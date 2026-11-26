"""Timings benchmark: how quickly structures can be added to a growing dataset, per DDA.

One run per seed. For each DDA and seed, writes
``output/<label>_timings_and_memory_addition_<seed>.csv`` (label ``MultiHashing_1``, ``MultiHashing_200``,
``MultiHashing_200_index`` (MH-hybrid) or ``DistanceMatrix``), columns ``Number of Structures``,
``Average Time per Vector``, ``Memory Usage (Bytes)``: the layout multi_hash_paper_data's timings/memory plots read
(see plot_timings.py; the paper's memory plot ignores ``MultiHashing_200_index``, whose tables are on disk).

MultiHashing timings include a ``flush()`` after every batch (see ``benchmarks.timings``), so they are not
comparable with runs made before that change. MH-hybrid saves its index only every ``HYBRID_FLUSH_EVERY`` vectors
(and after the last batch): saving after every 200-vector batch wrote 200 segment files each time and left every
lookup searching many small segments (~11 ms per vector vs ~4.6 ms now, MH ~1.9 ms). Hybrid runs from before
2026-11-26 flushed every batch.
"""

from pathlib import Path

import pandas as pd

from soft_hashing_benchmarking.benchmarks.timings import run_timings_benchmark
from soft_hashing_benchmarking.common.adv_descriptor import ADVDescriptor
from soft_hashing_benchmarking.common.dda_setup import paper_label, set_up_duplicate_detection_algorithms

OUTPUT_DIR = Path(__file__).resolve().parent / "output"

# SH (N=1), MH (N=200), MH-hybrid (N=200, hash tables in an on-disk storage index) and DM
ALGORITHMS = ["hash_1", "hash_200", "hash_index_200", "distance_matrix"]
SIGMA_ACCEPTANCE_THRESHOLD = 1
TOLERANCE = 0.01
SEEDS = [803, 804, 805, 806, 807]
STEP_SIZE = 200
NUMBER_OF_STRUCTURES = 20000
# MH-hybrid: fsync its index files on every flush? Off = files are written but the OS puts them on disk in the
# background, so the timings measure the hybrid storage itself, not btrfs's fsync latency (~76 s vs ~1 s per 2000).
INDEX_FSYNC = False
# MH-hybrid: vectors between index saves (each save is 1M hashes at N=200); None = after every batch.
HYBRID_FLUSH_EVERY = 5000


def results_csv(output_dir: Path, label: str, seed: int) -> Path:
    return Path(output_dir) / f"{label}_timings_and_memory_addition_{seed}.csv"


def main(
    output_dir: Path = OUTPUT_DIR,
    algorithms: list[str] = ALGORITHMS,
    seeds: list[int] = SEEDS,
    step_size: int = STEP_SIZE,
    number_of_structures: int = NUMBER_OF_STRUCTURES,
    index_fsync: bool = INDEX_FSYNC,
    hybrid_flush_every: int | None = HYBRID_FLUSH_EVERY,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dda_dict = set_up_duplicate_detection_algorithms(
        algorithms=algorithms, sigma_acceptance_threshold=SIGMA_ACCEPTANCE_THRESHOLD
    )
    labels = {name: paper_label(dda) for name, dda in dda_dict.items()}

    for seed in seeds:
        timings, memory = run_timings_benchmark(
            dda_dict,
            global_descriptor=ADVDescriptor(structure=None, max_distance=10.0, gd_dimensions=128),
            step_size=step_size,
            number_of_structures=number_of_structures,
            seed=seed,
            tolerance=TOLERANCE,
            index_root=output_dir / "hash_index",  # MH-hybrid's temporary indexes, on the same disk as the results
            index_fsync=index_fsync,
            hybrid_flush_every=hybrid_flush_every,
        )
        for name, label in labels.items():
            sizes = sorted(timings[name])
            pd.DataFrame(
                {
                    "Number of Structures": sizes,
                    "Average Time per Vector": [timings[name][n] for n in sizes],
                    "Memory Usage (Bytes)": [memory[name][n] for n in sizes],
                }
            ).to_csv(results_csv(output_dir, label, seed), index=False)
    print(f"Wrote CSVs to {output_dir}")


if __name__ == "__main__":
    main()
