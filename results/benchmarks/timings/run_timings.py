"""Timings benchmark: how quickly structures can be added to a growing dataset, per DDA.

One run per seed. For each DDA and seed, writes
``output/<label>_timings_and_memory_addition_<seed>.csv`` (label ``MultiHashing_1``, ``MultiHashing_200`` or
``DistanceMatrix``), columns ``Number of Structures``, ``Average Time per Vector``, ``Memory Usage (Bytes)``:
the layout multi_hash_paper_data's timings/memory plots read (see plot_timings.py).
"""

from pathlib import Path

import pandas as pd

from soft_hashing_benchmarking.benchmarks.timings import run_timings_benchmark
from soft_hashing_benchmarking.common.adv_descriptor import ADVDescriptor
from soft_hashing_benchmarking.common.dda_setup import paper_label, set_up_duplicate_detection_algorithms

OUTPUT_DIR = Path(__file__).resolve().parent / "output"

ALGORITHMS = ["hash_1", "hash_200", "distance_matrix"]  # the paper plots show SH (N=1), MH (N=200) and DM
SIGMA_ACCEPTANCE_THRESHOLD = 1
TOLERANCE = 0.01
SEEDS = [803, 804, 805, 806, 807]
STEP_SIZE = 500
NUMBER_OF_STRUCTURES = 20000


def results_csv(output_dir: Path, label: str, seed: int) -> Path:
    return Path(output_dir) / f"{label}_timings_and_memory_addition_{seed}.csv"


def main(
    output_dir: Path = OUTPUT_DIR,
    algorithms: list[str] = ALGORITHMS,
    seeds: list[int] = SEEDS,
    step_size: int = STEP_SIZE,
    number_of_structures: int = NUMBER_OF_STRUCTURES,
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
