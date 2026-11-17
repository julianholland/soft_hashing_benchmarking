"""Timings benchmark: how quickly structures can be added to a growing dataset, per DDA.

Repeats the benchmark SAMPLE_SIZE times with different seeds and writes mean/std CSVs
(rows = dataset size, columns = DDA) to output/. plot_timings.py reads them.
"""

from pathlib import Path

import pandas as pd
from readysetgo.structure_clustering.global_descriptors.atomic_distances_descriptor import (
    AtomicDistancesDescriptor,
)

from soft_hashing_benchmarking.benchmarks.timings import run_timings_benchmark
from soft_hashing_benchmarking.common.dda_setup import set_up_duplicate_detection_algorithms

OUTPUT_DIR = Path(__file__).resolve().parent / "output"

ALGORITHMS = ["hash_gauss_200", "distance_matrix"]
ACCEPTANCE_RATE = 0.5
SAMPLE_SIZE = 5
STEP_SIZE = 500
NUMBER_OF_STRUCTURES = 5000
BASE_SEED = 803


def main(
    output_dir: Path = OUTPUT_DIR,
    algorithms: list[str] = ALGORITHMS,
    sample_size: int = SAMPLE_SIZE,
    step_size: int = STEP_SIZE,
    number_of_structures: int = NUMBER_OF_STRUCTURES,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dda_dict = set_up_duplicate_detection_algorithms(AR=ACCEPTANCE_RATE, algorithms=algorithms)

    time_dfs, memory_dfs = [], []
    for i in range(sample_size):
        timings, memory = run_timings_benchmark(
            dda_dict,
            global_descriptor=AtomicDistancesDescriptor(),
            step_size=step_size,
            number_of_structures=number_of_structures,
            seed=BASE_SEED + i,
        )
        time_dfs.append(pd.DataFrame(timings))
        memory_dfs.append(pd.DataFrame(memory))

    for name, dfs in (("timings", time_dfs), ("memory", memory_dfs)):
        grouped = pd.concat(dfs).groupby(level=0)
        grouped.mean().to_csv(output_dir / f"{name}_mean.csv")
        grouped.std().to_csv(output_dir / f"{name}_std.csv")
    print(f"Wrote CSVs to {output_dir}")


if __name__ == "__main__":
    main()
