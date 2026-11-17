"""Plots for the timings benchmark, from the CSVs written by run_timings.py."""

from pathlib import Path

import pandas as pd
from run_timings import OUTPUT_DIR

from soft_hashing_benchmarking.benchmarks.timings import scaling_factors
from soft_hashing_benchmarking.plotting.timings import plot_timings_and_memory, plot_timings_for_slides


def load(output_dir: Path, name: str) -> dict[str, dict[int, float]]:
    return pd.read_csv(Path(output_dir) / f"{name}.csv", index_col=0).to_dict(orient="dict")


def main(output_dir: Path = OUTPUT_DIR) -> None:
    output_dir = Path(output_dir)
    timings, timings_std = load(output_dir, "timings_mean"), load(output_dir, "timings_std")
    memory, memory_std = load(output_dir, "memory_mean"), load(output_dir, "memory_std")

    for label, results in (("time", timings), ("memory", memory)):
        for dda, factors in scaling_factors(results).items():
            print(f"{label} scaling (2N/N) for {dda}: {factors}")

    plot_timings_for_slides(timings, output_dir / "timings_for_slides.png", timings_error=timings_std)
    plot_timings_and_memory(timings, memory, output_dir / "timings_and_memory.png",
                            timings_error=timings_std, memory_error=memory_std)


if __name__ == "__main__":
    main()
