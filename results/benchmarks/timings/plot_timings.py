"""Plots for the timings benchmark, from the CSVs written by run_timings.py."""

import pandas as pd
from run_timings import OUTPUT_DIR

from soft_hashing_benchmarking.benchmarks.timings import scaling_factors
from soft_hashing_benchmarking.plotting.timings import plot_timings_and_memory, plot_timings_for_slides


def load(name: str) -> dict[str, dict[int, float]]:
    return pd.read_csv(OUTPUT_DIR / f"{name}.csv", index_col=0).to_dict(orient="dict")


def main() -> None:
    timings, timings_std = load("timings_mean"), load("timings_std")
    memory, memory_std = load("memory_mean"), load("memory_std")

    for label, results in (("time", timings), ("memory", memory)):
        for dda, factors in scaling_factors(results).items():
            print(f"{label} scaling (2N/N) for {dda}: {factors}")

    plot_timings_for_slides(timings, OUTPUT_DIR / "timings_for_slides.png", timings_error=timings_std)
    plot_timings_and_memory(timings, memory, OUTPUT_DIR / "timings_and_memory.png",
                            timings_error=timings_std, memory_error=memory_std)


if __name__ == "__main__":
    main()
