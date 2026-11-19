"""Plots for the timings benchmark, using multi_hash_paper_data's plotting: mean +/- std over seeds of the time
to add a vector (``timings_addition.png``) and of the memory used (``memory_addition.png``)."""

from pathlib import Path

import matplotlib.pyplot as plt
from run_timings import OUTPUT_DIR

from soft_hashing_benchmarking.plotting.plot_benchmark_results import plot_memory_addition, plot_timings_addition


def main(output_dir: Path = OUTPUT_DIR) -> None:
    output_dir = Path(output_dir)
    if not any(output_dir.glob("*_timings_and_memory_addition_*.csv")):
        raise FileNotFoundError(f"No timings CSVs in {output_dir}; run run_timings.py first.")
    plot_timings_addition(output_dir)
    plt.close("all")
    plot_memory_addition(output_dir)
    plt.close("all")


if __name__ == "__main__":
    main()
