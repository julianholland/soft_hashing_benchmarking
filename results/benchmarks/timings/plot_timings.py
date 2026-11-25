"""Plot for the timings benchmark: ``timings_and_memory_addition.png`` (``plotting.timings``), three panels: mean +/-
std over seeds of the time to add a vector, the average time to create the whole dataset, and the memory used."""

from pathlib import Path

from run_timings import OUTPUT_DIR

from soft_hashing_benchmarking.plotting.timings import plot_timings_and_memory


def main(output_dir: Path = OUTPUT_DIR) -> None:
    output_dir = Path(output_dir)
    if not any(output_dir.glob("*_timings_and_memory_addition_*.csv")):
        raise FileNotFoundError(f"No timings CSVs in {output_dir}; run run_timings.py first.")
    plot_timings_and_memory(output_dir)


if __name__ == "__main__":
    main()
