"""Plots for the timings benchmark (``plotting.timings``), three panels each: mean +/- std over seeds of the time to
add a vector, the average time to create the whole dataset, and the memory used.

* ``timings_and_memory_addition.png``: SH, MH, DM.
* ``timings_and_memory_addition_hybrid.png``: the same with MH-hybrid.
* ``paper_timings_and_memory_addition.png``: SH, MH, DM, all three panels with much larger text.
"""

from pathlib import Path

from run_timings import OUTPUT_DIR

from soft_hashing_benchmarking.plotting.timings import plot_timings_and_memory


def main(output_dir: Path = OUTPUT_DIR) -> None:
    output_dir = Path(output_dir)
    if not any(output_dir.glob("*_timings_and_memory_addition_*.csv")):
        raise FileNotFoundError(f"No timings CSVs in {output_dir}; run run_timings.py first.")
    for include_hybrid in (False, True):
        plot_timings_and_memory(output_dir, include_hybrid=include_hybrid)
    plot_timings_and_memory(output_dir, include_hybrid=False, paper=True)


if __name__ == "__main__":
    main()
