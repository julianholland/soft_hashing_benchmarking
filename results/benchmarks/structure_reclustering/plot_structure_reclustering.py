"""Plots for the structure reclustering (LJ38) benchmark: per descriptor, ``structure_reclustering_<descriptor>.png``
with one panel per rattle std and horizontal stacked TP/FN/FP/TN bars per DDA (colour = DDA, hatch = category)."""

from pathlib import Path

from run_structure_reclustering import OUTPUT_DIR

from soft_hashing_benchmarking.plotting.structure_reclustering import plot_structure_reclustering_results


def main(output_dir: Path = OUTPUT_DIR) -> None:
    for path in plot_structure_reclustering_results(output_dir):
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
