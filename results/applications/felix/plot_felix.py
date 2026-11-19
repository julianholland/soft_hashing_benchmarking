"""Tolerance-probe plot (unique structures and new eliminations vs tolerance) for the Felix dataset (prototype), using
multi_hash_paper_data's ``plot_tolerance_probe``. Writes ``<csv stem>.png`` next to the CSV."""

from pathlib import Path

import matplotlib.pyplot as plt
from run_felix import OUTPUT_DIR, SWEEP_CSV_NAME

from soft_hashing_benchmarking.plotting.plot_benchmark_results import plot_tolerance_probe


def main(output_dir: Path = OUTPUT_DIR) -> None:
    plot_tolerance_probe(Path(output_dir) / SWEEP_CSV_NAME)
    plt.close("all")


if __name__ == "__main__":
    main()
