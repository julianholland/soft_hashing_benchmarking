"""Re-plot every methane tolerance probe (run_methane.py already plots after each run) with
multi_hash_paper_data's ``plot_tolerance_probe``."""

from pathlib import Path

import matplotlib.pyplot as plt
from run_methane import OUTPUT_DIR

from soft_hashing_benchmarking.plotting.plot_benchmark_results import plot_tolerance_probe


def main(output_dir: Path = OUTPUT_DIR) -> list[Path]:
    csv_paths = sorted(Path(output_dir).glob("*/tolerance_probe_results_*.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"No tolerance-probe CSVs in {output_dir}; run run_methane.py first.")
    for csv_path in csv_paths:
        plot_tolerance_probe(csv_path)
        plt.close("all")
    return csv_paths


if __name__ == "__main__":
    main()
