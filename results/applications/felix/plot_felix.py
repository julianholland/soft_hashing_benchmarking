"""Plot unique structures / eliminations vs tolerance for the Felix dataset (prototype)."""

from pathlib import Path

import pandas as pd
from run_felix import OUTPUT_DIR, SWEEP_CSV_NAME

from soft_hashing_benchmarking.plotting.tolerance_sweep import plot_tolerance_sweep


def main(output_dir: Path = OUTPUT_DIR) -> None:
    output_dir = Path(output_dir)
    plot_tolerance_sweep(pd.read_csv(output_dir / SWEEP_CSV_NAME), output_dir / "tolerance_effect_on_uniqueness.png")


if __name__ == "__main__":
    main()
