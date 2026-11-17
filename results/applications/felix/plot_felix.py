"""Plot unique structures / eliminations vs tolerance for the Felix dataset (prototype)."""

import pandas as pd
from run_felix import OUTPUT_DIR, SWEEP_CSV

from soft_hashing_benchmarking.plotting.tolerance_sweep import plot_tolerance_sweep

if __name__ == "__main__":
    plot_tolerance_sweep(pd.read_csv(SWEEP_CSV), OUTPUT_DIR / "tolerance_effect_on_uniqueness.png")
