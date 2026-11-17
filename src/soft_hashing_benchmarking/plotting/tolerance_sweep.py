"""Plot the output of :func:`soft_hashing_benchmarking.common.tuning.tolerance_sweep` (used by C-VII and Felix)."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

COLOURS = ["#29485d", "#006c66", "#37947a", "#a5b631"]


def plot_tolerance_sweep(results_df: pd.DataFrame, output_path: Path, dpi: int = 300) -> None:
    """Unique structures and new eliminations vs tolerance."""
    plt.rcParams.update({"font.size": 18})
    fig, ax = plt.subplots(figsize=(10, 6))
    lw = 3
    ax.plot(results_df["tolerance"], results_df["unique_structures"], marker="o",
            label="Unique Structures", color=COLOURS[1], linewidth=lw)
    ax.plot(results_df["tolerance"], results_df["eliminations"], marker="o",
            label="Eliminations", color=COLOURS[3], linewidth=lw)
    ax.set_xlabel("Tolerance")
    ax.set_ylabel("Number of Dataset structures")
    ax.grid(True)
    ax.legend()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
