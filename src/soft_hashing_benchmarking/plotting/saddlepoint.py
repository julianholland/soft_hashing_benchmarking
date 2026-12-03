"""Cross-descriptor plot for the saddlepoint (2GI) benchmark.

``saddlepoint_mean_q2gi.png``: Q2GI (the transition-point accuracy) averaged over the LJ cluster sizes, against
rattle magnitude, one panel per global descriptor and one line per DDA (SH, MH, DM). Same layout and style as the
structure reclustering :math:`Q_{LJ38}` plot (``plotting.structure_reclustering.plot_q_lj38``), with the mean Q2GI on
the y-axis. Read from every ``<output_dir>/<descriptor>/size_data.csv`` (the last row per size and magnitude, as in
the cumulative bar chart of ``plot_benchmark_results``).

``paper_saddlepoint_mean_q2gi.png``: the same plot with much larger text.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from soft_hashing_benchmarking.plotting.plot_benchmark_results import get_hex_color_from_shorthand
from soft_hashing_benchmarking.plotting.structure_reclustering import PAPER_STYLE, DDA_ORDER, _ordered_descriptors

MEAN_Q2GI_PNG = "saddlepoint_mean_q2gi.png"
PAPER_MEAN_Q2GI_PNG = "paper_saddlepoint_mean_q2gi.png"


def mean_q2gi(size_data: pd.DataFrame, dda: str) -> pd.Series:
    """Mean Q2GI over cluster sizes per rattle magnitude (index, ascending) for ``dda`` (``"SH"``, ``"MH"``,
    ``"DM"``), from the ``<dda>_q2gi <magnitude>`` columns of ``size_data.csv``."""
    prefix = f"{dda.lower()}_q2gi "
    columns = [c for c in size_data.columns if c.startswith(prefix)]
    means = pd.Series({float(c[len(prefix):]): size_data[c].mean() for c in columns})
    return means.sort_index()


def plot_mean_q2gi(output_dir: Path, output_path: Path | None = None, paper: bool = False) -> Path:
    """Mean Q2GI over sizes against rattle magnitude: a panel per descriptor, a line per DDA. ``paper``: the same plot
    with much larger text (``PAPER_STYLE``, as the structure reclustering paper line graph), by default saved as
    ``PAPER_MEAN_Q2GI_PNG``."""
    output_dir = Path(output_dir)
    csvs = sorted(output_dir.glob("*/size_data.csv"))
    if not csvs:
        raise FileNotFoundError(f"No */size_data.csv in {output_dir}; run run_saddlepoint.py first.")
    size_data = {csv.parent.name: pd.read_csv(csv) for csv in csvs}
    names = _ordered_descriptors(list(size_data))
    sizes = sorted(set().union(*(set(df["size"]) for df in size_data.values())))

    with plt.rc_context(PAPER_STYLE if paper else {}):
        figsize = (7 * len(names), 6.5) if paper else (3.6 * len(names), 3.4)
        fig, axes = plt.subplots(1, len(names), figsize=figsize, dpi=300, sharey=True, squeeze=False)
        axes = axes[0]
        lowest = 0.0
        for ax, name in zip(axes, names):
            for dda in DDA_ORDER:
                means = mean_q2gi(size_data[name], dda)
                ax.plot(means.index, means.to_numpy(), marker="o", markersize=None if paper else 4,
                        color=get_hex_color_from_shorthand(dda), label=dda)
                lowest = min(lowest, means.min())
            ax.set_xscale("log")
            ax.set_xlabel(r"Rattle std ($\sigma$)")
            ax.set_title(name, fontsize=None if paper else 9)
            ax.grid(alpha=0.3)
        axes[0].set_ylim(min(0.0, lowest - 0.02), 1.02)  # Q2GI can dip just below 0
        axes[0].set_ylabel(f"Average Transition Point Accuracy\nfor LJ Clusters {sizes[0]}-{sizes[-1]}")
        axes[-1].legend(fontsize=None if paper else 7, frameon=False)
        fig.tight_layout()
        if output_path is None:
            output_path = output_dir / (PAPER_MEAN_Q2GI_PNG if paper else MEAN_Q2GI_PNG)
        fig.savefig(output_path)
    plt.close(fig)
    return Path(output_path)
