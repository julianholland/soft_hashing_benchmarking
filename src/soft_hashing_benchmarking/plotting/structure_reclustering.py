"""Plots for the structure reclustering (LJ38) benchmark.

One figure per tolerance fraction (each DDA's ceiling, i.e. its maximum tolerance with no false positives among the
LJ38 minima, or a fraction of it), with one panel per global descriptor. In each panel the rattle stds run down the
y-axis, each with a group of three horizontal stacked bars (SH, MH, DM, coloured with the palette of
``plot_benchmark_results`` and identified by a colour key), like the grouped bars of
``plot_bar_chart_for_perturbation_magnitude_change``. The LJ temperature of each rattle std is on the right-hand axis.

Each bar is split into TP, TN, FP, FN (``PLOT_ORDER``: the correct predictions together, then the wrong ones). The hatch direction gives the prediction (``///`` = duplicate, ``\\\\\\`` =
unique). The fill gives correctness: true = coloured fill with white hatching; false = white fill with coloured
hatching.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from soft_hashing_benchmarking.benchmarks.structure_reclustering import CATEGORIES
from soft_hashing_benchmarking.plotting.plot_benchmark_results import get_hex_color_from_shorthand, get_shorthand_name

PREDICTED_DUPLICATE_HATCH = "///"
PREDICTED_UNIQUE_HATCH = "\\\\\\"
# category -> (hatch, correct?)
STYLES = {
    "TP": (PREDICTED_DUPLICATE_HATCH, True),
    "FN": (PREDICTED_UNIQUE_HATCH, False),
    "FP": (PREDICTED_DUPLICATE_HATCH, False),
    "TN": (PREDICTED_UNIQUE_HATCH, True),
}
CATEGORY_NAMES = {
    "TP": "True positive (parent kept, duplicate)",
    "FN": "False negative (parent kept, unique)",
    "FP": "False positive (parent removed, duplicate)",
    "TN": "True negative (parent removed, unique)",
}
DDA_ORDER = ("SH", "MH", "DM")
GD_ORDER = ("MBTR", "ADV", "GlobalSOAP")  # panel order; other descriptors follow alphabetically
PLOT_ORDER = ("TP", "TN", "FP", "FN")  # trues together, then falses
BAR_HEIGHT = 0.26
KEY_GREY = "#555555"


def format_temperature(temperature: float) -> str:
    """Kelvin label: scientific notation above 1000 K."""
    return f"{temperature:.1e} K" if temperature > 1000 else f"{temperature:.0f} K"


def category_style(category: str, colour: str) -> dict:
    hatch, correct = STYLES[category]
    if correct:
        return dict(facecolor=colour, hatch=hatch, hatchcolor="white")
    return dict(facecolor="white", hatch=hatch, hatchcolor=colour)


def _ordered_labels(labels) -> list[str]:
    return sorted(set(labels), key=lambda label: DDA_ORDER.index(get_shorthand_name(label)))


def fraction_title(fraction: float) -> str:
    """Figure title for a tolerance fraction. The ceiling is the largest tolerance with no false positives among the
    LJ38 minima (all of them still unique)."""
    base = "maximum with no false positives"
    if fraction == 1:
        return f"Tolerance = {base}"
    if fraction > 0 and (1 / fraction).is_integer():
        return f"Tolerance = 1/{int(1 / fraction)} × {base}"
    return f"Tolerance = {fraction:g} × {base}"


def _ordered_descriptors(names) -> list[str]:
    known = [name for name in GD_ORDER if name in names]
    return known + sorted(set(names) - set(known))


def plot_tolerance_fraction(confusions: dict[str, pd.DataFrame], fraction: float, output_path: Path) -> Path:
    """One figure for ``fraction``: a panel per global descriptor (``confusions``: descriptor name -> its
    ``confusion.csv``), saved to ``output_path``."""
    names = _ordered_descriptors(list(confusions))
    panels = {name: confusions[name][confusions[name]["Tolerance Fraction"] == fraction] for name in names}
    if any(panel.empty for panel in panels.values()):
        missing = [name for name, panel in panels.items() if panel.empty]
        raise ValueError(f"No results at tolerance fraction {fraction:g} for {missing}.")
    combined = pd.concat(panels.values())
    stds = sorted(combined["Rattle Std"].unique())
    labels = _ordered_labels(combined["DDA"])
    # same rattled structures (same seeds) for every descriptor, so one temperature per rattle std
    temperatures = combined.groupby("Rattle Std")["Temperature"].first()[stds].to_numpy()
    total = int(combined[list(CATEGORIES)].sum(axis=1).max())
    y = np.arange(len(stds))
    offsets = (np.arange(len(labels)) - (len(labels) - 1) / 2) * BAR_HEIGHT

    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names) + 1.2, 0.75 * len(stds) + 1.6),
                             dpi=300, sharey=True, squeeze=False)
    axes = axes[0]
    for ax, name in zip(axes, names):
        panel = panels[name].set_index(["DDA", "Rattle Std"])
        for offset, label in zip(offsets, labels):
            colour = get_hex_color_from_shorthand(get_shorthand_name(label))
            left = np.zeros(len(stds))
            for category in PLOT_ORDER:
                widths = np.array([panel.loc[(label, std), category] if (label, std) in panel.index else 0
                                   for std in stds])
                ax.barh(y + offset, widths, left=left, height=BAR_HEIGHT, edgecolor="black", linewidth=0.4,
                        **category_style(category, colour))
                left += widths
        ax.set_xlim(0, total)
        ax.set_xlabel("Rattled structures")
        ax.set_title(name, fontsize=9)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y, [f"{std:g}" for std in stds])
    axes[0].set_ylabel(r"Rattle std ($\sigma$)")
    axes[0].set_ylim(len(stds) - 0.5, -0.5)  # smallest rattle at the top

    ax_temperature = axes[-1].twinx()
    ax_temperature.set_ylim(axes[-1].get_ylim())
    ax_temperature.set_yticks(y, [format_temperature(t) for t in temperatures], fontsize=7)
    ax_temperature.tick_params(axis="y", length=0)
    ax_temperature.set_ylabel("Lennard-Jones temperature")

    dda_handles = [
        Patch(facecolor=get_hex_color_from_shorthand(get_shorthand_name(label)), edgecolor="black", linewidth=0.4,
              label=get_shorthand_name(label))
        for label in labels
    ]
    category_handles = [Patch(edgecolor="black", linewidth=0.4, label=CATEGORY_NAMES[c], **category_style(c, KEY_GREY))
                        for c in PLOT_ORDER]
    swatch = dict(fontsize=7, frameon=False, handlelength=3, handleheight=1.6, loc="lower center")
    fig.legend(handles=category_handles, ncol=2, bbox_to_anchor=(0.5, 0), **swatch)
    fig.legend(handles=dda_handles, ncol=len(dda_handles), bbox_to_anchor=(0.5, 0.075), **swatch)
    fig.suptitle(fraction_title(fraction), fontsize=10)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_structure_reclustering_results(output_dir: Path) -> list[Path]:
    """Read every ``<output_dir>/<descriptor>/confusion.csv`` and write one figure per tolerance fraction,
    ``<output_dir>/structure_reclustering_tolerance_<fraction>.png``, with a panel per descriptor."""
    output_dir = Path(output_dir)
    csvs = sorted(output_dir.glob("*/confusion.csv"))
    if not csvs:
        raise FileNotFoundError(f"No */confusion.csv in {output_dir}; run run_structure_reclustering.py first.")
    confusions = {csv.parent.name: pd.read_csv(csv) for csv in csvs}
    fractions = sorted(set().union(*(set(df["Tolerance Fraction"]) for df in confusions.values())), reverse=True)
    return [
        plot_tolerance_fraction(confusions, fraction, output_dir / f"structure_reclustering_tolerance_{fraction:g}.png")
        for fraction in fractions
    ]
