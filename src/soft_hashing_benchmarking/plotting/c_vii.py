"""Plot for the C-VII application (``applications.c_vii``): tolerance probes on the C24 dataset.

One panel per DDA (SH, MH, DM, as in the LJ38 plots, titled Single Hashing / Multi Hashing / Distance Matrix in
black), its lines in the DDA's palette colour from ``plot_benchmark_results``. Within a panel, one line per global
descriptor, told apart by line style (``DESCRIPTOR_STYLES``; one shared descriptor key right of the panels): structures removed
per sweep step (the CSV's ``New Eliminations``: structures newly counted as duplicates since the previous tolerance; the
first point counts all removed up to the first tolerance; MultiHashing can go slightly negative as its grids shift)
against relative tolerance, the tolerance / the pair's sweep maximum (where fewer than 5% of structures are left
unique), since descriptors and DDAs have very different tolerance scales. Text at the benchmark paper size
(``structure_reclustering.PAPER_STYLE``). Sweeps from before the relative sweep (no ``Relative Tolerance`` column) are skipped.
"""

from pathlib import Path

import warnings

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from soft_hashing_benchmarking.applications.c_vii import GLOBAL_DESCRIPTORS, read_tolerances
from soft_hashing_benchmarking.plotting.plot_benchmark_results import get_hex_color_from_shorthand, get_shorthand_name
from soft_hashing_benchmarking.plotting.structure_reclustering import PAPER_STYLE

DDA_ORDER = ("SH", "MH", "DM")
DDA_TITLES = {"SH": "Single Hashing", "MH": "Multi Hashing", "DM": "Distance Matrix"}
DESCRIPTOR_STYLES = {"ADV": "-", "MBTR": "--", "GlobalSOAP": "-."}
EXTRA_STYLES = (":", (0, (5, 1, 1, 1, 1, 1)), (0, (1, 3)))
OUTPUT_NAME = "c_vii_tolerance_probe.png"


def descriptor_style(descriptor: str, others: list[str]) -> str | tuple:
    if descriptor in DESCRIPTOR_STYLES:
        return DESCRIPTOR_STYLES[descriptor]
    return EXTRA_STYLES[others.index(descriptor) % len(EXTRA_STYLES)]


def load_probes(output_dir: Path) -> pd.DataFrame:
    """Every sweep listed in ``tolerances.csv``, with ``Shorthand`` (SH/MH/DM) and ``Relative Tolerance``."""
    output_dir = Path(output_dir)
    frames = []
    for _, row in read_tolerances(output_dir).iterrows():
        path = output_dir / row["Descriptor"] / f"tolerance_probe_results_{row['DDA']}.csv"
        if not path.exists():
            continue
        sweep = pd.read_csv(path)
        if "Relative Tolerance" not in sweep or pd.isna(row.get("Sweep Max Tolerance")):
            warnings.warn(f"Skipping {path}: made before relative sweeps; rerun run_c_vii.py for this pair.")
            continue
        sweep["Descriptor"], sweep["DDA"] = row["Descriptor"], row["DDA"]
        sweep["Shorthand"] = get_shorthand_name(row["DDA"])
        frames.append(sweep)
    if not frames:
        raise FileNotFoundError(f"No tolerance probe CSVs listed in {output_dir}/tolerances.csv.")
    return pd.concat(frames, ignore_index=True)


def plot_c_vii(output_dir: Path) -> Path:
    """Write ``c_vii_tolerance_probe.png`` in ``output_dir``."""
    output_dir = Path(output_dir)
    probes = load_probes(output_dir)
    shorthands = [s for s in DDA_ORDER if s in set(probes["Shorthand"])]
    descriptors = [d for d in GLOBAL_DESCRIPTORS if d in set(probes["Descriptor"])]
    descriptors += sorted(set(probes["Descriptor"]) - set(descriptors))
    others = [d for d in descriptors if d not in DESCRIPTOR_STYLES]

    with plt.rc_context(PAPER_STYLE):
        fig, axes = plt.subplots(1, len(shorthands), figsize=(7 * len(shorthands) + 3.5, 6.5), dpi=300, sharey=True,
                                 squeeze=False)
        axes = axes[0]
        for ax, shorthand in zip(axes, shorthands):
            colour = get_hex_color_from_shorthand(shorthand)
            for descriptor in descriptors:
                rows = probes[(probes["Shorthand"] == shorthand) & (probes["Descriptor"] == descriptor)]
                if rows.empty:
                    continue
                rows = rows.sort_values("Relative Tolerance")
                ax.plot(rows["Relative Tolerance"], rows["New Eliminations"],
                        linestyle=descriptor_style(descriptor, others), color=colour)
            ax.axhline(0, color="grey", linewidth=0.8)
            ax.set_title(DDA_TITLES.get(shorthand, shorthand))
            ax.set_xlim(0, 1)
            ax.grid(alpha=0.3)
        axes[0].set_ylabel("Structures removed per step")
        axes[len(axes) // 2].set_xlabel("Relative tolerance (1 = under 5% unique)")
        # one key for every panel: the descriptors' line styles, in black (each panel has its DDA's colour)
        handles = [Line2D([], [], color="black", linestyle=descriptor_style(d, others)) for d in descriptors]
        fig.tight_layout(rect=(0, 0, 1 - 3.5 / fig.get_figwidth(), 1))
        fig.legend(handles, descriptors, loc="center left", frameon=False, handlelength=3, title="Descriptor",
                   bbox_to_anchor=(axes[-1].get_position().x1 + 0.01, 0.55))
        output_path = output_dir / OUTPUT_NAME
        fig.savefig(output_path)
    plt.close(fig)
    return output_path
