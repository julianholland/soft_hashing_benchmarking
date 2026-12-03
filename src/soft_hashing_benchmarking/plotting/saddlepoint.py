"""Cross-descriptor plot for the saddlepoint (2GI) benchmark.

``saddlepoint_mean_q2gi.png``: Q2GI (the transition-point accuracy) averaged over the LJ cluster sizes, against
rattle magnitude, one panel per global descriptor and one line per DDA (SH, MH, DM). Same layout and style as the
structure reclustering :math:`Q_{LJ38}` plot (``plotting.structure_reclustering.plot_q_lj38``), with the mean Q2GI on
the y-axis. Read from every ``<output_dir>/<descriptor>/size_data.csv`` (the last row per size and magnitude, as in
the cumulative bar chart of ``plot_benchmark_results``).

``paper_saddlepoint_mean_q2gi.png``: the same plot with much larger text.

``saddlepoint_isomers.png`` (``plot_isomer_table``): a table of the structures the benchmark interpolates between,
one row per LJ cluster size: the size, the LxI (low-x isomer: the cluster and its mirror image, the moving atom in
place) and the ExI (equidistant-x isomer: the moving atom at the midpoint between the two groups), unrattled, as
``TwoGroupInterpolation.base_isomers`` builds them. Viewed perpendicular to x (the interpolation axis), turned about
x so the cluster's widest spread is in the picture plane; the moving atom is in MH orange, the rest grey. Text at
``ISOMER_FONT_SIZE``.

``saddlepoint_cartoon_isomers.png`` (``plot_cartoon_and_isomers``): two panels, the 2GI cartoon
(``latex_files/images/2gi_cartoon.png``) on the left and the isomer table on the right.
"""

from pathlib import Path

import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ase import Atoms
from ase.visualize.plot import plot_atoms

from soft_hashing_benchmarking.plotting.plot_benchmark_results import get_hex_color_from_shorthand
from soft_hashing_benchmarking.plotting.structure_reclustering import PAPER_STYLE, DDA_ORDER, _ordered_descriptors

MEAN_Q2GI_PNG = "saddlepoint_mean_q2gi.png"
ISOMERS_PNG = "saddlepoint_isomers.png"
CARTOON_ISOMERS_PNG = "saddlepoint_cartoon_isomers.png"
ISOMER_FONT_SIZE = 28
ISOMER_HEADERS = ("LJ Cluster Size", "Low-x Isomer", "Equidistant-x Isomer")
ATOM_RADIUS = 0.5  # LJ units: nearest neighbours ~1.12 apart
ATOM_GREY = "#B0B0B0"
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


def isomers(sizes: list[int]) -> dict[int, tuple[Atoms, Atoms, int]]:
    """Per LJ size: (LxI, ExI, moving atom index), unrattled, from ``TwoGroupInterpolation.base_isomers``."""
    from soft_hashing_benchmarking.benchmarks.two_group_interpolation import TwoGroupInterpolation

    result = {}
    with tempfile.TemporaryDirectory() as scratch:  # the benchmark object always opens a run.log
        for size in sizes:
            benchmark = TwoGroupInterpolation(None, None, structure_size=size, output_dir=Path(scratch),
                                              log_to_console=False)
            result[size] = benchmark.base_isomers()
    return result


def view_turned(structure: Atoms, reference: Atoms) -> Atoms:
    """``structure`` turned about the x-axis so ``reference``'s widest spread perpendicular to x lies along y (the
    picture's vertical), seen along z."""
    yz = reference.positions[:, 1:] - reference.positions[:, 1:].mean(axis=0)
    if len(yz) < 2 or np.allclose(yz, 0):
        return structure.copy()
    _, vectors = np.linalg.eigh(yz.T @ yz)
    angle = np.degrees(np.arctan2(vectors[1, -1], vectors[0, -1]))  # major axis angle from y towards z
    turned = structure.copy()
    turned.rotate(-angle, "x", center=(0, 0, 0))
    return turned


def plot_isomer_table(sizes: list[int], output_path: Path) -> Path:
    """Table figure: a header row (``ISOMER_HEADERS``), then per size its number, LxI and ExI images."""
    structures = isomers(sizes)
    # one common scale: every image cell spans the widest structure
    width = max(np.ptp(lxi.positions[:, 0]) for lxi, _, _ in structures.values()) + 2 * ATOM_RADIUS + 0.4
    height = max(max(np.ptp(view_turned(s, lxi).positions[:, 1]) for s in (lxi, exi))
                 for lxi, exi, _ in structures.values()) + 2 * ATOM_RADIUS + 0.4
    cell_w, cell_h = 0.45 * width, max(0.45 * height, 0.8)  # inches
    first_w, header_h = 0.155 * ISOMER_FONT_SIZE, 0.05 * ISOMER_FONT_SIZE  # fits the bold header text
    fig_w, fig_h = first_w + 2 * cell_w, header_h + cell_h * len(sizes)
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=300)

    def box(x, y, w, h):  # figure-fraction rectangle from inches (y from the top)
        return [x / fig_w, 1 - (y + h) / fig_h, w / fig_w, h / fig_h]

    lines = fig.add_axes([0, 0, 1, 1], zorder=-1)
    lines.set_axis_off()
    lines.set_xlim(0, fig_w)
    lines.set_ylim(fig_h, 0)
    for y in [0, header_h] + [header_h + cell_h * (i + 1) for i in range(len(sizes))]:
        lines.axhline(y, color="black", linewidth=1.5 if y in (0, header_h, fig_h) else 0.5)
    for x in (first_w, first_w + cell_w):
        lines.axvline(x, color="black", linewidth=0.5)
    for x, w, text in zip((0, first_w, first_w + cell_w), (first_w, cell_w, cell_w), ISOMER_HEADERS):
        lines.text(x + w / 2, header_h / 2, text, ha="center", va="center", fontsize=ISOMER_FONT_SIZE,
                   weight="bold")

    for row, size in enumerate(sizes):
        lxi, exi, moving = structures[size]
        top = header_h + cell_h * row
        lines.text(first_w / 2, top + cell_h / 2, str(size), ha="center", va="center",
                   fontsize=ISOMER_FONT_SIZE)
        for col, structure in enumerate((lxi, exi)):
            ax = fig.add_axes(box(first_w + col * cell_w, top, cell_w, cell_h))
            turned = view_turned(structure, lxi)
            colours = [ATOM_GREY] * len(turned)
            colours[moving] = get_hex_color_from_shorthand("MH")
            # plot_atoms puts the drawing's lower-left corner (atom edges) at the origin; centre it with the limits
            plot_atoms(turned, ax, radii=ATOM_RADIUS, colors=colours, offset=(0, 0))
            drawn_h = np.ptp(turned.positions[:, 1]) + 2 * ATOM_RADIUS
            ax.set_xlim(-0.2, width - 0.2)
            ax.set_ylim(-(height - drawn_h) / 2, drawn_h + (height - drawn_h) / 2)
            ax.set_aspect("equal")
            ax.set_axis_off()
    fig.savefig(output_path)
    plt.close(fig)
    return Path(output_path)


def plot_cartoon_and_isomers(cartoon_path: Path, isomers_path: Path, output_path: Path) -> Path:
    """Two panels side by side: the cartoon image (left) and the isomer table image (right), each drawn at the same
    width, the cartoon centred vertically against the taller table."""
    left, right = plt.imread(cartoon_path), plt.imread(isomers_path)
    ratio_left, ratio_right = left.shape[0] / left.shape[1], right.shape[0] / right.shape[1]  # height / width
    panel_w = 10.0  # inches per panel
    fig, axes = plt.subplots(1, 2, figsize=(2 * panel_w, panel_w * max(ratio_left, ratio_right)), dpi=300,
                             gridspec_kw={"wspace": 0.04})
    for ax, image in zip(axes, (left, right)):
        ax.imshow(image, interpolation="lanczos")
        ax.set_axis_off()
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.savefig(output_path)
    plt.close(fig)
    return Path(output_path)
