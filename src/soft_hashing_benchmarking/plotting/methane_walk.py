"""The Boltzmann exploration figure (``applications.methane_walk``): two panels.

1. The methane study's 2D PCA (the full dataset's axes, from a methane graph landscape cache if there is one, else
   ``plotting.methane.dataset_pca``) as hexagons holding the explored core only (log colour scale), with every arrived
   sampled walk traced thinly on top (where they overlap, the walkers' density shows), the most probable Boltzmann
   path in bold, the start point (gold star) and the target, the core's
   lowest-energy structure (white diamond).
2. Energy profiles relative to the target against the path fraction (every path rescaled to the same length): the
   most probable path in bold, every arrived sampled walk traced thinly, and their median; the legend gives the
   uphill steps (how many, and their summed rise).

:func:`plot_path_structures` draws a second figure: every structure along the most probable path, with arrows
carrying each move's energy change and :math:`\\nu_{ij}` (hashes shared by the two structures), and the path's key
values (:func:`path_key_values`) underneath.

Text is at the benchmark paper size (``WALK_STYLE``: ``PAPER_STYLE`` scaled to this figure's width), so it prints
like the other full-width figures. Only the paths in ``PLOTTED_PATHS`` are drawn. The Dijkstra lowest-barrier path is still computed and saved by
``applications.methane_walk`` but left out of the figure: below its minimax barrier it ignores energy, so its profile
climbs and falls freely and added little next to the sampled walks.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm
from matplotlib.ticker import NullFormatter

from soft_hashing_benchmarking.applications.methane_walk import PROFILE_POINTS, uphill, walk_files
from soft_hashing_benchmarking.plotting.methane import dataset_pca, hex_counts, visible_cmap
from soft_hashing_benchmarking.plotting.plot_benchmark_results import get_hex_color_from_shorthand
from soft_hashing_benchmarking.plotting.structure_reclustering import PAPER_STYLE

WALK_COLOURS = {"dijkstra_lowest_barrier": get_hex_color_from_shorthand("DM"),
                "boltzmann_most_probable": get_hex_color_from_shorthand("MH")}
WALK_TITLES = {"dijkstra_lowest_barrier": "Dijkstra lowest barrier",
               "boltzmann_most_probable": "Boltzmann most probable"}
PLOTTED_PATHS = ("boltzmann_most_probable",)  # of WALK_PATH_NAMES; the Dijkstra path is saved but not drawn
FLUX_COLOUR = "#3b4f6b"
FIGSIZE = (15, 6.2)
# The paper's other full-width figures use PAPER_STYLE on 30-inch-wide figures; this one is FIGSIZE[0] wide, so its
# text is scaled by the same ratio to print at the same size at \linewidth.
_SCALE = FIGSIZE[0] / 30
WALK_STYLE = {key: PAPER_STYLE[key] * _SCALE for key in ("font.size", "axes.titlesize", "legend.fontsize")}


def pca_axes(output_dir: Path, vectors_npy: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(mean, axes_2d, explained)`` of the dataset's 2D PCA: from a methane graph landscape cache in
    ``output_dir`` (same descriptors) if there is one, else computed (one streamed pass)."""
    for cache in sorted(Path(output_dir).glob(f"landscape_{Path(vectors_npy).stem}_*.npz")):
        with np.load(cache) as landscape:
            return landscape["mean"], landscape["axes_2d"], landscape["explained"]
    pca = dataset_pca(vectors_npy)
    return pca.mean, pca.axes_2d, pca.explained


def project_rows(vectors_npy: Path, rows: np.ndarray, mean: np.ndarray, axes_2d: np.ndarray,
                 chunk: int = 1_000_000) -> np.ndarray:
    """``(len(rows), 2)`` PCA coordinates of descriptor rows ``rows`` (sorted reads from the memory-mapped array)."""
    vectors = np.load(vectors_npy, mmap_mode="r")
    rows = np.asarray(rows)
    order = np.argsort(rows)
    coordinates = np.empty((len(rows), 2))
    for start in range(0, len(rows), chunk):
        part = order[start:start + chunk]
        coordinates[part] = (np.asarray(vectors[rows[part]], dtype=np.float64) - mean) @ axes_2d.T
    return coordinates


def _walk_samples(files: dict) -> list[np.ndarray]:
    """The arrived sampled walks (loop-erased, core rows); none for walks saved before they were kept."""
    if not files["samples"].exists():
        return []
    with np.load(files["samples"]) as saved:
        rows, offsets = saved["rows"], saved["offsets"]
    return [rows[a:b] for a, b in zip(offsets[:-1], offsets[1:])]


def plot_boltzmann_walk(output_dir: Path, wlabel: str, vectors_npy: Path, gridsize: int = 60) -> Path:
    """Write ``boltzmann_walk_<wlabel>.png`` from a walk's saved files (``applications.methane_walk.walk_files``).
    ``vectors_npy`` holds the descriptors of the graph's structures (rows = frame indices)."""
    files = walk_files(output_dir, wlabel)
    table = pd.read_csv(files["paths"], dtype={"Shared With Previous": "Int64"})
    nodes = np.load(files["core"])
    samples = _walk_samples(files)
    profiles = np.load(files["profiles"])
    mean, axes_2d, explained = pca_axes(output_dir, vectors_npy)
    core_2d = project_rows(vectors_npy, nodes, mean, axes_2d)
    target_energy = float(table.loc[table["Path"] == PLOTTED_PATHS[0], "Energy"].iloc[-1])

    with plt.rc_context(WALK_STYLE):
        return _draw(files, table, nodes, samples, profiles, explained, core_2d, target_energy, gridsize)


def _draw(files, table, nodes, samples, profiles, explained, core_2d, target_energy, gridsize) -> Path:
    fig, (pca_ax, energy_ax) = plt.subplots(1, 2, figsize=FIGSIZE, dpi=300,
                                            gridspec_kw={"width_ratios": (1.15, 1)})
    pad = 0.03 * (core_2d.max(axis=0) - core_2d.min(axis=0))
    extent = (core_2d[:, 0].min() - pad[0], core_2d[:, 0].max() + pad[0],
              core_2d[:, 1].min() - pad[1], core_2d[:, 1].max() + pad[1])
    centres, counts = hex_counts(core_2d, gridsize, extent)
    visited = counts > 0
    hexes = pca_ax.hexbin(*centres[visited].T, C=counts[visited], reduce_C_function=np.max, gridsize=gridsize,
                          extent=extent, cmap=visible_cmap("Greys", 0.15), norm=LogNorm(vmin=1, vmax=max(counts.max(), 2)),
                          linewidths=0, rasterized=True, zorder=1)
    bar = fig.colorbar(hexes, ax=pca_ax, pad=0.02, fraction=0.045, label="Core structures per hexagon (log scale)")
    ticks = [m * 10**e for e in range(int(np.log10(max(counts.max(), 1))) + 1) for m in (1, 2, 5)
             if m * 10**e <= counts.max()]
    bar.set_ticks(ticks, labels=[f"{t:,}" for t in ticks])  # 1, 2, 5, 10, 20, ... on the log scale
    bar.ax.yaxis.set_minor_formatter(NullFormatter())
    if samples:  # every arrived sampled walk, traced thinly
        segments = [core_2d[path] for path in samples if len(path) > 1]
        pca_ax.add_collection(LineCollection(segments, colors=FLUX_COLOUR, linewidths=0.35, alpha=0.12,
                                             rasterized=True, zorder=2))
        pca_ax.plot([], [], color=FLUX_COLOUR, linewidth=0.8, alpha=0.5,
                    label=f"sampled walks ({len(samples)} arrived)")
    for name in PLOTTED_PATHS:
        rows = table[table["Path"] == name].sort_values("Step")
        path_2d = core_2d[rows["Node"].to_numpy()]
        pca_ax.plot(*path_2d.T, "-o", color=WALK_COLOURS[name], linewidth=2.2, markersize=3, zorder=4,
                    label=f"{WALK_TITLES[name]} ({len(rows) - 1} hops)")
    first = table[table["Path"] == PLOTTED_PATHS[0]].sort_values("Step")
    start_2d, target_2d = core_2d[first["Node"].iloc[0]], core_2d[first["Node"].iloc[-1]]
    pca_ax.scatter(*start_2d, s=260, marker="*", facecolor="gold", edgecolor="black", linewidths=1.0, zorder=6,
                   label="start point")
    pca_ax.scatter(*target_2d, s=110, marker="D", facecolor="white", edgecolor="black", linewidths=1.3, zorder=6,
                   label="target: lowest energy in the core")
    pca_ax.set_xlabel(f"PC1 ({explained[0]:.0%})")
    pca_ax.set_ylabel(f"PC2 ({explained[1]:.0%})")
    pca_ax.set_title(f"Boltzmann exploration of the {len(nodes):,}-structure core")
    pca_ax.legend(loc="best", framealpha=0.9)

    fraction = np.linspace(0, 1, PROFILE_POINTS)
    if len(profiles):  # every arrived sampled walk's profile, traced thinly, and their median
        relative = profiles - target_energy
        energy_ax.add_collection(LineCollection([np.column_stack([fraction, r]) for r in relative],
                                                colors=FLUX_COLOUR, linewidths=0.35, alpha=0.15, rasterized=True))
        energy_ax.plot([], [], color=FLUX_COLOUR, linewidth=0.8, alpha=0.5,
                       label=f"sampled walks ({len(profiles)} arrived)")
        walks = pd.read_csv(files["walks"])
        climbs = ""
        if "Uphill Steps" in walks:  # walks saved before these columns: no summary
            arrived = walks[walks["Arrived"]]
            climbs = (f" ({arrived['Uphill Steps'].median():.0f} uphill, "
                      f"+{arrived['Uphill Total'].median():.2f} eV)")
        energy_ax.plot(fraction, np.median(relative, axis=0), color=FLUX_COLOUR, linewidth=1.4,
                       label=f"sampled walks, median{climbs}")
    for name in PLOTTED_PATHS:
        rows = table[table["Path"] == name].sort_values("Step")
        energy = rows["Energy"].to_numpy() - target_energy
        along = np.linspace(0, 1, len(energy))
        steps, total = uphill(energy)
        energy_ax.plot(along, energy, "-o", color=WALK_COLOURS[name], markersize=3, linewidth=1.8,
                       label=f"{WALK_TITLES[name]}: {steps} uphill, +{total:.2f} eV")
    energy_ax.axhline(0, color="grey", linewidth=0.6)
    energy_ax.set_xlabel("Fraction of the path (start point -> target)")
    energy_ax.set_ylabel("E - E(target) (eV)")
    energy_ax.set_xlim(0, 1)
    energy_ax.autoscale_view(scalex=False)
    energy_ax.grid(alpha=0.3)
    energy_ax.legend(frameon=False)
    energy_ax.set_title("Energy along the paths, rescaled to the same length")
    fig.tight_layout()
    fig.savefig(files["png"])
    plt.close(fig)
    return files["png"]


# --- the structures along one path ----------------------------------------------------------------------------------

STRIP_COLUMNS = 7  # structures per row of the path-structures figure
STRIP_PANEL = 1.0  # width of one molecule, in layout units
STRIP_GAP = 0.75  # width of the gap holding an arrow, in the same units
STRIP_MARGIN = 1.25  # left / right margin, in the same units: the turns between rows and their labels
STRIP_TURN = 0.18  # curvature (arc3 rad) of the arrow turning down into the next row
STRIP_ZOOM = 2.0  # mplot3d box zoom: its default leaves the molecule small inside its axes
STRIP_WIDTH = 15.0  # figure width (inches), like FIGSIZE
UPHILL_COLOUR = "#B22222"
DOWNHILL_COLOUR = get_hex_color_from_shorthand("SH")


def path_key_values(rows: pd.DataFrame) -> dict[str, float]:
    """Summary of one path's ``walk_paths`` rows (sorted by Step): hops, start / target energies (eV), total energy
    change, barrier (highest energy above the start), uphill steps and their summed rise, log10 of the path
    probability (product of the move probabilities) and the shared hashes per hop (mean, min)."""
    rows = rows.sort_values("Step")
    energy = rows["Energy"].to_numpy(dtype=np.float64)
    shared = rows["Shared With Previous"].iloc[1:].to_numpy(dtype=np.float64)
    probability = rows["Move Probability"].iloc[1:].to_numpy(dtype=np.float64)
    steps, rise = uphill(energy)
    return {"hops": len(rows) - 1, "start_energy": energy[0], "target_energy": energy[-1],
            "total_change": energy[-1] - energy[0], "barrier": energy.max() - energy[0],
            "uphill_steps": steps, "uphill_total": rise,
            "log10_probability": float(np.log10(probability).sum()) if len(probability) else 0.0,
            "mean_shared": float(shared.mean()) if len(shared) else np.nan,
            "min_shared": float(shared.min()) if len(shared) else np.nan}


def _arrow(fig, start, end, colour, connection="arc3"):
    from matplotlib.patches import FancyArrowPatch

    fig.add_artist(FancyArrowPatch(start, end, transform=fig.transFigure, arrowstyle="-|>", mutation_scale=14,
                                   linewidth=1.6, color=colour, connectionstyle=connection))


def plot_path_structures(output_dir: Path, wlabel: str, path: str = "boltzmann_most_probable",
                         columns: int = STRIP_COLUMNS) -> Path:
    """Write ``boltzmann_path_structures_<wlabel>.png``: every structure along ``path`` (the aligned frames of
    ``path_<path>_<wlabel>.extxyz``), in rows of ``columns`` that snake (left to right, then right to left, each row's last structure above the
    next row's first), with arrows between consecutive
    structures carrying the energy change (red uphill, blue downhill) and :math:`\\nu_{ij}`, the number of hashes the
    two share; at a row's end the arrow turns down through the margin. Each structure is labelled with its step
    and its energy relative to the start; the key values of :func:`path_key_values` are listed underneath."""
    from soft_hashing_benchmarking.applications.methane_graph import read_path_positions
    from soft_hashing_benchmarking.plotting.methane_graph import _draw_molecule

    files = walk_files(output_dir, wlabel)
    table = pd.read_csv(files["paths"], dtype={"Shared With Previous": "Int64"})
    rows = table[table["Path"] == path].sort_values("Step")
    positions = read_path_positions(files[f"{path}_extxyz"])
    energy = rows["Energy"].to_numpy(dtype=np.float64)
    shared = rows["Shared With Previous"].to_numpy()
    values = path_key_values(rows)
    n = len(rows)
    n_rows = -(-n // columns)
    limit = 1.1 * float(np.abs(positions).max())

    units = 2 * STRIP_MARGIN + columns * STRIP_PANEL + (columns - 1) * STRIP_GAP  # margins hold the turns
    unit = STRIP_WIDTH / units  # inches
    row_height, label_height, summary_height = 1.3 * unit, 0.45, 1.45  # inches
    pitch = row_height + label_height
    height = n_rows * pitch + summary_height
    side = STRIP_PANEL * unit
    small = WALK_STYLE["legend.fontsize"]
    with plt.rc_context(WALK_STYLE):
        fig = plt.figure(figsize=(STRIP_WIDTH, height), dpi=300)
        centres = []
        for k in range(n):
            r, c = divmod(k, columns)
            column = c if r % 2 == 0 else columns - 1 - c  # snake: odd rows run right to left
            x0 = (STRIP_MARGIN + column * (STRIP_PANEL + STRIP_GAP)) * unit
            top = height - r * pitch - label_height
            y0 = top - row_height + (row_height - side) / 2
            ax = fig.add_axes((x0 / STRIP_WIDTH, y0 / height, side / STRIP_WIDTH, side / height),
                              projection="3d")
            _draw_molecule(ax, positions[k], limit)
            ax.set_box_aspect((1, 1, 1), zoom=STRIP_ZOOM)
            for artist in ax.get_children():  # atoms reaching past the zoomed box stay whole
                artist.set_clip_on(False)
            centres.append(((x0 + side / 2) / STRIP_WIDTH, (y0 + side / 2) / height))
            name = "start" if k == 0 else "target" if k == n - 1 else None
            title = f"Step {k}" + (f" ({name})" if name else "")
            fig.text(centres[-1][0], (top + label_height * 0.55) / height, title, ha="center", va="bottom",
                     fontweight="bold")
            fig.text(centres[-1][0], (top + label_height * 0.05) / height, f"{energy[k] - energy[0]:+.3f} eV",
                     ha="center", va="bottom", fontsize=small, color="#555555")
            if name:
                marker = dict(marker="*", markersize=16, markerfacecolor="gold") if k == 0 else \
                    dict(marker="D", markersize=8, markerfacecolor="white")
                fig.add_artist(plt.Line2D([(x0 - 0.05 * side) / STRIP_WIDTH], [(top - 0.15 * side) / height],
                                          transform=fig.transFigure, color="black", markeredgecolor="black",
                                          linestyle="none", **marker))

        half = 0.5 * side / STRIP_WIDTH  # centre to panel edge, figure fraction
        gap = STRIP_GAP * unit / STRIP_WIDTH
        bulge = 0.5 * STRIP_TURN * pitch / STRIP_WIDTH  # how far a turn's arc reaches past its ends
        for k in range(1, n):
            change = energy[k] - energy[k - 1]
            colour = UPHILL_COLOUR if change > 0 else DOWNHILL_COLOUR
            labels = (f"{change:+.3f} eV", rf"$\nu_{{ij}} = {int(shared[k])}$")
            (xa, ya), (xb, yb) = centres[k - 1], centres[k]
            if k % columns:  # along a row
                sign = 1 if xb > xa else -1
                start, end = (xa + sign * (half + 0.08 * gap), ya), (xa + sign * (half + 0.92 * gap), ya)
                _arrow(fig, start, end, colour)
                middle = (start[0] + end[0]) / 2
                fig.text(middle, ya - 0.12 * unit / height, labels[0], ha="center", va="top", color=colour,
                         fontsize=small)
                fig.text(middle, ya - 0.36 * unit / height, labels[1], ha="center", va="top", color="#555555",
                         fontsize=small)
            else:  # a turn: down into the next row, bending out into the margin
                sign = 1 if (k // columns - 1) % 2 == 0 else -1  # right side after a left-to-right row
                x = xa + sign * (half + 0.04 * gap)
                _arrow(fig, (x, ya), (x, yb), colour, connection=f"arc3,rad={-sign * STRIP_TURN}")
                text_x = x + sign * (bulge + 0.08 * unit / STRIP_WIDTH)
                ha = "left" if sign > 0 else "right"
                fig.text(text_x, (ya + yb) / 2, labels[0], ha=ha, va="bottom", color=colour, fontsize=small)
                fig.text(text_x, (ya + yb) / 2, labels[1], ha=ha, va="top", color="#555555", fontsize=small)

        prob = values["log10_probability"]
        lines = [
            f"{values['hops']} hops    E(start) = {values['start_energy']:.3f} eV    "
            f"E(target) = {values['target_energy']:.3f} eV    total ΔE = {values['total_change']:+.3f} eV",
            f"highest energy above the start = {values['barrier']:+.3f} eV    uphill steps: "
            f"{values['uphill_steps']} (summed rise +{values['uphill_total']:.3f} eV)    "
            rf"path probability = $10^{{{prob:.1f}}}$",
            rf"$\nu_{{ij}}$ (hashes shared by consecutive structures): mean {values['mean_shared']:.1f}, "
            f"min {values['min_shared']:.0f}    energy under each step: E − E(start)",
        ]
        fig.text(0.5, 0.55 * summary_height / height, "\n".join(lines), ha="center", va="center",
                 linespacing=1.6, bbox=dict(boxstyle="round,pad=0.6", facecolor="#f5f5f5", edgecolor="#999999"))
        fig.savefig(files["structures_png"])
        plt.close(fig)
    return files["structures_png"]
