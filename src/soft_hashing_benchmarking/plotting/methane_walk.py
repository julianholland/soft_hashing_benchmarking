"""The Boltzmann exploration figure (``applications.methane_walk``): two panels.

1. The methane study's 2D PCA (the full dataset's axes, from a methane graph landscape cache if there is one, else
   ``plotting.methane.dataset_pca``) as hexagons holding the explored core only (log colour scale), with every arrived
   sampled walk traced thinly on top (where they overlap, the walkers' density shows), the most probable Boltzmann
   path in bold, the start point (gold star) and the target, the core's
   lowest-energy structure (white diamond).
2. Energy profiles relative to the target against the path fraction (every path rescaled to the same length): the
   most probable path in bold, every arrived sampled walk traced thinly, and their median; the legend gives the
   uphill steps (how many, and their summed rise).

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
