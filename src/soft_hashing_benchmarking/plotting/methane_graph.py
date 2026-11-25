"""Plots for the methane hash graph (``applications.methane_graph``), on the methane study's PCA hexagon grid.

- :func:`pca_backdrop`: a 2D PCA of the dataset's descriptors (``plotting.methane.dataset_pca``) and its hexagon
  counts on a ``gridsize`` grid, cached as ``.npz`` (one pass over 7.7M descriptors, then reused by every plot).
- :func:`plot_paths_pca`: both paths projected onto that PCA over the dataset's density hexagons; bridging hops
  dashed, pure CH4 a white diamond, the end point a star.
- :func:`plot_path_energies`: energy along each path relative to pure CH4, with its barrier, and the shared hashes
  of each hop below (bridging hops marked).
- :func:`write_path_gif`: one frame per path node: the aligned molecule, the energy profile with the current step,
  and the PCA with the path so far.

:func:`plot_graph_outputs` draws all of them from a run's saved files.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from PIL import Image

from soft_hashing_benchmarking.applications.methane import descriptor_vectors, methane_descriptor, pure_methane
from soft_hashing_benchmarking.applications.methane_graph import (
    PATH_NAMES,
    PATH_TITLES,
    graph_files,
    read_path_positions,
)
from soft_hashing_benchmarking.plotting.methane import dataset_pca, hex_counts, visible_cmap
from soft_hashing_benchmarking.plotting.plot_benchmark_results import get_hex_color_from_shorthand

PATH_WIDTHS = {"most_connected": 3.2, "lowest_barrier": 1.4}  # wide under narrow, so shared stretches show both
PATH_COLOURS = {"most_connected": get_hex_color_from_shorthand("MH"), "lowest_barrier": get_hex_color_from_shorthand("DM")}
ATOM_COLOURS = {0: "#404040", 1: "#f2f2f2"}  # C, H
ATOM_SIZES = {0: 420, 1: 200}
VIEW = (25, 35)  # elevation, azimuth (degrees) of the molecule in the GIFs


# --- PCA backdrop ---------------------------------------------------------------------------------------------------

def pca_backdrop(vectors_npy: Path, cache_path: Path, gridsize: int = 60, pca_subset_size: int = -1,
                 seed: int = 803) -> dict[str, np.ndarray]:
    """PCA axes of the dataset (``mean``, ``axes_2d``, ``explained``) and its hexagons on a ``gridsize`` grid
    (``centres``, ``counts``, ``extent``; pure CH4 inside the extent), cached at ``cache_path``."""
    if Path(cache_path).exists():
        with np.load(cache_path) as cached:
            return dict(cached)
    pca = dataset_pca(vectors_npy, pca_subset_size, seed)
    pure_2d = pca.project(descriptor_vectors(methane_descriptor(len(pca.mean)), [pure_methane()], progress=False))
    points = np.vstack([pca.coordinates.min(axis=0), pca.coordinates.max(axis=0), pure_2d])
    extent = np.array([points[:, 0].min(), points[:, 0].max(), points[:, 1].min(), points[:, 1].max()])
    centres, counts = hex_counts(pca.coordinates, gridsize, tuple(extent))
    backdrop = {"mean": pca.mean, "axes_2d": pca.axes_2d, "explained": pca.explained, "centres": centres,
                "counts": counts, "extent": extent, "gridsize": np.array(gridsize)}
    np.savez(cache_path, **backdrop)
    return backdrop


def project(backdrop: dict, vectors: np.ndarray) -> np.ndarray:
    return (np.asarray(vectors, dtype=np.float64) - backdrop["mean"]) @ backdrop["axes_2d"].T


def path_pca_coordinates(table: pd.DataFrame, vectors_npy: Path, backdrop: dict) -> np.ndarray:
    """``(len(table), 2)`` PCA coordinates of every row of a path table (pure CH4 for frame index -1)."""
    vectors = np.load(vectors_npy, mmap_mode="r")
    frames = table["Frame Index"].to_numpy()
    rows = np.empty((len(frames), vectors.shape[1]))
    dataset = frames >= 0
    rows[dataset] = vectors[frames[dataset]]
    if (~dataset).any():
        rows[~dataset] = descriptor_vectors(methane_descriptor(vectors.shape[1]), [pure_methane()], progress=False)[0]
    return project(backdrop, rows)


def _draw_backdrop(ax, backdrop: dict, colourbar: bool = False):
    visited = backdrop["counts"] > 0
    layer = ax.hexbin(*backdrop["centres"][visited].T, C=backdrop["counts"][visited], reduce_C_function=np.max,
                      gridsize=int(backdrop["gridsize"]), extent=tuple(backdrop["extent"]),
                      cmap=visible_cmap("Greys", 0.15), norm=LogNorm(vmin=1, vmax=max(backdrop["counts"].max(), 2)),
                      linewidths=0, rasterized=True, alpha=0.8, zorder=1)
    if colourbar:
        ax.figure.colorbar(layer, ax=ax, pad=0.02, fraction=0.05, label="Dataset structures per hexagon")
    ax.set_xlabel(f"PC1 ({backdrop['explained'][0]:.0%})")
    ax.set_ylabel(f"PC2 ({backdrop['explained'][1]:.0%})")
    return layer


def _draw_path(ax, coordinates: np.ndarray, bridge: np.ndarray, colour, upto: int | None = None, label=None,
               linewidth=1.4, markersize=3):
    """A path as line segments (bridging hops dashed) with markers, up to step ``upto``."""
    stop = len(coordinates) if upto is None else upto + 1
    for step in range(1, stop):
        ax.plot(*coordinates[step - 1:step + 1].T, color=colour, linewidth=linewidth, zorder=4,
                linestyle="--" if bridge[step] else "-", solid_capstyle="round")
    ax.plot(*coordinates[:stop].T, "o", color=colour, markersize=markersize, zorder=4)
    if label:
        ax.plot([], [], "-o", color=colour, linewidth=linewidth, markersize=markersize, label=label)


def _mark_ends(ax, start, end, size=1.0):
    ax.scatter(*start, s=70 * size, marker="D", facecolor="white", edgecolor="black", linewidths=1.2, zorder=6,
               label="pure CH$_4$")
    ax.scatter(*end, s=140 * size, marker="*", facecolor="gold", edgecolor="black", linewidths=0.8, zorder=6,
               label="end point")


def _rows(table: pd.DataFrame, name: str) -> pd.DataFrame:
    return table[table["Path"] == name].sort_values("Step")


def plot_paths_pca(table: pd.DataFrame, coordinates: np.ndarray, backdrop: dict, output_path: Path,
                   title: str = "") -> Path:
    """Both paths of a path table (``coordinates`` row-aligned with it) on the dataset's PCA hexagons."""
    fig, ax = plt.subplots(figsize=(7.5, 6), dpi=300)
    _draw_backdrop(ax, backdrop, colourbar=True)
    for name in PATH_NAMES:
        rows = _rows(table, name)
        if rows.empty:
            continue
        _draw_path(ax, coordinates[rows.index], rows["Bridge"].to_numpy(dtype=bool), PATH_COLOURS[name],
                   label=f"{PATH_TITLES[name]} ({len(rows) - 1} hops)", linewidth=PATH_WIDTHS[name],
                   markersize=PATH_WIDTHS[name] + 1.5)
    first = _rows(table, PATH_NAMES[0])
    _mark_ends(ax, coordinates[first.index[0]], coordinates[first.index[-1]])
    if table["Bridge"].any():
        ax.plot([], [], "k--", linewidth=1, label="bridging hop (< min shared)")
    ax.legend(fontsize=7, loc="best")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return Path(output_path)


def _relative(rows: pd.DataFrame) -> np.ndarray:
    return rows["Energy"].to_numpy() - rows["Energy"].iloc[0]


def plot_path_energies(table: pd.DataFrame, output_path: Path) -> Path:
    """Energy (relative to pure CH4) per step of each path, barrier marked, and the shared hashes of each hop below
    (bridging hops as open markers)."""
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7, 5.5), dpi=300, sharex=True,
                                      gridspec_kw={"height_ratios": [3, 1.3]})
    for name in PATH_NAMES:
        rows = _rows(table, name)
        if rows.empty:
            continue
        colour, energy = PATH_COLOURS[name], _relative(rows)
        barrier = energy[1:].max() if len(energy) > 1 else energy[0]
        top.plot(rows["Step"], energy, "-o", color=colour, markersize=3, linewidth=1.4,
                 label=f"{PATH_TITLES[name]}: barrier {barrier:.2f} eV")
        top.axhline(barrier, color=colour, linestyle=":", linewidth=0.9)
        hops = rows.iloc[1:]
        shared = hops["Shared With Previous"].astype(float).to_numpy()
        bridge = hops["Bridge"].to_numpy(dtype=bool)
        steps = hops["Step"].to_numpy()
        bottom.plot(steps, shared, "-", color=colour, linewidth=1.2)
        bottom.plot(steps[~bridge], shared[~bridge], "o", color=colour, markersize=3)
        bottom.plot(steps[bridge], shared[bridge], "o", markerfacecolor="white", markeredgecolor=colour, markersize=5)
    top.axhline(0, color="grey", linewidth=0.6)
    top.set_ylabel("E - E(pure CH$_4$) (eV)")
    top.legend(fontsize=8, frameon=False)
    top.grid(alpha=0.3)
    bottom.set_ylabel("Shared hashes\nwith previous")
    bottom.set_xlabel("Step along path")
    bottom.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return Path(output_path)


# --- GIFs -----------------------------------------------------------------------------------------------------------

def _draw_molecule(ax, positions: np.ndarray, limit: float) -> None:
    ax.view_init(elev=VIEW[0], azim=VIEW[1])
    ax.computed_zorder = False  # draw in the order below (bonds, then atoms back to front)
    elev, azim = np.radians(VIEW)
    towards_viewer = np.array([np.cos(elev) * np.cos(azim), np.cos(elev) * np.sin(azim), np.sin(elev)])
    for h in positions[1:]:
        ax.plot(*np.stack([positions[0], h]).T, color="#888888", linewidth=2.5, zorder=1)
    for rank, i in enumerate(np.argsort(positions @ towards_viewer)):  # back to front
        kind = 0 if i == 0 else 1
        ax.scatter(*positions[i], s=ATOM_SIZES[kind], color=ATOM_COLOURS[kind], edgecolor="black", linewidths=0.8,
                   depthshade=False, zorder=2 + rank)
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_zlim(-limit, limit)
    ax.set_box_aspect((1, 1, 1))
    ax.set_axis_off()


def _figure_image(fig) -> Image.Image:
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")


def write_path_gif(aligned: np.ndarray, rows: pd.DataFrame, coordinates: np.ndarray, backdrop: dict,
                   output_path: Path, fps: float = 4, title: str = "") -> Path:
    """GIF of one path (``rows`` of a path table, ``coordinates`` their PCA positions): per step the aligned molecule
    (``aligned[step]``), the energy profile with the step highlighted, and the PCA with the path so far."""
    name = rows["Path"].iloc[0]
    colour = PATH_COLOURS.get(name, "black")
    energy = _relative(rows)
    steps = rows["Step"].to_numpy()
    bridge = rows["Bridge"].to_numpy(dtype=bool)
    frame_indices = rows["Frame Index"].to_numpy()
    limit = max(1.0, float(np.abs(aligned).max()) + 0.3)
    frames = []
    for step in range(len(aligned)):
        fig = plt.figure(figsize=(12, 4.2), dpi=100)
        mol = fig.add_subplot(1, 3, 1, projection="3d")
        _draw_molecule(mol, aligned[step], limit)
        label = "pure CH$_4$" if frame_indices[step] < 0 else f"frame {frame_indices[step]}"
        mol.set_title(f"step {step}/{len(aligned) - 1}: {label}", fontsize=9)

        prof = fig.add_subplot(1, 3, 2)
        prof.plot(steps, energy, "-", color=colour, linewidth=1.2, alpha=0.4)
        prof.plot(steps[: step + 1], energy[: step + 1], "-o", color=colour, markersize=3, linewidth=1.6)
        prof.scatter(steps[step], energy[step], s=60, color=colour, edgecolor="black", zorder=5)
        prof.axhline(0, color="grey", linewidth=0.6)
        prof.set_xlabel("Step along path")
        prof.set_ylabel("E - E(pure CH$_4$) (eV)")
        prof.set_title(f"{energy[step]:+.2f} eV", fontsize=9)
        prof.grid(alpha=0.3)

        pca_ax = fig.add_subplot(1, 3, 3)
        _draw_backdrop(pca_ax, backdrop)
        _draw_path(pca_ax, coordinates, bridge, colour, upto=step, linewidth=1.2, markersize=2)
        _mark_ends(pca_ax, coordinates[0], coordinates[-1], size=0.6)
        pca_ax.scatter(*coordinates[step], s=60, color=colour, edgecolor="black", zorder=7)
        pca_ax.set_title("dataset PCA", fontsize=9)

        fig.suptitle(title or PATH_TITLES.get(name, name), fontsize=10)
        fig.tight_layout()
        frames.append(_figure_image(fig))
        plt.close(fig)
    frames[0].save(output_path, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0)
    return Path(output_path)


# --- everything from saved files ------------------------------------------------------------------------------------

def plot_graph_outputs(output_dir: Path, label: str, vectors_npy: Path, gridsize: int = 60,
                       pca_subset_size: int = -1, seed: int = 803, gif_fps: float = 4) -> dict[str, Path]:
    """All plots of a run (``graph_files(output_dir, label)``) from its paths CSV and aligned path extxyz files; the
    PCA backdrop is cached as ``pca_backdrop_<descriptor stem>_g<gridsize>.npz`` in ``output_dir``."""
    files = graph_files(output_dir, label)
    backdrop = pca_backdrop(vectors_npy, Path(output_dir) / f"pca_backdrop_{Path(vectors_npy).stem}_g{gridsize}.npz",
                            gridsize, pca_subset_size, seed)
    table = pd.read_csv(files["paths"], dtype={"Shared With Previous": "Int64"})
    coordinates = path_pca_coordinates(table, vectors_npy, backdrop)
    np.save(files["paths_pca"], coordinates)
    n_dataset = int(backdrop["counts"].sum())
    written = {
        "pca_png": plot_paths_pca(table, coordinates, backdrop, files["pca_png"],
                                  f"Hash-graph paths from pure CH$_4$ over {n_dataset:,} structures ({label})"),
        "energy_png": plot_path_energies(table, files["energy_png"]),
    }
    for name in PATH_NAMES:
        rows = _rows(table, name)
        if rows.empty:
            continue
        written[f"{name}_gif"] = write_path_gif(read_path_positions(files[f"{name}_extxyz"]),
                                                rows.reset_index(drop=True), coordinates[rows.index], backdrop,
                                                files[f"{name}_gif"], gif_fps,
                                                f"{PATH_TITLES[name]} path from pure CH$_4$ ({label})")
    return written
