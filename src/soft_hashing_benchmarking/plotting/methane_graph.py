"""Plots for the methane hash graph (``applications.methane_graph``): the paths in a 3D energy landscape.

The landscape has x = PC1, y = PC2 (a 2D PCA of the dataset's descriptors, ``plotting.methane.dataset_pca``; drawn
as one "PCA" plane without ticks) and z = energy relative to the start (the lowest-energy structure on the paths). The dataset is binned on a fine 3D grid over those three axes and each occupied bin
is drawn as a see-through density fog (:func:`density_fog`: a smoothed density grid whose cells get more opaque the
denser they are), with GLPlot
(``glplot``, GPU accelerated; headless exports use its matplotlib-based renderer).

- :func:`energy_landscape`: the PCA and the binned centroids, cached as ``.npz`` (one pass over 7.7M descriptors).
- :func:`best_view`: the camera that shows the most of the paths: the energy axis stays vertical (low energy at the
  bottom), the elevation within ``MAX_ELEVATION`` (10°) of a side view, and the azimuth maximises the paths'
  projected length on screen (the start on the left).
- :func:`render_landscape`: the centroids, the three paths (most connected, smoothest, lowest barrier; bridging hops
  dashed), the start (white diamond) and the end point (gold star) with GLPlot, saved as a PNG or opened
  interactively.
- :func:`plot_path_energies`: energy along each path relative to the start, with its barrier, and the ADV length of
  each hop below (bridging hops marked).
- :func:`write_path_gif`: one frame per path node: the aligned molecule, the energy profile with the current step,
  and the landscape with the path so far, turning one full circle about the energy axis over the path.

:func:`plot_graph_outputs` draws all of them from a run's saved files.
"""

import contextlib
import tempfile
from pathlib import Path

import glplot.pyplot as glplt
import glplot.utils.preview as glplot_preview
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.ticker import MaxNLocator
from PIL import Image
from scipy.ndimage import gaussian_filter
from tqdm import tqdm

from soft_hashing_benchmarking.applications.methane_graph import (
    PATH_NAMES,
    PATH_TITLES,
    graph_files,
    read_path_positions,
)
from soft_hashing_benchmarking.plotting.methane import dataset_pca
from soft_hashing_benchmarking.plotting.plot_benchmark_results import get_hex_color_from_shorthand

PATH_WIDTHS = {"most_connected": 8.0, "smoothest": 5.0, "lowest_barrier": 2.5}  # wide under narrow: shared
#                                                                                 stretches show every colour
PATH_COLOURS = {"most_connected": get_hex_color_from_shorthand("MH"), "smoothest": "#7B2D8E",
                "lowest_barrier": get_hex_color_from_shorthand("DM")}
ATOM_COLOURS = {0: "#404040", 1: "#f2f2f2"}  # C, H
ATOM_SIZES = {0: 420, 1: 200}
VIEW = (25, 35)  # elevation, azimuth (degrees) of the molecule in the GIFs
MAX_ELEVATION = 10.0  # degrees: the landscape camera stays within this of a side view
MIN_ELEVATION = 2.0  # and always looks slightly down, so the PC1-PC2 plane stays at the bottom
CAMERA_AZIM = 45.0  # the landscape camera never turns (energy axis on the left, "PCA" along the bottom); the data
#                      is turned about the energy axis instead to show it from any azimuth
MIN_AXIS_ANGLE = 20.0  # degrees: and at least this far from looking straight down PC1 or PC2 (keeps both readable)
LANDSCAPE_COLOUR = (0.30, 0.40, 0.55)  # the dataset's density fog: one muted blue, clear of the path colours
FOG_BINS = (56, 56, 42)  # PC1 x PC2 x energy grid of the density fog
FOG_SMOOTHING = 1.5  # Gaussian smoothing of the fog grid, in cells
FOG_THRESHOLD = 0.03  # cells below this fraction of the (log) peak density are left out
FOG_ALPHA = 0.35  # opacity of the densest cells; thinner ones fade to clear (see-through)
FOG_POINT_SIZE = 28.0  # size of each fog sample (the GIF panel uses 2/3 of it)
LANDSCAPE_POINT_SIZE = 9.0  # centroid marker size in the landscape PNG (the GIF panel uses 2/3 of it)
EXPORT_TEXT_SIZE = 22  # one size for all the landscape's text: title, axis labels, ticks, legend
EXPORT_FONTS = {name: EXPORT_TEXT_SIZE for name in
                ("TITLE_FONTSIZE", "AXIS_LABEL_FONTSIZE", "TICK_LABEL_FONTSIZE", "LEGEND_FONTSIZE")}
ENERGY_TICKS = 4  # at most this many energy ticks
ENERGY_LABEL = "E - E(start) (eV)"  # energies are relative to the start, the lowest-energy structure on the paths
EXPORT_LABEL_PAD = 36  # points between an axis label and its tick labels
GLYPH_SIZE = 0.035  # start diamond / end point star, as a fraction of the plot box


@contextlib.contextmanager
def _export_style():
    """GLPlot's headless export (``glplot.utils.preview``) draws 3D axes with matplotlib, with fixed fonts, no label
    padding, at most 5 legend entries and no way to drop a 3D axis's ticks. While saving: our fonts and a label pad,
    up to 10 legend entries, and once the axes are finished: the PC1 / PC2 ticks and the grid cleared (one "PCA"
    label stands for the plane; the energy ticks stay) and the energy label turned to read bottom to top."""
    # the title is shrunk until it fits (down to TITLE_MIN_FONTSIZE): a floor at our size keeps every text one size
    settings = {**EXPORT_FONTS, "MAX_LEGEND_ITEMS": 10, "TITLE_MIN_FONTSIZE": EXPORT_TEXT_SIZE}
    saved = {name: getattr(glplot_preview, name) for name in settings}
    finish_axes = glplot_preview._finish_axes

    def finish_without_plane_ticks(ax, has_3d, engine):
        finish_axes(ax, has_3d, engine)
        if has_3d:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            ax.zaxis.set_rotate_label(False)  # the energy label reads bottom to top, like a 2D y label
            ax.zaxis.label.set_rotation(90)
            ax.zaxis.set_major_locator(MaxNLocator(ENERGY_TICKS))
            for text in (ax.xaxis.label, ax.yaxis.label, ax.zaxis.label, ax.title):
                text.set_fontsize(EXPORT_TEXT_SIZE)
            ax.tick_params(labelsize=EXPORT_TEXT_SIZE)
            if ax.get_legend() is not None:
                for text in ax.get_legend().get_texts():
                    text.set_fontsize(EXPORT_TEXT_SIZE)

    for name, value in settings.items():
        setattr(glplot_preview, name, value)
    glplot_preview._finish_axes = finish_without_plane_ticks
    try:
        with matplotlib.rc_context({"axes.labelpad": EXPORT_LABEL_PAD}):
            yield
    finally:
        for name, value in saved.items():
            setattr(glplot_preview, name, value)
        glplot_preview._finish_axes = finish_axes


# --- the landscape --------------------------------------------------------------------------------------------------

def bin_centroids(points: np.ndarray, bins: tuple[int, int, int], limits: np.ndarray,
                  weights: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(centroids, counts, cells)`` of the occupied bins of a regular 3D grid (``bins`` per axis over ``limits``,
    shape ``(3, 2)``): each centroid is the (``weights``-weighted) mean of the points in its bin, ``cells`` the bins'
    flat indices (sorted). Points outside are dropped."""
    flat = point_cells(points, bins, limits)
    inside = flat >= 0
    points, flat = points[inside], flat[inside]
    weights = np.ones(len(points)) if weights is None else np.asarray(weights, dtype=float)[inside]
    return _group(points, flat, weights)


def point_cells(points: np.ndarray, bins, limits: np.ndarray) -> np.ndarray:
    """Flat grid cell of each point (-1 outside ``limits``)."""
    bins = np.asarray(bins)
    inside = np.all((points >= limits[:, 0]) & (points <= limits[:, 1]), axis=1)
    scaled = (points[inside] - limits[:, 0]) / (limits[:, 1] - limits[:, 0])
    cell = np.minimum((scaled * bins).astype(np.int64), bins - 1)
    flat = np.full(len(points), -1, dtype=np.int64)
    flat[inside] = np.ravel_multi_index(cell.T, bins)
    return flat


def _group(points: np.ndarray, flat: np.ndarray, weights: np.ndarray):
    occupied, inverse = np.unique(flat, return_inverse=True)
    counts = np.bincount(inverse, weights=weights)
    centroids = np.stack([np.bincount(inverse, weights=weights * points[:, k]) for k in range(3)], axis=1)
    return centroids / counts[:, None], counts, occupied


def _coarse_cells(cells: np.ndarray, fine_bins, factor: int, bins) -> np.ndarray:
    index = np.array(np.unravel_index(cells, tuple(fine_bins))) // factor
    return np.ravel_multi_index(tuple(np.minimum(index, np.asarray(bins)[:, None] - 1)), tuple(bins))


def energy_landscape(vectors_npy: Path, energies: np.ndarray, reference_energy: float, cache_path: Path,
                     bins: tuple[int, int, int] = (160, 160, 120), energy_quantiles: tuple[float, float] = (0.0, 0.99),
                     pca_subset_size: int = -1, seed: int = 803) -> dict[str, np.ndarray]:
    """The dataset's PCA (``mean``, ``axes_2d``, ``explained``) and its (PC1, PC2, energy - ``reference_energy``) points
    binned on a ``bins`` grid (``centroids``, ``counts``, ``limits``; energies outside ``energy_quantiles`` are left
    out so a few very high energies do not flatten the plot; ``n_total``, ``n_shown``). Cached at ``cache_path``."""
    if Path(cache_path).exists():
        with np.load(cache_path) as cached:
            return dict(cached)
    pca = dataset_pca(vectors_npy, pca_subset_size, seed)
    relative = np.asarray(energies, dtype=np.float64) - reference_energy
    if len(relative) != len(pca.coordinates):
        raise ValueError(f"{len(relative)} energies for {len(pca.coordinates)} PCA points (pca_subset_size must be -1).")
    points = np.column_stack([pca.coordinates, relative])
    limits = np.array([[points[:, 0].min(), points[:, 0].max()], [points[:, 1].min(), points[:, 1].max()],
                       np.quantile(relative, energy_quantiles)])
    structure_cell = point_cells(points, bins, limits)
    inside = structure_cell >= 0
    centroids, counts, cells = _group(points[inside], structure_cell[inside], np.ones(inside.sum()))
    landscape = {"mean": pca.mean, "axes_2d": pca.axes_2d, "explained": pca.explained, "centroids": centroids,
                 "counts": counts, "cells": cells, "limits": limits, "bins": np.asarray(bins), "factor": np.array(1),
                 "n_total": np.array(len(points)), "n_shown": np.array(int(counts.sum())),
                 "reference_energy": np.array(reference_energy)}
    np.savez(cache_path, **landscape)
    return landscape


def coarsen(landscape: dict, factor: int) -> dict:
    """The landscape on a grid ``factor`` times coarser per axis (each coarse bin merges ``factor``³ fine bins; its
    centroid is their count-weighted mean)."""
    if int(landscape["factor"]) != 1:
        raise ValueError("coarsen the fine landscape from energy_landscape, not a coarsened one")
    bins = tuple(max(1, int(b) // factor) for b in landscape["bins"])
    coarse = _coarse_cells(landscape["cells"], landscape["bins"], factor, bins)
    centroids, counts, cells = _group(landscape["centroids"], coarse, landscape["counts"])
    return {**landscape, "centroids": centroids, "counts": counts, "cells": cells, "bins": np.asarray(bins),
            "factor": np.array(factor)}


def project(landscape: dict, vectors: np.ndarray) -> np.ndarray:
    return (np.asarray(vectors, dtype=np.float64) - landscape["mean"]) @ landscape["axes_2d"].T


def path_coordinates(table: pd.DataFrame, vectors_npy: Path, landscape: dict) -> np.ndarray:
    """``(len(table), 3)`` landscape coordinates (PC1, PC2, energy - the landscape's reference energy) of every row of
    a path table."""
    vectors = np.load(vectors_npy, mmap_mode="r")
    rows = np.asarray(vectors[table["Frame Index"].to_numpy()], dtype=np.float64)
    return np.column_stack([project(landscape, rows),
                            table["Energy"].to_numpy() - float(landscape["reference_energy"])])


def rereference(landscape: dict, reference_energy: float) -> dict:
    """The landscape with energies relative to ``reference_energy`` instead (its energy axis shifted, nothing
    re-binned). Caches written before the rename stored the reference as ``pure_energy``."""
    old = float(landscape.get("reference_energy", landscape.get("pure_energy")))
    shift = old - float(reference_energy)
    centroids = landscape["centroids"].copy()
    centroids[:, 2] += shift
    limits = landscape["limits"].copy()
    limits[2] += shift
    moved = {key: value for key, value in landscape.items() if key != "pure_energy"}
    return {**moved, "centroids": centroids, "limits": limits, "reference_energy": np.array(reference_energy)}


# --- camera ---------------------------------------------------------------------------------------------------------

def screen_axes(elev: float, azim: float) -> tuple[np.ndarray, np.ndarray]:
    """Screen right and up directions (data space, matplotlib's ``elev`` / ``azim`` convention)."""
    el, az = np.radians(elev), np.radians(azim)
    right = np.array([-np.sin(az), np.cos(az), 0.0])
    up = np.array([-np.sin(el) * np.cos(az), -np.sin(el) * np.sin(az), np.cos(el)])
    return right, up


def best_view(paths: list[np.ndarray], limits: np.ndarray, max_elevation: float = MAX_ELEVATION,
              min_axis_angle: float = MIN_AXIS_ANGLE, step: float = 1.0, min_elevation: float = MIN_ELEVATION,
              tolerance: float = 0.02) -> tuple[float, float]:
    """``(elev, azim)`` showing the most of ``paths`` (each ``(k, 3)``): the largest total projected segment length
    on screen, axes scaled to the plot box (``limits``). The elevation stays between ``min_elevation`` and
    ``max_elevation`` (looking slightly down, so the energy axis is vertical and the PC1-PC2 plane is the floor) and
    the azimuth at least ``min_axis_angle`` from looking straight down PC1 or PC2. Among views within ``tolerance``
    of the longest, the longest with the first path's start on the left of its end."""
    span = limits[:, 1] - limits[:, 0]
    scaled = [(p - limits[:, 0]) / np.where(span > 0, span, 1) for p in paths]
    views = []
    for elev in np.arange(min_elevation, max_elevation + 1e-9, step):
        for azim in np.arange(-180.0, 180.0, step):
            if min(azim % 90.0, 90.0 - azim % 90.0) < min_axis_angle:
                continue
            right, up = screen_axes(elev, azim)
            length = sum(np.hypot(np.diff(p @ right), np.diff(p @ up)).sum() for p in scaled)
            left_to_right = scaled[0][0] @ right <= scaled[0][-1] @ right
            views.append((length, left_to_right, float(elev), float(azim)))
    longest = max(view[0] for view in views)
    close = [view for view in views if view[0] >= (1 - tolerance) * longest]
    preferred = [view for view in close if view[1]] or close
    _, _, elev, azim = max(preferred, key=lambda view: view[0])
    return elev, azim


# --- rendering ------------------------------------------------------------------------------------------------------

def _dashed(points: np.ndarray, dashes: int = 7) -> list[np.ndarray]:
    """A straight segment split into ``dashes`` pieces with gaps (GLPlot's 3D lines ignore dash styles)."""
    t = np.linspace(0, 1, 2 * dashes)
    along = points[0] + t[:, None] * (points[1] - points[0])
    return [along[k:k + 2] for k in range(0, len(along) - 1, 2)]


def _nan_join(segments: list[np.ndarray]) -> np.ndarray:
    """Polylines joined into one array with NaN rows between them, drawn by a single ``plot3d`` call."""
    if not segments:
        return np.zeros((0, 3))
    gap = np.full((1, 3), np.nan)
    return np.vstack([part for segment in segments for part in (segment, gap)])[:-1]


GLYPHS = {
    "diamond": np.array([[0, 1], [0.7, 0], [0, -1], [-0.7, 0]]),
    "star": np.array([[np.cos(a), np.sin(a)] for a in np.pi / 2 + np.arange(10) * np.pi / 5])
    * np.where(np.arange(10) % 2, 0.42, 1.0)[:, None],
}


def glyph_segments(centre: np.ndarray, shape: str, view: tuple[float, float], limits: np.ndarray,
                   size: float = GLYPH_SIZE, fill_lines: int = 16) -> tuple[np.ndarray, list[np.ndarray]]:
    """``(outline, fill)`` of a ``shape`` (:data:`GLYPHS`) facing the camera at ``view``, centred on ``centre``:
    a closed outline and horizontal fill strokes, in data coordinates (GLPlot draws 3D points only as discs).
    ``size`` is a fraction of the plot box."""
    right, up = screen_axes(*view)
    span = limits[:, 1] - limits[:, 0]
    polygon = GLYPHS[shape]

    def to_3d(xy):
        return centre + size * (np.outer(xy[:, 0], right) + np.outer(xy[:, 1], up)) * span

    fill = []
    for y in np.linspace(-0.97, 0.97, fill_lines):
        xs = []
        for (x0, y0), (x1, y1) in zip(polygon, np.roll(polygon, -1, axis=0)):
            if (y0 <= y < y1) or (y1 <= y < y0):
                xs.append(x0 + (y - y0) * (x1 - x0) / (y1 - y0))
        xs = sorted(xs)
        fill += [to_3d(np.array([[xs[k], y], [xs[k + 1], y]])) for k in range(0, len(xs) - 1, 2)]
    return to_3d(np.vstack([polygon, polygon[:1]])), fill


def plane_centre(landscape: dict) -> np.ndarray:
    """The dataset's centre of mass in the PCA plane (centroids weighted by their counts; the middle of the plane's
    limits if there are no centroids)."""
    if "centroids" in landscape and len(landscape["centroids"]):
        return np.average(landscape["centroids"][:, :2], axis=0, weights=landscape["counts"])
    return landscape["limits"][:2].mean(axis=1)


def turned_plane(landscape: dict, points: np.ndarray, turn: float) -> np.ndarray:
    """``points`` (PC1, PC2, energy) centred on the dataset's centre of mass in the PCA plane (:func:`plane_centre`)
    and turned by ``turn`` degrees about the energy axis through it, so the cloud spins in place. PC1 and PC2 keep
    their own units (no rescaling)."""
    plane = points[:, :2] - plane_centre(landscape)
    angle = np.radians(turn)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    return np.column_stack([plane @ rotation.T, points[:, 2]])


def plane_box(landscape: dict, paths: list[np.ndarray]) -> np.ndarray:
    """``(3, 2)`` plot limits that hold the whole dataset (its density fog) and ``paths`` at every turn: PC1 and PC2
    span the same width, the largest distance of any of them from the centre of mass in the PCA plane, either
    side of it (in PCA units, no rescaling); energy spans the landscape's and the paths' range."""
    centre = plane_centre(landscape)
    fog_points, _ = density_fog(landscape)
    every = np.vstack([landscape["centroids"], fog_points, *paths])
    radius = float(np.hypot(*(every[:, :2] - centre).T).max()) * 1.02
    return np.array([[centre[0] - radius, centre[0] + radius], [centre[1] - radius, centre[1] + radius],
                     [min(landscape["limits"][2, 0], every[:, 2].min()), max(landscape["limits"][2, 1],
                                                                             every[:, 2].max())]])


def density_fog(landscape: dict, bins: tuple[int, int, int] = FOG_BINS, smoothing: float = FOG_SMOOTHING,
                threshold: float = FOG_THRESHOLD, seed: int = 803) -> tuple[np.ndarray, np.ndarray]:
    """``(points, density)``: the dataset's density (its centroids weighted by counts) on a ``bins`` grid over the
    landscape's limits, Gaussian-smoothed and on a log scale in [0, 1], one sample per cell above ``threshold``,
    placed at a fixed random offset (``seed``) inside its cell so the regular grid does not show as stripes."""
    limits = landscape["limits"]
    edges = [np.linspace(lo, hi, n + 1) for (lo, hi), n in zip(limits, bins)]
    histogram, _ = np.histogramdd(landscape["centroids"], bins=edges, weights=landscape["counts"])
    smoothed = gaussian_filter(histogram, smoothing) if smoothing > 0 else histogram
    density = np.log1p(smoothed) / max(np.log1p(smoothed.max()), 1e-12)
    cells = np.argwhere(density > threshold)
    width = (limits[:, 1] - limits[:, 0]) / np.asarray(bins)
    jitter = np.random.default_rng(seed).random((len(cells), 3))
    points = limits[:, 0] + (cells + jitter) * width
    return points, density[tuple(cells.T)]


FOG_CMAP = ListedColormap(np.column_stack([np.tile(LANDSCAPE_COLOUR, (256, 1)), np.linspace(0, 1, 256) ** 1.5]),
                          name="density_fog")  # one colour, opacity rising with density


def render_landscape(landscape: dict, paths: list[dict], view: tuple[float, float], output_path: Path | None,
                     title: str = "", figsize=(13, 9.75), point_size: float = FOG_POINT_SIZE,
                     current: dict | None = None, legend: bool = True) -> None:
    """Draw the dataset as a see-through density fog (:func:`density_fog`) and ``paths`` (dicts with ``coords`` ``(k, 3)``, ``bridge`` ``(k,)``,
    ``colour``, ``width``, ``label``; drawn up to ``upto`` if given) as seen from ``view`` (elev, azim), with GLPlot;
    the start as a white diamond, the end point as a gold star. The camera stays at ``CAMERA_AZIM`` (axes fixed: the
    energy axis on the left, "PCA" along the bottom) and the data is turned to give the view (:func:`turned_plane`).
    Saved to ``output_path``, or opened in an interactive window if it is None. ``current`` (``coords``,
    ``colour``) highlights one point."""
    # a fresh figure every time, closed by its handle at the end: GLPlot's figure(name) hands back an open figure of
    # that name (adding to its layers), and close("all") is not supported, so renders would otherwise pile up
    figure = glplt.figure(figsize=figsize)
    turn = CAMERA_AZIM - view[1]  # turning the data by +t looks like turning the camera by -t
    camera = (view[0], CAMERA_AZIM)

    def place(points):
        return turned_plane(landscape, np.atleast_2d(points), turn)

    def label(text):  # GLPlot draws a legend whenever anything is labelled
        return text if legend else None

    fog_points, fog_density = density_fog(landscape)
    glplt.volume3d(*place(fog_points).T, fog_density, cmap=FOG_CMAP, alpha=FOG_ALPHA, s=point_size, elev=camera[0],
                   azim=camera[1], label=label(f"dataset density ({int(landscape['n_shown']):,} structures)"))
    limits = plane_box(landscape, [p["coords"] for p in paths]) - np.r_[plane_centre(landscape), 0.0][:, None]
    for path in paths:
        coords = place(path["coords"][: path.get("upto", len(path["coords"]) - 1) + 1])
        bridge = path["bridge"]
        solid = [coords[k - 1:k + 1] for k in range(1, len(coords)) if not bridge[k]]
        dashed = [piece for k in range(1, len(coords)) if bridge[k] for piece in _dashed(coords[k - 1:k + 1])]
        if solid or dashed:
            glplt.plot3d(*_nan_join(solid + dashed).T, "-", color=path["colour"], linewidth=path["width"])
        glplt.scatter3d(*coords.T, c=path["colour"], s=6 * path["width"] + 12, label=label(path["label"]))
    first = place(paths[0]["coords"])
    for centre, shape, colour, text in ((first[0], "diamond", "white", "start: lowest energy (white diamond)"),
                                        (first[-1], "star", "gold", "end point (gold star)")):
        outline, fill = glyph_segments(centre, shape, camera, limits)
        glplt.plot3d(*_nan_join(fill).T, "-", color=colour, linewidth=3.0)
        glplt.plot3d(*outline.T, "-", color="black", linewidth=2.0, label=label(text))
    if current is not None:
        glplt.scatter3d(*place(current["coords"]).T, c=current["colour"], s=220)
    glplt.xlim(*limits[0])
    glplt.ylim(*limits[1])
    glplt.zlim(*limits[2])
    glplt.xticks([])  # the PC values mean little; one label for the plane
    glplt.yticks([])
    glplt.xlabel("PCA")
    glplt.ylabel("")
    glplt.zlabel(ENERGY_LABEL)
    if legend:
        glplt.legend(max_items=12)
    glplt.title(title or " ")
    try:
        if output_path is None:
            glplt.show()
        else:
            with _export_style():
                glplt.savefig(str(output_path))
    finally:
        glplt.close(figure)


def _path_layers(table: pd.DataFrame, coordinates: np.ndarray) -> list[dict]:
    layers = []
    for name in PATH_NAMES:
        rows = _rows(table, name)
        if not rows.empty:
            bridge = rows["Bridge"].to_numpy(bool) if "Bridge" in rows else np.zeros(len(rows), dtype=bool)
            layers.append({"name": name, "coords": coordinates[rows.index], "bridge": bridge,
                           "colour": PATH_COLOURS[name], "width": PATH_WIDTHS[name],
                           "label": f"{PATH_TITLES[name]} ({len(rows) - 1} hops)"})
    return layers


def _rows(table: pd.DataFrame, name: str) -> pd.DataFrame:
    return table[table["Path"] == name].sort_values("Step")


# --- energy profile -------------------------------------------------------------------------------------------------

def _relative(rows: pd.DataFrame) -> np.ndarray:
    return rows["Energy"].to_numpy() - rows["Energy"].iloc[0]


def plot_path_energies(table: pd.DataFrame, output_path: Path) -> Path:
    """Energy (relative to the start) per step of each path, barrier marked, and the ADV length of each hop below
    (bridging hops as open markers), which shows how smooth each path is."""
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
        shared = hops["ADV Distance From Previous"].astype(float).to_numpy()
        bridge = hops["Bridge"].to_numpy(dtype=bool) if "Bridge" in hops else np.zeros(len(hops), dtype=bool)
        steps = hops["Step"].to_numpy()
        bottom.plot(steps, shared, "-", color=colour, linewidth=1.2)
        bottom.plot(steps[~bridge], shared[~bridge], "o", color=colour, markersize=3)
        bottom.plot(steps[bridge], shared[bridge], "o", markerfacecolor="white", markeredgecolor=colour, markersize=5)
    top.axhline(0, color="grey", linewidth=0.6)
    top.set_ylabel(ENERGY_LABEL)
    top.yaxis.set_major_locator(MaxNLocator(ENERGY_TICKS + 1))
    top.legend(fontsize=8, frameon=False)
    top.grid(alpha=0.3)
    bottom.set_ylabel("ADV hop\nlength")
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


def _ink_box(image: Image.Image, pad: int = 10) -> tuple[int, int, int, int]:
    """Bounding box of ``image``'s non-white pixels, ``pad`` pixels wider on each side."""
    grey = np.asarray(image.convert("RGB")).min(axis=2) < 250
    cols, rows = np.flatnonzero(grey.any(axis=0)), np.flatnonzero(grey.any(axis=1))
    if not len(cols):
        return 0, 0, image.width, image.height
    return (max(cols[0] - pad, 0), max(rows[0] - pad, 0), min(cols[-1] + pad, image.width),
            min(rows[-1] + pad, image.height))


def _side_by_side(left: Image.Image, right: Image.Image, box: tuple[int, int, int, int] | None = None) -> Image.Image:
    """``left`` and ``right`` (cropped to ``box``, default its own ink) side by side at ``left``'s height."""
    right = right.convert("RGB").crop(box or _ink_box(right))
    right = right.resize((round(right.width * left.height / right.height), left.height), Image.LANCZOS)
    frame = Image.new("RGB", (left.width + right.width, left.height), "white")
    frame.paste(left, (0, 0))
    frame.paste(right, (left.width, 0))
    return frame


def gif_step(frame: int, n_frames: int, n_steps: int) -> int:
    """The path step shown on GIF frame ``frame`` of ``n_frames``: steps spread evenly, the first frame on step 0 and
    the last on step ``n_steps - 1``."""
    if n_frames <= 1:
        return n_steps - 1
    return int(round(frame * (n_steps - 1) / (n_frames - 1)))


def write_path_gif(aligned: np.ndarray, rows: pd.DataFrame, path_layer: dict, landscape: dict,
                   view: tuple[float, float], output_path: Path, fps: float = 15, title: str = "",
                   n_frames: int = 180, dpi: int = 150, hold_last: float = 0.0, progress: bool = True) -> Path:
    """GIF of one path (``rows`` of a path table, ``path_layer`` from :func:`_path_layers`): per step the aligned
    molecule (``aligned[step]``) and the energy profile (matplotlib, ``dpi``), next to the landscape with the path so
    far (GLPlot). The data (points and path) turns one full circle about the energy axis over the whole path,
    starting from ``view``, with the axes fixed, in ``n_frames`` frames at ``fps`` whatever the path's length: frame
    ``k`` of ``N`` is turned ``360 k / N`` degrees and shows path step :func:`gif_step` (steps spread evenly from the
    CH4 on the first frame to the end point on the last; held over several frames for short paths, some skipped
    for long ones). The path completes just as the turn comes back to the start, so the looping GIF seems to rotate
    forever; ``hold_last`` > 0 pauses on the last frame instead."""
    name = rows["Path"].iloc[0]
    colour = PATH_COLOURS.get(name, "black")
    energy = _relative(rows)
    steps = rows["Step"].to_numpy()
    frame_indices = rows["Frame Index"].to_numpy()
    limit = max(1.0, float(np.abs(aligned).max()) + 0.3)
    total = max(int(n_frames), 1)
    frames = []
    render_kwargs = dict(figsize=(10, 7.5), point_size=FOG_POINT_SIZE * 2 / 3, legend=False)
    bar = tqdm(total=1 + total, desc=f"GIF {Path(output_path).name}", unit="frame", disable=not progress)
    with tempfile.TemporaryDirectory() as scratch:
        # one crop for every frame: the camera and axes never move (only the data turns), so one render of the
        # whole path fixes it
        probe = Path(scratch) / "probe.png"
        render_landscape(landscape, [path_layer], view, probe, **render_kwargs)
        image = Image.open(probe)
        box = _ink_box(image, pad=max(image.width, image.height) // 30)
        bar.update()
        panels = {}  # molecule + energy panel per path step, drawn once

        def step_panel(step):
            if step not in panels:
                fig = plt.figure(figsize=(4.8, 7.2), dpi=dpi)
                grid = fig.add_gridspec(2, 1, height_ratios=(1.25, 1))
                mol = fig.add_subplot(grid[0], projection="3d")
                _draw_molecule(mol, aligned[step], limit)
                label = f"frame {frame_indices[step]}"
                mol.set_title(f"step {step}/{len(aligned) - 1}: {label}", fontsize=9)
                prof = fig.add_subplot(grid[1])
                prof.plot(steps, energy, "-", color=colour, linewidth=1.2, alpha=0.4)
                prof.plot(steps[: step + 1], energy[: step + 1], "-o", color=colour, markersize=3, linewidth=1.6)
                prof.scatter(steps[step], energy[step], s=60, color=colour, edgecolor="black", zorder=5)
                prof.axhline(0, color="grey", linewidth=0.6)
                prof.set_xlabel("Step along path")
                prof.set_ylabel(ENERGY_LABEL)
                prof.yaxis.set_major_locator(MaxNLocator(ENERGY_TICKS + 1))
                prof.set_title(f"{energy[step]:+.2f} eV", fontsize=9)
                prof.grid(alpha=0.3)
                fig.suptitle(title or PATH_TITLES.get(name, name), fontsize=10)
                fig.tight_layout()
                panels[step] = _figure_image(fig)
                plt.close(fig)
            return panels[step]

        for k in range(total):
            step = gif_step(k, total, len(aligned))
            azim = (view[1] + 360.0 * k / total + 180.0) % 360.0 - 180.0
            render_path = Path(scratch) / f"landscape_{k:04d}.png"
            render_landscape(landscape, [{**path_layer, "upto": step}], (view[0], azim), render_path,
                             current={"coords": path_layer["coords"][step], "colour": colour}, **render_kwargs)
            frame = _side_by_side(step_panel(step), Image.open(render_path), box)
            # adaptive palette per frame, no dithering: the default conversion merges the gold star into the orange
            frames.append(frame.quantize(colors=255, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE))
            bar.update()
    bar.close()
    durations = [int(1000 / fps)] * len(frames)
    if hold_last > 0:
        durations[-1] = int(1000 * hold_last)
    frames[0].save(output_path, save_all=True, append_images=frames[1:], duration=durations, loop=0,
                   optimize=False)
    return Path(output_path)


# --- everything from saved files ------------------------------------------------------------------------------------

def plot_graph_outputs(output_dir: Path, label: str, vectors_npy: Path, energies: np.ndarray,
                       bins: tuple[int, int, int] = (160, 160, 120), gif_coarsen: int = 1,
                       energy_quantiles: tuple[float, float] = (0.0, 0.99), seed: int = 803, gif_fps: float = 4,
                       interactive: bool = False, gif_frames: int = 180,
                       gif_dpi: int = 150) -> dict[str, Path]:
    """All plots of a run (``graph_files(output_dir, label)``) from its paths CSV and aligned path extxyz files.
    ``energies`` are the dataset's, in descriptor order. The landscape is cached as ``landscape_<descriptor stem>_
    <bins>.npz`` in ``output_dir``; GIFs use it ``gif_coarsen`` times coarser. ``interactive`` also opens the
    landscape in a GLPlot window."""
    files = graph_files(output_dir, label)
    table = pd.read_csv(files["paths"], dtype={"Shared With Previous": "Int64"})
    reference = float(table.loc[table["Step"] == 0, "Energy"].iloc[0])  # the start (lowest energy)
    cache = Path(output_dir) / f"landscape_{Path(vectors_npy).stem}_{'x'.join(map(str, bins))}.npz"
    landscape = energy_landscape(vectors_npy, energies, reference, cache, bins, energy_quantiles, seed=seed)
    if "cells" not in landscape:  # cache from before the density fog: rebuild
        cache.unlink()
        landscape = energy_landscape(vectors_npy, energies, reference, cache, bins, energy_quantiles, seed=seed)
    stored = float(landscape.get("reference_energy", landscape.get("pure_energy")))
    if not np.isclose(stored, reference) or "pure_energy" in landscape:  # another reference: shift, don't re-bin
        landscape = rereference(landscape, reference)
        np.savez(cache, **landscape)
    coordinates = path_coordinates(table, vectors_npy, landscape)
    np.save(files["paths_3d"], coordinates)
    layers = _path_layers(table, coordinates)
    box = plane_box(landscape, [layer["coords"] for layer in layers])  # the box the plots draw in (PCA units)
    view = best_view([layer["coords"] for layer in layers], box, min_axis_angle=0.0)  # no PC ticks
    title = "Hash-graph paths from the lowest-energy structure"
    render_landscape(landscape, layers, view, files["landscape_png"], title)
    if interactive:
        render_landscape(landscape, layers, view, None, title)
    written = {"landscape_png": files["landscape_png"], "energy_png": plot_path_energies(table, files["energy_png"])}
    coarse = coarsen(landscape, gif_coarsen) if gif_coarsen > 1 else landscape
    for layer in layers:
        name = layer["name"]
        rows = _rows(table, name).reset_index(drop=True)
        view_one = best_view([layer["coords"]], plane_box(landscape, [layer["coords"]]), min_axis_angle=0.0)
        written[f"{name}_gif"] = write_path_gif(read_path_positions(files[f"{name}_extxyz"]), rows, layer, coarse,
                                                view_one, files[f"{name}_gif"], gif_fps,
                                                f"{PATH_TITLES[name]} path from the lowest-energy structure",
                                                n_frames=gif_frames, dpi=gif_dpi)
    return written
