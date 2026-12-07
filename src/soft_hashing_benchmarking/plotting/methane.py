"""Plots for the methane application (``applications.methane``).

- :func:`plot_relative_sweep`: the MultiHashing tolerance sweep on the subset. Unique structures against relative
  tolerance (tolerance / the sweep maximum, where fewer than 5% of the subset is unique), as in the C-VII plot, with
  the absolute tolerance on a secondary x-axis on top so a scoring tolerance can be read off.
- :func:`plot_trial_overview`: three panels for the scored trial structures, titled "Uniqueness distribution", "Most
  unique structure found" and "PCA of most unique structures", text at the benchmark paper size
  (``structure_reclustering.PAPER_STYLE``): (1) the distribution of their uniqueness scores (log counts, x up to the highest score, the ``top_n`` most unique in orange), (2) the most unique trial, drawn with ASE, its C-H distances, uniqueness score and trial ID underneath, (3) a 2D PCA of the dataset's descriptors (by default the whole
  dataset, streamed from the memory-mapped array) with the ``top_n`` most unique trials projected onto it.
- :func:`plot_trial_regions`: where *all* the trials fall on that PCA compared with the dataset, on one PCA hexagon
  grid, three panels: hexagons both visit (overlap), hexagons only the trials visit (new regions), hexagons only the
  dataset visits (regions the trials missed). A hexagon is visited by a set if it holds at least one of its
  structures. One PCA
  serves both plots (:func:`dataset_pca`).

In the MH colour of ``plot_benchmark_results``.
"""

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LogNorm
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from ase import Atoms
from ase.io import read
from ase.visualize.plot import plot_atoms

from soft_hashing_benchmarking.applications.methane import descriptor_vectors, methane_descriptor, subset_indices
from soft_hashing_benchmarking.plotting.plot_benchmark_results import get_hex_color_from_shorthand
from soft_hashing_benchmarking.plotting.structure_reclustering import PAPER_STYLE


def plot_relative_sweep(csv_path: Path) -> Path:
    """Write ``<csv stem>.png`` next to a relative sweep CSV (needs ``Tolerance`` and ``Relative Tolerance``)."""
    csv_path = Path(csv_path)
    sweep = pd.read_csv(csv_path)
    max_tolerance = float((sweep["Tolerance"] / sweep["Relative Tolerance"]).iloc[-1])
    colour = get_hex_color_from_shorthand("MH")

    fig, ax = plt.subplots(figsize=(5, 3.8), dpi=300)
    ax.plot(sweep["Relative Tolerance"], sweep["Unique Structures"], color=colour, linewidth=1.6,
            label="Unique structures")
    ax.plot(sweep["Relative Tolerance"], sweep["New Eliminations"], color=colour, linewidth=1.2, linestyle="--",
            label="New eliminations")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Relative tolerance (1 = under 5% unique)")
    ax.set_ylabel("Count")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, frameon=False)
    top = ax.secondary_xaxis("top", functions=(lambda x: x * max_tolerance, lambda t: t / max_tolerance))
    top.set_xlabel("Tolerance", fontsize=8)
    top.tick_params(labelsize=7)
    fig.tight_layout()
    output_path = csv_path.with_suffix(".png")
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def _blocks(vectors: np.ndarray, indices: np.ndarray | None, chunk_rows: int):
    """``vectors`` (or its rows ``indices``) as float64 blocks of up to ``chunk_rows`` rows."""
    n = len(vectors) if indices is None else len(indices)
    for start in range(0, n, chunk_rows):
        stop = min(start + chunk_rows, n)
        rows = vectors[start:stop] if indices is None else vectors[indices[start:stop]]
        yield np.asarray(rows, dtype=np.float64)


def pca_2d(
    vectors: np.ndarray, indices: np.ndarray | None = None, chunk_rows: int = 1_000_000
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """2D PCA of ``vectors`` (all rows, or only ``indices``), streamed in blocks of ``chunk_rows`` so a memory-mapped
    array is never loaded whole: one pass accumulates the sums and XᵀX for the mean and covariance, a second projects.

    Returns the mean, the two leading principal axes (rows), their explained-variance fractions, and the ``(n, 2)``
    projected coordinates.
    """
    dim = vectors.shape[1]
    n, total, gram = 0, np.zeros(dim), np.zeros((dim, dim))
    for block in _blocks(vectors, indices, chunk_rows):
        n += len(block)
        total += block.sum(axis=0)
        gram += block.T @ block
    mean = total / n
    covariance = (gram - n * np.outer(mean, mean)) / (n - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1][:2]
    axes_2d = eigenvectors[:, order].T
    coordinates = np.vstack([(block - mean) @ axes_2d.T for block in _blocks(vectors, indices, chunk_rows)])
    return mean, axes_2d, eigenvalues[order] / eigenvalues.sum(), coordinates


@dataclass
class DatasetPCA:
    """A 2D PCA of the dataset's descriptors: fitted axes and the dataset's projected coordinates."""

    mean: np.ndarray
    axes_2d: np.ndarray
    explained: np.ndarray
    coordinates: np.ndarray
    label: str  # legend text for the dataset layer

    def project(self, vectors: np.ndarray) -> np.ndarray:
        return (np.asarray(vectors, dtype=np.float64) - self.mean) @ self.axes_2d.T


def dataset_pca(vectors_npy: Path, pca_subset_size: int = -1, seed: int = 803) -> DatasetPCA:
    """PCA of the whole descriptor array (streamed from disk) or of ``pca_subset_size`` random rows (``seed``)."""
    dataset = np.load(vectors_npy, mmap_mode="r")
    full = pca_subset_size < 0 or pca_subset_size >= len(dataset)
    indices = None if full else subset_indices(len(dataset), pca_subset_size, seed)
    mean, axes_2d, explained, coordinates = pca_2d(dataset, indices)
    label = f"dataset ({len(coordinates):,}{'' if full else ' random'}, log density)"
    return DatasetPCA(mean, axes_2d, explained, coordinates, label)


def _mark_pure_methane(ax, pca: DatasetPCA, pure_methane_npy: Path | None) -> None:
    """Pure methane (its ADV vector in ``pure_methane_npy``, from ``applications.methane.write_pure_methane``) as a
    white diamond."""
    if pure_methane_npy is None:
        return
    x, y = pca.project(np.load(pure_methane_npy))
    ax.scatter(x, y, s=60, marker="D", facecolor="white", edgecolor="black", linewidths=1.2, zorder=5,
               label="pure CH$_4$")


def plot_trial_overview(
    trials_extxyz: Path,
    vectors_npy: Path,
    pca_subset_size: int = -1,
    top_n: int = 100,
    seed: int = 803,
    histogram_bins: int = 50,
    pca_gridsize: int = 60,
    pure_methane_npy: Path | None = None,
    pca: DatasetPCA | None = None,
) -> Path:
    """Write ``trial_overview_<label>.png`` next to ``trial_structures_<label>.extxyz`` (sorted, most unique first,
    as written by run_methane.py: the most unique trials only) and return its path. The score histogram covers every
    trial, from ``trial_uniqueness_<label>.csv`` next to it (or the extxyz's scores if there is no CSV). ``vectors_npy`` is the dataset's descriptor array; the trials'
    descriptors are recomputed with the same ADV settings (its width). The PCA is fitted on the whole array by default
    (streamed from disk), or on ``pca_subset_size`` random rows of it (``seed``). ``histogram_bins``: bins across
    0..the highest score in the (log-scale) score histogram, with the ``top_n`` most unique in orange; ``pca_gridsize``: hexagons across the x-axis of the PCA density map. ``pure_methane_npy``: the ADV vector of
    ideal tetrahedral CH4 (``applications.methane.write_pure_methane``), marked on the PCA. ``pca``: a precomputed
    :func:`dataset_pca` (to share it with :func:`plot_trial_regions`); otherwise it is computed here."""
    trials_extxyz = Path(trials_extxyz)
    trials = read(trials_extxyz, index=":")  # the most unique trials only, most unique first
    csv_path = trial_path(trials_extxyz, "trial_uniqueness", ".csv")
    if csv_path.exists():  # every trial's score, ranked
        scores = pd.read_csv(csv_path, usecols=["Uniqueness Score"])["Uniqueness Score"].to_numpy()
    else:
        scores = np.array([atoms.info["uniqueness_score"] for atoms in trials])
    colour = get_hex_color_from_shorthand("MH")

    pca = pca or dataset_pca(vectors_npy, pca_subset_size, seed)
    subset_2d, explained = pca.coordinates, pca.explained
    top = trials[:top_n]
    top_vectors = descriptor_vectors(methane_descriptor(len(pca.mean)), top, progress=False)
    top_2d = pca.project(top_vectors)

    with plt.rc_context(PAPER_STYLE):
        fig, (ax_hist, ax_atoms, ax_pca) = plt.subplots(1, 3, figsize=(30, 8), dpi=300,
                                                         gridspec_kw={"width_ratios": [1, 1, 1]})

        max_score = float(scores.max()) if scores.max() > 0 else 1.0
        bins = np.linspace(0, max_score, histogram_bins + 1)
        # trials are sorted most unique first, so the top_n are the first rows; stacked so a bin straddling the
        # cut-off shows both parts
        ax_hist.hist([scores[len(top):], scores[:len(top)]], bins=bins, stacked=True, color=["lightgrey", colour],
                     edgecolor="white", linewidth=0.4, label=["other trials", f"{len(top)} most unique"])
        ax_hist.set_yscale("log")
        ax_hist.legend(frameon=False, loc="upper right")
        ax_hist.set_xlim(0, max_score)
        ax_hist.set_xlabel("Uniqueness score\n(1 - fraction of clashing hashes)")
        ax_hist.set_ylabel("Trial structures")
        ax_hist.set_title("Uniqueness distribution")

        best = trials[0]
        plot_atoms(best, ax_atoms, radii=0.3, rotation="15x,30y,0z")
        ax_atoms.set_axis_off()
        ch_distances = sorted(best.get_distances(0, range(1, len(best))))
        ax_atoms.text(0.5, -0.02, "C–H: " + ", ".join(f"{d:.2f}" for d in ch_distances) + " Å\n"
                      f"Uniqueness score: {best.info['uniqueness_score']:.3f}\nID: {best.info['trial']}",
                      transform=ax_atoms.transAxes, ha="center", va="top", linespacing=1.4)
        ax_atoms.set_title("Most unique structure found")

        ax_pca.hexbin(subset_2d[:, 0], subset_2d[:, 1], gridsize=pca_gridsize, bins="log", mincnt=1, cmap="Greys",
                      linewidths=0, rasterized=True)
        ax_pca.scatter([], [], s=20, marker="h", color="grey", label=pca.label)
        ax_pca.scatter(top_2d[:, 0], top_2d[:, 1], s=30, color=colour, edgecolor="white", linewidths=0.4,
                       label=f"{len(top)} most unique trials")
        ax_pca.scatter(top_2d[:1, 0], top_2d[:1, 1], s=250, marker="*", color="black", label="most unique")
        _mark_pure_methane(ax_pca, pca, pure_methane_npy)
        ax_pca.set_xlabel(f"PC1 ({explained[0]:.0%})")
        ax_pca.set_ylabel(f"PC2 ({explained[1]:.0%})")
        ax_pca.set_title("PCA of most unique structures")
        legend = ax_pca.legend(frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))  # off the data
        for handle in legend.legend_handles:  # one key-marker size, so the big plot markers don't overlap in the key
            handle.set_sizes([80])

        fig.tight_layout()
        output_path = trial_path(trials_extxyz, "trial_overview", ".png")
        fig.savefig(output_path)
    plt.close(fig)
    return output_path


def trial_path(trials_extxyz: Path, prefix: str, suffix: str) -> Path:
    """The sibling of ``trial_structures_<label>.extxyz`` called ``<prefix>_<label><suffix>``."""
    trials_extxyz = Path(trials_extxyz)
    return trials_extxyz.with_name(trials_extxyz.stem.replace("trial_structures", prefix) + suffix)


def trial_vectors(trials_extxyz: Path, dimensions: int, trial_vectors_npy: Path | None = None) -> np.ndarray:
    """Descriptors of every trial: from ``trial_vectors_npy`` if it exists, otherwise recomputed from
    ``trials_extxyz`` (runs from before the descriptors were saved, whose extxyz still held every trial; ADV,
    ``dimensions`` wide) and, if a path is given, saved there for next time."""
    if trial_vectors_npy is not None and Path(trial_vectors_npy).exists():
        return np.load(trial_vectors_npy, mmap_mode="r")
    vectors = descriptor_vectors(methane_descriptor(dimensions), read(trials_extxyz, index=":"),
                                 desc="trial ADV descriptors")
    if trial_vectors_npy is not None:
        np.save(trial_vectors_npy, vectors)
    return vectors


def project_blocks(pca: DatasetPCA, vectors: np.ndarray, chunk_rows: int = 1_000_000) -> np.ndarray:
    """``pca.project`` in blocks, so a memory-mapped array of millions of trials is never loaded whole."""
    return np.vstack([pca.project(block) for block in _blocks(vectors, None, chunk_rows)])


def hex_counts(points: np.ndarray, gridsize: int, extent: tuple[float, float, float, float]
               ) -> tuple[np.ndarray, np.ndarray]:
    """Centres and counts of every hexagon of matplotlib's hexbin grid (``gridsize`` across x, ``extent``), including
    empty ones, so two sets binned with the same grid line up hexagon by hexagon."""
    fig, ax = plt.subplots()
    try:
        collection = ax.hexbin(points[:, 0], points[:, 1], gridsize=gridsize, extent=extent, mincnt=None)
        return np.asarray(collection.get_offsets()), np.asarray(collection.get_array(), dtype=float)
    finally:
        plt.close(fig)


def visible_cmap(name: str, start: float = 0.3) -> ListedColormap:
    """``name`` without its palest part, so bins holding a single structure still stand out from the backdrop."""
    return ListedColormap(plt.get_cmap(name)(np.linspace(start, 1.0, 256)), name=f"{name}_visible")


def region_masks(dataset_counts: np.ndarray, trial_counts: np.ndarray) -> dict[str, np.ndarray]:
    """Bins (hexagons) visited (count >= 1) by both sets, by the trials only, and by the dataset only."""
    dataset, trials = dataset_counts > 0, trial_counts > 0
    return {"both": dataset & trials, "trials_only": trials & ~dataset, "dataset_only": dataset & ~trials}


def plot_trial_regions(
    trials_extxyz: Path,
    vectors_npy: Path,
    trial_vectors_npy: Path | None = None,
    pca: DatasetPCA | None = None,
    pca_subset_size: int = -1,
    seed: int = 803,
    pca_gridsize: int = 60,
    pure_methane_npy: Path | None = None,
) -> Path:
    """Write ``trial_regions_<label>.png`` next to ``trial_structures_<label>.extxyz``: three panels over the same
    PCA hexagon grid (``pca_gridsize`` across PC1, as the overview's density map): (1) hexagons visited by both the
    dataset and the trials, coloured by trial count; (2) hexagons only the trials visit (new regions), coloured by
    trial count; (3) hexagons only the dataset visits (regions the trials missed), coloured by dataset count. Every
    visited hexagon is drawn faintly behind each panel; panel titles give the bins and the share of each set in them (no
    figure title). Text at the benchmark paper size (``PAPER_STYLE``). Trial descriptors come from ``trial_vectors_npy``
    (see :func:`trial_vectors`); ``pca`` / ``pca_subset_size`` / ``seed`` as in :func:`plot_trial_overview`."""
    trials_extxyz = Path(trials_extxyz)
    pca = pca or dataset_pca(vectors_npy, pca_subset_size, seed)
    trials_2d = project_blocks(pca, trial_vectors(trials_extxyz, len(pca.mean), trial_vectors_npy))
    both_2d = np.vstack([pca.coordinates.min(axis=0), pca.coordinates.max(axis=0),
                         trials_2d.min(axis=0), trials_2d.max(axis=0)])
    extent = (both_2d[:, 0].min(), both_2d[:, 0].max(), both_2d[:, 1].min(), both_2d[:, 1].max())
    centres, dataset_counts = hex_counts(pca.coordinates, pca_gridsize, extent)
    _, trial_counts = hex_counts(trials_2d, pca_gridsize, extent)
    masks = region_masks(dataset_counts, trial_counts)

    def share(counts, mask):
        return f"{counts[mask].sum() / max(counts.sum(), 1):.2%}"

    panels = (
        ("both", trial_counts, "Oranges", "Trial structures per hexagon",
         f"Overlap: {masks['both'].sum():,} hexagons\n{share(trial_counts, masks['both'])} of trials, "
         f"{share(dataset_counts, masks['both'])} of dataset"),
        ("trials_only", trial_counts, "Oranges", "Trial structures per hexagon",
         f"Explored only by the trials\n{masks['trials_only'].sum():,} hexagons, "
         f"{share(trial_counts, masks['trials_only'])} of trials"),
        ("dataset_only", dataset_counts, "Greys", "Dataset structures per hexagon",
         f"Missed by the trials\n{masks['dataset_only'].sum():,} hexagons, "
         f"{share(dataset_counts, masks['dataset_only'])} of dataset"),
    )
    visited = masks["both"] | masks["trials_only"] | masks["dataset_only"]
    # each panel redraws the chosen hexagons from their centres on the same grid, one centre per hexagon
    hexagons = dict(gridsize=pca_gridsize, extent=extent, linewidths=0, rasterized=True)
    with plt.rc_context(PAPER_STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(30, 8.5), dpi=300, sharex=True, sharey=True)
        for ax, (key, counts, cmap, colour_label, title) in zip(axes, panels):
            ax.hexbin(centres[visited, 0], centres[visited, 1], C=np.ones(visited.sum()), cmap="Greys", vmin=0,
                      vmax=12, **hexagons)  # faint backdrop: every visited hexagon
            mask = masks[key]
            if mask.any():
                layer = ax.hexbin(centres[mask, 0], centres[mask, 1], C=counts[mask], reduce_C_function=np.max,
                                  cmap=visible_cmap(cmap),
                                  norm=LogNorm(vmin=1, vmax=max(counts[mask].max(), 1.0 + 1e-9)), **hexagons)
                colourbar = fig.colorbar(layer, ax=ax, pad=0.02, fraction=0.05)
                colourbar.set_label(colour_label)
                if counts[mask].max() < 10:  # a log bar under one decade labels 2 as 2x10^0: plain numbers instead
                    colourbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
                    colourbar.ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            _mark_pure_methane(ax, pca, pure_methane_npy)
            ax.set_title(title)
            ax.set_xlabel(f"PC1 ({pca.explained[0]:.0%})")
        axes[0].set_ylabel(f"PC2 ({pca.explained[1]:.0%})")
        if pure_methane_npy is not None:
            axes[0].legend(frameon=False, loc="upper right")
        fig.tight_layout()
        output_path = trial_path(trials_extxyz, "trial_regions", ".png")
        fig.savefig(output_path)
    plt.close(fig)
    return output_path
