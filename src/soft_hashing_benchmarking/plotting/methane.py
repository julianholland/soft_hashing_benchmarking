"""Plots for the methane application (``applications.methane``).

- :func:`plot_relative_sweep`: the MultiHashing tolerance sweep on the subset. Unique structures against relative
  tolerance (tolerance / the sweep maximum, where fewer than 5% of the subset is unique), as in the C-VII plot, with
  the absolute tolerance on a secondary x-axis on top so a scoring tolerance can be read off.
- :func:`plot_trial_overview`: three panels for the scored trial structures: (1) the distribution of their uniqueness
  scores (log counts, x up to the highest score, the ``top_n`` most unique in orange), (2) the most unique trial, drawn with ASE, (3) a 2D PCA of the dataset's descriptors (by default the whole
  dataset, streamed from the memory-mapped array) with the ``top_n`` most unique trials projected onto it.

In the MH colour of ``plot_benchmark_results``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ase import Atoms
from ase.io import read
from ase.visualize.plot import plot_atoms

from soft_hashing_benchmarking.applications.methane import descriptor_vectors, methane_descriptor, subset_indices
from soft_hashing_benchmarking.plotting.plot_benchmark_results import get_hex_color_from_shorthand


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


def plot_trial_overview(
    trials_extxyz: Path,
    vectors_npy: Path,
    pca_subset_size: int = -1,
    top_n: int = 100,
    seed: int = 803,
    histogram_bins: int = 50,
    pca_gridsize: int = 60,
    reference: Atoms | None = None,
) -> Path:
    """Write ``trial_overview_<label>.png`` next to ``trial_structures_<label>.extxyz`` (sorted, most unique first,
    as written by run_methane.py) and return its path. ``vectors_npy`` is the dataset's descriptor array; the trials'
    descriptors are recomputed with the same ADV settings (its width). The PCA is fitted on the whole array by default
    (streamed from disk), or on ``pca_subset_size`` random rows of it (``seed``). ``histogram_bins``: bins across
    0..the highest score in the (log-scale) score histogram, with the ``top_n`` most unique in orange; ``pca_gridsize``: hexagons across the x-axis of the PCA density map. ``reference``: pure methane from
    ``applications.methane.lowest_energy_frame``, marked on the PCA at its dataset row (``info["frame_index"]``)."""
    trials_extxyz = Path(trials_extxyz)
    trials = read(trials_extxyz, index=":")
    scores = np.array([atoms.info["uniqueness_score"] for atoms in trials])
    colour = get_hex_color_from_shorthand("MH")

    dataset = np.load(vectors_npy, mmap_mode="r")
    full = pca_subset_size < 0 or pca_subset_size >= len(dataset)
    indices = None if full else subset_indices(len(dataset), pca_subset_size, seed)
    top = trials[:top_n]
    top_vectors = descriptor_vectors(methane_descriptor(dataset.shape[1]), top, progress=False)
    mean, axes_2d, explained, subset_2d = pca_2d(dataset, indices)
    top_2d = (top_vectors - mean) @ axes_2d.T
    dataset_label = f"dataset ({len(subset_2d):,}{'' if full else ' random'}, log density)"

    fig, (ax_hist, ax_atoms, ax_pca) = plt.subplots(1, 3, figsize=(14, 4.2), dpi=300)

    max_score = float(scores.max()) if scores.max() > 0 else 1.0
    bins = np.linspace(0, max_score, histogram_bins + 1)
    # trials are sorted most unique first, so the top_n are the first rows; stacked so a bin straddling the
    # cut-off shows both parts
    ax_hist.hist([scores[len(top):], scores[:len(top)]], bins=bins, stacked=True, color=["lightgrey", colour],
                 edgecolor="white", linewidth=0.4, label=["other trials", f"{len(top)} most unique"])
    ax_hist.set_yscale("log")
    ax_hist.legend(fontsize=7, frameon=False, loc="upper left")
    ax_hist.set_xlim(0, max_score)
    ax_hist.set_xlabel("Uniqueness score (1 - fraction of clashing hashes)")
    ax_hist.set_ylabel("Trial structures")
    ax_hist.set_title(f"Uniqueness of {len(trials)} trial structures", fontsize=10)

    best = trials[0]
    plot_atoms(best, ax_atoms, radii=0.3, rotation="15x,30y,0z")
    ax_atoms.set_axis_off()
    ch_distances = sorted(best.get_distances(0, range(1, len(best))))
    ax_atoms.text(0.5, 0.0, "C–H: " + ", ".join(f"{d:.2f}" for d in ch_distances) + " Å", transform=ax_atoms.transAxes,
                  ha="center", va="top", fontsize=8)
    ax_atoms.set_title(f"Most unique trial (#{best.info['trial']}, score {best.info['uniqueness_score']:.3f})",
                       fontsize=10)

    ax_pca.hexbin(subset_2d[:, 0], subset_2d[:, 1], gridsize=pca_gridsize, bins="log", mincnt=1, cmap="Greys",
                  linewidths=0, rasterized=True)
    ax_pca.scatter([], [], s=20, marker="h", color="grey", label=dataset_label)
    ax_pca.scatter(top_2d[:, 0], top_2d[:, 1], s=10, color=colour, edgecolor="white", linewidths=0.3,
                   label=f"{len(top)} most unique trials")
    ax_pca.scatter(top_2d[:1, 0], top_2d[:1, 1], s=60, marker="*", color="black", label="most unique")
    if reference is not None:
        reference_2d = (np.asarray(dataset[reference.info["frame_index"]], dtype=np.float64) - mean) @ axes_2d.T
        ax_pca.scatter(reference_2d[0], reference_2d[1], s=60, marker="D", facecolor="white", edgecolor="black",
                       linewidths=1.2, zorder=5,
                       label="pure CH$_4$")
    ax_pca.set_xlabel(f"PC1 ({explained[0]:.0%})")
    ax_pca.set_ylabel(f"PC2 ({explained[1]:.0%})")
    ax_pca.set_title("PCA of ADV descriptors", fontsize=10)
    legend = ax_pca.legend(fontsize=7, frameon=False)
    for handle in legend.legend_handles:  # one key-marker size, so the big plot markers don't overlap in the key
        handle.set_sizes([25])

    fig.tight_layout()
    output_path = trials_extxyz.with_name(trials_extxyz.stem.replace("trial_structures", "trial_overview") + ".png")
    fig.savefig(output_path)
    plt.close(fig)
    return output_path
