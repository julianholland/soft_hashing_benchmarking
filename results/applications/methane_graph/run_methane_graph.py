"""Methane hash graph: interpolation paths through all 7.7M CH4 structures from shared MultiHashing hashes.

0. Hashes: ``PERTURBATIONS`` MultiHashing hashes of every structure at ``HASH_TOLERANCE`` (seed ``SEED``), a
   ``(N, n)`` uint64 file ``output/hashes_N<N>_tol<tol>_s<seed>.npy`` (~12 GB for 7.7M), written from the methane
   study's cached ADV descriptors if missing (``--hashes-only`` stops there). A given ``HASHES_NPY`` is checked
   against the descriptors.
1. Graph: pairs sharing at least ``MIN_SHARED`` hashes, weighted by the count (buckets of more than ``MAX_BUCKET``
   structures skipped), by blocked counting on disk (``output/shards_<label>/``, resumable, removed when done)
   -> ``edges_<label>.npz``. Raises before counting if the pair keys would exceed ``MAX_PAIR_DISK_GB``.
2. Pure (ideal tetrahedral) CH4, energy ``PURE_CH4_ENERGY`` (required), joins the structures sharing at least
   ``MIN_SHARED`` hashes with it, else (bridging) the ``BRIDGE_K`` sharing the most, else the ``BRIDGE_K`` nearest.
3. End point: a random structure (``SEED``) at or beyond the ``FAR_QUANTILE`` of hop distance from pure CH4, or
   ``END_DATASET_FRAME``. Three paths over the hash-graph edges: most connected (edge cost log((N + 1) / shared)), smoothest
   (edge cost the squared ADV distance, so many short hops) and lowest barrier (the lowest possible highest energy,
   then the most connected path below it). Frames rotated / H relabelled to match the previous one.

Outputs in ``output/`` (``<label>`` = ``N<N>_tol<tol>_min<min shared>_cap<max bucket>``): ``paths_<label>.csv``
(Path, Step, Node, Frame Index (-1 = pure CH4), Energy, Shared With Previous, Bridge, ADV Distance From Previous), ``path_<rule>_<label>.extxyz``
(aligned frames), ``paths_3d_<label>.png`` (the paths in a 3D landscape: x = PC1, y = PC2, z = energy relative to
pure CH4; the dataset binned on ``LANDSCAPE_BINS``, one centroid per occupied bin coloured by log density; drawn with
GLPlot from the view showing the most of the paths, energy axis vertical, within 10° of a side view),
``path_energy_<label>.png``, ``path_<rule>_<label>.gif``, and the caches ``<dataset>_frames.npz`` (frame offsets
and energies) and ``landscape_*.npz``. The method is in ``soft_hashing_benchmarking.applications.methane_graph``.

Inputs: data/methane/methane.extxyz (or dummy_methane.extxyz with ``--dummy``) and the methane study's descriptors.
"""

import argparse
from pathlib import Path

import numpy as np

from soft_hashing_benchmarking.applications.methane import (
    compute_descriptor_npy,
    descriptor_vectors,
    methane_descriptor,
    pure_methane,
    scan_frames,
    subset_indices,
)
from soft_hashing_benchmarking.applications.methane_graph import (
    LOGGER_NAME,
    hash_file_name,
    run_graph,
    write_hash_npy,
    write_subset,
)
from soft_hashing_benchmarking.common.logging_utils import setup_logger
from soft_hashing_benchmarking.common.paths import DATA_DIR, RESULTS_DIR
from soft_hashing_benchmarking.plotting.methane_graph import plot_graph_outputs

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
METHANE_DIR = DATA_DIR / "methane"
METHANE_OUTPUT_DIR = RESULTS_DIR / "applications" / "methane" / "output" / "ADV"  # cached descriptors are reused

LOWEST_DATASET_ENERGY = -40.3788733410252  # eV, frame 230639 (applications.methane.lowest_energy_frame); not tetrahedral
PURE_CH4_ENERGY: float | None = -42.08  # eV, placeholder for ideal CH4 until its DFT energy is in
HASHES_NPY: Path | None = None  # None = output/hashes_N<N>_tol<tol>_s<seed>.npy, written if missing
HASH_TOLERANCE = 1.0  # starting cell size; crowded buckets are split finer (MAX_BUCKET). 1M test: median 38
#                      neighbours at MIN_SHARED 10, none isolated, ~26 GB of pair keys (~200 GB at 7.7M)
PERTURBATIONS = 200  # MultiHashing N: hashes per structure
SEED = 803  # MultiHashing perturbations, the subset and the random end point
SUBSET_SIZE = -1  # random subset of this many structures (a trial run); -1 = the whole dataset
GD_DIMENSIONS = 64
MIN_SHARED = 10  # shared hashes for an edge
MAX_BUCKET = 200  # buckets with more structures are re-hashed at half the tolerance until none are bigger
MAX_SHARD_PAIRS = 250_000_000  # pair keys per shard (~2 GB; counting needs ~3x that in RAM)
MAX_PAIR_DISK_GB = 350.0  # stop before counting if the pair keys would need more disk than this
BRIDGE_K = 5  # neighbours of pure CH4 if it shares fewer than MIN_SHARED hashes with every structure
FAR_QUANTILE = 0.75  # the end point is at or beyond this quantile of hop distance from pure CH4
END_DATASET_FRAME: int | None = 6616983  # fixed end point (dataset frame index; None = random far node). 6616983 is
#                                          the 100K trial's end point (its subset row 85655), kept for the full run
LANDSCAPE_BINS = (160, 160, 120)  # PC1 x PC2 x energy bins; one density-coloured centroid per occupied bin
ENERGY_QUANTILES = (0.0, 0.99)  # energies outside these dataset quantiles are left out of the landscape
GIF_COARSEN = 2  # the GIFs' landscape uses bins this many times coarser per axis (1 = the full landscape)
GIF_FPS = 15  # frames a second
GIF_FRAMES = 180  # frames per GIF whatever the path length (steps spread over them); the data turns 360° over them
GIF_DPI = 150  # molecule and energy panels (the landscape is scaled to match)


def descriptor_npy_for(extxyz: Path, dimensions: int, output_dir: Path) -> Path:
    """The methane study's cached descriptor ``.npy`` for ``extxyz``, else one in ``output_dir`` (computed if
    missing)."""
    name = f"{extxyz.stem}_ADV_{dimensions}_vector_array.npy"
    for candidate in (METHANE_OUTPUT_DIR / name, Path(output_dir) / name):
        if candidate.exists():
            return candidate
    return compute_descriptor_npy(extxyz, methane_descriptor(dimensions), Path(output_dir) / name)


def subset_files(extxyz: Path, descriptor_npy: Path, size: int, seed: int, output_dir: Path, logger
                 ) -> tuple[Path, Path]:
    """A random ``size``-structure subset of the dataset as its own extxyz + descriptor ``.npy`` in ``output_dir``
    (made once), so it runs through the same pipeline; ``<subset stem>_frames.csv`` maps it back to the dataset."""
    stem = f"{extxyz.stem}_subset{size}_s{seed}"
    out_extxyz = Path(output_dir) / f"{stem}.extxyz"
    out_npy = Path(output_dir) / f"{stem}_ADV_{np.load(descriptor_npy, mmap_mode='r').shape[1]}_vector_array.npy"
    if not (out_extxyz.exists() and out_npy.exists()):
        frames = scan_frames(extxyz, Path(output_dir) / f"{extxyz.stem}_frames.npz")
        indices = subset_indices(len(frames["offsets"]), size, seed)
        write_subset(extxyz, descriptor_npy, frames["offsets"], indices, out_extxyz, out_npy)
        np.savetxt(Path(output_dir) / f"{stem}_frames.csv", indices, fmt="%d", header="Dataset Frame Index",
                   comments="")
        logger.info("Subset of %d structures -> %s", size, out_extxyz)
    return out_extxyz, out_npy


def subset_row(dataset_frame: int, subset_extxyz: Path) -> int:
    """The row of a subset (``subset_files``) holding dataset frame ``dataset_frame``."""
    indices = np.loadtxt(subset_extxyz.with_name(f"{subset_extxyz.stem}_frames.csv"), dtype=np.int64, skiprows=1)
    row = int(np.searchsorted(indices, dataset_frame))
    if row >= len(indices) or indices[row] != dataset_frame:
        raise ValueError(f"Dataset frame {dataset_frame} is not in the subset {subset_extxyz.name}; set "
                         "END_DATASET_FRAME = None for a random end point.")
    return row


def main(
    pure_energy: float | None = PURE_CH4_ENERGY,
    output_dir: Path = OUTPUT_DIR,
    dummy: bool = False,
    hashes_npy: Path | None = HASHES_NPY,
    hash_tolerance: float = HASH_TOLERANCE,
    perturbations: int = PERTURBATIONS,
    seed: int = SEED,
    gd_dimensions: int = GD_DIMENSIONS,
    min_shared: int = MIN_SHARED,
    max_bucket: int = MAX_BUCKET,
    max_shard_pairs: int = MAX_SHARD_PAIRS,
    max_pair_disk_gb: float = MAX_PAIR_DISK_GB,
    bridge_k: int = BRIDGE_K,
    far_quantile: float = FAR_QUANTILE,
    end_frame: int | None = END_DATASET_FRAME,
    landscape_bins: tuple[int, int, int] = LANDSCAPE_BINS,
    energy_quantiles: tuple[float, float] = ENERGY_QUANTILES,
    gif_coarsen: int = GIF_COARSEN,
    gif_fps: float = GIF_FPS,
    gif_frames: int = GIF_FRAMES,
    gif_dpi: int = GIF_DPI,
    hashes_only: bool = False,
    subset_size: int = SUBSET_SIZE,
) -> dict[str, Path]:
    if pure_energy is None and not hashes_only:
        raise ValueError("Set PURE_CH4_ENERGY (or pass --pure-energy): the DFT energy of ideal tetrahedral CH4 at the "
                         "dataset's level of theory, in eV. It is not in the dataset.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(output_dir / "run.log", LOGGER_NAME)
    extxyz = METHANE_DIR / ("dummy_methane.extxyz" if dummy else "methane.extxyz")
    descriptor_npy = descriptor_npy_for(extxyz, gd_dimensions, output_dir)
    if subset_size > 0:
        extxyz, descriptor_npy = subset_files(extxyz, descriptor_npy, subset_size, seed, output_dir, logger)
        if end_frame is not None:
            end_frame = subset_row(end_frame, extxyz)

    hashes_npy = Path(hashes_npy) if hashes_npy else output_dir / hash_file_name(perturbations, hash_tolerance, seed,
                                                                                 max_bucket)
    if not hashes_npy.exists():
        logger.info("Hashing %s (N=%d, tol %g, buckets split above %d, seed %d) -> %s", descriptor_npy,
                    perturbations, hash_tolerance, max_bucket, seed, hashes_npy)
        pure_vector = descriptor_vectors(methane_descriptor(gd_dimensions), [pure_methane()], progress=False)
        write_hash_npy(descriptor_npy, hashes_npy, hash_tolerance, perturbations, seed, max_bucket, pure_vector)
    if hashes_only:
        return {"hashes": hashes_npy}

    logger.info("Hash graph of %s (hashes %s) + pure CH4 (E = %g eV)", extxyz, hashes_npy, pure_energy)
    label, files = run_graph(
        extxyz, descriptor_npy, hashes_npy, output_dir, pure_energy, hash_tolerance, perturbations=perturbations,
        seed=seed, min_shared=min_shared, max_bucket=max_bucket, max_shard_pairs=max_shard_pairs,
        max_pair_disk_gb=max_pair_disk_gb, bridge_k=bridge_k, far_quantile=far_quantile, end_frame=end_frame,
        frames_cache=output_dir / f"{extxyz.stem}_frames.npz",
    )
    energies = scan_frames(extxyz, output_dir / f"{extxyz.stem}_frames.npz")["energies"]  # (of the subset, if any)
    files.update(plot_graph_outputs(output_dir, label, descriptor_npy, energies, landscape_bins, gif_coarsen,
                                    energy_quantiles, seed, gif_fps,
                                    gif_frames=gif_frames, gif_dpi=gif_dpi))
    files["hashes"] = hashes_npy
    logger.info("Wrote %s", ", ".join(p.name for p in files.values() if p.exists()))
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pure-energy", type=float, default=PURE_CH4_ENERGY, help="DFT energy of pure CH4 (eV)")
    parser.add_argument("--dummy", action="store_true", help="use data/methane/dummy_methane.extxyz")
    parser.add_argument("--hashes", type=Path, default=HASHES_NPY, help="(N, n) uint64 hash file (default: write one)")
    parser.add_argument("--tolerance", type=float, default=HASH_TOLERANCE)
    parser.add_argument("--min-shared", type=int, default=MIN_SHARED)
    parser.add_argument("--max-bucket", type=int, default=MAX_BUCKET)
    parser.add_argument("--end-frame", type=int, default=END_DATASET_FRAME, help="end point (dataset frame index)")
    parser.add_argument("--hashes-only", action="store_true", help="only write the hash file")
    parser.add_argument("--subset", type=int, default=SUBSET_SIZE, help="random subset size for a trial run")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    main(args.pure_energy, output_dir=args.output_dir, dummy=args.dummy, hashes_npy=args.hashes,
         hash_tolerance=args.tolerance, min_shared=args.min_shared, max_bucket=args.max_bucket,
         end_frame=args.end_frame, hashes_only=args.hashes_only, subset_size=args.subset)
