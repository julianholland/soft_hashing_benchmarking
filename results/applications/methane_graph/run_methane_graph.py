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
   ``END_FRAME``. Two paths (edge cost log((N + 1) / shared)): most connected, and lowest barrier (the lowest possible
   highest energy, then the most connected path below it). Frames rotated / H relabelled to match the previous one.

Outputs in ``output/`` (``<label>`` = ``N<N>_tol<tol>_min<min shared>_cap<max bucket>``): ``paths_<label>.csv``
(Path, Step, Node, Frame Index (-1 = pure CH4), Energy, Shared With Previous, Bridge), ``path_<rule>_<label>.extxyz``
(aligned frames), ``paths_pca_<label>.png`` (both paths on the dataset's PCA hexagons, ``PCA_GRIDSIZE`` across PC1),
``path_energy_<label>.png``, ``path_<rule>_<label>.gif``, and the caches ``<dataset>_frames.npz`` (frame offsets
and energies) and ``pca_backdrop_*.npz``. The method is in ``soft_hashing_benchmarking.applications.methane_graph``.

Inputs: data/methane/methane.extxyz (or dummy_methane.extxyz with ``--dummy``) and the methane study's descriptors.
"""

import argparse
from pathlib import Path

from soft_hashing_benchmarking.applications.methane import compute_descriptor_npy, methane_descriptor
from soft_hashing_benchmarking.applications.methane_graph import (
    LOGGER_NAME,
    hash_file_name,
    run_graph,
    write_hash_npy,
)
from soft_hashing_benchmarking.common.logging_utils import setup_logger
from soft_hashing_benchmarking.common.paths import DATA_DIR, RESULTS_DIR
from soft_hashing_benchmarking.plotting.methane_graph import plot_graph_outputs

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
METHANE_DIR = DATA_DIR / "methane"
METHANE_OUTPUT_DIR = RESULTS_DIR / "applications" / "methane" / "output" / "ADV"  # cached descriptors are reused

PURE_CH4_ENERGY: float | None = None  # eV, DFT energy of ideal tetrahedral CH4 on the dataset's level of theory
HASHES_NPY: Path | None = None  # None = output/hashes_N<N>_tol<tol>_s<seed>.npy, written if missing
HASH_TOLERANCE = 0.013  # ~20 neighbours at 7.7M (0.026 gave 20 at 20K; scaled by n^(-1/9))
PERTURBATIONS = 200  # MultiHashing N: hashes per structure
SEED = 803  # MultiHashing perturbations and the random end point
GD_DIMENSIONS = 64
MIN_SHARED = 10  # shared hashes for an edge
MAX_BUCKET = 1000  # buckets with more structures are skipped (uninformative, m^2/2 pairs)
MAX_SHARD_PAIRS = 250_000_000  # pair keys per shard (~2 GB; counting needs ~3x that in RAM)
MAX_PAIR_DISK_GB = 200.0  # stop before counting if the pair keys would need more disk than this
BRIDGE_K = 5  # neighbours of pure CH4 if it shares fewer than MIN_SHARED hashes with every structure
FAR_QUANTILE = 0.75  # the end point is at or beyond this quantile of hop distance from pure CH4
END_FRAME: int | None = None  # or a fixed end point (frame index)
PCA_GRIDSIZE = 60  # hexagons across PC1, as in the methane plots
PCA_SUBSET_SIZE = -1  # -1 = PCA of the whole dataset
GIF_FPS = 4


def descriptor_npy_for(extxyz: Path, dimensions: int, output_dir: Path) -> Path:
    """The methane study's cached descriptor ``.npy`` for ``extxyz``, else one in ``output_dir`` (computed if
    missing)."""
    name = f"{extxyz.stem}_ADV_{dimensions}_vector_array.npy"
    for candidate in (METHANE_OUTPUT_DIR / name, Path(output_dir) / name):
        if candidate.exists():
            return candidate
    return compute_descriptor_npy(extxyz, methane_descriptor(dimensions), Path(output_dir) / name)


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
    end_frame: int | None = END_FRAME,
    pca_gridsize: int = PCA_GRIDSIZE,
    pca_subset_size: int = PCA_SUBSET_SIZE,
    gif_fps: float = GIF_FPS,
    hashes_only: bool = False,
) -> dict[str, Path]:
    if pure_energy is None and not hashes_only:
        raise ValueError("Set PURE_CH4_ENERGY (or pass --pure-energy): the DFT energy of ideal tetrahedral CH4 at the "
                         "dataset's level of theory, in eV. It is not in the dataset.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(output_dir / "run.log", LOGGER_NAME)
    extxyz = METHANE_DIR / ("dummy_methane.extxyz" if dummy else "methane.extxyz")
    descriptor_npy = descriptor_npy_for(extxyz, gd_dimensions, output_dir)

    hashes_npy = Path(hashes_npy) if hashes_npy else output_dir / hash_file_name(perturbations, hash_tolerance, seed)
    if not hashes_npy.exists():
        logger.info("Hashing %s (N=%d, tol %g, seed %d) -> %s", descriptor_npy, perturbations, hash_tolerance, seed,
                    hashes_npy)
        write_hash_npy(descriptor_npy, hashes_npy, hash_tolerance, perturbations, seed)
    if hashes_only:
        return {"hashes": hashes_npy}

    logger.info("Hash graph of %s (hashes %s) + pure CH4 (E = %g eV)", extxyz, hashes_npy, pure_energy)
    label, files = run_graph(
        extxyz, descriptor_npy, hashes_npy, output_dir, pure_energy, hash_tolerance, perturbations=perturbations,
        seed=seed, min_shared=min_shared, max_bucket=max_bucket, max_shard_pairs=max_shard_pairs,
        max_pair_disk_gb=max_pair_disk_gb, bridge_k=bridge_k, far_quantile=far_quantile, end_frame=end_frame,
        frames_cache=output_dir / f"{extxyz.stem}_frames.npz",
    )
    files.update(plot_graph_outputs(output_dir, label, descriptor_npy, pca_gridsize, pca_subset_size, seed, gif_fps))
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
    parser.add_argument("--end-frame", type=int, default=END_FRAME)
    parser.add_argument("--hashes-only", action="store_true", help="only write the hash file")
    args = parser.parse_args()
    main(args.pure_energy, dummy=args.dummy, hashes_npy=args.hashes, hash_tolerance=args.tolerance,
         min_shared=args.min_shared, max_bucket=args.max_bucket, end_frame=args.end_frame,
         hashes_only=args.hashes_only)
