"""Boltzmann exploration of the methane hash graph made by ``run_methane_graph.py`` (same output folder and settings).

1. The graph's ``MIN_DEGREE``-core (structures with fewer neighbours removed, repeatedly), the part holding the end
   point ``END_DATASET_FRAME``. The target is the core's lowest-energy structure.
2. Moves from i to a neighbour j with probability ∝ exp(-[max(0, E_j - E_i) + ALPHA (1 - shared / N)] / KT): uphill
   costs the energy rise, every hop costs ``ALPHA`` times the dissimilarity (fewer shared hashes, harder jump).
3. From the end point to the target: the exact expected visits per structure and traffic per edge (``VISIT_TOL`` /
   ``VISIT_MAX_ITER``), the most probable path, and ``N_WALKERS`` sampled walkers (at most ``MAX_STEPS`` moves each)
   for the spread of energy profiles; plus the Dijkstra lowest-barrier path.

Outputs in the graph's output folder (``<wlabel>`` = ``<graph label>_k<MIN_DEGREE>_kT<KT>_a<ALPHA>``):
``walk_paths_<wlabel>.csv`` (Path, Step, Node, Frame Index, Energy, Shared With Previous, Move Probability; paths
``dijkstra_lowest_barrier`` / ``boltzmann_most_probable``), ``walks_<wlabel>.csv`` (one row per sampled walker),
``walk_visits_<wlabel>.npy`` (expected visits per core structure), ``walk_core_<wlabel>.npy`` (the core's frame
indices), ``walk_flux_<wlabel>.npz``, ``walk_profiles_<wlabel>.npy``, ``path_<path>_<wlabel>.extxyz`` (aligned) and
``boltzmann_walk_<wlabel>.png``. The method is in ``soft_hashing_benchmarking.applications.methane_walk``.
"""

import argparse
from pathlib import Path

import pandas as pd

from run_methane_graph import (
    END_DATASET_FRAME,
    GD_DIMENSIONS,
    HASH_TOLERANCE,
    MAX_BUCKET,
    METHANE_DIR,
    MIN_SHARED,
    OUTPUT_DIR,
    PERTURBATIONS,
    SEED,
    SUBSET_SIZE,
    descriptor_npy_for,
    subset_files,
    subset_row,
)

from soft_hashing_benchmarking.applications.methane_graph import graph_files, graph_label
from soft_hashing_benchmarking.applications.methane_walk import LOGGER_NAME, run_walk
from soft_hashing_benchmarking.common.logging_utils import setup_logger
from soft_hashing_benchmarking.plotting.methane_walk import plot_boltzmann_walk


MIN_DEGREE = 5  # k-core: every structure kept has at least this many neighbours among those kept
KT = 0.025  # eV, the walkers' temperature
ALPHA = 0.1  # eV per unit dissimilarity (1 - shared / N): a hop sharing 10 of 200 hashes costs 0.095 eV
N_WALKERS = 200  # sampled walkers, only for the spread of energy profiles
MAX_STEPS = 1_000_000  # moves per sampled walker before it gives up
VISIT_TOL = 1e-8  # the expected visits stop once less than this fraction of the walkers is still walking
VISIT_MAX_ITER = 20_000  # or after this many moves (then: expected visits within that many moves)
MAX_FLUX_EDGES = 20_000  # strongest edges of expected traffic kept for the figure
PCA_GRIDSIZE = 60  # hexagons across PC1, as in the methane study's PCA plots


def main(
    output_dir: Path = OUTPUT_DIR,
    dummy: bool = False,
    subset_size: int = SUBSET_SIZE,
    end_frame: int | None = END_DATASET_FRAME,
    min_degree: int = MIN_DEGREE,
    kT: float = KT,
    alpha: float = ALPHA,
    n_walkers: int = N_WALKERS,
    max_steps: int = MAX_STEPS,
    visit_tol: float = VISIT_TOL,
    visit_max_iter: int = VISIT_MAX_ITER,
    max_flux_edges: int = MAX_FLUX_EDGES,
    pca_gridsize: int = PCA_GRIDSIZE,
    hash_tolerance: float = HASH_TOLERANCE,
    perturbations: int = PERTURBATIONS,
    min_shared: int = MIN_SHARED,
    max_bucket: int = MAX_BUCKET,
    seed: int = SEED,
) -> dict[str, Path]:
    """``end_frame`` None: the end point of the graph run's paths (its ``paths_*.csv``)."""
    output_dir = Path(output_dir)
    logger = setup_logger(output_dir / "walk.log", LOGGER_NAME)
    extxyz = METHANE_DIR / ("dummy_methane.extxyz" if dummy else "methane.extxyz")
    descriptor_npy = descriptor_npy_for(extxyz, GD_DIMENSIONS, output_dir)
    if subset_size > 0:
        extxyz, descriptor_npy = subset_files(extxyz, descriptor_npy, subset_size, seed, output_dir, logger)
        if end_frame is not None:
            end_frame = subset_row(end_frame, extxyz)
    label = graph_label(perturbations, hash_tolerance, min_shared, max_bucket)
    graph = graph_files(output_dir, label)
    if not graph["edges"].exists():
        raise FileNotFoundError(f"{graph['edges']} is missing: run run_methane_graph.py with the same settings first.")
    if end_frame is None:
        paths = pd.read_csv(graph["paths"])
        end_frame = int(paths.sort_values("Step")["Frame Index"].iloc[-1])
    logger.info("Boltzmann walk on %s from frame %d: %d-core, kT %g eV, alpha %g eV", graph["edges"].name, end_frame,
                min_degree, kT, alpha)
    wlabel, files = run_walk(
        extxyz, graph["edges"], output_dir, label, end_frame, min_degree=min_degree, kT=kT, alpha=alpha,
        n_perturbations=perturbations, n_walkers=n_walkers, max_steps=max_steps, seed=seed, visit_tol=visit_tol,
        visit_max_iter=visit_max_iter, max_flux_edges=max_flux_edges,
        frames_cache=output_dir / f"{extxyz.stem}_frames.npz",
    )
    plot_boltzmann_walk(output_dir, wlabel, descriptor_npy, pca_gridsize)
    logger.info("Wrote %s", ", ".join(p.name for p in files.values() if p.exists()))
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--dummy", action="store_true", help="use data/methane/dummy_methane.extxyz")
    parser.add_argument("--subset", type=int, default=SUBSET_SIZE, help="the subset size the graph run used")
    parser.add_argument("--end-frame", type=int, default=END_DATASET_FRAME, help="end point (dataset frame index)")
    parser.add_argument("--min-degree", type=int, default=MIN_DEGREE)
    parser.add_argument("--kT", type=float, default=KT)
    parser.add_argument("--alpha", type=float, default=ALPHA)
    parser.add_argument("--walkers", type=int, default=N_WALKERS)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    args = parser.parse_args()
    main(args.output_dir, dummy=args.dummy, subset_size=args.subset, end_frame=args.end_frame,
         min_degree=args.min_degree, kT=args.kT, alpha=args.alpha, n_walkers=args.walkers, max_steps=args.max_steps)
