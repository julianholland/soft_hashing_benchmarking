"""Methane application: find holes in a dataset of 7.7M CH4 structures, with ADV + MultiHashing (N=200).

1. ADV descriptors (128 dims) for every structure, in file order -> ``output/ADV/methane_ADV_128_vector_array.npy``
   (``dummy_methane_...`` for ``--dummy``; cached; streamed, ~7.9 GB for the full set).
2. Only if no scoring tolerance is given: tolerance sweep over a random ``SUBSET_SIZE`` subset, from ``MIN_RELATIVE`` to 1 times the tolerance at which
   fewer than ``UNIQUE_FRACTION`` (5%) of it is unique -> ``tolerance_probe_results_MultiHashing_perturbations_<N>``
   ``.csv/.png`` (relative tolerance on the x-axis, absolute on top).
3.-5. ``N_TRIALS`` random trial CH4 structures (C at the origin, 4 H uniform within ``MAX_RADIUS`` Å, no two atoms
   closer than ``MIN_DISTANCE`` Å; the dataset was made the same way with 3 Å), their ADV descriptors and each
   trial's uniqueness score against the *full* dataset (1 - fraction of its N hashes that clash; hash tables in an
   on-disk index ``hash_index_N<N>_tol<tol>/``, reused by later runs at the same tolerance). Done in chunks of
   ``CHUNK_SIZE`` on ``WORKERS`` processes, each chunk saved to ``trial_chunks_<label>_s<seed>_c<chunk size>/`` as it
   finishes: rerunning the same command resumes an interrupted run. Trials are kept as arrays (14M fit in RAM).
6. Trials sorted by uniqueness (most unique first), ``<label>`` = ``N<N>_tol<tol>_r<radius>_n<trials>``:
   ``trial_uniqueness_<label>.csv`` (every trial), ``trial_positions_<label>.npy`` / ``trial_vectors_<label>.npy``
   (every trial, ranked order), ``trial_structures_<label>.extxyz`` (the ``TOP_N`` most unique only, most unique
   first), plus the plots, which share one 2D PCA of the dataset (``PCA_SUBSET_SIZE``, default all of it):
   ``trial_overview_<label>.png`` (score distribution, the most unique trial, the ``TOP_N`` on the PCA) and
   ``trial_regions_<label>.png`` (PCA hexagons visited by both / only the trials / only the dataset). Pure methane (ideal
   tetrahedral CH4, C-H ``PURE_CH_DISTANCE`` Å; not in the dataset, which has no near-tetrahedral structure) is marked
   on both; it is kept in its own files, ``pure_methane.extxyz`` and its ADV vector ``pure_methane_ADV_<dims>.npy``.

The scoring tolerance is ``SCORING_TOLERANCE`` / ``--scoring-tolerance``; with one set, the sweep (step 2) is skipped.
If neither is set, the run sweeps, then asks for one after the sweep plot (or, without a terminal, logs how to rerun
and stops).
The method is in ``soft_hashing_benchmarking.applications.methane``.

Inputs: data/methane/methane.extxyz (4.7 GB) or data/methane/dummy_methane.extxyz (``--dummy``).
"""

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
from ase.io import write

from soft_hashing_benchmarking.applications.methane import (
    LOGGER_NAME,
    ask_tolerance,
    build_reference_dda,
    compute_descriptor_npy,
    load_trial_chunks,
    write_pure_methane,
    methane_descriptor,
    rank_table,
    ranked_atoms,
    run_trials,
    subset_sweep,
)
from soft_hashing_benchmarking.common.logging_utils import setup_logger
from soft_hashing_benchmarking.common.paths import DATA_DIR
from soft_hashing_benchmarking.plotting.methane import (
    dataset_pca,
    plot_relative_sweep,
    plot_trial_overview,
    plot_trial_regions,
)

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
METHANE_DIR = DATA_DIR / "methane"

GD_DIMENSIONS = 64
PERTURBATIONS = 200  # MultiHashing N
SUBSET_SIZE = 100_000  # structures in the tolerance sweep
SWEEP_STEPS = 30
UNIQUE_FRACTION = 0.05  # the sweep ends where fewer than this fraction of the subset is unique
MIN_RELATIVE = 0.0  # and starts at this fraction of that tolerance
SWEEP_START_TOL = 0.000001  # where the search for that tolerance starts
SCORING_TOLERANCE: float | None = 0.19  # set after looking at the sweep plot; None = ask
N_TRIALS = 20_000_000  # 14M fits in RAM (~9 GB of arrays at the end)
TRIAL_SEED = 803
MAX_RADIUS = 3.0  # Å, H atoms within this distance of C (the dataset uses 3 Å)
CHUNK_SIZE = 50_000  # trials per saved chunk (the unit of resume and of parallel work)
WORKERS = 8  # processes for generating, describing and scoring trials
MIN_DISTANCE = 0.5  # Å, minimum distance between any two atoms
PURE_CH_DISTANCE = 1.09  # Å, C-H bond of the pure (tetrahedral) methane marked on the PCA plots
SEED = 803  # subset choice and MultiHashing perturbations
TOP_N = 100  # most unique trials highlighted in the PCA panel and saved to the extxyz
PCA_SUBSET_SIZE = -1  # structures in the PCA; -1 = whole dataset (streamed, never loaded whole)
HISTOGRAM_BINS = 100  # bins across 0..highest score in the uniqueness-score histogram
PCA_GRIDSIZE = 60  # hexagons across PC1 in the PCA plots (overview and regions)


def main(
    output_dir: Path = OUTPUT_DIR,
    dummy: bool = False,
    gd_dimensions: int = GD_DIMENSIONS,
    perturbations: int = PERTURBATIONS,
    subset_size: int = SUBSET_SIZE,
    sweep_steps: int = SWEEP_STEPS,
    unique_fraction: float = UNIQUE_FRACTION,
    min_relative: float = MIN_RELATIVE,
    sweep_start_tol: float = SWEEP_START_TOL,
    scoring_tolerance: float | None = SCORING_TOLERANCE,
    n_trials: int = N_TRIALS,
    trial_seed: int = TRIAL_SEED,
    max_radius: float = MAX_RADIUS,
    min_distance: float = MIN_DISTANCE,
    chunk_size: int = CHUNK_SIZE,
    workers: int = WORKERS,
    top_n: int = TOP_N,
    pca_subset_size: int = PCA_SUBSET_SIZE,
    histogram_bins: int = HISTOGRAM_BINS,
    pca_gridsize: int = PCA_GRIDSIZE,
    interactive: bool | None = None,
    input_fn: Callable[[str], str] = input,
) -> dict[str, Path]:
    """Run steps 1-6; returns the paths written (keys ``vectors``, ``pure_methane``, ``pure_methane_vector``, ``sweep`` if swept, and if scored ``chunks``,
    ``trials_csv``, ``trial_positions``, ``trial_vectors``, ``trials_extxyz``, ``trials_png``, ``regions_png``). ``interactive=None`` asks for a missing tolerance only when stdin is a terminal."""
    gd = methane_descriptor(gd_dimensions)
    descriptor_dir = Path(output_dir, str(gd))
    descriptor_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(descriptor_dir / "run.log", LOGGER_NAME)
    written = {}

    # 1. descriptors for the whole dataset
    extxyz = METHANE_DIR / ("dummy_methane.extxyz" if dummy else "methane.extxyz")
    npy_path = descriptor_dir / f"{extxyz.stem}_{gd}_{gd_dimensions}_vector_array.npy"
    if npy_path.exists():
        logger.info("Using cached descriptors %s", npy_path)
    else:
        logger.info("Computing %s descriptors for %s", gd, extxyz)
        compute_descriptor_npy(extxyz, gd, npy_path)
        logger.info("Wrote %s", npy_path)
    written["vectors"] = npy_path
    written["pure_methane"] = descriptor_dir / "pure_methane.extxyz"
    written["pure_methane_vector"] = write_pure_methane(written["pure_methane"], gd_dimensions, PURE_CH_DISTANCE)
    logger.info("Pure methane (tetrahedral, C-H %g Å): %s and its ADV vector %s", PURE_CH_DISTANCE,
                written["pure_methane"], written["pure_methane_vector"])

    # 2. tolerance sweep on a subset, only to choose a scoring tolerance when none is given
    if scoring_tolerance is None:
        logger.info("Sweeping MultiHashing N=%d over %s structures up to under %.0f%% unique, %d steps",
                    perturbations, subset_size, 100 * unique_fraction, sweep_steps)
        sweep, max_tolerance = subset_sweep(npy_path, subset_size, perturbations, sweep_steps, unique_fraction,
                                            min_relative, sweep_start_tol, SEED)
        logger.info("Under %.0f%% unique from tolerance %g", 100 * unique_fraction, max_tolerance)
        sweep_csv = descriptor_dir / f"tolerance_probe_results_MultiHashing_perturbations_{perturbations}.csv"
        sweep.to_csv(sweep_csv, index=False)
        plot_relative_sweep(sweep_csv)
        written["sweep"] = sweep_csv
        logger.info("Wrote %s and %s", sweep_csv, sweep_csv.with_suffix(".png"))

        if interactive is None:
            interactive = sys.stdin.isatty()
        message = (f"No scoring tolerance set. Look at the sweep plot {sweep_csv.with_suffix('.png')}"
                   f" (data: {sweep_csv})")
        if not interactive:
            logger.warning("%s, then rerun with --scoring-tolerance <tol> or set SCORING_TOLERANCE. "
                           "Stopping after the sweep.", message)
            return written
        table = sweep[["Relative Tolerance", "Tolerance", "Unique Structures"]].to_string(index=False)
        print(f"\n{message}:\n{table}\n(enter an absolute tolerance, the 'Tolerance' column)")
        scoring_tolerance = ask_tolerance(input_fn)
    else:
        logger.info("Scoring tolerance given, skipping the tolerance sweep")
    logger.info("Scoring tolerance: %g", scoring_tolerance)

    # 3.-5. trial structures, their descriptors and uniqueness against the full dataset (chunked, parallel, resumable)
    index_label = f"N{perturbations}_tol{scoring_tolerance:g}"
    label = f"{index_label}_r{max_radius:g}_n{n_trials}"
    dda = build_reference_dda(npy_path, scoring_tolerance, perturbations, descriptor_dir / f"hash_index_{index_label}",
                              SEED)
    logger.info("Reference: %s over %d structures", dda, dda.vector_count)
    logger.info("Scoring %d trial structures (seed %d, radius %g Å, min distance %g Å) in chunks of %d on %d workers",
                n_trials, trial_seed, max_radius, min_distance, chunk_size, workers)
    written["chunks"] = run_trials(dda, descriptor_dir / f"trial_chunks_{label}_s{trial_seed}_c{chunk_size}", n_trials,
                                   chunk_size, trial_seed, max_radius, min_distance, gd_dimensions, workers)
    trials = load_trial_chunks(written["chunks"], n_trials, chunk_size)
    scores = trials["scores"]

    # 6. sort by uniqueness
    table = rank_table(scores)
    order = table["Trial"].to_numpy()
    written["trials_csv"] = descriptor_dir / f"trial_uniqueness_{label}.csv"
    written["trial_positions"] = descriptor_dir / f"trial_positions_{label}.npy"
    written["trial_vectors"] = descriptor_dir / f"trial_vectors_{label}.npy"
    written["trials_extxyz"] = descriptor_dir / f"trial_structures_{label}.extxyz"
    table.to_csv(written["trials_csv"], index=False)
    np.save(written["trial_positions"], trials["positions"][order])  # ranked, as in the CSV
    np.save(written["trial_vectors"], trials["vectors"][order])
    write(written["trials_extxyz"], ranked_atoms(trials["positions"], table, top_n), format="extxyz")  # most unique first
    del trials
    logger.info("Uniqueness scores: max %.3f, median %.3f, min %.3f; %d trials fully unique",
                scores.max(), float(np.median(scores)), scores.min(), int((scores == 1).sum()))
    for key in ("trials_csv", "trial_positions", "trial_vectors", "trials_extxyz"):
        logger.info("Wrote %s", written[key])

    pca = dataset_pca(npy_path, pca_subset_size, SEED)
    written["trials_png"] = plot_trial_overview(written["trials_extxyz"], npy_path, top_n=top_n,
                                                histogram_bins=histogram_bins, pca_gridsize=pca_gridsize,
                                                pure_methane_npy=written["pure_methane_vector"], pca=pca)
    written["regions_png"] = plot_trial_regions(written["trials_extxyz"], npy_path, written["trial_vectors"],
                                                pca=pca, pca_gridsize=pca_gridsize, pure_methane_npy=written["pure_methane_vector"])
    logger.info("Wrote %s and %s", written["trials_png"], written["regions_png"])
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dummy", action="store_true", help="use data/methane/dummy_methane.extxyz")
    parser.add_argument("--scoring-tolerance", type=float, default=SCORING_TOLERANCE)
    parser.add_argument("--n-trials", type=int, default=N_TRIALS)
    parser.add_argument("--subset-size", type=int, default=SUBSET_SIZE, help="-1 = whole dataset")
    parser.add_argument("--histogram-bins", type=int, default=HISTOGRAM_BINS)
    parser.add_argument("--pca-gridsize", type=int, default=PCA_GRIDSIZE)
    parser.add_argument("--max-radius", type=float, default=MAX_RADIUS)
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    parser.add_argument("--workers", type=int, default=WORKERS)
    args = parser.parse_args()
    main(dummy=args.dummy, scoring_tolerance=args.scoring_tolerance, n_trials=args.n_trials,
         subset_size=args.subset_size, histogram_bins=args.histogram_bins, pca_gridsize=args.pca_gridsize,
         max_radius=args.max_radius, chunk_size=args.chunk_size, workers=args.workers)
