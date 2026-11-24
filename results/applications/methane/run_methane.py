"""Methane application: find holes in a dataset of 7.7M CH4 structures, with ADV + MultiHashing (N=200).

1. ADV descriptors (128 dims) for every structure, in file order -> ``output/ADV/methane_ADV_128_vector_array.npy``
   (``dummy_methane_...`` for ``--dummy``; cached; streamed, ~7.9 GB for the full set).
2. Tolerance sweep over a random ``SUBSET_SIZE`` subset, from ``MIN_RELATIVE`` to 1 times the tolerance at which
   fewer than ``UNIQUE_FRACTION`` (5%) of it is unique -> ``tolerance_probe_results_MultiHashing_perturbations_<N>``
   ``.csv/.png`` (relative tolerance on the x-axis, absolute on top).
3./4. ``N_TRIALS`` random trial CH4 structures: C at the origin, 4 H uniform within ``MAX_RADIUS`` Å, no two atoms
   closer than ``MIN_DISTANCE`` Å.
5. Each trial's uniqueness score against the *full* dataset (1 - fraction of its N hashes that clash), with the hash
   tables in an on-disk index ``hash_index_N<N>_tol<tol>/`` (reused by later runs at the same tolerance).
6. Trials sorted by uniqueness (most unique first) -> ``trial_uniqueness_N<N>_tol<tol>.csv`` and
   ``trial_structures_N<N>_tol<tol>.extxyz``, plus ``trial_overview_N<N>_tol<tol>.png``: score distribution, the most
   unique trial, and a 2D PCA of the dataset (``PCA_SUBSET_SIZE``, default all of it) with the ``TOP_N`` most
   unique trials highlighted and pure methane (the dataset's lowest-energy frame, cached in
   ``<dataset>_lowest_energy.extxyz``) marked.

The scoring tolerance is ``SCORING_TOLERANCE`` / ``--scoring-tolerance``. If neither is set, the run stops after the
sweep plot and asks for one (or, without a terminal, logs how to rerun and stops).
The method is in ``soft_hashing_benchmarking.applications.methane``.

Inputs: data/methane/methane.extxyz (4.7 GB) or data/methane/dummy_methane.extxyz (``--dummy``).
"""

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

from ase.io import write

from soft_hashing_benchmarking.applications.methane import (
    LOGGER_NAME,
    ask_tolerance,
    build_reference_dda,
    compute_descriptor_npy,
    descriptor_vectors,
    generate_trial_structures,
    lowest_energy_frame,
    methane_descriptor,
    rank_trials,
    score_trials,
    subset_sweep,
)
from soft_hashing_benchmarking.common.logging_utils import setup_logger
from soft_hashing_benchmarking.common.paths import DATA_DIR
from soft_hashing_benchmarking.plotting.methane import plot_relative_sweep, plot_trial_overview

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
N_TRIALS = 1_000_000
TRIAL_SEED = 803
MAX_RADIUS = 3.0  # Å, H atoms within this distance of C
MIN_DISTANCE = 0.5  # Å, minimum distance between any two atoms
SEED = 803  # subset choice and MultiHashing perturbations
TOP_N = 100  # most unique trials highlighted in the PCA panel
PCA_SUBSET_SIZE = -1  # structures in the PCA; -1 = whole dataset (streamed, never loaded whole)
HISTOGRAM_BINS = 50  # bins across 0..highest score in the uniqueness-score histogram
PCA_GRIDSIZE = 60  # hexagons across the PCA density map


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
    pca_subset_size: int = PCA_SUBSET_SIZE,
    histogram_bins: int = HISTOGRAM_BINS,
    pca_gridsize: int = PCA_GRIDSIZE,
    interactive: bool | None = None,
    input_fn: Callable[[str], str] = input,
) -> dict[str, Path]:
    """Run steps 1-6; returns the paths written (keys ``vectors``, ``reference``, ``sweep``, and if scored ``trials_csv``,
    ``trials_extxyz``). ``interactive=None`` asks for a missing tolerance only when stdin is a terminal."""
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
    written["reference"] = descriptor_dir / f"{extxyz.stem}_lowest_energy.extxyz"
    reference = lowest_energy_frame(extxyz, written["reference"])
    logger.info("Pure methane: frame %d, E = %.6f eV, C-H %s Å", reference.info["frame_index"],
                reference.info["dataset_energy"],
                ", ".join(f"{d:.3f}" for d in sorted(reference.get_distances(0, range(1, len(reference))))))

    # 2. tolerance sweep on a subset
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

    if scoring_tolerance is None:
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
    logger.info("Scoring tolerance: %g", scoring_tolerance)

    # 3./4. trial structures
    trials = generate_trial_structures(n_trials, trial_seed, max_radius, min_distance)
    trial_vectors = descriptor_vectors(gd, trials, desc="trial ADV descriptors")
    logger.info("Generated %d trial structures (seed %d, radius %g Å, min distance %g Å)",
                n_trials, trial_seed, max_radius, min_distance)

    # 5. uniqueness against the full dataset
    label = f"N{perturbations}_tol{scoring_tolerance:g}"
    dda = build_reference_dda(npy_path, scoring_tolerance, perturbations, descriptor_dir / f"hash_index_{label}", SEED)
    logger.info("Reference: %s over %d structures", dda, dda.vector_count)
    scores = score_trials(dda, trial_vectors)

    # 6. sort by uniqueness
    table, sorted_trials = rank_trials(trials, scores)
    written["trials_csv"] = descriptor_dir / f"trial_uniqueness_{label}.csv"
    written["trials_extxyz"] = descriptor_dir / f"trial_structures_{label}.extxyz"
    table.to_csv(written["trials_csv"], index=False)
    write(written["trials_extxyz"], sorted_trials, format="extxyz")
    logger.info("Uniqueness scores: max %.3f, median %.3f, min %.3f; %d trials fully unique",
                scores.max(), float(table["Uniqueness Score"].median()), scores.min(), int((scores == 1).sum()))
    logger.info("Wrote %s and %s", written["trials_csv"], written["trials_extxyz"])
    written["trials_png"] = plot_trial_overview(written["trials_extxyz"], npy_path, pca_subset_size=pca_subset_size,
                                                top_n=TOP_N, seed=SEED, histogram_bins=histogram_bins,
                                                pca_gridsize=pca_gridsize, reference=reference)
    logger.info("Wrote %s", written["trials_png"])
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dummy", action="store_true", help="use data/methane/dummy_methane.extxyz")
    parser.add_argument("--scoring-tolerance", type=float, default=SCORING_TOLERANCE)
    parser.add_argument("--n-trials", type=int, default=N_TRIALS)
    parser.add_argument("--subset-size", type=int, default=SUBSET_SIZE, help="-1 = whole dataset")
    parser.add_argument("--histogram-bins", type=int, default=HISTOGRAM_BINS)
    parser.add_argument("--pca-gridsize", type=int, default=PCA_GRIDSIZE)
    args = parser.parse_args()
    main(dummy=args.dummy, scoring_tolerance=args.scoring_tolerance, n_trials=args.n_trials,
         subset_size=args.subset_size, histogram_bins=args.histogram_bins, pca_gridsize=args.pca_gridsize)
