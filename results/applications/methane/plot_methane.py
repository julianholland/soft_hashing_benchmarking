"""Re-plot the methane outputs (run_methane.py already plots after each run):

- every tolerance sweep (runs without a scoring tolerance): unique structures against relative tolerance, absolute tolerance on top
  (``plotting.methane.plot_relative_sweep``);
- every set of scored trials (``trial_structures_*.extxyz``), against the descriptor array of the full set
  (``--dummy``: the dummy set), with one dataset PCA per descriptor array:
  - score distribution, most unique trial, PCA with the most unique trials highlighted and pure methane (ideal
    tetrahedral CH4, ``pure_methane.extxyz`` / ``pure_methane_ADV_<dims>.npy``) marked (``plotting.methane.plot_trial_overview``);
  - PCA bins visited by both the dataset and the trials / only the trials / only the dataset
    (``plotting.methane.plot_trial_regions``).
"""

import argparse
from pathlib import Path

from run_methane import GD_DIMENSIONS, HISTOGRAM_BINS, OUTPUT_DIR, PURE_CH_DISTANCE, PCA_GRIDSIZE, PCA_SUBSET_SIZE, SEED, TOP_N

from soft_hashing_benchmarking.applications.methane import write_pure_methane
from soft_hashing_benchmarking.plotting.methane import (
    dataset_pca,
    plot_relative_sweep,
    plot_trial_overview,
    plot_trial_regions,
    trial_path as sibling_path,
)


def main(output_dir: Path = OUTPUT_DIR, dummy: bool = False, gd_dimensions: int = GD_DIMENSIONS,
         pca_subset_size: int = PCA_SUBSET_SIZE, top_n: int = TOP_N, histogram_bins: int = HISTOGRAM_BINS,
         pca_gridsize: int = PCA_GRIDSIZE) -> list[Path]:
    """Returns the sweep CSVs and trial extxyz files that were plotted."""
    output_dir = Path(output_dir)
    csv_paths = sorted(output_dir.glob("*/tolerance_probe_results_*.csv"))
    for csv_path in csv_paths:
        plot_relative_sweep(csv_path)

    trial_paths = sorted(output_dir.glob("*/trial_structures_*.extxyz"))
    pcas = {}
    for trial_path in trial_paths:
        stem = "dummy_methane" if dummy else "methane"
        npy_path = trial_path.parent / f"{stem}_{trial_path.parent.name}_{gd_dimensions}_vector_array.npy"
        pure_methane_npy = trial_path.parent / f"pure_methane_ADV_{gd_dimensions}.npy"  # written by the run
        if not pure_methane_npy.exists():  # runs from before pure methane had its own files
            pure_methane_npy = write_pure_methane(trial_path.parent / "pure_methane.extxyz", gd_dimensions,
                                                  PURE_CH_DISTANCE)
        if npy_path not in pcas:
            pcas[npy_path] = dataset_pca(npy_path, pca_subset_size, SEED)
        pca = pcas[npy_path]
        plot_trial_overview(trial_path, npy_path, top_n=top_n, histogram_bins=histogram_bins,
                            pca_gridsize=pca_gridsize, pure_methane_npy=pure_methane_npy, pca=pca)
        # trial descriptors: saved by the run (recomputed and saved for runs from before it saved them)
        plot_trial_regions(trial_path, npy_path, sibling_path(trial_path, "trial_vectors", ".npy"), pca=pca,
                           pca_gridsize=pca_gridsize, pure_methane_npy=pure_methane_npy)
    if not csv_paths and not trial_paths:
        raise FileNotFoundError(f"No tolerance sweeps or scored trials in {output_dir}; run run_methane.py first.")
    return csv_paths + trial_paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dummy", action="store_true", help="trials were scored against the dummy set")
    parser.add_argument("--histogram-bins", type=int, default=HISTOGRAM_BINS)
    parser.add_argument("--pca-gridsize", type=int, default=PCA_GRIDSIZE)
    args = parser.parse_args()
    main(dummy=args.dummy, histogram_bins=args.histogram_bins, pca_gridsize=args.pca_gridsize)
