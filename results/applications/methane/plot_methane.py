"""Re-plot the methane outputs (run_methane.py already plots after each run):

- every tolerance sweep: unique structures against relative tolerance, absolute tolerance on top
  (``plotting.methane.plot_relative_sweep``);
- every set of scored trials: score distribution, most unique trial, PCA with the most unique trials highlighted and pure methane
  (lowest-energy frame) marked (``plotting.methane.plot_trial_overview``), against the descriptor array of the full set (``--dummy``: the dummy set).
"""

import argparse
from pathlib import Path

from run_methane import GD_DIMENSIONS, HISTOGRAM_BINS, METHANE_DIR, OUTPUT_DIR, PCA_GRIDSIZE, PCA_SUBSET_SIZE, SEED, TOP_N

from soft_hashing_benchmarking.applications.methane import lowest_energy_frame
from soft_hashing_benchmarking.plotting.methane import plot_relative_sweep, plot_trial_overview


def main(output_dir: Path = OUTPUT_DIR, dummy: bool = False, gd_dimensions: int = GD_DIMENSIONS,
         pca_subset_size: int = PCA_SUBSET_SIZE, top_n: int = TOP_N, histogram_bins: int = HISTOGRAM_BINS,
         pca_gridsize: int = PCA_GRIDSIZE) -> list[Path]:
    """Returns the sweep CSVs and trial extxyz files that were plotted."""
    output_dir = Path(output_dir)
    csv_paths = sorted(output_dir.glob("*/tolerance_probe_results_*.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"No tolerance-probe CSVs in {output_dir}; run run_methane.py first.")
    for csv_path in csv_paths:
        plot_relative_sweep(csv_path)

    trial_paths = sorted(output_dir.glob("*/trial_structures_*.extxyz"))
    for trial_path in trial_paths:
        stem = "dummy_methane" if dummy else "methane"
        npy_path = trial_path.parent / f"{stem}_{trial_path.parent.name}_{gd_dimensions}_vector_array.npy"
        reference = lowest_energy_frame(METHANE_DIR / f"{stem}.extxyz",
                                        trial_path.parent / f"{stem}_lowest_energy.extxyz")  # cached by the run
        plot_trial_overview(trial_path, npy_path, pca_subset_size=pca_subset_size, top_n=top_n, seed=SEED,
                            histogram_bins=histogram_bins, pca_gridsize=pca_gridsize, reference=reference)
    return csv_paths + trial_paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dummy", action="store_true", help="trials were scored against the dummy set")
    parser.add_argument("--histogram-bins", type=int, default=HISTOGRAM_BINS)
    parser.add_argument("--pca-gridsize", type=int, default=PCA_GRIDSIZE)
    args = parser.parse_args()
    main(dummy=args.dummy, histogram_bins=args.histogram_bins, pca_gridsize=args.pca_gridsize)
