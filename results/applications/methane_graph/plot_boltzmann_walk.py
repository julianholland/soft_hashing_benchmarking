"""Re-plot every Boltzmann walk in the graph's output folder (one per ``walk_paths_<wlabel>.csv``). See
``run_boltzmann_walk.py``."""

import argparse
from pathlib import Path

from run_boltzmann_walk import PCA_GRIDSIZE
from run_methane_graph import GD_DIMENSIONS, METHANE_DIR, OUTPUT_DIR, SEED, SUBSET_SIZE, descriptor_npy_for, subset_files

from soft_hashing_benchmarking.plotting.methane_walk import plot_boltzmann_walk, plot_path_structures


def main(output_dir: Path = OUTPUT_DIR, dummy: bool = False, subset_size: int = SUBSET_SIZE,
         pca_gridsize: int = PCA_GRIDSIZE) -> list[str]:
    labels = sorted(p.stem.removeprefix("walk_paths_") for p in Path(output_dir).glob("walk_paths_*.csv"))
    if not labels:
        raise FileNotFoundError(f"No walk_paths_*.csv in {output_dir}; run run_boltzmann_walk.py first.")
    extxyz = METHANE_DIR / ("dummy_methane.extxyz" if dummy else "methane.extxyz")
    descriptor_npy = descriptor_npy_for(extxyz, GD_DIMENSIONS, output_dir)
    if subset_size > 0:
        import logging

        _, descriptor_npy = subset_files(extxyz, descriptor_npy, subset_size, SEED, output_dir,
                                         logging.getLogger(__name__))
    for label in labels:
        plot_boltzmann_walk(output_dir, label, descriptor_npy, pca_gridsize)
        plot_path_structures(output_dir, label)
    return labels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--dummy", action="store_true")
    parser.add_argument("--subset", type=int, default=SUBSET_SIZE)
    args = parser.parse_args()
    main(args.output_dir, dummy=args.dummy, subset_size=args.subset)
