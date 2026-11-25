"""Re-plot every methane hash graph run in ``output/`` (one per ``paths_<label>.csv``) from its saved files: both
paths in the 3D energy landscape (PC1, PC2, energy), the path energies and one GIF per path. ``--interactive`` also
opens the landscape in a GLPlot window. See ``run_methane_graph.py``."""

import argparse
from pathlib import Path

from run_methane_graph import (
    ENERGY_QUANTILES,
    GD_DIMENSIONS,
    GIF_COARSEN,
    GIF_DPI,
    GIF_FPS,
    GIF_FRAMES_PER_STEP,
    LANDSCAPE_BINS,
    METHANE_DIR,
    OUTPUT_DIR,
    SEED,
    SUBSET_SIZE,
    descriptor_npy_for,
    subset_files,
)

from soft_hashing_benchmarking.applications.methane import scan_frames
from soft_hashing_benchmarking.plotting.methane_graph import plot_graph_outputs


def main(output_dir: Path = OUTPUT_DIR, dummy: bool = False, landscape_bins: tuple[int, int, int] = LANDSCAPE_BINS,
         energy_quantiles: tuple[float, float] = ENERGY_QUANTILES, gif_coarsen: int = GIF_COARSEN,
         gif_fps: float = GIF_FPS, interactive: bool = False, subset_size: int = SUBSET_SIZE,
         gif_frames_per_step: int = GIF_FRAMES_PER_STEP, gif_dpi: int = GIF_DPI) -> list[str]:
    labels = sorted(p.stem.removeprefix("paths_") for p in Path(output_dir).glob("paths_*.csv"))
    if not labels:
        raise FileNotFoundError(f"No paths_*.csv in {output_dir}; run run_methane_graph.py first.")
    extxyz = METHANE_DIR / ("dummy_methane.extxyz" if dummy else "methane.extxyz")
    descriptor_npy = descriptor_npy_for(extxyz, GD_DIMENSIONS, output_dir)
    if subset_size > 0:
        import logging

        extxyz, descriptor_npy = subset_files(extxyz, descriptor_npy, subset_size, SEED, output_dir,
                                              logging.getLogger(__name__))
    energies = scan_frames(extxyz, Path(output_dir) / f"{extxyz.stem}_frames.npz")["energies"]
    for label in labels:
        plot_graph_outputs(output_dir, label, descriptor_npy, energies, landscape_bins, gif_coarsen, energy_quantiles,
                           SEED, gif_fps, interactive,
                           gif_frames_per_step=gif_frames_per_step, gif_dpi=gif_dpi)
    return labels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dummy", action="store_true", help="use data/methane/dummy_methane.extxyz")
    parser.add_argument("--interactive", action="store_true", help="also open the landscape in a GLPlot window")
    parser.add_argument("--subset", type=int, default=SUBSET_SIZE, help="the subset size the run used")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    main(args.output_dir, dummy=args.dummy, interactive=args.interactive, subset_size=args.subset)
