"""Re-plot every methane hash graph run in ``output/`` (one per ``paths_<label>.csv``) from its saved files: both
paths on the dataset's PCA hexagons, the path energies and one GIF per path. See ``run_methane_graph.py``."""

from pathlib import Path

from run_methane_graph import (
    GD_DIMENSIONS,
    GIF_FPS,
    METHANE_DIR,
    OUTPUT_DIR,
    PCA_GRIDSIZE,
    PCA_SUBSET_SIZE,
    SEED,
    descriptor_npy_for,
)

from soft_hashing_benchmarking.plotting.methane_graph import plot_graph_outputs


def main(output_dir: Path = OUTPUT_DIR, dummy: bool = False, pca_gridsize: int = PCA_GRIDSIZE,
         pca_subset_size: int = PCA_SUBSET_SIZE, gif_fps: float = GIF_FPS) -> list[str]:
    labels = sorted(p.stem.removeprefix("paths_") for p in Path(output_dir).glob("paths_*.csv"))
    if not labels:
        raise FileNotFoundError(f"No paths_*.csv in {output_dir}; run run_methane_graph.py first.")
    extxyz = METHANE_DIR / ("dummy_methane.extxyz" if dummy else "methane.extxyz")
    descriptor_npy = descriptor_npy_for(extxyz, GD_DIMENSIONS, output_dir)
    for label in labels:
        plot_graph_outputs(output_dir, label, descriptor_npy, pca_gridsize, pca_subset_size, SEED, gif_fps)
    return labels


if __name__ == "__main__":
    main()
