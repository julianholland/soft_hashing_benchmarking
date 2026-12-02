"""Plots for the hash-count convergence benchmark: ``hash_convergence_model.png`` (shared-hash fraction vs Euclidean
distance with the kernel model), ``hash_convergence_mu_s<scale>.png`` (mu_N vs log distance for each L and N, one
figure per change scale) and ``hash_convergence_summary.png`` (Spearman, log-fit R^2 and convergence to the model,
against N), plus the paper figures ``paper_mh_distance_vs_euclidean.png`` and ``paper_rank_rmse_vs_hashes.png`` at
``PAPER_CHANGE_SCALE`` (and ``PAPER_HASHES`` for the first). See ``soft_hashing_benchmarking.plotting.hash_convergence``."""

from pathlib import Path

from run_hash_convergence import (
    CHANGE_SCALES,
    HASHES,
    LENGTHS,
    OUTPUT_DIR,
    REFERENCE_HASHES,
    pairs_csv,
    summary_csv,
)

from soft_hashing_benchmarking.plotting.hash_convergence import plot_hash_convergence_results, plot_paper_figures

PAPER_CHANGE_SCALE = 0.01
PAPER_HASHES = 200  # the paper's MH


def main(
    output_dir: Path = OUTPUT_DIR,
    lengths: list[int] = LENGTHS,
    change_scales: list[float] = CHANGE_SCALES,
    paper_change_scale: float = PAPER_CHANGE_SCALE,
    paper_hashes: int = PAPER_HASHES,
    hashes: list[int] = HASHES,
    reference_hashes: int = REFERENCE_HASHES,
) -> None:
    pair_files = {
        scale: {length: pairs_csv(output_dir, scale, length) for length in lengths} for scale in change_scales
    }
    paths = plot_hash_convergence_results(output_dir, pair_files, summary_csv(output_dir))
    paths += plot_paper_figures(
        output_dir, pair_files[paper_change_scale], summary_csv(output_dir), paper_change_scale, paper_hashes, hashes,
        reference_hashes,
    )
    for path in paths:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
