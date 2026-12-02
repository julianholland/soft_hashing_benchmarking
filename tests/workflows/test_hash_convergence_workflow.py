import pandas as pd
import pytest

from soft_hashing_benchmarking.benchmarks.hash_convergence import PAIR_COLUMNS, SUMMARY_COLUMNS

from .conftest import load_script, pngs

pytestmark = pytest.mark.workflow


def test_hash_convergence_run_and_plot(tmp_path):
    run = load_script("benchmarks/hash_convergence/run_hash_convergence.py")
    run.main(
        output_dir=tmp_path,
        n_vectors=10,
        lengths=[16, 32],
        hashes=[1, 10],
        reference_hashes=50,
        seeds=[803, 804],
        change_scales=[0.03, 0.1],
        show_progress=False,
    )
    n_pairs = 10 * 9 // 2
    for scale in (0.03, 0.1):
        for length in (16, 32):
            pairs = pd.read_csv(run.pairs_csv(tmp_path, scale, length))
            assert list(pairs.columns) == PAIR_COLUMNS
            assert len(pairs) == n_pairs * 2 * 3  # seeds x (hashes + reference)
            assert sorted(pairs["Hashes"].unique()) == [1, 10, 50]
            assert (pairs["Change Scale"] == scale).all()
    summary = pd.read_csv(run.summary_csv(tmp_path))
    assert list(summary.columns) == SUMMARY_COLUMNS
    assert len(summary) == 2 * 2 * 3 * 2  # change scales x lengths x (hashes + reference) x seeds
    assert (summary["Model RMSE"] >= 0).all()

    plot = load_script("benchmarks/hash_convergence/plot_hash_convergence.py")
    plot.main(output_dir=tmp_path, lengths=[16, 32], change_scales=[0.03, 0.1], paper_change_scale=0.03,
              paper_hashes=10, hashes=[1, 10], reference_hashes=50)
    assert pngs(tmp_path) == [
        "hash_convergence_model.png", "hash_convergence_mu_s0.03.png", "hash_convergence_mu_s0.1.png",
        "hash_convergence_summary.png", "paper_mh_distance_vs_euclidean.png", "paper_rank_rmse_vs_hashes.png",
    ]
