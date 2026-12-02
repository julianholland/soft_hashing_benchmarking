import numpy as np
from deduplicate_lib.plugins.duplicate_detection_algorithms.multi_hashing import MultiHashing

from soft_hashing_benchmarking.benchmarks.hash_convergence import (
    compare,
    euclidean_distances,
    log_fit,
    mh_distance,
    rank_rmse,
    make_variant_chain,
    model_shared_fraction,
    mu,
    perturbation_array,
    shared_fractions,
)


def test_perturbation_array_is_multihashings():
    dda = MultiHashing(tolerance=0.1, perturbations=50, seed=805)
    dda.set_perturbation_array()
    np.testing.assert_array_equal(perturbation_array(50, 0.1, 805), dda.perturbation_array)


def test_shared_fractions_symmetric_one_on_diagonal_and_single_hash_binary():
    vectors = make_variant_chain(12, 32, 0.1, np.random.default_rng(0), change_scale=0.03)
    x = shared_fractions(vectors, 50, 0.1, seed=803)
    np.testing.assert_array_equal(x, x.T)
    np.testing.assert_array_equal(np.diag(x), 1.0)
    assert ((x >= 0) & (x <= 1)).all()
    assert set(np.unique(shared_fractions(vectors, 1, 0.1, seed=803))) <= {0.0, 1.0}


def test_shared_fraction_matches_uniqueness_score():
    vectors = make_variant_chain(2, 16, 0.2, np.random.default_rng(1), change_scale=0.03)
    dda = MultiHashing(tolerance=0.1, perturbations=100, seed=804, dataset_array=vectors[:1], max_vector_array_size=4)
    dda.input_vector = vectors[1]
    assert np.isclose(shared_fractions(vectors, 100, 0.1, seed=804)[0, 1], 1 - dda.get_uniqueness_score())


def test_mu_endpoints():
    assert np.isclose(mu(np.array(0.0), 100), 0.0)
    assert np.isclose(mu(np.array(1.0), 100), 1 + np.log(1.01) / np.log(100))
    assert np.isnan(mu(np.array([0.5]), 1)).all()


def test_model_single_component_is_exact_integral():
    # one differing component: K = P(s < s_0) + E_s[(1 - s d/t)_+; s >= s_0], s_0 = t / (2 max|v|), s ~ |N(0, 1)|;
    # check against brute-force sampling
    vectors = np.array([[0.0, 0.3], [0.05, 0.3]])
    s = np.abs(np.random.default_rng(0).normal(size=2_000_000))
    s_0 = 0.1 / (2 * 0.3)
    expected = np.where(s < s_0, 1.0, np.clip(1 - s * 0.05 / 0.1, 0, None)).mean()
    assert np.isclose(model_shared_fraction(vectors, 0.1)[0, 1], expected, atol=2e-3)


def test_model_matches_hashing_at_large_n():
    vectors = make_variant_chain(20, 64, 0.03, np.random.default_rng(4), change_scale=0.03)
    model = model_shared_fraction(vectors, 0.1)
    x = shared_fractions(vectors, 3000, 0.1, seed=803)
    upper = np.triu_indices(20, k=1)
    np.testing.assert_array_equal(np.diag(model), 1.0)
    assert np.abs(model - x)[upper].mean() < 0.02
    assert np.corrcoef(model[upper], x[upper])[0, 1] > 0.95


def test_variant_chain_small_changes_nudge_components():
    vectors = make_variant_chain(5, 100, 0.1, np.random.default_rng(3), change_scale=0.01)
    step = vectors[1] - vectors[0]
    assert np.count_nonzero(step) == 10
    assert np.abs(step).max() < 0.1


def test_log_fit_recovers_line_and_compare_keys():
    d = np.geomspace(0.01, 1, 50)
    r2, slope, intercept = log_fit(d, 0.2 - 0.3 * np.log(d))
    assert np.isclose(r2, 1) and np.isclose(slope, -0.3) and np.isclose(intercept, 0.2)
    vectors = make_variant_chain(10, 32, 0.1, np.random.default_rng(5), change_scale=0.03)
    metrics = compare(euclidean_distances(vectors), shared_fractions(vectors, 1, 0.1, 803),
                      model_shared_fraction(vectors, 0.1), hashes=1)
    assert np.isnan(metrics["Mu Model RMSE"]) and np.isnan(metrics["Log Fit R2"])


def test_rank_rmse_and_mh_distance():
    d = np.array([0.1, 0.2, 0.3, 0.4])
    assert rank_rmse(d, np.array([0.9, 0.5, 0.3, 0.1])) == 0.0
    reversed_order = rank_rmse(d, np.array([0.1, 0.3, 0.5, 0.9]))
    assert np.isclose(reversed_order, np.sqrt(np.mean((np.array([1, 2, 3, 4]) - np.array([4, 3, 2, 1])) ** 2)) / 4)
    assert np.isclose(mh_distance(np.array(0.0), 100), 1.0)
    assert np.isclose(mh_distance(np.array(1.0), 100), -np.log(1.01) / np.log(100))
