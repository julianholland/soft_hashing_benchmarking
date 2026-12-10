from itertools import permutations

import networkx as nx
import numpy as np
import pytest
from scipy import sparse

from soft_hashing_benchmarking.applications.methane_walk import (
    best_walk,
    boltzmann_walks,
    core_graph,
    cumulative_rows,
    edge_flux,
    expected_visits,
    k_core,
    most_probable_path,
    move_probabilities,
    profile,
    uphill,
)


def symmetric(edges, n, weight=20):
    rows, cols = zip(*edges)
    m = sparse.coo_matrix((np.full(len(edges), weight, np.uint8), (rows, cols)), shape=(n, n))
    return (m + m.T).tocsr()


def test_k_core_matches_networkx():
    graph = nx.gnm_random_graph(200, 700, seed=3)
    adjacency = nx.to_scipy_sparse_array(graph, format="csr", dtype=np.uint8)
    for k in (2, 4, 6):
        expected = np.zeros(200, dtype=bool)
        expected[list(nx.k_core(graph, k).nodes)] = True
        np.testing.assert_array_equal(k_core(sparse.csr_matrix(adjacency), k), expected)


def test_core_graph_keeps_the_end_points_component():
    triangle_a, triangle_b = [(0, 1), (1, 2), (0, 2)], [(3, 4), (4, 5), (3, 5)]
    graph = symmetric(triangle_a + triangle_b + [(2, 6)], 7)  # 6 dangles
    core, nodes = core_graph(graph, 2, end=4)
    assert list(nodes) == [3, 4, 5] and core.shape == (3, 3)
    with pytest.raises(ValueError, match="fewer than 2"):
        core_graph(graph, 2, end=6)


def test_move_probabilities_are_boltzmann_and_normalised():
    graph = symmetric([(0, 1), (0, 2)], 3, weight=200)  # all hashes shared: no dissimilarity barrier
    energies = np.array([0.0, 0.1, -0.1])
    probabilities = move_probabilities(graph, energies, kT=0.05, alpha=0.3, n_perturbations=200)
    np.testing.assert_allclose(np.asarray(probabilities.sum(axis=1)).ravel(), 1.0)
    up, down = probabilities[0, 1], probabilities[0, 2]
    assert up / down == pytest.approx(np.exp(-0.1 / 0.05))  # uphill pays exp(-dE/kT), downhill is free
    cumulative = cumulative_rows(probabilities)
    assert cumulative[probabilities.indptr[1] - 1] == 1.0 and np.all(np.diff(cumulative[:2]) >= 0)
    less_shared = symmetric([(0, 1), (0, 2)], 3, weight=100)
    p = move_probabilities(less_shared, np.zeros(3), kT=0.05, alpha=0.3, n_perturbations=200)
    assert p[0, 1] == pytest.approx(0.5)  # equal dissimilarity, equal odds


def chain(n=6):
    return symmetric([(i, i + 1) for i in range(n - 1)], n)


def test_expected_visits_match_the_exact_solution_and_the_sampled_walkers():
    graph = chain(6)
    probabilities = move_probabilities(graph, np.linspace(0.05, 0.0, 6), kT=0.05, alpha=0.0, n_perturbations=200)
    visits, arrived = expected_visits(probabilities, 0, 5, tol=1e-12, max_iter=100_000, progress=False)
    q = probabilities.toarray()[:5, :5]
    exact = np.linalg.inv(np.eye(5) - q)[0]
    np.testing.assert_allclose(visits[:5], exact, rtol=1e-6)
    assert arrived == pytest.approx(1.0)
    walks = boltzmann_walks(probabilities, 0, 5, n_walkers=2000, max_steps=10_000, seed=1)
    assert walks["arrived"].all()
    np.testing.assert_allclose(walks["visits"][:5] / 2000, exact, rtol=0.1)  # sampling noise
    again = boltzmann_walks(probabilities, 0, 5, n_walkers=2000, max_steps=10_000, seed=1)
    np.testing.assert_array_equal(walks["steps"], again["steps"])  # reproducible
    for path in walks["paths"]:  # loop-erased: a simple path along the chain
        assert list(path) == [0, 1, 2, 3, 4, 5]
    rows, cols, flux = edge_flux(probabilities, visits, 5)
    assert flux.min() > 0 and set(zip(rows, cols)) == {(i, i + 1) for i in range(5)}


def test_most_probable_path_maximises_the_product_of_probabilities():
    graph = symmetric([(0, 1), (1, 3), (0, 2), (2, 3), (0, 3), (1, 2)], 4)
    energies = np.array([0.0, 0.08, -0.02, -0.05])
    probabilities = move_probabilities(graph, energies, kT=0.05, alpha=0.1, n_perturbations=200).toarray()
    best, best_product = None, -1.0
    for middle in [p for r in range(3) for p in permutations([1, 2], r)]:
        route = [0, *middle, 3]
        product = np.prod([probabilities[a, b] for a, b in zip(route, route[1:])])
        if product > best_product:
            best, best_product = route, product
    assert most_probable_path(sparse.csr_matrix(probabilities), 0, 3) == best


def test_best_walk_and_profile():
    energies = np.array([0.0, 0.5, 0.2, -0.1])
    assert list(best_walk([np.array([0, 1, 3]), np.array([0, 2, 3]), np.array([], dtype=int)], energies)) == [0, 2, 3]
    assert best_walk([np.array([], dtype=int)], energies) is None
    np.testing.assert_allclose(profile(np.array([0, 2, 3]), energies, points=5), [0.0, 0.1, 0.2, 0.05, -0.1])


def test_uphill_counts_and_sums_only_the_rises():
    assert uphill(np.array([0.3, 0.1, 0.25, 0.2, 0.4, 0.0])) == (2, pytest.approx(0.35))
    assert uphill(np.array([0.5, 0.4, 0.1])) == (0, 0.0)


def test_path_key_values_summarises_a_path():
    import pandas as pd

    from soft_hashing_benchmarking.plotting.methane_walk import path_key_values

    rows = pd.DataFrame({"Step": [2, 0, 1], "Energy": [-1.5, -1.0, -0.8],
                         "Shared With Previous": pd.array([20, pd.NA, 10], dtype="Int64"),
                         "Move Probability": [0.1, np.nan, 0.01]})
    values = path_key_values(rows)
    assert values["hops"] == 2
    assert values["total_change"] == pytest.approx(-0.5)
    assert values["barrier"] == pytest.approx(0.2)
    assert (values["uphill_steps"], values["uphill_total"]) == (1, pytest.approx(0.2))
    assert values["log10_probability"] == pytest.approx(-3.0)
    assert (values["mean_shared"], values["min_shared"]) == (15.0, 10.0)
