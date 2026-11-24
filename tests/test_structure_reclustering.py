import numpy as np
import pytest

from soft_hashing_benchmarking.benchmarks.structure_reclustering import (
    classify_queries,
    is_duplicate,
    lj_temperature,
    split_reference,
    tolerance_ceiling,
)
from soft_hashing_benchmarking.common.dda_setup import make_dda

# Four well-separated originals on a line; 0 and 1 are kept in the reference set, 2 and 3 are removed.
ORIGINALS = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0], [30.0, 0.0]])


@pytest.mark.parametrize("name", ["distance_matrix", "hash_200"])
def test_classify_queries_counts_every_category(name):
    dda = make_dda(name)
    reference = ORIGINALS[:2]
    queries = np.array([
        [0.01, 0.0],   # parent 0 kept, close        -> TP
        [10.01, 0.0],  # parent 1 kept, close        -> TP
        [5.0, 0.0],    # parent 0 kept, far away     -> FN
        [20.0, 0.0],   # parent 2 removed, unique    -> TN
        [30.0, 0.0],   # parent 3 removed, unique    -> TN
        [0.02, 0.0],   # parent 3 removed, but sits on original 0 -> FP
    ])
    parent_in_reference = np.array([True, True, True, False, False, False])
    counts = classify_queries(dda, reference, queries, parent_in_reference, tolerance=0.5)
    assert counts == {"TP": 2, "FN": 1, "FP": 1, "TN": 2}
    assert dda.vector_count == 0  # the template is untouched


def test_split_reference():
    kept = split_reference(100, 10, seed=803)
    assert kept.sum() == 90
    assert np.array_equal(kept, split_reference(100, 10, seed=803))
    with pytest.raises(ValueError):
        split_reference(5, 5, seed=0)


@pytest.mark.parametrize("name", ["distance_matrix", "hash_200"])
def test_tolerance_ceiling_keeps_all_unique(name):
    vectors = np.random.default_rng(0).normal(size=(30, 8))
    dda = make_dda(name)
    ceiling = tolerance_ceiling(dda, vectors)
    probe = dda.tuning_copy(vectors)
    probe.tolerance = ceiling
    assert probe.get_dataset_unique_structures() == 30
    probe.tolerance = ceiling * 1.5
    assert probe.get_dataset_unique_structures() < 30  # the ceiling really is (close to) the largest such tolerance


def test_tolerance_ceiling_raises_on_duplicate_inputs():
    vectors = np.vstack([np.eye(4), np.eye(4)[:1]])
    with pytest.raises(ValueError):
        tolerance_ceiling(make_dda("distance_matrix"), vectors)


@pytest.mark.parametrize("name", ["hash_1", "hash_200", "distance_matrix"])
def test_is_duplicate_matches_dataset_rule(name):
    """A query must be classified exactly as get_dataset_unique_structures classifies it when appended last."""
    rng = np.random.default_rng(1)
    reference = rng.normal(size=(20, 16))
    queries = reference[rng.integers(0, 20, size=40)] + rng.normal(scale=0.05, size=(40, 16))
    dda = make_dda(name)
    tolerance = 0.3 if name.startswith("hash") else 0.2
    checker = dda.tuning_copy(reference)
    checker.tolerance = tolerance
    for query in queries:
        checker.input_vector = query
        appended = dda.tuning_copy(np.vstack([reference, query]))
        appended.tolerance = tolerance
        appended.get_dataset_unique_structures()
        assert is_duplicate(checker) == (not appended.get_unique_vector_mask()[-1])


def test_lj_temperature():
    from ase.cluster import Icosahedron

    base = Icosahedron("Ar", 2, latticeconstant=2 ** (2 / 3))
    assert lj_temperature([base.copy() for _ in range(3)]) == 0.0  # identical copies: no energy spread

    def rattled(std):
        copies = []
        for seed in range(5):
            atoms = base.copy()
            atoms.rattle(std, rng=np.random.default_rng(seed))
            copies.append(atoms)
        return copies

    assert 0 < lj_temperature(rattled(0.001)) < lj_temperature(rattled(0.01))
    assert base.calc is None


def test_format_temperature():
    from soft_hashing_benchmarking.plotting.structure_reclustering import format_temperature

    assert format_temperature(264.07) == "264 K"
    assert format_temperature(1085.8) == "1.1e+03 K"


def test_fraction_title():
    from soft_hashing_benchmarking.plotting.structure_reclustering import fraction_title

    assert fraction_title(1.0) == "Tolerance = maximum with no false positives"
    assert fraction_title(0.5) == "Tolerance = 1/2 × maximum with no false positives"
    assert fraction_title(0.75) == "Tolerance = 0.75 × maximum with no false positives"


def test_q_lj38():
    from soft_hashing_benchmarking.plotting.structure_reclustering import q_lj38

    assert q_lj38({"TP": 1384, "FN": 416, "FP": 0, "TN": 200}) == (1384 + 200) / 2000
    assert q_lj38({"TP": 0, "FN": 0, "FP": 0, "TN": 0}) != q_lj38({"TP": 0, "FN": 0, "FP": 0, "TN": 0})  # nan
