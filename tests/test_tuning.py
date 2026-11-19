import numpy as np
import pytest

from soft_hashing_benchmarking.common.dda_setup import set_up_duplicate_detection_algorithms
from soft_hashing_benchmarking.common.descriptors import descriptor_matrix
from soft_hashing_benchmarking.common.tuning import PrecomputedTuningSet, count_unique, tolerance_sweep


@pytest.fixture
def clustered_vectors():
    """20 well-separated centres, each with 3 tiny-noise copies (80 rows)."""
    rng = np.random.default_rng(0)
    centres = rng.uniform(0, 1, (20, 16))
    noisy = np.repeat(centres, 4, axis=0) + rng.normal(0, 1e-3, (80, 16))
    return centres, noisy


@pytest.mark.parametrize("name", ["MultiHashing_N200", "DistanceMatrix"])
def test_tuning_recovers_target(clustered_vectors, name):
    centres, noisy = clustered_vectors
    dda = set_up_duplicate_detection_algorithms(["hash_200", "distance_matrix"])[name]
    tol = PrecomputedTuningSet(dda, noisy, target_unique_vectors=20, binary_search_steps=20).calculate_tolerance()
    assert tol > 0
    dda.tolerance = tol
    assert count_unique(dda, noisy) == 20
    assert count_unique(dda, centres) == 20
    assert dda.vector_count == 0  # the template DDA is never filled


def test_invalid_threshold():
    dda = set_up_duplicate_detection_algorithms(["distance_matrix"])["DistanceMatrix"]
    with pytest.raises(ValueError):
        PrecomputedTuningSet(dda, np.zeros((2, 2)), 1, threshold="upper")


def test_tolerance_sweep_catches_exact_duplicate(clustered_vectors):
    centres, _ = clustered_vectors
    dda = set_up_duplicate_detection_algorithms(["distance_matrix"])["DistanceMatrix"]
    df = tolerance_sweep(dda, np.vstack([centres, centres[:1]]), 1e-8, 0.01, steps=2)
    assert list(df.columns) == ["Tolerance", "Unique Structures", "New Eliminations"]
    assert list(df["Unique Structures"]) == [20, 20]
    assert list(df["New Eliminations"]) == [1, 0]


def test_descriptor_matrix_requires_descriptors():
    from ase import Atoms

    with pytest.raises(ValueError):
        descriptor_matrix([Atoms("H")])
