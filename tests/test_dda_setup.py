import pytest
from deduplicate_lib.plugins.duplicate_detection_algorithms.distance_matrix import DistanceMatrix
from deduplicate_lib.plugins.duplicate_detection_algorithms.multi_hashing import MultiHashing

from soft_hashing_benchmarking.common.dda_setup import dda_name, make_dda, set_up_duplicate_detection_algorithms


def test_builds_requested_algorithms():
    ddas = set_up_duplicate_detection_algorithms(algorithms=["hash_gauss_200", "hash_gauss_1", "distance_matrix"])
    assert set(ddas) == {"MultiHashing_N200", "MultiHashing_N1", "DistanceMatrix"}
    assert isinstance(ddas["MultiHashing_N200"], MultiHashing)
    assert ddas["MultiHashing_N200"].perturbations == 200
    assert ddas["MultiHashing_N200"].acceptance_threshold == pytest.approx(0.6827, abs=1e-4)
    assert isinstance(ddas["DistanceMatrix"], DistanceMatrix)


def test_sigma_acceptance_threshold_is_passed_through():
    dda = make_dda("hash_200", sigma_acceptance_threshold=2)
    assert dda.acceptance_threshold == pytest.approx(0.9545, abs=1e-4)


def test_name_is_stable_when_tolerance_changes():
    dda = make_dda("hash_50")
    before = dda_name(dda)
    dda.tolerance = 0.123
    assert dda_name(dda) == before == "MultiHashing_N50"


def test_unknown_name_raises():
    with pytest.raises(ValueError):
        set_up_duplicate_detection_algorithms(algorithms=["nonsense"])


def test_hybrid_storage_multihashing():
    from soft_hashing_benchmarking.common.dda_setup import INDEX_MARKER, paper_label, uses_storage_index

    hybrid, plain = make_dda("hash_index_200"), make_dda("hash_200")
    assert isinstance(hybrid, MultiHashing) and hybrid.perturbations == 200
    assert hybrid.index_dir == INDEX_MARKER and uses_storage_index(hybrid)
    assert not uses_storage_index(plain)
    assert (dda_name(hybrid), paper_label(hybrid)) == ("MultiHashing_N200_index", "MultiHashing_200_index")
    assert (dda_name(plain), paper_label(plain)) == ("MultiHashing_N200", "MultiHashing_200")
