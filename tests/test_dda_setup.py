import pytest

from soft_hashing_benchmarking.common.dda_setup import set_up_duplicate_detection_algorithms


def test_builds_requested_algorithms():
    ddas = set_up_duplicate_detection_algorithms(
        AR=0.5, algorithms=["hash_gauss_200", "hash_gauss_1", "distance_matrix"]
    )
    assert set(ddas) == {
        "HashingDuplicateDetection_N200",
        "HashingDuplicateDetection_N1",
        "DistanceMatrixDuplicateDetection",
    }
    assert ddas["HashingDuplicateDetection_N200"].acceptance_rate == 0.5


def test_plain_hash_name_works():
    assert list(set_up_duplicate_detection_algorithms(algorithms=["hash_50"])) == ["HashingDuplicateDetection_N50"]


def test_unknown_name_raises():
    with pytest.raises(ValueError):
        set_up_duplicate_detection_algorithms(algorithms=["nonsense"])
