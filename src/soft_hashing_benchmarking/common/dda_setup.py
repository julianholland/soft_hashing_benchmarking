"""Construct duplicate detection algorithm (DDA) objects from short string names."""

from readysetgo.structure_clustering.duplicate_detection_algorithms.core import (
    DuplicateDetectionAlgorithm,
)
from readysetgo.structure_clustering.duplicate_detection_algorithms.distance_matrix_duplicate_detection import (
    DistanceMatrixDuplicateDetection,
)
from readysetgo.structure_clustering.duplicate_detection_algorithms.hashing_duplicate_detection import (
    HashingDuplicateDetection,
)
from readysetgo.structure_clustering.global_descriptors.atomic_distances_descriptor import (
    AtomicDistancesDescriptor,
)


def set_up_duplicate_detection_algorithms(
    AR: float = 0.4, algorithms: list[str] | None = None
) -> dict[str, DuplicateDetectionAlgorithm]:
    """Build DDA objects keyed by their ``str()`` name.

    Names:
        ``hash_<N>`` / ``hash_gauss_<N>``: multi-hash DDA with N perturbations and acceptance rate ``AR``.
        anything containing ``dist`` (e.g. ``distance_matrix``): distance-matrix DDA.

    All DDAs start with tolerance 0.01 and an AtomicDistancesDescriptor; callers are expected to set
    the real tolerance / global descriptor with ``set_attribute``.
    """
    if algorithms is None:
        algorithms = ["hash_200", "distance_matrix"]

    dda_list: list[DuplicateDetectionAlgorithm] = []
    for alg in algorithms:
        if alg.startswith("hash"):
            dda_list.append(
                HashingDuplicateDetection(
                    tolerance=0.01,
                    global_descriptor_object=AtomicDistancesDescriptor(),
                    atoms_list=[],
                    perturbations=int(alg.split("_")[-1]),
                    acceptance_rate=AR,
                )
            )
        elif "dist" in alg:
            dda_list.append(
                DistanceMatrixDuplicateDetection(
                    tolerance=0.01,
                    atoms_list=[],
                    global_descriptor_object=AtomicDistancesDescriptor(),
                )
            )
        else:
            raise ValueError(f"Unknown duplicate detection algorithm name: {alg!r}")

    return {str(dda): dda for dda in dda_list}
