"""Construct deduplicate_lib duplicate detection algorithm (DDA) objects from short names.

DDAs work on plain vectors; global descriptors are computed separately
(:mod:`soft_hashing_benchmarking.common.descriptors`).
"""

from deduplicate_lib.core.duplicate_detection_algorithm import DuplicateDetectionAlgorithm
from deduplicate_lib.plugins.duplicate_detection_algorithms.distance_matrix import DistanceMatrix
from deduplicate_lib.plugins.duplicate_detection_algorithms.multi_hashing import MultiHashing

# deduplicate_lib's default (10000 rows) would preallocate an 800 MB distance matrix. DDAs built here
# are templates: callers size them to their data with ``dda.tuning_copy(vectors)`` or by passing
# ``max_vector_array_size`` explicitly.
DEFAULT_MAX_VECTORS = 1000


def dda_name(dda: DuplicateDetectionAlgorithm) -> str:
    """Stable label for a DDA (``str(dda)`` includes the tolerance, so it changes after tuning)."""
    if isinstance(dda, MultiHashing):
        return f"MultiHashing_N{dda.perturbations}"
    if isinstance(dda, DistanceMatrix):
        return "DistanceMatrix"
    return type(dda).__name__


def paper_label(dda: DuplicateDetectionAlgorithm) -> str:
    """multi_hash_paper_data's file label: ``MultiHashing_<N>`` or ``DistanceMatrix`` (its plots glob for these)."""
    if isinstance(dda, MultiHashing):
        return f"MultiHashing_{dda.perturbations}"
    return dda_name(dda)


def make_dda(
    name: str,
    tolerance: float = 0.01,
    sigma_acceptance_threshold: int = 1,
    max_vector_array_size: int = DEFAULT_MAX_VECTORS,
    seed: int = 803,
) -> DuplicateDetectionAlgorithm:
    """Build one DDA.

    Names:
        ``hash_<N>`` / ``hash_gauss_<N>``: :class:`MultiHashing` with N perturbations. Its acceptance
        threshold is set by ``sigma_acceptance_threshold`` (1 -> 68.3%, 2 -> 95.4%, 3 -> 99.7%, 4 -> 99.99%).
        anything containing ``dist`` (e.g. ``distance_matrix``): :class:`DistanceMatrix` (euclidean).
    """
    if name.startswith("hash"):
        return MultiHashing(
            tolerance=tolerance,
            perturbations=int(name.split("_")[-1]),
            sigma_accepatnce_threshold=sigma_acceptance_threshold,  # (sic) deduplicate_lib spelling
            max_vector_array_size=max_vector_array_size,
            seed=seed,
        )
    if "dist" in name:
        return DistanceMatrix(tolerance=tolerance, max_vector_array_size=max_vector_array_size)
    raise ValueError(f"Unknown duplicate detection algorithm name: {name!r}")


def set_up_duplicate_detection_algorithms(
    algorithms: list[str] | None = None,
    sigma_acceptance_threshold: int = 1,
    max_vector_array_size: int = DEFAULT_MAX_VECTORS,
) -> dict[str, DuplicateDetectionAlgorithm]:
    """Build DDAs keyed by :func:`dda_name` (e.g. ``MultiHashing_N200``, ``DistanceMatrix``)."""
    if algorithms is None:
        algorithms = ["hash_200", "distance_matrix"]
    ddas = [
        make_dda(name, sigma_acceptance_threshold=sigma_acceptance_threshold,
                 max_vector_array_size=max_vector_array_size)
        for name in algorithms
    ]
    return {dda_name(dda): dda for dda in ddas}
