"""Tolerance tuning and tolerance sweeps on top of deduplicate_lib.

deduplicate_lib's own ``PerturbedDatasetReclustering`` perturbs the descriptor vectors with Gaussian
noise. The studies here perturb the *structures* instead (rattling atoms, then recomputing
descriptors), so :class:`PrecomputedTuningSet` reuses deduplicate_lib's binary search over a tuning
set we build ourselves.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from ase import Atoms
from deduplicate_lib.core.duplicate_detection_algorithm import DuplicateDetectionAlgorithm
from deduplicate_lib.core.tolerance_calculator import ToleranceCalculator

from soft_hashing_benchmarking.common.descriptors import descriptor_matrix
from soft_hashing_benchmarking.common.tuning_data import generate_rattle_tuning_data

THRESHOLDS = ("average", "loose", "tight")


class PrecomputedTuningSet(ToleranceCalculator):
    """Find the tolerance at which ``tuning_vectors`` has ``target_unique_vectors`` unique vectors.

    ``threshold``: ``"loose"`` = largest such tolerance, ``"tight"`` = smallest, ``"average"`` = their mean
    (same meaning as deduplicate_lib's ``PerturbedDatasetReclustering``). The DDA passed in is not modified.
    """

    def __init__(
        self,
        duplicate_detection_algorithm_object: DuplicateDetectionAlgorithm,
        tuning_vectors: np.ndarray,
        target_unique_vectors: int,
        threshold: str = "average",
        binary_search_steps: int = 20,
    ) -> None:
        super().__init__(duplicate_detection_algorithm_object, binary_search_steps=binary_search_steps)
        if threshold not in THRESHOLDS:
            raise ValueError(f"Invalid threshold {threshold!r}. Must be one of {THRESHOLDS}.")
        self.tuning_vectors = np.asarray(tuning_vectors, dtype=float)
        self.target_unique_vectors = int(target_unique_vectors)
        self.threshold = threshold

    def calculate_tolerance(self) -> float:
        self.tuning_array = self.tuning_vectors  # used by tolerance_upper_bound()
        tuning_dda = self.duplicate_detection_algorithm_object.tuning_copy(self.tuning_array)
        target = self.target_unique_vectors

        if self.threshold == "loose":
            return self.binary_search_tolerance(tuning_dda, target, find_largest_tolerance_for_target=True)
        low = self.binary_search_tolerance(tuning_dda, target, find_largest_tolerance_for_target=False)
        if self.threshold == "tight":
            return low
        high = self.binary_search_tolerance(tuning_dda, target, find_largest_tolerance_for_target=True)
        return (low + high) / 2


def tune_tolerance(
    dda: DuplicateDetectionAlgorithm,
    tuning_vectors: np.ndarray,
    target_unique_vectors: int,
    threshold: str = "average",
    binary_search_steps: int = 20,
) -> float:
    """Convenience wrapper around :class:`PrecomputedTuningSet`."""
    return PrecomputedTuningSet(
        dda, tuning_vectors, target_unique_vectors, threshold=threshold, binary_search_steps=binary_search_steps
    ).calculate_tolerance()


def quick_tune(
    dda: DuplicateDetectionAlgorithm,
    global_descriptor,
    atoms_list: list[Atoms],
    rattled_output_path: Path,
    rattle_std: float = 0.001,
    number_of_rattled_strucs: int = 5,
    threshold: str = "average",
    binary_search_steps: int = 10,
) -> float:
    """Tune ``dda`` so rattled copies of ``atoms_list`` collapse back to ``len(atoms_list)`` unique structures.

    The rattled structures are written to ``rattled_output_path``.
    """
    rattled_atoms_list = generate_rattle_tuning_data(
        global_descriptor_object=global_descriptor,
        atoms_list=atoms_list,
        output_file_path=Path(rattled_output_path),
        number_of_rattled_strucs=number_of_rattled_strucs,
        rattle_std=rattle_std,
        read_output_structures=False,
    )
    print(f"Generated {len(rattled_atoms_list)} rattled structures for tuning.")
    return tune_tolerance(
        dda,
        descriptor_matrix(rattled_atoms_list),
        target_unique_vectors=len(atoms_list),
        threshold=threshold,
        binary_search_steps=binary_search_steps,
    )


def count_unique(dda: DuplicateDetectionAlgorithm, vectors: np.ndarray) -> int:
    """Unique vectors in ``vectors`` with ``dda``'s settings (works on a fresh copy; ``dda`` is untouched)."""
    return dda.tuning_copy(np.asarray(vectors, dtype=float)).get_dataset_unique_structures()


def tolerance_sweep(
    dda: DuplicateDetectionAlgorithm,
    vectors: np.ndarray,
    min_tol: float,
    max_tol: float,
    steps: int = 30,
) -> pd.DataFrame:
    """Unique vectors in ``vectors`` at ``steps`` tolerances in [min_tol, max_tol].

    Returns a DataFrame with multi_hash_paper_data's tolerance-probe columns ``Tolerance``, ``Unique Structures``
    and ``New Eliminations`` (structures newly eliminated compared with the previous tolerance), which
    ``plotting.plot_benchmark_results.plot_tolerance_probe`` reads.
    """
    vectors = np.asarray(vectors, dtype=float)
    sweep_dda = dda.tuning_copy(vectors)  # sized to the data; dda itself is untouched
    rows = []
    total_eliminated_so_far = 0
    for tol in np.linspace(min_tol, max_tol, steps):
        sweep_dda.tolerance = float(tol)
        unique_structures = int(sweep_dda.get_dataset_unique_structures())
        total_eliminated = len(vectors) - unique_structures
        new_eliminations = total_eliminated - total_eliminated_so_far
        total_eliminated_so_far = total_eliminated
        print(f"tol={tol:.6f}: {unique_structures} unique, {new_eliminations} new eliminations")
        rows.append({"Tolerance": float(tol), "Unique Structures": unique_structures, "New Eliminations": new_eliminations})
    return pd.DataFrame(rows)
