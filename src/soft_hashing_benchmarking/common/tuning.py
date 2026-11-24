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
from tqdm import tqdm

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
    progress: bool = True,
) -> pd.DataFrame:
    """Unique vectors in ``vectors`` at ``steps`` tolerances in [min_tol, max_tol] (with a tqdm bar if ``progress``).

    Returns a DataFrame with multi_hash_paper_data's tolerance-probe columns ``Tolerance``, ``Unique Structures``
    and ``New Eliminations`` (structures newly eliminated compared with the previous tolerance), which
    ``plotting.plot_benchmark_results.plot_tolerance_probe`` reads. A tolerance of 0 (where MultiHashing would divide
    by zero) counts exactly distinct vectors, the limit of every DDA as the tolerance goes to 0.
    """
    vectors = np.asarray(vectors, dtype=float)
    sweep_dda = dda.tuning_copy(vectors)  # sized to the data; dda itself is untouched
    rows = []
    total_eliminated_so_far = 0
    bar = tqdm(np.linspace(min_tol, max_tol, steps), desc="tolerance sweep", unit="tol", disable=not progress)
    for tol in bar:
        if tol <= 0:
            unique_structures = len(np.unique(vectors, axis=0))
        else:
            sweep_dda.tolerance = float(tol)
            unique_structures = int(sweep_dda.get_dataset_unique_structures())
        total_eliminated = len(vectors) - unique_structures
        new_eliminations = total_eliminated - total_eliminated_so_far
        total_eliminated_so_far = total_eliminated
        bar.set_postfix(tol=f"{tol:.4g}", unique=unique_structures)
        tqdm.write(f"tol={tol:.6f}: {unique_structures} unique, {new_eliminations} new eliminations")
        rows.append({"Tolerance": float(tol), "Unique Structures": unique_structures, "New Eliminations": new_eliminations})
    return pd.DataFrame(rows)


def collapse_tolerance(
    dda: DuplicateDetectionAlgorithm,
    vectors: np.ndarray,
    unique_fraction: float = 0.05,
    start: float | None = None,
    bisection_steps: int = 20,
    max_doublings: int = 200,
    progress: bool = True,
) -> float:
    """Smallest tolerance (to within the bisection) at which fewer than ``unique_fraction`` of ``vectors`` are unique.

    Brackets the tolerance by halving / doubling from ``start`` (default: ``dda.tolerance``), then bisects
    ``bisection_steps`` times. Works on a copy; ``dda`` is untouched. MultiHashing's count is not strictly
    monotonic in the tolerance (its grids shift), so the result is the upper end of the final bracket.
    With ``progress``, a tqdm bar counts the evaluations (its total is known once the bracket is found).
    """
    vectors = np.asarray(vectors, dtype=float)
    target = unique_fraction * len(vectors)
    search_dda = dda.tuning_copy(vectors)
    bar = tqdm(desc=f"bracketing <{unique_fraction:.0%} unique", unit="eval", disable=not progress)

    def collapsed(tolerance: float) -> bool:
        search_dda.tolerance = float(tolerance)
        unique = search_dda.get_dataset_unique_structures()
        bar.update()
        bar.set_postfix(tol=f"{tolerance:.4g}", unique=unique)
        return unique < target

    tolerance = float(start if start is not None else dda.tolerance)
    if not tolerance > 0:
        raise ValueError(f"start tolerance must be positive, got {tolerance}")
    if collapsed(tolerance):
        high = tolerance
        for _ in range(max_doublings):
            low = high / 2
            if not collapsed(low):
                break
            high = low
        else:
            raise RuntimeError(f"Still under {unique_fraction:.0%} unique at tolerance {high:g}.")
    else:
        low = tolerance
        for _ in range(max_doublings):
            high = low * 2
            if collapsed(high):
                break
            low = high
        else:
            raise RuntimeError(f"Never under {unique_fraction:.0%} unique up to tolerance {low:g}.")
    bar.set_description(f"bisecting <{unique_fraction:.0%} unique")
    bar.total = bar.n + bisection_steps
    bar.refresh()
    for _ in range(bisection_steps):
        middle = (low + high) / 2
        if collapsed(middle):
            high = middle
        else:
            low = middle
    bar.close()
    return high


def relative_tolerance_sweep(
    dda: DuplicateDetectionAlgorithm,
    vectors: np.ndarray,
    unique_fraction: float = 0.05,
    steps: int = 30,
    min_relative: float = 0.01,
    start: float | None = None,
    progress: bool = True,
) -> tuple[pd.DataFrame, float]:
    """:func:`tolerance_sweep` from ``min_relative`` to 1 times :func:`collapse_tolerance` (the tolerance at which
    fewer than ``unique_fraction`` of ``vectors`` are left unique), so every DDA / descriptor pair is swept over its
    own range. Adds a ``Relative Tolerance`` column (tolerance / that maximum); returns ``(sweep, max_tolerance)``."""
    max_tolerance = collapse_tolerance(dda, vectors, unique_fraction=unique_fraction, start=start, progress=progress)
    sweep = tolerance_sweep(dda, vectors, min_relative * max_tolerance, max_tolerance, steps, progress=progress)
    sweep["Relative Tolerance"] = sweep["Tolerance"] / max_tolerance
    return sweep, max_tolerance
