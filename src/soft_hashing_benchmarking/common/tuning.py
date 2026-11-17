"""Tolerance tuning and tolerance sweeps shared by the applications."""

from pathlib import Path

import numpy as np
import pandas as pd
from ase import Atoms
from readysetgo.structure_clustering.duplicate_detection_algorithms.core import (
    DuplicateDetectionAlgorithm,
)
from readysetgo.structure_clustering.duplicate_detection_algorithms.utils.tune_tolerance import (
    tune_tolerance_value,
)

from soft_hashing_benchmarking.common.tuning_data import generate_rattle_tuning_data

TUNE_TYPES = ("average", "upper", "lower")


def quick_tune(
    dda_object: DuplicateDetectionAlgorithm,
    atoms_list: list[Atoms],
    rattled_output_path: Path,
    rattle_std: float = 0.001,
    number_of_rattled_strucs: int = 5,
    tune_type: str = "average",
    bin_search_steps: int = 10,
) -> float:
    """Tune ``dda_object``'s tolerance so rattled copies of ``atoms_list`` collapse back to ``len(atoms_list)``.

    ``tune_type``: ``"upper"`` / ``"lower"`` use the upper / lower edge of the tolerance window that
    gives the target count; ``"average"`` returns their midpoint. The rattled structures are written
    to ``rattled_output_path``.
    """
    if tune_type not in TUNE_TYPES:
        raise ValueError(f"Unsupported tune_type: {tune_type!r}. Supported: {TUNE_TYPES}")

    rattled_atoms_list = generate_rattle_tuning_data(
        global_descriptor_object=dda_object.global_descriptor_object,
        atoms_list=atoms_list,
        output_file_path=Path(rattled_output_path),
        number_of_rattled_strucs=number_of_rattled_strucs,
        rattle_std=rattle_std,
        read_output_structures=False,
    )
    print(f"Generated {len(rattled_atoms_list)} rattled structures for tuning.")

    def _tune(target_upper: bool) -> float:
        return tune_tolerance_value(
            duplicate_detection_object=dda_object,
            tuning_atoms_list=rattled_atoms_list,
            target_structures=len(atoms_list),
            bin_search_steps=bin_search_steps,
            target_upper=target_upper,
            verbose=1,
        )

    if tune_type == "upper":
        return _tune(True)
    if tune_type == "lower":
        return _tune(False)
    return (_tune(True) + _tune(False)) / 2


def tolerance_sweep(
    dda_object: DuplicateDetectionAlgorithm,
    min_tol: float,
    max_tol: float,
    steps: int = 30,
) -> pd.DataFrame:
    """Run duplicate detection on ``dda_object.atoms_list`` at ``steps`` tolerances in [min_tol, max_tol].

    Returns a DataFrame with columns ``tolerance``, ``unique_structures`` and ``eliminations``
    (the number of structures newly eliminated at that tolerance compared with the previous one).
    """
    dataset_length = len(dda_object.atoms_list)
    rows = []
    total_eliminated_so_far = 0
    for tol in np.linspace(min_tol, max_tol, steps):
        dda_object.set_attribute("tolerance", float(tol))
        dda_object.reset_duplicate_detection(reset_indexing=True)
        unique_structures = int(dda_object.detect_duplicates_in_atoms_list(reset_indexing=False))
        total_eliminated = dataset_length - unique_structures
        new_eliminations = total_eliminated - total_eliminated_so_far
        total_eliminated_so_far = total_eliminated
        print(f"tol={tol:.6f}: {unique_structures} unique, {new_eliminations} new eliminations")
        rows.append(
            {
                "tolerance": float(tol),
                "unique_structures": unique_structures,
                "eliminations": new_eliminations,
            }
        )
    return pd.DataFrame(rows)
