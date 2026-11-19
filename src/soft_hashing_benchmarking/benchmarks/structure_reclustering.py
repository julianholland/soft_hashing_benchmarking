"""Structure reclustering benchmark (LJ38): are rattled copies of known structures recognised as duplicates of a
reference set when, and only when, their parent structure is in it?

For one global descriptor:

1. **Tolerance.** For each DDA, its own ceiling: the largest tolerance at which all original structures (the 100
   LJ38 minima) are still unique (``tune_tolerance(..., threshold="loose")``). Each DDA is run at fractions of its
   ceiling (``tolerance_fractions``; by default the ceiling itself and half of it). Tolerances are not shared
   between DDAs, because they mean different things for each.
2. **Reference set.** ``n_removed`` random originals are dropped; the rest are the reference dataset.
3. **Rattled sets.** For each rattle std, ``n_rattled`` atom-rattled copies of *every* original
   (``generate_rattle_tuning_data``). Its LJ temperature is ``lj_temperature`` of each original's copies, averaged
   over the originals.
4. **Query.** Each rattled copy's vector is checked against the reference set (``is_duplicate``; it is never
   added). Parent kept + duplicate = TP, parent kept + unique = FN, parent removed + duplicate = FP,
   parent removed + unique = TN.

Query rule: the ceiling is found with ``get_dataset_unique_structures``, so the queries use the same rule. For
MultiHashing this is *not* ``duplicate_check()``. The dataset rule calls a vector unique only if it is the first in
its bucket in >= ``acceptance_threshold`` of the hashes, i.e. a duplicate once more than
``1 - acceptance_threshold`` of its hashes clash. ``duplicate_check()`` needs >= ``acceptance_threshold`` clashes.
``is_duplicate`` applies the dataset rule to the query as if it were appended to the reference set. For
DistanceMatrix (reference set all unique at the ceiling) and single-hash SH the two rules agree.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from ase import Atoms
from ase.calculators.lj import LennardJones
from deduplicate_lib.core.duplicate_detection_algorithm import DuplicateDetectionAlgorithm
from deduplicate_lib.plugins.duplicate_detection_algorithms.multi_hashing import MultiHashing
from tqdm import tqdm

from soft_hashing_benchmarking.common.dda_setup import paper_label
from soft_hashing_benchmarking.common.descriptors import compute_descriptor_matrix, descriptor_matrix
from soft_hashing_benchmarking.common.tuning import tune_tolerance
from soft_hashing_benchmarking.common.tuning_data import generate_rattle_tuning_data

LOGGER_NAME = "structure_reclustering"
logger = logging.getLogger(LOGGER_NAME)

CATEGORIES = ("TP", "FN", "FP", "TN")
TOLERANCE_COLUMNS = ["DDA", "Ceiling"]
CONFUSION_COLUMNS = ["DDA", "Tolerance Fraction", "Tolerance", "Rattle Std", "Temperature", *CATEGORIES]
KB_EV = 8.617333262145e-5  # Boltzmann constant in eV/K


def lj_temperature(structures: list[Atoms]) -> float:
    """LJ temperature of a set of perturbed copies of one structure: ``(2/3) * std(E) / k_B`` with ASE's default
    ``LennardJones()`` (epsilon = 1 eV). Same definition as ``TwoGroupInterpolation.compute_temperature``. The
    structures are copied, so no calculator is left attached."""
    calculator = LennardJones()
    energies = []
    for structure in structures:
        structure = structure.copy()
        structure.calc = calculator
        energies.append(structure.get_potential_energy())
    return float((2 / 3) * np.std(energies) / KB_EV)


def mean_lj_temperature(rattled: list[Atoms]) -> float:
    """``lj_temperature`` of each original's rattled copies (grouped by ``info["original_structure_id"]``),
    averaged over the originals."""
    groups: dict[int, list[Atoms]] = {}
    for atoms in rattled:
        groups.setdefault(atoms.info["original_structure_id"], []).append(atoms)
    return float(np.mean([lj_temperature(group) for group in groups.values()]))


def tolerance_ceiling(dda: DuplicateDetectionAlgorithm, vectors: np.ndarray, binary_search_steps: int = 30) -> float:
    """Largest tolerance at which every row of ``vectors`` is unique.

    Raises if the binary search did not find such a tolerance (too few steps, or duplicates among ``vectors``):
    every later step depends on it.
    """
    ceiling = tune_tolerance(dda, vectors, len(vectors), threshold="loose", binary_search_steps=binary_search_steps)
    probe = dda.tuning_copy(np.asarray(vectors, dtype=float))
    probe.tolerance = ceiling
    unique = probe.get_dataset_unique_structures()
    if unique != len(vectors):
        raise ValueError(
            f"{paper_label(dda)}: no tolerance keeps all {len(vectors)} structures unique "
            f"(best {ceiling:.5g} gives {unique}). Increase binary_search_steps or check for duplicate inputs."
        )
    return ceiling


def split_reference(n_structures: int, n_removed: int, seed: int) -> np.ndarray:
    """Boolean mask over the originals: True = kept in the reference set, False = one of the ``n_removed`` dropped."""
    if not 0 <= n_removed < n_structures:
        raise ValueError(f"n_removed must be in [0, {n_structures}), got {n_removed}.")
    kept = np.ones(n_structures, dtype=bool)
    kept[np.random.default_rng(seed).choice(n_structures, size=n_removed, replace=False)] = False
    return kept


def is_duplicate(reference: DuplicateDetectionAlgorithm) -> bool:
    """Whether ``reference.input_vector`` duplicates the reference dataset, by the rule
    ``get_dataset_unique_structures`` would apply if it were appended (see the module docstring)."""
    if isinstance(reference, MultiHashing):
        # fraction of hashes where the query would be first in its bucket
        return reference.get_uniqueness_score() < reference.acceptance_threshold
    return reference.duplicate_check()


def classify_queries(
    dda: DuplicateDetectionAlgorithm,
    reference_vectors: np.ndarray,
    query_vectors: np.ndarray,
    parent_in_reference: np.ndarray,
    tolerance: float,
) -> dict[str, int]:
    """Count TP/FN/FP/TN for ``query_vectors`` checked one at a time against ``reference_vectors``.

    ``parent_in_reference[i]`` says whether query ``i``'s parent is in the reference set (so it *should* be
    flagged as a duplicate). ``dda`` is a template and is not modified.
    """
    reference = dda.tuning_copy(np.asarray(reference_vectors, dtype=float))
    reference.tolerance = float(tolerance)
    counts = dict.fromkeys(CATEGORIES, 0)
    for vector, should_be_duplicate in zip(np.asarray(query_vectors, dtype=float), parent_in_reference):
        reference.input_vector = vector
        duplicate = is_duplicate(reference)
        if should_be_duplicate:
            counts["TP" if duplicate else "FN"] += 1
        else:
            counts["FP" if duplicate else "TN"] += 1
    return counts


def run_structure_reclustering_benchmark(
    dda_dict: dict[str, DuplicateDetectionAlgorithm],
    global_descriptor,
    atoms_list: list[Atoms],
    output_dir: Path,
    rattle_stds: list[float],
    tolerance_fractions: tuple[float, ...] = (1.0, 0.5),
    n_removed: int = 10,
    n_rattled: int = 5,
    removal_seed: int = 803,
    binary_search_steps: int = 30,
    dda_bar: tqdm | None = None,
    rattle_bar: tqdm | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run steps 1-4 (module docstring) for every DDA in ``dda_dict``, tolerance fraction and rattle std.

    Returns ``(tolerances, confusion)`` DataFrames with ``TOLERANCE_COLUMNS`` / ``CONFUSION_COLUMNS``. ``DDA`` is
    the paper label (``MultiHashing_1``, ``MultiHashing_200``, ``DistanceMatrix``). The rattled structures are
    written to ``output_dir/lj38_rattled_std_<std>.xyz``.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    originals = [atoms.copy() for atoms in atoms_list]
    original_vectors = compute_descriptor_matrix(global_descriptor, originals)

    kept = split_reference(len(originals), n_removed, removal_seed)
    logger.info("Removed structures (not in the reference set): %s", np.flatnonzero(~kept).tolist())

    if dda_bar is not None:
        dda_bar.reset(total=len(dda_dict))
        dda_bar.set_description_str("DDAs (ceilings)")
    tolerances = {}
    for dda in dda_dict.values():
        label = paper_label(dda)
        tolerances[label] = tolerance_ceiling(dda, original_vectors, binary_search_steps)
        logger.info("%s: ceiling %.5g", label, tolerances[label])
        if dda_bar is not None:
            dda_bar.update(1)

    confusion_rows = []
    if rattle_bar is not None:
        rattle_bar.reset(total=len(rattle_stds))
    for rattle_std in rattle_stds:
        if rattle_bar is not None:
            rattle_bar.set_description_str(f"rattle stds ({rattle_std:g})")
        rattled = generate_rattle_tuning_data(
            global_descriptor_object=global_descriptor,
            atoms_list=originals,
            output_file_path=output_dir / f"lj38_rattled_std_{rattle_std:g}.xyz",
            number_of_rattled_strucs=n_rattled,
            rattle_std=rattle_std,
            read_output_structures=False,
        )
        query_vectors = descriptor_matrix(rattled)
        parent_in_reference = np.array([kept[atoms.info["original_structure_id"]] for atoms in rattled])
        temperature = mean_lj_temperature(rattled)
        logger.info("Rattle std %g: LJ temperature %.4g K", rattle_std, temperature)
        if dda_bar is not None:
            dda_bar.reset(total=len(dda_dict) * len(tolerance_fractions))
        for dda in dda_dict.values():
            label = paper_label(dda)
            if dda_bar is not None:
                dda_bar.set_description_str(f"DDAs ({label})")
            for fraction in tolerance_fractions:
                tolerance = fraction * tolerances[label]
                counts = classify_queries(dda, original_vectors[kept], query_vectors, parent_in_reference, tolerance)
                logger.info("%s: rattle std %g, tolerance %g x ceiling -> %s", label, rattle_std, fraction, counts)
                confusion_rows.append({
                    "DDA": label, "Tolerance Fraction": fraction, "Tolerance": tolerance,
                    "Rattle Std": rattle_std, "Temperature": temperature, **counts,
                })
                if dda_bar is not None:
                    dda_bar.update(1)
        if rattle_bar is not None:
            rattle_bar.update(1)

    return (
        pd.DataFrame(list(tolerances.items()), columns=TOLERANCE_COLUMNS),
        pd.DataFrame(confusion_rows, columns=CONFUSION_COLUMNS),
    )
