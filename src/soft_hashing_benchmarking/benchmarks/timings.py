"""Timings benchmark: how fast (and with how much memory) structures can be added to a growing dataset.

Uses deduplicate_lib's streaming API: for each new structure, ``duplicate_check()`` against the
dataset, then ``add_input_vector_to_dda()``. Descriptor computation is done up front and is not timed.
Plotting lives in :mod:`soft_hashing_benchmarking.plotting.timings`.
"""

import time

import numpy as np
from ase import Atoms
from deduplicate_lib.core.duplicate_detection_algorithm import DuplicateDetectionAlgorithm
from deduplicate_lib.plugins.duplicate_detection_algorithms.multi_hashing import MultiHashing
from tqdm import tqdm

from soft_hashing_benchmarking.common.descriptors import assign_descriptors, descriptor_matrix


def _cubic_side_length(num_atoms: int, density: float, atom_mass: float = 12.011) -> float:
    """Side length (Angstrom) of a cube holding ``num_atoms`` atoms of ``atom_mass`` at ``density`` g/cm^3."""
    avogadro_number = 6.022e23
    total_mass = atom_mass * num_atoms / avogadro_number  # grams
    return (total_mass / density) ** (1 / 3) * 1e8


def create_random_structure_dataset(
    global_descriptor,
    number_of_structures: int,
    number_of_atoms: int = 5,
    density: float = 1.7,
    seed: int = 803,
) -> list[Atoms]:
    """Random periodic carbon cubes at a given density, with ids and global descriptors assigned."""
    side_length = _cubic_side_length(number_of_atoms, density)
    rng = np.random.default_rng(seed)
    structures = [
        Atoms(
            positions=rng.uniform(0, side_length, size=(number_of_atoms, 3)),
            symbols=["C"] * number_of_atoms,
            cell=[side_length] * 3,
            pbc=True,
        )
        for _ in range(number_of_structures)
    ]
    return assign_descriptors(global_descriptor, structures)


def data_structure_bytes(dda: DuplicateDetectionAlgorithm) -> int:
    """Bytes of the structure the DDA grows per vector: hash tables + unique counts for MultiHashing,
    the filled n x n part of the distance matrix otherwise."""
    if isinstance(dda, MultiHashing):
        dda.flush()  # merge pending hashes into the sorted tables
        return int(sum(t.nbytes for t in dda.sorted_hashes) + dda.unique_counts[: dda.vector_count].nbytes)
    return int(dda.get_filled_distance_matrix().nbytes)


def time_dda(
    template: DuplicateDetectionAlgorithm,
    vectors: np.ndarray,
    step_size: int = 10,
) -> tuple[dict[int, float], dict[int, int]]:
    """Stream ``vectors`` into a fresh copy of ``template``, timing each batch of ``step_size``.

    Returns ``(timings, memory)`` keyed by dataset size: mean seconds per structure (duplicate check +
    append) in that batch, and bytes held by the DDA's growing data structure.
    """
    dda = template.tuning_copy(np.empty((0, vectors.shape[1])))  # empty, same settings
    dda.max_vector_array_size = len(vectors)  # preallocate for the whole run (set before the first append)

    timings: dict[int, float] = {}
    memory: dict[int, int] = {}
    for end in tqdm(range(step_size, len(vectors) + 1, step_size)):
        batch = vectors[end - step_size : end]
        start_time = time.perf_counter()
        for vector in batch:
            dda.input_vector = vector
            dda.duplicate_check()
            dda.add_input_vector_to_dda()
        per_structure = (time.perf_counter() - start_time) / step_size
        timings[dda.vector_count] = per_structure
        memory[dda.vector_count] = data_structure_bytes(dda)
    return timings, memory


def run_timings_benchmark(
    dda_dict: dict[str, DuplicateDetectionAlgorithm],
    global_descriptor,
    step_size: int = 10,
    number_of_structures: int = 5000,
    number_of_atoms: int = 5,
    density: float = 1.6,
    seed: int = 803,
    tolerance: float = 0.01,
) -> tuple[dict[str, dict[int, float]], dict[str, dict[int, int]]]:
    """Time every DDA in ``dda_dict`` (at ``tolerance``) on the same random dataset.

    Returns ``(timings, memory)`` keyed by DDA name.
    """
    structures = create_random_structure_dataset(
        global_descriptor,
        number_of_structures=number_of_structures,
        number_of_atoms=number_of_atoms,
        density=density,
        seed=seed,
    )
    vectors = descriptor_matrix(structures)
    timings_by_dda, memory_by_dda = {}, {}
    for name, template in dda_dict.items():
        template.tolerance = tolerance
        print(f"Running timings benchmark for {name}")
        timings_by_dda[name], memory_by_dda[name] = time_dda(template, vectors, step_size=step_size)
    return timings_by_dda, memory_by_dda


def scaling_factors(results_by_dda: dict[str, dict[int, float]]) -> dict[str, dict[str, float]]:
    """Ratio of value at 2N vs N for every N where both were measured (2 means linear scaling)."""
    factors: dict[str, dict[str, float]] = {}
    for name, results in results_by_dda.items():
        factors[name] = {
            f"{n}:{2 * n}": results[2 * n] / results[n] for n in results if 2 * n in results
        }
    return factors
