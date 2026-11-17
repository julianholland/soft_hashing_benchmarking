"""Timings benchmark: how fast (and with how much memory) structures can be added to a growing dataset.

Plain functions (no Benchmark base class). Plotting lives in
:mod:`soft_hashing_benchmarking.plotting.timings`.
"""

import time

import numpy as np
from ase import Atoms
from pympler import asizeof
from readysetgo.structure_clustering.duplicate_detection_algorithms.core import (
    DuplicateDetectionAlgorithm,
)
from readysetgo.structure_clustering.duplicate_detection_algorithms.hashing_duplicate_detection import (
    HashingDuplicateDetection,
)
from readysetgo.structure_clustering.global_descriptors.core import GlobalDescriptor
from readysetgo.structure_clustering.global_descriptors.utils.format_atoms_list import (
    assign_id_and_global_descriptor_to_atoms_list,
)
from tqdm import tqdm


def _cubic_side_length(num_atoms: int, density: float, atom_mass: float = 12.011) -> float:
    """Side length (Angstrom) of a cube holding ``num_atoms`` atoms of ``atom_mass`` at ``density`` g/cm^3."""
    avogadro_number = 6.022e23
    total_mass = atom_mass * num_atoms / avogadro_number  # grams
    return (total_mass / density) ** (1 / 3) * 1e8


def create_random_structure_dataset(
    global_descriptor: GlobalDescriptor,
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
    return assign_id_and_global_descriptor_to_atoms_list(global_descriptor, structures)


def _memory_footprint(dda: DuplicateDetectionAlgorithm) -> int:
    if isinstance(dda, HashingDuplicateDetection):
        hash_array = dda.global_descriptor_array
        return asizeof.asizeof(hash_array[hash_array != 0])
    return asizeof.asizeof(dda.dist_mat)


def time_dda(
    dda: DuplicateDetectionAlgorithm,
    structures: list[Atoms],
    step_size: int = 10,
    anomaly_threshold: float | None = 0.01,
) -> tuple[dict[int, float], dict[int, int]]:
    """Add ``structures`` to ``dda`` one at a time, timing each batch of ``step_size``.

    Returns ``(timings, memory)`` dicts keyed by the number of structures in the dataset:
    average seconds per structure in that batch, and bytes held by the DDA's growing data structure.
    For hashing DDAs, a batch averaging more than ``anomaly_threshold`` seconds per structure
    (after the first two batches) raises ``ValueError``; pass ``None`` to disable.
    """
    dataset: list[Atoms] = []
    dda.set_attribute("atoms_list", dataset)
    dda.reset_duplicate_detection(reset_indexing=False)
    dda.preinitialise_global_descriptor_array(size=int(len(structures) * 1.2))
    dataset = dda.atoms_list  # the list object the DDA actually holds

    timings: dict[int, float] = {}
    memory: dict[int, int] = {}
    for end in tqdm(range(step_size, len(structures) + 1, step_size)):
        batch = structures[end - step_size : end]
        start_time = time.perf_counter()
        for atoms in batch:
            dataset.append(atoms)
            descriptor = dda.get_input_global_descriptor(atoms)
            dda.duplicate_check(atoms, descriptor)
            dda.add_to_global_descriptor_array(atoms, descriptor)
        per_structure = (time.perf_counter() - start_time) / step_size

        if (
            anomaly_threshold is not None
            and isinstance(dda, HashingDuplicateDetection)
            and end > 2 * step_size
            and per_structure > anomaly_threshold
        ):
            raise ValueError(
                f"Anomalous timing for {dda}: {per_structure:.6f} s/structure at {len(dataset)} structures."
            )
        timings[len(dataset)] = per_structure
        memory[len(dataset)] = _memory_footprint(dda)
    return timings, memory


def run_timings_benchmark(
    dda_dict: dict[str, DuplicateDetectionAlgorithm],
    global_descriptor: GlobalDescriptor,
    step_size: int = 10,
    number_of_structures: int = 5000,
    number_of_atoms: int = 5,
    density: float = 1.6,
    seed: int = 803,
) -> tuple[dict[str, dict[int, float]], dict[str, dict[int, int]]]:
    """Time every DDA in ``dda_dict`` on the same random dataset. Returns ``(timings, memory)`` keyed by DDA name."""
    structures = create_random_structure_dataset(
        global_descriptor,
        number_of_structures=number_of_structures,
        number_of_atoms=number_of_atoms,
        density=density,
        seed=seed,
    )
    timings_by_dda, memory_by_dda = {}, {}
    for name, dda in dda_dict.items():
        dda.set_attribute("global_descriptor_object", global_descriptor)
        print(f"Running timings benchmark for {name}")
        timings_by_dda[name], memory_by_dda[name] = time_dda(dda, structures, step_size=step_size)
    return timings_by_dda, memory_by_dda


def scaling_factors(results_by_dda: dict[str, dict[int, float]]) -> dict[str, dict[str, float]]:
    """Ratio of value at 2N vs N for every N where both were measured (2 means linear scaling)."""
    factors: dict[str, dict[str, float]] = {}
    for name, results in results_by_dda.items():
        factors[name] = {
            f"{n}:{2 * n}": results[2 * n] / results[n] for n in results if 2 * n in results
        }
    return factors
