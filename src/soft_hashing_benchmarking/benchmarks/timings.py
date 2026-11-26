"""Timings benchmark: how fast (and with how much memory) structures can be added to a growing dataset.

Uses deduplicate_lib's streaming API: for each new structure, ``duplicate_check()`` against the
dataset, then ``add_input_vector_to_dda()``. Descriptor computation is done up front and is not timed.
Plotting lives in :mod:`soft_hashing_benchmarking.plotting.timings`.

MultiHashing is flushed after every batch, *inside* the timed region: each batch is "add ``step_size`` vectors,
then persist them". For in-memory MultiHashing a flush merges the batch's new hashes into the sorted tables; for the
hybrid-storage MultiHashing (``hash_index_<N>``, tables in an on-disk index) it writes the tables and fsyncs them.
Without timing it, the hybrid would never touch the disk in the timed region (deduplicate_lib only commits an index
on its own after ~``memory_limit / 400`` pending hashes), and the in-memory merges would go unmeasured too.

``hybrid_flush_every`` (vectors) sets how often the hybrid saves its index instead: each save writes one delta
segment file per perturbation (200 files for N=200), and every lookup then prefetches each segment, so saving after
every small batch makes it several times slower than MH. In use, an index is saved after many additions, not after
every few hundred, so the hybrid flushes once every ``hybrid_flush_every`` vectors (rounded up to whole batches) and
after the last batch; that flush's cost is still inside the timed region of its batch. ``None`` = every batch.

``index_fsync`` sets deduplicate_lib's ``hash_index.FSYNC`` for the run (restored afterwards). With it off, index
files are written but not forced to disk at each flush (the OS writes them out in the background), so the hybrid's
timings measure its storage and file handling, not the filesystem's fsync latency (large on btrfs).
"""

import contextlib
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
from ase import Atoms
from deduplicate_lib.core import hash_index
from deduplicate_lib.core.duplicate_detection_algorithm import DuplicateDetectionAlgorithm
from deduplicate_lib.plugins.duplicate_detection_algorithms.multi_hashing import MultiHashing
from tqdm import tqdm

from soft_hashing_benchmarking.common.dda_setup import uses_storage_index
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
    """Bytes of the structure the DDA grows per vector: hash tables (base tables, the hybrid's delta segments and any
    hashes still pending a flush, 8 bytes each) + unique counts for MultiHashing (for the hybrid-storage variant the
    tables are on disk, memory-mapped), the filled n x n part of the distance matrix otherwise."""
    if isinstance(dda, MultiHashing):
        tables = sum(t.nbytes for t in dda.sorted_hashes)
        deltas = 8 * sum(len(d) for segments in dda._delta_hashes for d in segments)
        return int(tables + deltas + 8 * dda._pending_total + dda.unique_counts[: dda.vector_count].nbytes)
    return int(dda.get_filled_distance_matrix().nbytes)


@contextlib.contextmanager
def index_fsync_setting(enabled: bool):
    """Temporarily set whether deduplicate_lib fsyncs hash-index files on commit."""
    previous = hash_index.FSYNC
    hash_index.FSYNC = enabled
    try:
        yield
    finally:
        hash_index.FSYNC = previous


def time_dda(
    template: DuplicateDetectionAlgorithm,
    vectors: np.ndarray,
    step_size: int = 10,
    index_root: Path | None = None,
    hybrid_flush_every: int | None = None,
) -> tuple[dict[int, float], dict[int, int]]:
    """Stream ``vectors`` into a fresh copy of ``template``, timing each batch of ``step_size``.

    Returns ``(timings, memory)`` keyed by dataset size: mean seconds per structure (duplicate check +
    append, plus the batch's ``flush()`` for MultiHashing) in that batch, and bytes held by the DDA's growing data
    structure. A hybrid-storage template gets a fresh index directory under ``index_root`` (default: a temporary
    directory), deleted afterwards. Its location matters: the timings include writing and fsyncing the index.
    It is flushed only every ``hybrid_flush_every`` vectors (and after the last batch); ``None`` = every batch.
    """
    dda = template.tuning_copy(np.empty((0, vectors.shape[1])))  # empty, same settings
    dda.max_vector_array_size = len(vectors)  # preallocate for the whole run (set before the first append)
    index_dir = None
    if uses_storage_index(template):  # tuning_copy() drops index_dir
        if index_root is not None:
            Path(index_root).mkdir(parents=True, exist_ok=True)
        index_dir = Path(tempfile.mkdtemp(prefix="hash_index_", dir=index_root))
        dda.index_dir = index_dir
    flush = isinstance(dda, MultiHashing)
    flush_every = hybrid_flush_every if (index_dir is not None and hybrid_flush_every) else step_size
    last_flush = 0

    timings: dict[int, float] = {}
    memory: dict[int, int] = {}
    try:
        for end in tqdm(range(step_size, len(vectors) + 1, step_size)):
            batch = vectors[end - step_size : end]
            start_time = time.perf_counter()
            for vector in batch:
                dda.input_vector = vector
                dda.duplicate_check()
                dda.add_input_vector_to_dda()
            if flush and (end - last_flush >= flush_every or end + step_size > len(vectors)):
                dda.flush()  # merge (or, with an index, write) the pending hashes: part of the timed cost
                last_flush = end
            per_structure = (time.perf_counter() - start_time) / step_size
            timings[dda.vector_count] = per_structure
            memory[dda.vector_count] = data_structure_bytes(dda)
    finally:
        if index_dir is not None:
            dda.sorted_hashes = None  # release the memory-mapped tables before deleting their files
            shutil.rmtree(index_dir, ignore_errors=True)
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
    index_root: Path | None = None,
    index_fsync: bool = True,
    hybrid_flush_every: int | None = None,
) -> tuple[dict[str, dict[int, float]], dict[str, dict[int, int]]]:
    """Time every DDA in ``dda_dict`` (at ``tolerance``) on the same random dataset.

    ``index_root``: where hybrid-storage MultiHashing runs keep their (temporary) index directories.
    ``index_fsync``: whether those indexes fsync their files on every flush (see module docstring).
    ``hybrid_flush_every``: vectors between those indexes' saves (``None`` = every batch).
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
        with index_fsync_setting(index_fsync):
            timings_by_dda[name], memory_by_dda[name] = time_dda(template, vectors, step_size=step_size,
                                                                 index_root=index_root,
                                                                 hybrid_flush_every=hybrid_flush_every)
    return timings_by_dda, memory_by_dda


def scaling_factors(results_by_dda: dict[str, dict[int, float]]) -> dict[str, dict[str, float]]:
    """Ratio of value at 2N vs N for every N where both were measured (2 means linear scaling)."""
    factors: dict[str, dict[str, float]] = {}
    for name, results in results_by_dda.items():
        factors[name] = {
            f"{n}:{2 * n}": results[2 * n] / results[n] for n in results if 2 * n in results
        }
    return factors
