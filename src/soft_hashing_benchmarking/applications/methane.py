"""Methane application: find holes in a dataset of 7.7M CH4 structures with ADV + MultiHashing.

Steps (driven by ``results/applications/methane/run_methane.py``):

1. :func:`compute_descriptor_npy`: ADV vectors for every structure, streamed from the extxyz into a ``.npy`` memmap
   (file order). :func:`write_pure_methane`: ideal tetrahedral CH4 (:func:`pure_methane`) and its ADV vector, kept in
   their own files, as the PCA reference. (:func:`lowest_energy_frame` finds the dataset's lowest-energy frame; the
   dataset is random H positions within 3 Å, so that frame is far from tetrahedral.)
2. :func:`subset_sweep`: tolerance sweep over a random subset of those vectors, up to the tolerance at which fewer
   than 5% are unique (``common.tuning.relative_tolerance_sweep``).
3. :func:`random_methane_positions` / :func:`random_methane`: a random trial CH4 (C at the origin, 4 H uniform in a
   ball, minimum pair distance).
4./5. :func:`build_reference_dda` (MultiHashing over the *full* descriptor array, out-of-core, hash tables in an on-disk
   index) and :func:`run_trials`: N trials generated, described and scored (1 - fraction of their hashes that clash)
   in independent chunks (:func:`score_trial_chunk`), in parallel worker processes, each chunk saved as it finishes so
   an interrupted run resumes. Trials are kept as arrays, never as millions of ``Atoms`` (~1.4 KB each).
6. :func:`rank_table`: trials sorted by uniqueness, most unique (most likely a hole) first.

:func:`generate_trial_structures`, :func:`score_trials` and :func:`rank_trials` do the same on ``Atoms`` lists, for
small sets.
"""

import multiprocessing
import re
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from ase import Atoms
from ase.io import iread, read, write
from deduplicate_lib.plugins.duplicate_detection_algorithms.multi_hashing import MultiHashing
from tqdm import tqdm

from soft_hashing_benchmarking.common.adv_descriptor import ADVDescriptor
from soft_hashing_benchmarking.common.dda_setup import make_dda
from soft_hashing_benchmarking.common.tuning import relative_tolerance_sweep

LOGGER_NAME = "methane"


def methane_descriptor(gd_dimensions: int = 128, max_distance: float = 10.0) -> ADVDescriptor:
    return ADVDescriptor(structure=None, max_distance=max_distance, gd_dimensions=gd_dimensions)


def descriptor_vectors(gd: ADVDescriptor, atoms_list, progress: bool = True, desc: str = "ADV descriptors") -> np.ndarray:
    """``(len(atoms_list), gd.gd_dimensions)`` ADV vectors."""
    vectors = np.empty((len(atoms_list), gd.gd_dimensions))
    for i, atoms in enumerate(tqdm(atoms_list, desc=desc, disable=not progress)):
        gd.structure = atoms
        vectors[i] = gd.compute_descriptor()
    return vectors


def count_frames(extxyz_path: Path, progress: bool = True) -> int:
    """Number of frames in an (ext)xyz file, by walking the atom-count lines (no parsing of the frames)."""
    n_frames = 0
    bar = tqdm(total=Path(extxyz_path).stat().st_size, desc="counting frames", unit="B", unit_scale=True,
               disable=not progress)
    with open(extxyz_path, "rb") as f:
        while True:
            line = f.readline()
            if not line:
                bar.update(f.tell() - bar.n)
                bar.close()
                return n_frames
            if not line.strip():
                continue
            n_atoms = int(line)
            for _ in range(n_atoms + 1):  # comment line + atom lines
                f.readline()
            n_frames += 1
            if n_frames % 10_000 == 0:
                bar.update(f.tell() - bar.n)


PURE_CH_DISTANCE = 1.09  # Å, equilibrium C-H bond length of methane


def pure_methane(ch_distance: float = PURE_CH_DISTANCE) -> Atoms:
    """Ideal tetrahedral CH4: C at the origin, the 4 H at ``ch_distance`` along alternate cube corners
    (H-C-H angles of 109.47°)."""
    corners = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)
    atoms = methane_atoms(np.vstack([np.zeros(3), ch_distance * corners]))
    atoms.info["ch_distance"] = ch_distance
    return atoms


def write_pure_methane(extxyz_path: Path, gd_dimensions: int, ch_distance: float = PURE_CH_DISTANCE) -> Path:
    """Write pure methane to ``extxyz_path`` and its ADV vector (``gd_dimensions`` wide) to
    ``<stem>_ADV_<gd_dimensions>.npy`` next to it; returns the ``.npy`` path."""
    extxyz_path = Path(extxyz_path)
    atoms = pure_methane(ch_distance)
    write(extxyz_path, atoms, format="extxyz")
    npy_path = extxyz_path.with_name(f"{extxyz_path.stem}_ADV_{gd_dimensions}.npy")
    np.save(npy_path, descriptor_vectors(methane_descriptor(gd_dimensions), [atoms], progress=False)[0])
    return npy_path


ENERGY_PATTERN = re.compile(rb"(?:^|\s)energy=([-+0-9.eE]+)")


def scan_frames(extxyz_path: Path, cache_path: Path | None = None, progress: bool = True) -> dict[str, np.ndarray]:
    """``offsets`` (byte offset of each frame's atom-count line) and ``energies`` (its ``energy=``) of every frame,
    in file order. One byte-level pass (no ASE parsing); cached as ``.npz`` at ``cache_path`` if given."""
    if cache_path is not None and Path(cache_path).exists():
        with np.load(cache_path) as cached:
            return {key: cached[key] for key in ("offsets", "energies")}
    offsets, energies = [], []
    bar = tqdm(total=Path(extxyz_path).stat().st_size, desc="scanning frames", unit="B", unit_scale=True,
               disable=not progress)
    with open(extxyz_path, "rb") as f:
        while True:
            offset = f.tell()
            line = f.readline()
            if not line:
                break
            if not line.strip():
                continue
            n_atoms = int(line)
            match = ENERGY_PATTERN.search(f.readline())
            if match is None:
                raise ValueError(f"Frame {len(offsets)} of {extxyz_path} has no energy= in its comment line.")
            offsets.append(offset)
            energies.append(float(match.group(1)))
            for _ in range(n_atoms):
                f.readline()
            if len(offsets) % 10_000 == 0:
                bar.update(f.tell() - bar.n)
        bar.update(f.tell() - bar.n)
    bar.close()
    frames = {"offsets": np.asarray(offsets, dtype=np.int64), "energies": np.asarray(energies, dtype=np.float64)}
    if cache_path is not None:
        np.savez(cache_path, **frames)
    return frames


def lowest_energy_frame(extxyz_path: Path, cache_path: Path | None = None, progress: bool = True) -> Atoms:
    """The lowest-energy frame of an extxyz dataset, from the ``energy=`` of each comment line (:func:`scan_frames`).

    Returned as a plain ``Atoms`` with ``info["frame_index"]`` (its row in the file-order descriptor ``.npy``) and
    ``info["dataset_energy"]``. If ``cache_path`` exists it is read instead of scanning; otherwise the frame is
    written there.
    """
    if cache_path is not None and Path(cache_path).exists():
        return read(cache_path)
    energies = scan_frames(extxyz_path, progress=progress)["energies"]
    if len(energies) == 0:
        raise ValueError(f"No frames in {extxyz_path}.")
    best_index = int(np.argmin(energies))
    frame = read(extxyz_path, index=best_index)
    atoms = Atoms(frame.get_chemical_symbols(), positions=frame.get_positions(), pbc=False)
    atoms.info.update(frame_index=best_index, dataset_energy=float(energies[best_index]))
    if cache_path is not None:
        write(cache_path, atoms, format="extxyz")
    return atoms


def compute_descriptor_npy(
    extxyz_path: Path, gd: ADVDescriptor, npy_path: Path, progress: bool = True, position: int = 0
) -> Path:
    """Stream ``extxyz_path`` and write each frame's descriptor (file order) to ``npy_path``.

    Written to ``<stem>.partial.npy`` first and renamed when complete, so an existing ``npy_path`` is always whole.
    """
    npy_path = Path(npy_path)
    n_frames = count_frames(extxyz_path, progress)
    partial = npy_path.with_name(npy_path.stem + ".partial.npy")
    out = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float64, shape=(n_frames, gd.gd_dimensions))
    bar = tqdm(total=n_frames, desc="ADV descriptors", disable=not progress, position=position, leave=True)
    i = 0
    for atoms in iread(extxyz_path, index=":"):
        gd.structure = atoms
        out[i] = gd.compute_descriptor()
        i += 1
        bar.update()
    bar.close()
    if i != n_frames:
        raise RuntimeError(f"Counted {n_frames} frames in {extxyz_path} but read {i}.")
    out.flush()
    del out
    partial.replace(npy_path)
    return npy_path


def subset_indices(n_total: int, subset_size: int, seed: int = 803) -> np.ndarray:
    """Sorted random subset of ``range(n_total)``; ``subset_size < 0`` or ``>= n_total`` = everything."""
    if subset_size < 0 or subset_size >= n_total:
        return np.arange(n_total)
    return np.sort(np.random.default_rng(seed).choice(n_total, size=subset_size, replace=False))


def subset_sweep(
    npy_path: Path,
    subset_size: int,
    perturbations: int,
    steps: int,
    unique_fraction: float = 0.05,
    min_relative: float = 0.01,
    start_tolerance: float = 0.01,
    seed: int = 803,
    progress: bool = True,
) -> tuple[pd.DataFrame, float]:
    """Relative tolerance sweep of MultiHashing(``perturbations``) over a random ``subset_size`` rows of ``npy_path``:
    from ``min_relative`` to 1 times the tolerance at which fewer than ``unique_fraction`` of them are unique (found
    by bracketing from ``start_tolerance``). Returns ``(sweep, max_tolerance)``."""
    vectors = np.load(npy_path, mmap_mode="r")
    subset = np.asarray(vectors[subset_indices(len(vectors), subset_size, seed)], dtype=np.float64)
    return relative_tolerance_sweep(make_dda(f"hash_{perturbations}"), subset, unique_fraction=unique_fraction,
                                    steps=steps, min_relative=min_relative, start=start_tolerance,
                                    progress=progress)


PAIRS = np.triu_indices(5, k=1)


def random_methane_positions(
    rng: np.random.Generator, max_radius: float = 3.0, min_distance: float = 0.5
) -> np.ndarray:
    """``(5, 3)`` positions of CH4 with C at the origin and 4 H uniform in a ball of radius ``max_radius``.

    A draw with any pair of atoms (C-H or H-H) closer than ``min_distance`` is rejected as a whole and redrawn,
    so the result is uniform over the allowed configurations.
    """
    while True:
        directions = rng.normal(size=(4, 3))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        radii = max_radius * rng.random(4) ** (1 / 3)
        positions = np.vstack([np.zeros(3), directions * radii[:, None]])
        if np.linalg.norm(positions[:, None] - positions[None], axis=-1)[PAIRS].min() >= min_distance:
            return positions


def methane_atoms(positions: np.ndarray) -> Atoms:
    return Atoms("CH4", positions=positions, pbc=False)


def random_methane(rng: np.random.Generator, max_radius: float = 3.0, min_distance: float = 0.5) -> Atoms:
    """:func:`random_methane_positions` as ``Atoms``."""
    return methane_atoms(random_methane_positions(rng, max_radius, min_distance))


def generate_trial_structures(
    n: int, seed: int = 803, max_radius: float = 3.0, min_distance: float = 0.5
) -> list[Atoms]:
    rng = np.random.default_rng(seed)
    return [random_methane(rng, max_radius, min_distance) for _ in range(n)]


def build_reference_dda(
    npy_path: Path, tolerance: float, perturbations: int, index_dir: Path, seed: int = 803
) -> MultiHashing:
    """MultiHashing over all rows of ``npy_path`` (out-of-core); hash tables kept and reused in ``index_dir``.

    An index is tied to one tolerance and perturbation set, so give each tolerance its own ``index_dir``.
    """
    dda = MultiHashing(
        tolerance=tolerance,
        perturbations=perturbations,
        sigma_accepatnce_threshold=1,  # (sic) deduplicate_lib spelling
        seed=seed,
        dataset=Path(npy_path),
        index_dir=Path(index_dir),
        progress=True,
    )
    dda.pre_dda_processing()  # build (or open) the index once, up front
    return dda


def score_trials(dda: MultiHashing, vectors: np.ndarray, progress: bool = True, position: int = 0) -> np.ndarray:
    """Uniqueness score of each vector against ``dda``'s dataset: 1 - (clashing hashes / perturbations)."""
    scores = np.empty(len(vectors))
    for i, vector in enumerate(tqdm(vectors, desc="scoring trials", disable=not progress, position=position)):
        dda.input_vector = np.asarray(vector, dtype=np.float64)
        scores[i] = dda.get_uniqueness_score()
    return scores


_REFERENCE_DDA: MultiHashing | None = None  # set by run_trials; forked workers inherit it, index already open


def chunk_rng(seed: int, chunk_index: int) -> np.random.Generator:
    """The random stream of one chunk: independent of the chunk size of other chunks and of the worker count."""
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(chunk_index,)))


def score_trial_chunk(
    chunk_index: int,
    size: int,
    seed: int,
    max_radius: float,
    min_distance: float,
    gd_dimensions: int,
    dda: MultiHashing | None = None,
) -> dict[str, np.ndarray]:
    """``size`` trials of chunk ``chunk_index``: their ``positions`` (size, 5, 3), ADV ``vectors`` and uniqueness
    ``scores`` against ``dda`` (default: the reference set by :func:`run_trials`)."""
    dda = dda if dda is not None else _REFERENCE_DDA
    rng = chunk_rng(seed, chunk_index)
    positions = np.array([random_methane_positions(rng, max_radius, min_distance) for _ in range(size)])
    gd = methane_descriptor(gd_dimensions)
    atoms = methane_atoms(positions[0]) if size else None
    vectors = np.empty((size, gd_dimensions))
    for i, position in enumerate(positions):
        atoms.positions = position
        gd.structure = atoms
        vectors[i] = gd.compute_descriptor()
    scores = score_trials(dda, vectors, progress=False)
    return {"positions": positions, "vectors": vectors, "scores": scores}


def trial_chunk_sizes(n_trials: int, chunk_size: int) -> list[int]:
    return [min(chunk_size, n_trials - start) for start in range(0, n_trials, chunk_size)]


def trial_chunk_path(chunk_dir: Path, chunk_index: int) -> Path:
    return Path(chunk_dir) / f"chunk_{chunk_index:05d}.npz"


def run_trials(
    dda: MultiHashing,
    chunk_dir: Path,
    n_trials: int,
    chunk_size: int = 50_000,
    seed: int = 803,
    max_radius: float = 3.0,
    min_distance: float = 0.5,
    gd_dimensions: int = 64,
    workers: int = 1,
    progress: bool = True,
) -> Path:
    """Generate, describe and score ``n_trials`` trials in chunks of ``chunk_size`` against ``dda``, writing each
    chunk to ``chunk_dir/chunk_<i>.npz`` as it finishes. Chunks already there are skipped, so a rerun resumes.

    ``workers > 1`` runs chunks in forked processes, which inherit the opened ``dda`` (its on-disk index is only read).
    Results depend on ``seed`` and ``chunk_size`` only, not on ``workers``; keep one ``chunk_dir`` per setting.
    """
    global _REFERENCE_DDA
    chunk_dir = Path(chunk_dir)
    chunk_dir.mkdir(parents=True, exist_ok=True)
    sizes = trial_chunk_sizes(n_trials, chunk_size)
    todo = [i for i in range(len(sizes)) if not trial_chunk_path(chunk_dir, i).exists()]
    bar = tqdm(total=n_trials, initial=n_trials - sum(sizes[i] for i in todo), desc="trials (generate, ADV, score)",
               unit="trial", unit_scale=True, disable=not progress)

    def save(index: int, chunk: dict[str, np.ndarray]) -> None:
        path = trial_chunk_path(chunk_dir, index)
        partial = path.with_name(path.stem + ".partial.npz")
        np.savez(partial, **chunk)
        partial.replace(path)
        bar.update(sizes[index])

    args = (seed, max_radius, min_distance, gd_dimensions)
    _REFERENCE_DDA = dda
    try:
        if workers <= 1:
            for i in todo:
                save(i, score_trial_chunk(i, sizes[i], *args))
        else:
            with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as pool:
                futures = {pool.submit(score_trial_chunk, i, sizes[i], *args): i for i in todo}
                for future in as_completed(futures):
                    save(futures[future], future.result())
    finally:
        _REFERENCE_DDA = None
        bar.close()
    return chunk_dir


def load_trial_chunks(chunk_dir: Path, n_trials: int, chunk_size: int) -> dict[str, np.ndarray]:
    """All chunks of :func:`run_trials`, concatenated in trial order (``positions``, ``vectors``, ``scores``)."""
    parts = [np.load(trial_chunk_path(chunk_dir, i)) for i in range(len(trial_chunk_sizes(n_trials, chunk_size)))]
    return {key: np.concatenate([part[key] for part in parts]) for key in ("positions", "vectors", "scores")}


def rank_table(scores: np.ndarray) -> pd.DataFrame:
    """Trials sorted by uniqueness score, most unique first (stable for ties): ``Rank``, ``Trial`` (index into
    ``scores``), ``Uniqueness Score``, ``Clash Percentage``."""
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(-scores, kind="stable")
    return pd.DataFrame({
        "Rank": np.arange(1, len(order) + 1),
        "Trial": order,
        "Uniqueness Score": scores[order],
        "Clash Percentage": np.round(100 * (1 - scores[order]), 10),
    })


def ranked_atoms(positions: np.ndarray, table: pd.DataFrame, n: int) -> list[Atoms]:
    """The ``n`` most unique trials, most unique first (``table`` from :func:`rank_table`), as ``Atoms`` with
    ``trial``, ``uniqueness_score``, ``clash_percentage`` in ``atoms.info``."""
    return [_ranked_atoms(positions[trial], trial, score, clash)
            for trial, score, clash in _ranked_rows(table.head(n))]


def _ranked_rows(table: pd.DataFrame):
    return zip(table["Trial"].to_numpy(), table["Uniqueness Score"].to_numpy(), table["Clash Percentage"].to_numpy())


def _ranked_atoms(positions_or_atoms, trial, score, clash) -> Atoms:
    atoms = positions_or_atoms.copy() if isinstance(positions_or_atoms, Atoms) else methane_atoms(positions_or_atoms)
    atoms.info.update(trial=int(trial), uniqueness_score=float(score), clash_percentage=float(clash))
    return atoms


def rank_trials(atoms_list: list[Atoms], scores: np.ndarray) -> tuple[pd.DataFrame, list[Atoms]]:
    """Trials sorted by uniqueness score, most unique first (stable for ties).

    Returns a table (``Rank``, ``Trial`` = index in ``atoms_list``, ``Uniqueness Score``, ``Clash Percentage``) and
    the sorted structures, each carrying ``uniqueness_score``, ``clash_percentage`` and ``trial`` in ``atoms.info``.
    """
    table = rank_table(scores)
    return table, [_ranked_atoms(atoms_list[trial], trial, score, clash) for trial, score, clash in _ranked_rows(table)]


def ask_tolerance(input_fn: Callable[[str], str] = input, prompt: str | None = None) -> float:
    """Ask until the answer is a positive float."""
    prompt = prompt or "Look at the sweep plot and enter a scoring tolerance: "
    while True:
        answer = input_fn(prompt).strip()
        try:
            tolerance = float(answer)
        except ValueError:
            print(f"{answer!r} is not a number.")
            continue
        if np.isfinite(tolerance) and tolerance > 0:
            return tolerance
        print("The tolerance must be a positive number.")
