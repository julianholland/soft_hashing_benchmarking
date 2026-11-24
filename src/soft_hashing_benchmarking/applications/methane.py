"""Methane application: find holes in a dataset of 7.7M CH4 structures with ADV + MultiHashing.

Steps (driven by ``results/applications/methane/run_methane.py``):

1. :func:`compute_descriptor_npy`: ADV vectors for every structure, streamed from the extxyz into a ``.npy`` memmap
   (file order). :func:`lowest_energy_frame` finds pure methane (the lowest-energy frame) as a PCA reference.
2. :func:`subset_sweep`: tolerance sweep over a random subset of those vectors, up to the tolerance at which fewer
   than 5% are unique (``common.tuning.relative_tolerance_sweep``).
3. :func:`random_methane`: a random trial CH4 (C at the origin, 4 H uniform in a ball, minimum pair distance).
4. :func:`generate_trial_structures`: N such trials.
5. :func:`build_reference_dda` + :func:`score_trials`: MultiHashing over the *full* descriptor array (out-of-core,
   hash tables in an on-disk index) and each trial's uniqueness score, 1 - fraction of its hashes that clash.
6. :func:`rank_trials`: trials sorted by uniqueness, most unique (most likely a hole) first.
"""

import re
from collections.abc import Callable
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


ENERGY_PATTERN = re.compile(rb"(?:^|\s)energy=([-+0-9.eE]+)")


def lowest_energy_frame(extxyz_path: Path, cache_path: Path | None = None, progress: bool = True) -> Atoms:
    """The lowest-energy frame of an extxyz dataset ("pure" methane), from the ``energy=`` of each comment line.

    One byte-level pass (no ASE parsing), then only that frame is read. Returned as a plain ``Atoms`` with
    ``info["frame_index"]`` (its row in the file-order descriptor ``.npy``) and ``info["dataset_energy"]``.
    If ``cache_path`` exists it is read instead of scanning; otherwise the frame is written there.
    """
    if cache_path is not None and Path(cache_path).exists():
        return read(cache_path)
    best_index, best_energy, n_frames = -1, np.inf, 0
    bar = tqdm(total=Path(extxyz_path).stat().st_size, desc="finding lowest energy", unit="B", unit_scale=True,
               disable=not progress)
    with open(extxyz_path, "rb") as f:
        while True:
            line = f.readline()
            if not line:
                break
            if not line.strip():
                continue
            n_atoms = int(line)
            match = ENERGY_PATTERN.search(f.readline())
            if match is None:
                raise ValueError(f"Frame {n_frames} of {extxyz_path} has no energy= in its comment line.")
            energy = float(match.group(1))
            if energy < best_energy:
                best_index, best_energy = n_frames, energy
            for _ in range(n_atoms):
                f.readline()
            n_frames += 1
            if n_frames % 10_000 == 0:
                bar.update(f.tell() - bar.n)
        bar.update(f.tell() - bar.n)
    bar.close()
    if best_index < 0:
        raise ValueError(f"No frames in {extxyz_path}.")
    frame = read(extxyz_path, index=best_index)
    atoms = Atoms(frame.get_chemical_symbols(), positions=frame.get_positions(), pbc=False)
    atoms.info.update(frame_index=best_index, dataset_energy=best_energy)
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


def random_methane(rng: np.random.Generator, max_radius: float = 3.0, min_distance: float = 0.5) -> Atoms:
    """CH4 with C at the origin and 4 H uniform in a ball of radius ``max_radius``.

    A draw with any pair of atoms (C-H or H-H) closer than ``min_distance`` is rejected as a whole and redrawn,
    so the result is uniform over the allowed configurations.
    """
    while True:
        directions = rng.normal(size=(4, 3))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        radii = max_radius * rng.random(4) ** (1 / 3)
        positions = np.vstack([np.zeros(3), directions * radii[:, None]])
        pair_distances = np.linalg.norm(positions[:, None] - positions[None], axis=-1)[np.triu_indices(5, k=1)]
        if pair_distances.min() >= min_distance:
            return Atoms("CH4", positions=positions, pbc=False)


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


def rank_trials(atoms_list: list[Atoms], scores: np.ndarray) -> tuple[pd.DataFrame, list[Atoms]]:
    """Trials sorted by uniqueness score, most unique first (stable for ties).

    Returns a table (``Rank``, ``Trial`` = index in ``atoms_list``, ``Uniqueness Score``, ``Clash Percentage``) and
    the sorted structures, each carrying ``uniqueness_score``, ``clash_percentage`` and ``trial`` in ``atoms.info``.
    """
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(-scores, kind="stable")
    clash_percentage = np.round(100 * (1 - scores), 10)
    table = pd.DataFrame({
        "Rank": np.arange(1, len(order) + 1),
        "Trial": order,
        "Uniqueness Score": scores[order],
        "Clash Percentage": clash_percentage[order],
    })
    sorted_atoms = []
    for trial in order:
        atoms = atoms_list[trial].copy()
        atoms.info.update(trial=int(trial), uniqueness_score=float(scores[trial]),
                          clash_percentage=float(clash_percentage[trial]))
        sorted_atoms.append(atoms)
    return table, sorted_atoms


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
