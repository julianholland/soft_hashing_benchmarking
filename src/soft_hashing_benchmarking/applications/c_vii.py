"""C-VII application: find duplicates in a real dataset of C24 structures (data/C-VII/10GPa/*.res).

Extracted from legacy/notebooks/c-vii_processing.ipynb. For each chosen global descriptor (GD) and duplicate
detection algorithm (DDA):

1. tune the tolerance on a subset (rattled copies of it must collapse back to the subset), with
   ``tune_tolerance`` on rattled structures generated once per GD;
2. find the pair's sweep maximum, the tolerance at which fewer than ``unique_fraction`` (5%) of the full dataset
   (plus one deliberate duplicate) is left unique, and sweep from ``min_relative`` to 1 times it, recording unique
   structures / new eliminations at each step (``common.tuning.relative_tolerance_sweep``).

Descriptors and DDAs differ widely in their tolerance scales, so each pair is swept over its own range and the plot
(``plotting.c_vii``) puts tolerance / that pair's sweep maximum on the x-axis.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from ase import Atoms
from ase.io import read
from deduplicate_lib.plugins.duplicate_detection_algorithms.multi_hashing import MultiHashing

from soft_hashing_benchmarking.common.adv_descriptor import ADVDescriptor
from soft_hashing_benchmarking.common.dda_setup import make_dda, paper_label
from soft_hashing_benchmarking.common.descriptors import (
    compute_descriptor_matrix,
    descriptor_matrix,
    set_descriptor_dimensions,
)
from soft_hashing_benchmarking.common.paths import DATA_DIR
from soft_hashing_benchmarking.common.tuning import relative_tolerance_sweep, tune_tolerance
from soft_hashing_benchmarking.common.tuning_data import generate_rattle_tuning_data

C_VII_DIR = DATA_DIR / "C-VII" / "10GPa"
LOGGER_NAME = "c_vii"
GLOBAL_DESCRIPTORS = ("ADV", "MBTR", "GlobalSOAP")
# GLOBAL_DESCRIPTORS = ["ADV"]
ALGORITHMS = ("hash_1", "hash_200", "distance_matrix")  # SH, MH, DM
TOLERANCES_CSV = "tolerances.csv"

log = logging.getLogger(LOGGER_NAME)


def load_c24_structures(
    seed: int = 803, number_of_structures: int = 100, data_dir: Path = C_VII_DIR
) -> list[Atoms]:
    """Read a random subset of the C-VII ``.res`` files. ``number_of_structures < 0`` reads all of them."""
    res_files = sorted(Path(data_dir).glob("*.res"))
    if number_of_structures < 0:
        number_of_structures = len(res_files)
    rng = np.random.default_rng(seed)
    subset = rng.choice(len(res_files), size=number_of_structures, replace=False)
    return [read(res_files[i]) for i in subset]


def make_global_descriptor(name: str, dimensions: int = 128):
    """``ADV`` (as in multi_hash_paper_data's c-vii_probe), ``MBTR`` or ``GlobalSOAP`` (readysetgo; species and
    periodicity are taken from each structure), all ``dimensions`` long."""
    if name == "ADV":
        return ADVDescriptor(structure=None, max_distance=10.0, gd_dimensions=dimensions)
    if name == "MBTR":
        from readysetgo.structure_clustering.global_descriptors.mbtr_descriptor import MBTRDescriptor

        gd = MBTRDescriptor()
    elif name == "GlobalSOAP":
        from readysetgo.structure_clustering.global_descriptors.global_soap_descriptor import GlobalSOAPDescriptor

        gd = GlobalSOAPDescriptor()
    else:
        raise ValueError(f"Unknown global descriptor {name!r}; choose from {GLOBAL_DESCRIPTORS}.")
    set_descriptor_dimensions(gd, dimensions)
    return gd


def make_default_descriptor(dimensions: int = 128) -> ADVDescriptor:
    """ADV descriptor used for the C-VII study (same settings as multi_hash_paper_data's c-vii_probe)."""
    return make_global_descriptor("ADV", dimensions)


def make_default_dda(perturbations: int = 200, sigma_acceptance_threshold: int = 1) -> MultiHashing:
    """Multi-hash DDA template used for the C-VII study (tolerance is tuned later)."""
    return make_dda(f"hash_{perturbations}", tolerance=0.5, sigma_acceptance_threshold=sigma_acceptance_threshold,
                    max_vector_array_size=1)


def sweep_csv_path(output_dir: Path, descriptor: str, dda) -> Path:
    """``<output_dir>/<descriptor>/tolerance_probe_results_<MultiHashing_N|DistanceMatrix>.csv``."""
    return Path(output_dir) / descriptor / f"tolerance_probe_results_{paper_label(dda)}.csv"


def run_c_vii(
    output_dir: Path,
    global_descriptors: tuple[str, ...] = GLOBAL_DESCRIPTORS,
    algorithms: tuple[str, ...] = ALGORITHMS,
    tuning_structures: int = 100,
    sweep_structures: int = -1,
    sweep_steps: int = 30,
    unique_fraction: float = 0.05,
    min_relative: float = 0.01,
    binary_search_steps: int = 20,
    dimensions: int = 128,
    rattle_std: float = 0.001,
    rattled_copies: int = 5,
    sigma_acceptance_threshold: int = 1,
    seed: int = 803,
) -> pd.DataFrame:
    """Tune and sweep every (descriptor, DDA) pair; writes the sweep CSVs and ``tolerances.csv`` (Descriptor, DDA,
    Tuned Tolerance, Unique In Tuning Set, Sweep Max Tolerance) and returns the latter."""
    output_dir = Path(output_dir)
    tuning_atoms = load_c24_structures(seed=seed, number_of_structures=tuning_structures)
    sweep_atoms = load_c24_structures(seed=seed, number_of_structures=sweep_structures)
    sweep_atoms = sweep_atoms + [sweep_atoms[0].copy()]  # one known duplicate as a sanity check
    rows = []
    for descriptor in global_descriptors:
        gd = make_global_descriptor(descriptor, dimensions)
        gd_dir = output_dir / descriptor
        gd_dir.mkdir(parents=True, exist_ok=True)
        settings = f"{dimensions}d_seed{seed}"

        def rattled_matrix():
            return descriptor_matrix(generate_rattle_tuning_data(
                global_descriptor_object=gd, atoms_list=[a.copy() for a in tuning_atoms],
                output_file_path=gd_dir / "c24_rattled_structures.xyz", number_of_rattled_strucs=rattled_copies,
                rattle_std=rattle_std, read_output_structures=False,
            ))

        rattled_vectors = cached_matrix(
            gd_dir / f"tuning_vectors_{settings}_n{len(tuning_atoms)}x{rattled_copies}_std{rattle_std:g}.npy",
            rattled_matrix,
        )
        sweep_vectors = cached_matrix(
            gd_dir / f"sweep_vectors_{settings}_n{len(sweep_atoms)}.npy",
            lambda: compute_descriptor_matrix(gd, [a.copy() for a in sweep_atoms]),
        )
        log.info("%s: %d tuning structures (%d rattled), %d sweep structures", descriptor, len(tuning_atoms),
                 len(rattled_vectors), len(sweep_vectors))
        for algorithm in algorithms:
            dda = make_dda(algorithm, sigma_acceptance_threshold=sigma_acceptance_threshold)
            tuned = tune_tolerance(dda, rattled_vectors, target_unique_vectors=len(tuning_atoms),
                                   threshold="average", binary_search_steps=binary_search_steps)
            dda.tolerance = tuned
            unique_in_tuning = dda.tuning_copy(rattled_vectors).get_dataset_unique_structures()
            log.info("%s / %s: tuned tolerance %.6g (%d unique of %d rattled, target %d)", descriptor,
                     paper_label(dda), tuned, unique_in_tuning, len(rattled_vectors), len(tuning_atoms))
            sweep, max_tolerance = relative_tolerance_sweep(
                dda, sweep_vectors, unique_fraction=unique_fraction, steps=sweep_steps, min_relative=min_relative,
                start=tuned,
            )
            log.info("%s / %s: under %.0f%% unique from tolerance %.6g (%.3g x tuned)", descriptor, paper_label(dda),
                     100 * unique_fraction, max_tolerance, max_tolerance / tuned)
            sweep.to_csv(sweep_csv_path(output_dir, descriptor, dda), index=False)
            rows.append({"Descriptor": descriptor, "DDA": paper_label(dda), "Tuned Tolerance": tuned,
                         "Unique In Tuning Set": int(unique_in_tuning), "Sweep Max Tolerance": max_tolerance})
            write_tolerances(output_dir, rows[-1])  # after each pair, so a partial run can be plotted
    return pd.DataFrame(rows)


def cached_matrix(path: Path, compute) -> np.ndarray:
    """Descriptor matrix from ``path`` if it exists, else ``compute()`` saved there (MBTR takes ~3 s per periodic
    C24 structure, ~9 h for the dataset, so a run with other DDAs reuses it). The name encodes the settings."""
    path = Path(path)
    if path.exists():
        log.info("Reusing descriptors %s", path.name)
        return np.load(path)
    matrix = compute()
    np.save(path, matrix)
    return matrix


def write_tolerances(output_dir: Path, row: dict) -> None:
    """Add (or replace) one pair's row in ``tolerances.csv``, keeping the pairs of earlier runs."""
    path = Path(output_dir) / TOLERANCES_CSV
    table = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=list(row))
    same = (table["Descriptor"] == row["Descriptor"]) & (table["DDA"] == row["DDA"])
    table = pd.concat([table[~same], pd.DataFrame([row])], ignore_index=True)
    table.to_csv(path, index=False)


def read_tolerances(output_dir: Path) -> pd.DataFrame:
    path = Path(output_dir) / TOLERANCES_CSV
    if not path.exists():
        raise FileNotFoundError(f"No {TOLERANCES_CSV} in {output_dir}; run run_c_vii.py first.")
    return pd.read_csv(path)
