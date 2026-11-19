"""C-VII application: find duplicates in a real dataset of C24 structures (data/C-VII/10GPa/*.res).

Extracted from legacy/notebooks/c-vii_processing.ipynb.
"""

from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read
from deduplicate_lib.plugins.duplicate_detection_algorithms.multi_hashing import MultiHashing

from soft_hashing_benchmarking.common.adv_descriptor import ADVDescriptor
from soft_hashing_benchmarking.common.paths import DATA_DIR

C_VII_DIR = DATA_DIR / "C-VII" / "10GPa"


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


def make_default_descriptor(dimensions: int = 128) -> ADVDescriptor:
    """ADV descriptor used for the C-VII study (same settings as multi_hash_paper_data's c-vii_probe)."""
    return ADVDescriptor(structure=None, max_distance=10.0, gd_dimensions=dimensions)


def make_default_dda(perturbations: int = 200, sigma_acceptance_threshold: int = 1) -> MultiHashing:
    """Multi-hash DDA template used for the C-VII study (tolerance is tuned later)."""
    return MultiHashing(
        tolerance=0.5,
        perturbations=perturbations,
        sigma_accepatnce_threshold=sigma_acceptance_threshold,  # (sic) deduplicate_lib spelling
        max_vector_array_size=1,  # template only; sized per use via tuning_copy()
    )
