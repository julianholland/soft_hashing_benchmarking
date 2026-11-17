"""C-VII application: find duplicates in a real dataset of C24 structures (data/C-VII/10GPa/*.res).

Extracted from legacy/notebooks/c-vii_processing.ipynb.
"""

from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read
from readysetgo.structure_clustering.duplicate_detection_algorithms.hashing_duplicate_detection import (
    HashingDuplicateDetection,
)
from readysetgo.structure_clustering.global_descriptors.atomic_distances_descriptor import (
    AtomicDistancesDescriptor,
)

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


def make_default_dda(
    dimensions: int = 128, perturbations: int = 200, acceptance_rate: float = 0.5
) -> HashingDuplicateDetection:
    """The AtomicDistances + multi-hash combination used for the C-VII study."""
    gd_object = AtomicDistancesDescriptor()
    gd_object.set_attribute("dimensions", dimensions)
    dda_object = HashingDuplicateDetection(
        tolerance=0.5,  # placeholder, tuned later
        atoms_list=[],
        global_descriptor_object=gd_object,
    )
    dda_object.set_attribute("perturbations", perturbations)
    dda_object.set_attribute("acceptance_rate", acceptance_rate)
    return dda_object
