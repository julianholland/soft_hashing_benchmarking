"""Felix application (prototype): demonstrate handling a high volume of structures.

Not finished yet. These helpers come from the old process_database.py / felix_processing.ipynb
prototype; the driver lives in results/applications/felix/run_felix.py. See ROADMAP.md.
"""

from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import iread
from h5py import File
from readysetgo.structure_clustering.duplicate_detection_algorithms.core import (
    DuplicateDetectionAlgorithm,
)
from readysetgo.structure_clustering.duplicate_detection_algorithms.distance_matrix_duplicate_detection import (
    DistanceMatrixDuplicateDetection,
)
from readysetgo.structure_clustering.duplicate_detection_algorithms.hashing_duplicate_detection import (
    HashingDuplicateDetection,
)
from readysetgo.structure_clustering.global_descriptors.core import GlobalDescriptor
from tqdm import tqdm

from soft_hashing_benchmarking.common.paths import DATA_DIR

FELIX_DIR = DATA_DIR / "Felix_repo"


def create_dda(
    gd_object: GlobalDescriptor,
    atoms_list: list[Atoms],
    dda_type: str = "hashing",
    perturbations: int = 200,
) -> DuplicateDetectionAlgorithm:
    if not isinstance(atoms_list, list):
        atoms_list = [atoms_list]

    if dda_type == "hashing":
        dda_object = HashingDuplicateDetection(
            tolerance=0.05,  # placeholder, tuned later
            atoms_list=atoms_list,
            global_descriptor_object=gd_object,
        )
        dda_object.set_attribute("perturbations", perturbations)
        dda_object.set_attribute("acceptance_rate", 0.5)
        return dda_object
    if dda_type == "distance_matrix":
        return DistanceMatrixDuplicateDetection(
            tolerance=0.05,
            atoms_list=atoms_list,
            global_descriptor_object=gd_object,
        )
    raise ValueError(
        f"Unsupported dda_type: {dda_type}. Supported types are 'hashing' and 'distance_matrix'."
    )


def read_atoms_list_from_xyz(path: Path) -> list[Atoms]:
    return list(iread(path, index=":"))


def save_atoms_list_as_hdf5(atoms_list: list[Atoms], output_path: Path) -> None:
    with File(output_path, "w") as hdf5_file:
        for i, atoms in tqdm(enumerate(atoms_list), total=len(atoms_list)):
            group = hdf5_file.create_group(f"structure_{i}")
            group.attrs["atomic_numbers"] = np.array(atoms.get_atomic_numbers())
            group.attrs["positions"] = atoms.positions
            group.attrs["cell"] = atoms.cell
            group.attrs["pbc"] = atoms.pbc
            group.attrs["info_values"] = [str(atoms.info[key]) for key in atoms.info]
            group.attrs["info_keys"] = [str(key) for key in atoms.info]


def fast_read_atoms_list_from_hdf5(input_path: Path) -> list[Atoms]:
    """Read structures written by :func:`save_atoms_list_as_hdf5`. ``atoms.info`` values come back as strings."""
    atoms_list = []
    with File(input_path, "r", libver="latest", swmr=True) as hdf5_file:

        def process_group(name, group):
            a = group.attrs
            info = dict(zip(a["info_keys"], a["info_values"]))
            atoms_list.append(
                Atoms(
                    numbers=a["atomic_numbers"],
                    positions=a["positions"],
                    cell=a["cell"],
                    pbc=a["pbc"],
                    info=info,
                )
            )

        hdf5_file.visititems(process_group)
    return atoms_list


def random_select_structures(
    atoms_list: list[Atoms], seed: int = 803, number_of_structures: int = 40
) -> list[Atoms]:
    if number_of_structures < 0:
        number_of_structures = len(atoms_list)
    rng = np.random.default_rng(seed)
    subset = rng.choice(len(atoms_list), size=number_of_structures, replace=False)
    return [atoms_list[i] for i in subset]
