"""Bridge between ASE structures and the plain vectors deduplicate_lib works on.

Two descriptor interfaces are supported:

* paper style (``common.adv_descriptor.ADVDescriptor``): ``descriptor.structure = atoms``,
  ``descriptor.compute_descriptor()``, size in ``gd_dimensions``;
* readysetgo style (``MBTRDescriptor``, ``GlobalSOAPDescriptor``): ``set_attribute("structure", atoms)``,
  ``make_char_vec(max_distance)``, size in ``dimensions``.

Each structure's vector is stored in ``atoms.info["global_descriptor"]``; deduplicate_lib only ever sees
the stacked ``(n_structures, dimensions)`` array.
"""

import numpy as np
from ase import Atoms
from readysetgo.structure_clustering.global_descriptors.utils.format_atoms_list import (
    assign_id_and_global_descriptor_to_atoms_list,
)


def is_paper_style(global_descriptor) -> bool:
    return hasattr(global_descriptor, "compute_descriptor")


def set_descriptor_dimensions(global_descriptor, dimensions: int | None) -> None:
    """Set the vector size on either interface (``None`` = natural size, paper-style descriptors only)."""
    if is_paper_style(global_descriptor):
        global_descriptor.gd_dimensions = dimensions
    else:
        if dimensions is None:
            raise ValueError(f"{global_descriptor} needs an explicit number of dimensions.")
        global_descriptor.set_attribute("dimensions", dimensions)


def descriptor_dimensions(global_descriptor) -> int | None:
    if is_paper_style(global_descriptor):
        return global_descriptor.gd_dimensions
    return global_descriptor.dimensions


def assign_descriptors(global_descriptor, atoms_list: list[Atoms]) -> list[Atoms]:
    """Assign ``info["id"]`` and ``info["global_descriptor"]`` to every structure (in place; returns the list)."""
    if not is_paper_style(global_descriptor):
        return assign_id_and_global_descriptor_to_atoms_list(global_descriptor, atoms_list)
    for i, atoms in enumerate(atoms_list):
        atoms.info["id"] = i
        global_descriptor.structure = atoms
        atoms.info["global_descriptor"] = np.asarray(global_descriptor.compute_descriptor(), dtype=float)
    return atoms_list


def descriptor_matrix(atoms_list: list[Atoms]) -> np.ndarray:
    """Stack the already-assigned ``info["global_descriptor"]`` of each structure into a float array."""
    if not atoms_list:
        raise ValueError("Cannot build a descriptor matrix from an empty atoms list.")
    missing = [i for i, atoms in enumerate(atoms_list) if "global_descriptor" not in atoms.info]
    if missing:
        raise ValueError(f"Structures {missing[:5]}... have no global descriptor; call assign_descriptors first.")
    return np.vstack([np.asarray(atoms.info["global_descriptor"], dtype=float) for atoms in atoms_list])


def compute_descriptor_matrix(global_descriptor, atoms_list: list[Atoms]) -> np.ndarray:
    """Assign descriptors to ``atoms_list`` and return them as an array."""
    return descriptor_matrix(assign_descriptors(global_descriptor, atoms_list))
