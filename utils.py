from tqdm import tqdm
from ase import Atoms, atoms
from ase.optimize import BFGS
import numpy as np
from ase.units import mol
from readysetgo.structure_clustering.clustering_algorithms.hashing_clustering_algorithm import (
    HashingClusteringAlgorithm,
)

import pandas as pd
from pathlib import Path



def run_clustering_on_atoms_list(atoms_list, cluster_object):
    if isinstance(cluster_object, HashingClusteringAlgorithm):
        cluster_object.set_attribute("atoms_list", [])
        hashing_dict = cluster_object.create_hashing_dict()
        new_structures = 0
        for i in range(len(atoms_list)):
            new_structure, new_hashing_dict = cluster_object.add_new_atoms(
                atoms_list[i], hashing_dict
            )
            hashing_dict = new_hashing_dict
            new_structures += int(new_structure)
    else:
        cluster_object.set_attribute("global_descriptor_array", np.array([]))
        cluster_object.set_attribute("dist_mat", np.array([]))
        group_dict = cluster_object.group()
        new_structures = len(group_dict)

    return new_structures


def create_randomized_carbon(
    carbons=5, calculator=None, number_of_structures=1, density=1.0
):
    atoms_list = []
    box_side_length = (carbons * 1e-24 * mol) / density 
    for _ in tqdm(range(number_of_structures)):
        atoms = Atoms(
            f"C{carbons}",
            positions=np.random.rand(carbons, 3) * box_side_length,
            cell=np.eye(3) * box_side_length,
            pbc=True,
        )
        atoms.calc = calculator
        opt = BFGS(atoms, logfile=None)
        opt.run(fmax=0.05, steps=200)
        atoms_list.append(atoms)
    return atoms_list
