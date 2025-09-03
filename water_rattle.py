import glob
from ase.io import read, write
from tqdm import tqdm
from pathlib import Path
from utils import run_clustering_on_atoms_list
from tune_clustering_tolerance import tune_ct, generate_tuning_data
from ase.calculators.emt import EMT
from readysetgo.structure_clustering.global_descriptors.atomic_distances_descriptor import (
    AtomicDistancesDescriptor,
)

def read_water_rattle_data(structure_dir, global_descriptor):
    new_atoms_lol = []
    total_rattles = Path.glob(Path(structure_dir), "H2O_rattle_*.extxyz")
    print('reading water rattle data...')
    for j in tqdm(range(len(list(total_rattles))), disable=False):
    # for j in tqdm(range(94, 99), disable=False):
        atoms_list = read(Path(structure_dir, f"H2O_rattle_{j}.extxyz"), ":")
        global_descriptor.set_attribute(
            'structure', atoms_list[0]
        )
        max_distance = global_descriptor.get_max_possible_distance()
        new_atoms_list = []
        i = 0
        for atoms in atoms_list:
            new_atoms = atoms.copy()
            global_descriptor.set_attribute('structure', new_atoms)
            new_atoms.info["global_descriptor"] = global_descriptor.make_char_vec(max_distance)
            new_atoms.info["id"] = i
            i += 1
            new_atoms_list.append(new_atoms)
        new_atoms_lol.append(new_atoms_list)
    return new_atoms_lol

def run_water_rattle_benchmark(new_atoms_lol, cluster_object):

    unique_structure_num_list=[]
    print(f'{cluster_object.__str__()} running water rattle benchmark...')
    for atoms_list in tqdm(new_atoms_lol):
        cluster_object.set_attribute('atoms_list', atoms_list)
        unique_structures=run_clustering_on_atoms_list(atoms_list, cluster_object)
        unique_structure_num_list.append(unique_structures)

    return unique_structure_num_list