from tqdm import tqdm
from ase.optimize import BFGS
from ase.md.langevin import Langevin
from ase.units import fs
from ase.io import read, write
import numpy as np
import os
from pathlib import Path

from readysetgo.structure_clustering.clustering_algorithms.hashing_clustering_algorithm import (
    HashingClusteringAlgorithm,
)


def run_md(structure, seed, name, calculator, save_traj):
    md_structure=structure.copy()
    md_structure.calc = calculator
    md_structure.info["md_seed"] = seed
    if save_traj:
        md_dir = "optimized_structures/md_trajectories"
        Path(md_dir).mkdir(parents=True, exist_ok=True)
        dyn = Langevin(
            md_structure,
            temperature_K=5,
            friction=0.02,
            timestep=0.5 * fs,
            logfile=f"{md_dir}/md_seed_{seed}_{name}.log",
            trajectory=f"{md_dir}/md_seed_{seed}_{name}.traj",
        )

    dyn.run(20)
    return md_structure

def optimize_structure(structure, calculator):
    opt_structure = structure.copy()
    opt_structure.calc = calculator
    opt = BFGS(opt_structure, logfile=None)
    opt.run(fmax=0.05)
    
    return opt_structure

def generate_tuning_data(
    global_descriptor_object,
    calculator,
    input_filename,
    output_dirname,
    save_opt,
    number_of_md,
) -> list:
    """
    Generates the data for tuning this data will consist of a file containing atoms,
    preferably containing structures that are similar to that of the structures you actually wish to cluster.

    """
    atoms_list = read(input_filename, ":")

    global_descriptor_object.set_attribute("structure", atoms_list[0])
    max_distance = global_descriptor_object.get_max_possible_distance()
    post_opt_structures = []
    for i, atoms in tqdm(enumerate(atoms_list)):
        structure = atoms.copy()
        # structure = optimize_structure(structure, calculator)
        post_md_structures = [structure]
        for seed in range(number_of_md):
            post_md_structures.append(
                run_md(structure, seed, name=str(i), calculator=calculator, save_traj=True).copy()
            )

        # locally optimize structures
        
        for j, md_structure in enumerate(post_md_structures):
            # opt_structure=optimize_structure(md_structure, calculator)
            md_structure.info["id"] = (i * len(post_md_structures) + j)
            global_descriptor_object.set_attribute("structure", md_structure)

            md_structure.info["global_descriptor"] = (
                global_descriptor_object.make_char_vec(max_distance)
            )
            md_structure.info["original_structure_id"] = i
            md_structure.info["original_file"] = Path(input_filename).stem
            post_opt_structures.append(md_structure)

    if save_opt:
        Path(output_dirname).mkdir(exist_ok=True)
        write(
            Path(output_dirname, f"{Path(input_filename).stem}_{number_of_md}MD.extxyz"),
            post_opt_structures,
        )

    return post_opt_structures

def tune_ct(
    cluster_object,
    atoms_list,
    target
):
    def calculate_upper_limit_ct(atoms_list, step_size) -> float:
        cluster_object.set_attribute("tolerance", 0.0)
        cluster_object.set_attribute("atoms_list", atoms_list)
        unique_structures = target + 1
        while unique_structures > target:
            cluster_object.set_attribute(
                "tolerance", cluster_object.tolerance + step_size
            )
            group_dict = cluster_object.group()
            if isinstance(cluster_object, HashingClusteringAlgorithm):
                unique_structures = np.mean([len(v) for v in group_dict.values()])
            else:
                unique_structures = len(group_dict)
            
            print(
                f"tolerance: {np.round(cluster_object.tolerance, decimals=6)}, detected unique structures: {unique_structures}, target: {target}",
                " " * 50,
                end="\r",
            )
        print('Final tolerance:', np.round(cluster_object.tolerance, decimals=6), 'detected unique structures:', unique_structures, 'target:', target)
        return cluster_object.tolerance

    max_tol = calculate_upper_limit_ct(atoms_list, 0.0001)
    return max_tol
