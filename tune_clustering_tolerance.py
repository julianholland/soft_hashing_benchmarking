from tqdm import tqdm
from ase.optimize import BFGS
from ase.md.langevin import Langevin
from ase.units import fs
from ase.io import read, write
from ase import Atoms
import numpy as np
import os
from pathlib import Path

from readysetgo.structure_clustering.clustering_algorithms.hashing_clustering_algorithm import (
    HashingClusteringAlgorithm,
)


def run_md(structure, seed, name, calculator, save_traj):
    md_structure = structure.copy()
    md_structure.calc = calculator
    md_structure.info["md_seed"] = seed
    if save_traj:
        md_dir = "optimized_structures/md_trajectories"
        Path(md_dir).mkdir(parents=True, exist_ok=True)
        dyn = Langevin(
            md_structure,
            temperature_K=300,
            friction=0.02,
            timestep=0.5 * fs,
            logfile=f"{md_dir}/md_seed_{seed}_{name}.log",
            trajectory=f"{md_dir}/md_seed_{seed}_{name}.traj",
        )

    dyn.run(50)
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
    atoms_list,
    output_file_path,
    save_opt,
    number_of_rattled_strucs,
    rattle_type,
    rattle_std=0.0,
) -> "list[Atoms]":
    """
    Generates the data for tuning this data will consist of a file containing atoms,
    preferably containing structures that are similar to that of the structures you actually wish to cluster.

    """

    max_dist_list = []
    for atoms in atoms_list:
        global_descriptor_object.set_attribute("structure", atoms)
        max_distance = global_descriptor_object.get_max_possible_distance()
        max_dist_list.append(max_distance)
    max_distance = np.max(np.array(max_dist_list))

    post_opt_structures = []
    for i, atoms in tqdm(enumerate(atoms_list)):
        structure = atoms.copy()
        structure = optimize_structure(structure, calculator)
        post_rattle_structures = [structure]
        for seed in range(number_of_rattled_strucs):
            if rattle_type == "rattle":
                rattled_structure = structure.copy()
                rattled_structure.rattle(stdev=rattle_std, rng=np.random)
            else:
                rattled_structure = run_md(
                    structure, seed, name=str(i), calculator=calculator, save_traj=True
                ).copy()
                structure = optimize_structure(structure, calculator)
            post_rattle_structures.append(rattled_structure)

        for j, rattled_structure in enumerate(post_rattle_structures):
            # opt_structure=optimize_structure(md_structure, calculator)
            rattled_structure.info["id"] = i * len(post_rattle_structures) + j
            global_descriptor_object.set_attribute("structure", rattled_structure)

            rattled_structure.info["global_descriptor"] = (
                global_descriptor_object.make_char_vec(max_distance)
            )
            rattled_structure.info["original_structure_id"] = i
            post_opt_structures.append(rattled_structure)

    if save_opt:
        Path(output_file_path.parent).mkdir(exist_ok=True)
        write(
            Path(output_file_path),
            post_opt_structures,
        )

    return post_opt_structures


def tune_ct(cluster_object, atoms_list, target):
    def calculate_upper_limit_ct(atoms_list, step_size) -> float:
        cluster_object.set_attribute("tolerance", 0.0)
        cluster_object.set_attribute("atoms_list", atoms_list)
        unique_structures = target + 1
        while unique_structures > target:
            cluster_object.set_attribute(
                "tolerance", np.round(cluster_object.tolerance + step_size, decimals=6)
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
        print(
            "Final tolerance:",
            np.round(cluster_object.tolerance, decimals=6),
            "detected unique structures:",
            unique_structures,
            "target:",
            target,
        )
        return cluster_object.tolerance

    max_tol = calculate_upper_limit_ct(atoms_list, 0.0001)
    return max_tol
