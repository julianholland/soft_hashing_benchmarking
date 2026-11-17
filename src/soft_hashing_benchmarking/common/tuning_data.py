from sys import stdout
from tqdm import tqdm
from ase.optimize import BFGS
from ase.md.langevin import Langevin
from ase.units import fs
from ase.io import read, write
from ase import Atoms
import numpy as np
import os
from pathlib import Path
from readysetgo.structure_clustering.global_descriptors.utils.format_atoms_list import (
    assign_id_and_global_descriptor_to_atoms_list,
)
from readysetgo.structure_clustering.global_descriptors.core import GlobalDescriptor
from ase.calculators.calculator import BaseCalculator

from soft_hashing_benchmarking.common.paths import DATA_DIR


def run_md(structure, seed, md_temp, name, calculator, save_traj, verbose=0):
    md_structure = structure.copy()
    md_structure.calc = calculator
    md_structure.info["md_seed"] = seed
    if verbose > 1:
        logfile = stdout
    else:
        logfile = None
    if save_traj:
        md_dir = DATA_DIR / "optimized_structures" / "md_trajectories"
        Path(md_dir).mkdir(parents=True, exist_ok=True)
        dyn = Langevin(
            md_structure,
            temperature_K=md_temp,
            friction=0.02,
            timestep=0.5 * fs,
            logfile=logfile,
            trajectory=f"{md_dir}/md_seed_{seed}_{name}.traj",
        )

    dyn.run(100)
    return md_structure


def optimize_structure(structure, calculator, fmax, verbose=0) -> Atoms | None:
    if fmax is None or fmax <= 0:
        return structure
    opt_structure = structure.copy()
    opt_structure.calc = calculator
    if verbose > 1:
        logfile = stdout
    else:
        logfile = None
    opt = BFGS(opt_structure, logfile=logfile)
    opt.run(fmax=fmax, steps=2000)
    if opt.converged:
        return opt_structure
    else:
        print(
            "Warning: Optimization did not converge within the maximum number of steps."
        )
        return None


def generate_rattle_tuning_data(
    global_descriptor_object: GlobalDescriptor,
    atoms_list: list[Atoms],
    output_file_path: str | Path,
    number_of_rattled_strucs: int,
    rattle_std: float,
    read_output_structures: bool = True,
) -> list[Atoms]:
    """generates a number of rattled structures based off an atoms list

    Args:
        global_descriptor_object (GlobalDescriptor): a readysetgo global descriptor object
        atoms_list (list[Atoms]): a list of ase atoms objects
        output_file_path (str | Path): the file path to where the rattled structures will be written
        number_of_rattled_strucs (int): the number of rattled strucutres to generate per atom in the atoms list
        rattle_std (float): the standard deviation of the rattle
        read_output_structures (bool, optional): whether to read an existing file of output structures and reassign the global descriptor and ID or not. Defaults to True.

    Raises:
        TypeError: Ensures atoms list or atoms object is read in

    Returns:
        list[Atoms]: a list of rattled structures of length `len(atoms_list)*number_of_rattled_strucs`
    """
    if read_output_structures and os.path.exists(output_file_path):
        print(f"Reading existing tuning data from {output_file_path}")
        rattled_atoms_read = read(output_file_path, index=":")
        if isinstance(rattled_atoms_read, list):
            rattled_atoms_list = rattled_atoms_read
        elif isinstance(rattled_atoms_read, Atoms):
            rattled_atoms_list = [rattled_atoms_read]
        else:
            raise TypeError(
                "Read structures must be either a list of Atoms objects or a single Atoms object."
            )
    else:
        rattled_atoms_list = []
        atoms_list = assign_id_and_global_descriptor_to_atoms_list(
            global_descriptor_object, atoms_list
        )
        for i, atoms in enumerate(atoms_list):
            for seed in range(number_of_rattled_strucs):
                rattled_atoms = atoms.copy()
                rattled_atoms.rattle(
                    stdev=rattle_std, rng=np.random.default_rng(803 + seed)
                )
                rattled_atoms.info["original_structure_id"] = atoms.info["id"]
                rattled_atoms_list.append(rattled_atoms)

    rattled_atoms_list = assign_id_and_global_descriptor_to_atoms_list(
        global_descriptor_object, rattled_atoms_list
    )
    Path(output_file_path).parent.mkdir(exist_ok=True)
    write(
        Path(output_file_path),
        rattled_atoms_list,
    )
    return rattled_atoms_list


def generate_tuning_data(
    global_descriptor_object: GlobalDescriptor,
    calculator: BaseCalculator,
    atoms_list: list[Atoms],
    output_file_path: str | Path,
    save_opt: bool,
    number_of_rattled_strucs: int,
    rattle_type: str,
    read_output_structures: bool = True,
    rattle_std: float = 0.0,
    fmax: float | None = 0.01,
    md_temp: float = 300,
    verbose: int = 0,
) -> "list[Atoms]":
    """
    Generates the data for tuning this data will consist of a file containing atoms,
    preferably containing structures that are similar to that of the structures you actually wish to cluster.

    """
    if verbose > 0:
        print("Generating tuning data with the following parameters:")
        print(f" - Output file path: {output_file_path}")
        print(f" - Save optimized structures: {save_opt}")
        print(f" - Number of rattled structures: {number_of_rattled_strucs}")
        print(f" - Rattle type: {rattle_type}")
        print(f" - Read output structures: {read_output_structures}")
        print(f" - Rattle standard deviation: {rattle_std}")
        print(f" - Fmax: {fmax}")
        print(f" - MD temperature: {md_temp}")

    if read_output_structures and os.path.exists(output_file_path):
        if verbose > 0:
            print(f"Reading existing tuning data from {output_file_path}")
        post_opt_structures = read(output_file_path, index=":")
        if not isinstance(post_opt_structures, list):
            post_opt_structures = [post_opt_structures]

    else:
        max_dist_list = []
        for i, atoms in enumerate(atoms_list):
            global_descriptor_object.set_attribute("structure", atoms)
            max_distance = global_descriptor_object.get_max_possible_distance()
            max_dist_list.append(max_distance)
            atoms.info["id"] = i
        max_distance = np.max(np.array(max_dist_list))

        post_opt_structures = []
        for i, atoms in enumerate(atoms_list):
            structure = atoms.copy()
            structure = optimize_structure(structure, calculator, fmax, verbose=verbose)
            if structure is None:
                continue
            post_rattle_structures = [structure]
            if verbose > 0:
                print(f"Generating {number_of_rattled_strucs} MD rattled structures")
            for seed in tqdm(range(number_of_rattled_strucs), disable=verbose == 0):
                if rattle_type == "rattle":
                    rattled_structure = structure.copy()
                    # rattled_structure.rattle(stdev=rattle_std)
                    rattled_structure.rattle(
                        stdev=rattle_std, rng=np.random.default_rng(seed)
                    )
                else:
                    rattled_structure = run_md(
                        structure,
                        seed,
                        md_temp=md_temp,
                        name=str(i),
                        calculator=calculator,
                        save_traj=True,
                        verbose=verbose,
                    ).copy()

                post_rattle_structures.append(rattled_structure)
            if verbose > 0:
                print(f"Optimizing {len(post_rattle_structures)} structures")
            # for j, rattled_structure in tqdm(enumerate(post_rattle_structures), total=len(post_rattle_structures), disable=verbose==0):
            for j, rattled_structure in enumerate(post_rattle_structures):
                opt_structure = optimize_structure(
                    rattled_structure, calculator, fmax, verbose=verbose
                )
                if opt_structure is None:
                    raise ValueError(
                        "Optimization did not converge for structure with original ID "
                        f"{atoms.info['id']} and rattle seed {seed}."
                    )
                opt_structure.info["id"] = i * len(post_rattle_structures) + j
                global_descriptor_object.set_attribute("structure", opt_structure)

                opt_structure.info["global_descriptor"] = (
                    global_descriptor_object.make_char_vec(max_distance)
                )
                opt_structure.info["original_structure_id"] = atoms.info["id"]

                post_opt_structures.append(opt_structure)

    if save_opt:
        Path(output_file_path).parent.mkdir(exist_ok=True)
        write(
            Path(output_file_path),
            post_opt_structures,
        )

    return post_opt_structures