from ase.io import read, write
from tqdm import tqdm
from pathlib import Path
from ase.calculators.emt import EMT
from readysetgo.structure_clustering.global_descriptors.core import (
    GlobalDescriptor,
)
from readysetgo.structure_clustering.duplicate_detection_algorithms.core import (
    DuplicateDetectionAlgorithm,
)

from readysetgo.structure_clustering.duplicate_detection_algorithms.utils.tune_tolerance import tune_tolerance_value
import numpy as np
from numpy import dtype
import pandas as pd
from abc import ABC, abstractmethod
from ase import Atoms
from ase.calculators.calculator import BaseCalculator
from typing import Union, Any


class Benchmark(ABC):
    def __init__(
        self,
        duplicate_detection_object_dict: dict[str, DuplicateDetectionAlgorithm],
        global_descriptor: GlobalDescriptor,
        number_of_rattled_strucs: int,
        use_default_values: bool,
        input_data_dir: Path,
        results_dir: Path,
        default_ct_dict: dict = {},
        calculator: BaseCalculator = EMT(),
        struc_cap: int = 0,
    ):
        self.duplicate_detection_object_dict = duplicate_detection_object_dict
        self.global_descriptor = global_descriptor
        self.number_of_rattled_strucs = number_of_rattled_strucs
        self.use_default_values = use_default_values
        self.input_data_dir = input_data_dir
        self.results_dir = results_dir
        self.default_ct_dict = default_ct_dict
        self.calculator = calculator
        self.struc_cap = struc_cap

    def read_input_data(self) -> "list[list[Atoms]]":
        """
        Read input data from the specified directory and return a list of lists of Atoms objects.
        Each inner list corresponds to a file and contains Atoms objects read from that file.

        Returns:
            list[list[Atoms]]: A list of lists of Atoms objects.
        """
        new_atoms_lol = []
        file_list = [str(p) for p in list(Path.glob(self.input_data_dir, "*xyz"))]
        file_list.sort()
        print("reading benchmark input data...")
        
        for file in tqdm((file_list), disable=False):
            atoms_list = read(file, ":")
            atoms_list = [
                atoms for atoms in atoms_list if isinstance(atoms, Atoms)
            ]  # filter Atom objects
            new_atoms_list=self.assign_global_descriptor_to_atoms_list(atoms_list)
            new_atoms_lol.append(new_atoms_list)
        return new_atoms_lol


    def get_all_cts(
        self,
        tuning_atoms_list: "list[Atoms]",
        bin_search_steps: int = 20,
        target_structures: int| None = None,
        ct_bound: str|None = 'average',
        verbose: int = 0,
    ) -> "dict[str, float]":
        """
        Get all clustering tolerances for the specified atoms list.
        If use_default_values is True, return the default_ct_dict.
        Otherwise, tune the clustering tolerances for each clustering algorithm
        in the cluster_object_dict and return a dictionary of clustering tolerances.
        Args:
            tunining_atoms_list (list[list[Atoms]]): A list of lists of Atoms objects
                to be used for tuning the clustering tolerances.
            bin_search_steps (int): The number of steps to use in the binary search
                for tuning the clustering tolerances.
            unique_condition (str): The condition to use for determining unique structures.
                Options are "ar" (accepted/rejected), "vote" (voting), or "membership_score".
            target_structures (int): The target number of unique structures to aim for
                during tuning. If None, it will be set to len(tuning_atoms_list) /
                (number_of_rattled_strucs + 1).
            ct_bound (str|None): Specify which threshold to find: 'upper', 'lower', or 'average'.
                If None, defaults to 'average'.
            verbose (int): Verbosity level. If greater than 0, progress will be printed
        Returns:
            dict[str, float]: A dictionary of clustering tolerances for each clustering algorithm.
        """
        if verbose > 0:
            print("Tuning clustering tolerances...")
        if self.use_default_values:
            cluster_tol_dict = self.default_ct_dict
        else:
            cluster_tol_dict = {}

        cts_to_calculate = [
            name
            for name in self.duplicate_detection_object_dict.keys()
            if name not in self.default_ct_dict
        ]

        if target_structures is None:
            target_structures = int(
                len(tuning_atoms_list) / (self.number_of_rattled_strucs + 1)
            )
            if verbose > 0:
                print('setting target structures to: ', target_structures)

        for name in cts_to_calculate:
            if verbose > 0:
                print(f"Tuning {name}...")
            duplicate_detection_object = self.duplicate_detection_object_dict[name]
            if ct_bound == 'upper':
                clustering_tolerance = tune_tolerance_value(
                    duplicate_detection_object=duplicate_detection_object,
                    tuning_atoms_list=tuning_atoms_list,
                    target_structures=target_structures,
                    bin_search_steps=bin_search_steps,
                    target_upper=True,
                    verbose=verbose,
                )
            elif ct_bound == 'lower':
                clustering_tolerance = tune_tolerance_value(
                    duplicate_detection_object=duplicate_detection_object,
                    tuning_atoms_list=tuning_atoms_list,
                    target_structures=target_structures,
                    verbose=verbose,
                    target_upper=False,
                )
            
            elif ct_bound=='average' or ct_bound is None:
                upper_clustering_tolerance = tune_tolerance_value(
                    duplicate_detection_object=duplicate_detection_object,
                    tuning_atoms_list=tuning_atoms_list,
                    target_structures=target_structures,
                    verbose=verbose,
                    target_upper=True,
                )
                lower_clustering_tolerance = tune_tolerance_value(
                    bin_search_steps=bin_search_steps,
                    duplicate_detection_object=duplicate_detection_object,
                    tuning_atoms_list=tuning_atoms_list,
                    target_structures=target_structures,
                    verbose=verbose,
                    target_upper=False,
                )
                clustering_tolerance = (upper_clustering_tolerance + lower_clustering_tolerance) / 2
            else:
                raise ValueError(f"ct_bound must be 'upper', 'lower', or 'average', got {ct_bound}")
            cluster_tol_dict[name] = clustering_tolerance

        if verbose > 0:
            print("Final clustering tolerances:", cluster_tol_dict)

        return cluster_tol_dict

    def run_clustering_on_atoms_list(
        self,
        atoms_list: "list[Atoms]",
        duplicate_detection_object: DuplicateDetectionAlgorithm,
        verbose: int = 0,
    ) -> int:
  
        duplicate_detection_object.set_attribute("atoms_list", atoms_list)
        duplicate_detection_object.reset_duplicate_detection(reset_indexing=True)
        duplicate_detection_object.preinitialise_global_descriptor_array(size=len(atoms_list))
        new_structures = 0
        for atoms in atoms_list:
            input_descriptor = duplicate_detection_object.get_input_global_descriptor(atoms)
            new_structures += duplicate_detection_object.duplicate_check(atoms, input_global_descriptor=input_descriptor)
            duplicate_detection_object.add_to_global_descriptor_array(atoms, input_global_descriptor=input_descriptor)
        

        if verbose:
            print(
                f"Found {new_structures} unique structures using {duplicate_detection_object.__str__()}"
            )
        return new_structures

    def unique_structures_from_list_of_atom_lists(
        self,
        new_atoms_lol: "list[list[Atoms]]",
        duplicate_detection_object: DuplicateDetectionAlgorithm,
        verbose: int = 0,
    ) -> "list[int]":
        """
        Run a single clustering algorithm on the provided atoms list of lists.
        Args:
            new_atoms_lol (list[list[Atoms]]): A list of lists of Atoms objects to be clustered.
            duplicate_detection_object (DuplicateDetectionAlgorithm): The duplicate detection algorithm to be used.
            vote (bool): Whether to use voting for determining unique structures (only for HashingClusteringAlgorithm).
            verbose (int): Verbosity level. If greater than 0, progress will be printed
        Returns:
            list[int]: A list of integers representing the number of unique structures
                identified in each inner list of Atoms objects.
        """
        unique_structure_num_list = []
        if verbose > 0:
            print(f"running {duplicate_detection_object.__str__()} duplicate detection...")
        for atoms_list in tqdm(new_atoms_lol, disable=verbose == 0):
            duplicate_detection_object.set_attribute("atoms_list", atoms_list)
            unique_structures = self.run_clustering_on_atoms_list(
                atoms_list, duplicate_detection_object, verbose=verbose
            )
            unique_structure_num_list.append(unique_structures)

        return unique_structure_num_list

    def assign_global_descriptor_to_atoms_list(
        self,
        atoms_list: "list[Atoms]",
    ) -> "list[Atoms]":
        """
        Assign the global descriptor to each Atoms object in the provided list.
        Args:
            atoms_list (list[Atoms]): A list of Atoms objects to which the global descriptor will be assigned.
        Returns:
            list[Atoms]: The modified list of Atoms objects with the global descriptor assigned.
        """
        assert len(atoms_list) > 0, "atoms_list must contain at least one Atoms object"

        self.global_descriptor.set_attribute("structure", atoms_list[0])
        max_distance = self.global_descriptor.get_max_possible_distance()
        print(f'dimensions of gd: {self.global_descriptor.dimensions}')
        new_atoms_list = []
        for atoms in atoms_list:
            new_atoms = atoms.copy()
            self.global_descriptor.set_attribute("structure", new_atoms)
            new_atoms.info["global_descriptor"] = (
                self.global_descriptor.make_char_vec(max_distance)
            )
            new_atoms_list.append(new_atoms)

        return new_atoms_list
    
    def assign_id_to_atoms_list(
        self,
        atoms_list: "list[Atoms]",
        start_id: int = 0,
    ) -> "list[Atoms]":
        """
        Assign a unique ID to each Atoms object in the provided list.
        Args:
            atoms_list (list[Atoms]): A list of Atoms objects to which the IDs will be assigned.
        Returns:
            list[Atoms]: The modified list of Atoms objects with unique IDs assigned.
        """
        assert len(atoms_list) > 0, "atoms_list must contain at least one Atoms object"

        for i, atoms in enumerate(atoms_list):
            atoms.info["id"] = start_id + i
        return atoms_list

    def calculate_temperature_from_rattled_structures(self, atoms_list: "list[Atoms]") -> float:
        ev_per_atom_list = []
        for atoms in atoms_list:
            atoms.calc=self.calculator
            atoms.get_potential_energy()
            ev_per_atom = atoms.get_total_energy() / len(atoms)
            ev_per_atom_list.append(ev_per_atom)
        
        std_dev_ev_per_atom = np.std(np.array(ev_per_atom_list))
        temperature = float((2 / 3) * (std_dev_ev_per_atom / (8.617333e-5)))
        return temperature

    def add_data_to_df(
        self,
        filename,
        data_dict,
        index_col=[],
        index_col_name="y",
        reset=False,
        verbose=0,
    ):
        if Path.exists(Path(filename)) and not reset:
            if verbose > 0:
                print(f"adding data to existing {filename}")
            df = pd.read_csv(filename, index_col=0)
            for col in data_dict.keys():
                df[col] = data_dict[col]
        else:
            df = pd.DataFrame(data_dict)
        if len(index_col) == len(df):
            df.insert(0, index_col_name, index_col)
            df.set_index(index_col_name, inplace=True)

        return df

    @abstractmethod
    def plot_results(self):
        NotImplementedError("Subclasses must implement this method")
        pass

    @abstractmethod
    def run_benchmark(
        self,
    ) -> pd.DataFrame:
        NotImplementedError("Subclasses must implement this method")
        pass
