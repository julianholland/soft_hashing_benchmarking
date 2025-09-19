import glob
from ase.io import read, write
from matplotlib import use
from tqdm import tqdm
from pathlib import Path
from tune_clustering_tolerance import tune_ct, generate_tuning_data
from ase.calculators.emt import EMT
from readysetgo.structure_clustering.global_descriptors.core import (
    GlobalDescriptor,
)
from readysetgo.structure_clustering.clustering_algorithms.core import (
    ClusteringAlgorithm,
)
from readysetgo.structure_clustering.clustering_algorithms.hashing_clustering_algorithm import (
    HashingClusteringAlgorithm,
)
import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
from ase import Atoms
from ase.calculators.calculator import BaseCalculator
from typing import Union


class Benchmark(ABC):
    def __init__(
        self,
        cluster_object_dict: "dict[str, ClusteringAlgorithm]",
        global_descriptor: GlobalDescriptor,
        number_of_rattled_strucs: int,
        use_default_values: bool,
        input_data_dir: Path,
        results_dir: Path,
        default_ct_dict: dict = {},
        calculator: BaseCalculator = EMT(),
        struc_cap: int = 0,
    ):
        self.cluster_object_dict = cluster_object_dict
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
            self.global_descriptor.set_attribute("structure", atoms_list[0])
            max_distance = self.global_descriptor.get_max_possible_distance()
            new_atoms_list = []
            i = 0
            for atoms in atoms_list:
                new_atoms = atoms.copy()
                self.global_descriptor.set_attribute("structure", new_atoms)
                new_atoms.info["global_descriptor"] = (
                    self.global_descriptor.make_char_vec(max_distance)
                )
                new_atoms.info["id"] = i
                i += 1
                new_atoms_list.append(new_atoms)
            new_atoms_lol.append(new_atoms_list)
        return new_atoms_lol

    def get_all_cts(self, tunining_atoms_list) -> "dict[str, float]":
        """
        Get all clustering tolerances for the specified atoms list.
        If use_default_values is True, return the default_ct_dict.
        Otherwise, tune the clustering tolerances for each clustering algorithm
        in the cluster_object_dict and return a dictionary of clustering tolerances.
        Args:
            tunining_atoms_list (list[list[Atoms]]): A list of lists of Atoms objects
                to be used for tuning the clustering tolerances.
        Returns:
            dict[str, float]: A dictionary of clustering tolerances for each clustering algorithm.
        """
        print("Tuning clustering tolerances...")
        if self.use_default_values:
            cluster_tol_dict = self.default_ct_dict
        else:
            cluster_tol_dict = {}

        cts_to_calculate = [
            name
            for name in self.cluster_object_dict.keys()
            if name not in self.default_ct_dict
        ]

        for name in cts_to_calculate:
            print(f"Tuning {name}...")
            cluster_object = self.cluster_object_dict[name]
            clustering_tolerance = tune_ct(
                cluster_object=cluster_object,
                atoms_list=tunining_atoms_list,
                target=len(tunining_atoms_list) / (self.number_of_rattled_strucs + 1),
            )
            cluster_tol_dict[name] = clustering_tolerance

        print("Final clustering tolerances:", cluster_tol_dict)

        return cluster_tol_dict

    def run_clustering_on_atoms_list(
        self,
        atoms_list: "list[Atoms]",
        cluster_object: ClusteringAlgorithm,
        vote: bool = False,
    ) -> "Union[float, int]":
    
        if isinstance(cluster_object, HashingClusteringAlgorithm):
            cluster_object.set_attribute("atoms_list", [])
            hash_dict=cluster_object.create_hashing_dict()
            ar_structures = 0
            vote_structures = 0

            for atoms in atoms_list:
                unique_structure, uniqueness_vote, hash_dict= cluster_object.add_new_atoms(atoms, hash_dict)
                ar_structures += int(unique_structure)
                vote_structures += uniqueness_vote

            if vote:
                new_structures = vote_structures
            else:
                new_structures = ar_structures

        else:
            cluster_object.set_attribute("atoms_list", atoms_list)
            cluster_object.set_attribute("global_descriptor_array", np.array([]))
            cluster_object.set_attribute("dist_mat", np.array([]))
            group_dict = cluster_object.group()
            new_structures = len(group_dict)

        return new_structures

    def unique_structures_from_list_of_atom_lists(
        self,
        new_atoms_lol: "list[list[Atoms]]",
        cluster_object: ClusteringAlgorithm,
        vote: bool = False,
        verbose: int = 1,
    ) -> "list[int]":
        """
        Run a single clustering algorithm on the provided atoms list of lists.
        Args:
            new_atoms_lol (list[list[Atoms]]): A list of lists of Atoms objects to be clustered.
            cluster_object (ClusteringAlgorithm): The clustering algorithm to be used.
            vote (bool): Whether to use voting for determining unique structures (only for HashingClusteringAlgorithm).
            verbose (int): Verbosity level. If greater than 0, progress will be printed
        Returns:
            list[int]: A list of integers representing the number of unique structures
                identified in each inner list of Atoms objects.
        """
        unique_structure_num_list = []
        if verbose > 0:
            print(f"running {cluster_object.__str__()} clustering...")
        for atoms_list in tqdm(new_atoms_lol, disable=verbose == 0):
            cluster_object.set_attribute("atoms_list", atoms_list)
            unique_structures = self.run_clustering_on_atoms_list(atoms_list, cluster_object, vote)
            unique_structure_num_list.append(unique_structures)

        return unique_structure_num_list

    def add_data_to_df(self, filename, data_dict, index_col=[], index_col_name="y"):
        if Path.exists(Path(filename)):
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
