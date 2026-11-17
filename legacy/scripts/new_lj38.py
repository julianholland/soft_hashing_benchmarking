from benchmark_core import Benchmark
from ase.io import read
from ase.atoms import Atoms
from pathlib import Path
from readysetgo.structure_clustering.global_descriptors.utils.format_atoms_list import (
    assign_id_and_global_descriptor_to_atoms_list,
)
from tune_clustering_tolerance import generate_rattle_tuning_data
import pandas as pd
import numpy as np
from tqdm import tqdm
from typing import Union


class LJ38Benchmark(Benchmark):
    # def __init__(self, run: bool = True, working_dir: str = "lj38_benchmark_results"):
    #     super().__init__(
    #         benchmark_name="LJ38 Benchmark",
    #         benchmark_description="Benchmarking the performance of different clustering algorithms on the LJ38 dataset.",
    #         benchmark_goal="Evaluate the performance of different clustering algorithms on the LJ38 dataset.",
    #     )

    def load_all_lj38_structure(self, lj38_atoms_path: Path):
        lj38_atoms_list = read(lj38_atoms_path, ":")
        return lj38_atoms_list

    def run_benchmark(self, rattle_std: float = 0.001, regenerate_data: bool = False):

        # retrieve all lj38 structures and prepare them for clustering
        lj38_file_read = self.load_all_lj38_structure(Path("lj38_data/all_lj38.xyz"))
        if isinstance(lj38_file_read, list) and all(isinstance(a, Atoms) for a in lj38_file_read):
            lj38_structures = lj38_file_read
        else:
            raise ValueError("The file read from the specified path could not be interpreted as a list of Atoms objects.")

        self.global_descriptor.set_attribute(
            "dimensions",
            int(
                len(lj38_structures[0])
                * (len(lj38_structures[0]) - 1)
                // 2
            ),
        )  # assign the natural dimensions for the ADV global descriptor based on the number of atoms in the structures (38 atoms -> 703 dimensions)

        lj38_structures_with_descriptors = (
            assign_id_and_global_descriptor_to_atoms_list(self.global_descriptor, lj38_structures)
        )

        # create results directory if it doesn't exist
        Path.mkdir(self.results_dir, exist_ok=True)

        # tune cluster tolerances to get the loosest tolerance that returns the same number of structures as the number of unique structures in the original lj38 dataset
        dda_tol_dict = self.get_all_cts(
            tuning_atoms_list=lj38_structures_with_descriptors,
            bin_search_steps=10,
            target_structures=len(lj38_structures_with_descriptors),
            ct_bound='upper',
            verbose=1,
        )

        # generate rattled structures from the original lj38 dataset
        lj38_rattled_atoms_list = generate_rattle_tuning_data(
            global_descriptor_object=self.global_descriptor,
            atoms_list=lj38_structures_with_descriptors,
            output_file_path=Path(self.results_dir, "lj38_rattled_structures.xyz"),
            number_of_rattled_strucs=self.number_of_rattled_strucs,
            rattle_std=rattle_std,
            read_output_structures=not regenerate_data,
        )

        # calculate the temperature of the rattled structures based on their average distance from the original structures
        temperatures = []
        for i in set(x.info['original_structure_id'] for x in lj38_rattled_atoms_list):
            temperatures.append(self.calculate_temperature_from_rattled_structures([x for x in lj38_rattled_atoms_list if x.info['original_structure_id'] == i]))
        avg_temperature = np.mean(temperatures)
        print(f"Average temperature of rattled structures: {avg_temperature} K")

        # cluster the rattled structures using the tuned cluster tolerances and evaluate the performance of each clustering algorithm
        results_dict = {}
        for dda_name, dda_object in self.cluster_object_dict.items():
            print(f"Clustering with {dda_name}...")
            dda_object.set_attribute("tolerance", dda_tol_dict[dda_name])
            dda_object.set_attribute("atoms_list", lj38_rattled_atoms_list[:10])
            group_dict, unique_structures=dda_object.group(return_group_dict=True)
            print(group_dict)
            results_dict[dda_name] = {
                "tolerance": dda_tol_dict[dda_name],
                "unique_structures": unique_structures,
            }
        results_df = pd.DataFrame(results_dict).T
        print(results_df)

        # 
    def plot_results(self):
        # placeholder for plotting results
        pass