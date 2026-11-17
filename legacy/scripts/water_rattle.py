from ase.io import read
from pathlib import Path
from tune_clustering_tolerance import generate_tuning_data
import numpy as np
import pandas as pd
from benchmark_core import Benchmark
from matplotlib import pyplot as plt

class WaterRattleBenchmark(Benchmark):
    """
    A class to benchmark clustering algorithms using the water rattle dataset.
    Inherits from the Benchmark class.
    
    Attributes:
        cluster_object_dict (dict): A dictionary of clustering algorithm objects to be benchmarked.
        global_descriptor (GlobalDescriptor): The global descriptor object used for clustering.
        number_of_md (int): The number of molecular dynamics simulations to run for generating tuning data.
        use_default_values (bool): Whether to use default clustering tolerances or tune them.
        input_data_dir (Path): The directory containing the input data files.
        default_ct_dict (dict): A dictionary of default clustering tolerances for each clustering algorithm.
        calculator (BaseCalculator): The calculator used for optimizing structures.
    """

    def run_benchmark(
        self,
        cluster_tuning_file_path: Path = Path('.'),
        input_rattle_file: Path = Path("water_rattle_data/H2O_rattle_99.extxyz"),
        read_csv: bool = True,
        csv_name: str = "water_rattle_benchmark_results.csv",
    ):
        
        if not Path.exists(cluster_tuning_file_path):
            print("Generating tuning data...")
            water_rattle_tune = generate_tuning_data(
                global_descriptor_object=self.global_descriptor,
                calculator=self.calculator,
                atoms_list=read(input_rattle_file,":"),
                output_file_path=Path(
                    self.results_dir, cluster_tuning_file_path.name
                ),
                save_opt=True,
                number_of_rattled_strucs=self.number_of_rattled_strucs,
                rattle_type="md",
            )

        else:
            water_rattle_tune = read(cluster_tuning_file_path, ":")
 
        # tune clustering tolerances
        cluster_tol_dict = self.get_all_cts(
            water_rattle_tune,
        )
        
        cluster_water_rattle_dict = {}
        water_rattle_data_lol = self.read_input_data()
        for i, cluster_object in enumerate(self.cluster_object_dict.values()):
            print(cluster_object.__str__())
            cluster_object.set_attribute(
                "tolerance", cluster_tol_dict[cluster_object.__str__()]
            )
            unique_structure_num_list = self.unique_structures_from_list_of_atom_lists(
                water_rattle_data_lol, cluster_object
            )
            cluster_water_rattle_dict[cluster_object.__str__()] = unique_structure_num_list

        df=self.add_data_to_df(
            csv_name, 
            cluster_water_rattle_dict,
        )

        df.to_csv(csv_name, index=True)
        return df

    def plot_results(self, data: pd.DataFrame):
        plt.figure(figsize=(10, 6))
        for col in data.columns:
            plt.plot(data.index, data[col], label=col)
        plt.xlabel("Rattle Size")
        plt.ylabel("Unique Structures")
        plt.title("Water Rattle Benchmark Results")
        plt.legend()
        plt.savefig("water_rattle_benchmark_results.png")
        plt.show()
