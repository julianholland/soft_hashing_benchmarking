from ase.io import read
from pathlib import Path
from tune_clustering_tolerance import generate_tuning_data
import numpy as np
import pandas as pd
from benchmark_core import Benchmark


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
        # generate tuning data if not already present
        output_dirname = str(Path(cluster_tuning_file_path.parent, "water_rattle_tuning_structures"))
        
        if not Path.exists(cluster_tuning_file_path):
            print("Generating tuning data...")
            water_rattle_tune = generate_tuning_data(
                global_descriptor_object=self.global_descriptor,
                calculator=self.calculator,
                input_filename=input_rattle_file,
                output_dirname=output_dirname,
                save_opt=True,
                number_of_md=self.number_of_md,
            )

        else:
            water_rattle_tune = read(cluster_tuning_file_path, ":")

        # tune clustering tolerances
        cluster_tol_dict = self.get_all_cts(
            water_rattle_tune,
        )

        if read_csv and Path.exists(Path(csv_name)):
            df = pd.read_csv(csv_name, index_col=0)
        else:
            data_array = np.zeros((100, len(self.cluster_object_dict)))
            water_rattle_data_lol = self.read_input_data()
            for i, cluster_object in enumerate(self.cluster_object_dict.values()):
                print(cluster_object.__str__())
                cluster_object.set_attribute(
                    "tolerance", cluster_tol_dict[cluster_object.__str__()]
                )
                unique_structure_num_list = self.unique_structures_from_list_of_atom_lists(
                    water_rattle_data_lol, cluster_object
                )
                data_array[:, i] = unique_structure_num_list
            print(data_array)
        if Path.exists(Path("water_rattle_benchmark_results.csv")):
            df = pd.read_csv("water_rattle_benchmark_results.csv", index_col=0)
            for i, col in enumerate(self.cluster_object_dict.keys()):
                df[col] = data_array[:, i]
        else:
            df = pd.DataFrame(
                data_array, columns=[name for name in self.cluster_object_dict.keys()]
            )
        df.to_csv("water_rattle_benchmark_results.csv", index=True)
        return df
