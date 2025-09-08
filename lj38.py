from benchmark_core import Benchmark
from tune_clustering_tolerance import generate_tuning_data, tune_ct
from pathlib import Path
from ase.io import read

import pandas as pd
import numpy as np
from tqdm import tqdm


class LJ38Benchmark(Benchmark):
    def run_benchmark(
        self,
        rattled_lj38_file: Path = Path("all_lj38_rattled.xyz"),
        input_data_file_name: str = "all_lj38.xyz",
        step_size: float = 0.0001,
        steps: int = 1000,
    ):
        data = self.read_input_data()

        if not Path.exists(Path("lj38_tuning_structures", rattled_lj38_file)):
            print("Generating tuning data...")
            lj38_rattled_atoms_list = generate_tuning_data(
                global_descriptor_object=self.global_descriptor,
                calculator=self.calculator,
                input_filename=Path(self.input_data_dir, input_data_file_name),
                output_dirname="lj38_tuning_structures",
                save_opt=True,
                number_of_md=self.number_of_md,
            )

        else:
            lj38_rattled_atoms_list = read(
                Path("lj38_tuning_structures", rattled_lj38_file), ":"
            )

        unique_structures = len(lj38_rattled_atoms_list)
        # print("total strucs", unique_structures)

        def find_cluster_object_range(cluster_object, atoms_list):
            tolerance = step_size
            cluster_object.set_attribute("atoms_list", atoms_list)
            # find beginning
            best_min=0
            best_max=5

            for _ in range(20):
                cluster_object.set_attribute("tolerance", tolerance)
                unique_structures = self.unique_structures_from_list_of_atom_lists(
                    [atoms_list],
                    cluster_object,
                    verbose=0,
                )[0]
                
                if unique_structures < len(atoms_list) and tolerance>best_min:
                    # print('found better max', tolerance, unique_structures)
                    best_max = tolerance
                elif unique_structures == len(atoms_list) and tolerance<best_max:
                    # print('found better min', tolerance, unique_structures)
                    best_min = tolerance

                tolerance = (best_min + best_max) / 2
                # print(f"best min: {best_min}, best max: {best_max}, tolerance: {tolerance}, unique structures: {unique_structures}")
            min_tol = tolerance
            
            # find end
            best_min=0
            best_max=5
            tolerance = 5.0
            for _ in range(20):
                cluster_object.set_attribute("tolerance", tolerance)
                unique_structures = self.unique_structures_from_list_of_atom_lists(
                    [atoms_list],
                    cluster_object,
                    verbose=0,
                )[0]
                if unique_structures > 1 and tolerance>best_min:
                    best_min = tolerance
                    # print('found better min', tolerance, unique_structures)
                elif unique_structures == 1 and tolerance<best_max:
                    best_max = tolerance
                    # print('found better max', tolerance, unique_structures)

                tolerance = (best_min + best_max) / 2
                # print(f"best min: {best_min}, best max: {best_max}, tolerance: {tolerance}, unique structures: {unique_structures}")
                
            max_tol = tolerance
            print(f"{cluster_object.__str__()} range: {min_tol} to {max_tol}")
            return min_tol, max_tol
            

        cluster_object_unique_structures_dict = {}
        for cluster_object in self.cluster_object_dict.values():
            print("LJ38 benchmark for", cluster_object.__str__())
            cluster_object.set_attribute("atoms_list", lj38_rattled_atoms_list)
            min_tol, max_tol = find_cluster_object_range(cluster_object, lj38_rattled_atoms_list)
            
            unique_structures_by_tolerance_list = []
            for tolerance in tqdm(
                np.linspace(
                    min_tol,
                    max_tol,
                    num=steps,
                )
            ):
                cluster_object.set_attribute("tolerance", tolerance)
                unique_structures = self.unique_structures_from_list_of_atom_lists(
                    [lj38_rattled_atoms_list], cluster_object, verbose=0
                )[0]
                # print("tolerance", tolerance, "unique strucs", unique_structures)
                unique_structures_by_tolerance_list.append(unique_structures)

            cluster_object_unique_structures_dict[cluster_object.__str__()] = (
                unique_structures_by_tolerance_list
            )

        df = self.add_data_to_df(
            "lj38_benchmark_results.csv",
            cluster_object_unique_structures_dict,
            np.linspace(0, 1, num=steps),
            "Relative Tolerance",
        )

        df.to_csv("lj38_benchmark_results.csv", index=True)
        return df
