from pandas.core import base
from ase import Atoms
from ase.data import atomic_numbers, vdw_radii
import numpy as np
from ase.io import read, write
from ase.visualize import view
from pathlib import Path
from benchmark_core import Benchmark
from tune_clustering_tolerance import generate_tuning_data
from matplotlib import pyplot as plt
import pandas as pd


class SaddlePointBenchmark(Benchmark):
    def generate_saddlepoint_structures(self, steps=10):
        min_spacing = vdw_radii[atomic_numbers["C"]] / 2
        base_atoms = Atoms(
            "C3",
            positions=[(0, 5, 5), (min_spacing, 5, 5), (5, 5, 5)],
            cell=[10, 10, 10],
        )

        saddlepoint_atom_pos = np.linspace(min_spacing, 5 - min_spacing, steps)
        saddlepoint_structures = []
        for pos in saddlepoint_atom_pos:
            # Generate a new structure by perturbing the base_atoms
            new_structure = base_atoms.copy()
            new_structure.positions[1] = (pos, 5, 5)
            saddlepoint_structures.append(new_structure)
        return saddlepoint_structures

    def run_benchmark(self, input_rattle_file: Path = Path("saddlepoint_rattled.xyz")):
        # tune the structure on two clusters slightly perturbed
        if self.use_default_values:
            cluster_tol_dict = self.default_ct_dict
        else:
            saddlepoint_tuning_atoms_list = self.generate_saddlepoint_structures(steps=3)[:2] # only two structures for tuning first and last should be the same

            saddlepoint_tuning_atoms_list = generate_tuning_data(
                global_descriptor_object=self.global_descriptor,
                calculator=self.calculator,
                atoms_list=saddlepoint_tuning_atoms_list,
                output_file_path=Path(self.results_dir, 'saddlepoint_tuning_data.xyz'),
                save_opt=True,
                number_of_rattled_strucs=self.number_of_rattled_strucs,
                rattle_type="rattle",
                rattle_std=0.0001,
            )
            cluster_tol_dict = self.get_all_cts(saddlepoint_tuning_atoms_list)

        # run benchmark
        base_saddlepoint_atoms_list = self.generate_saddlepoint_structures(steps=3)[:2]
        new_saddlepoint_atoms_list = self.generate_saddlepoint_structures(steps=2000)

        self.global_descriptor.set_attribute('structure', base_saddlepoint_atoms_list[0])
        max_length = self.global_descriptor.get_max_possible_distance()
        for i, atoms in enumerate(base_saddlepoint_atoms_list + new_saddlepoint_atoms_list):
            atoms.calc = self.calculator
            self.global_descriptor.set_attribute("structure", atoms)
            atoms.info['global_descriptor'] = self.global_descriptor.make_char_vec(max_length)
            atoms.info["id"] = i

        cluster_object_unique_structures_dict = {}
        for cluster_object in self.cluster_object_dict.values():
            print("Saddle Point benchmark for", cluster_object.__str__())
            cluster_object.set_attribute("tolerance", cluster_tol_dict[cluster_object.__str__()])
            unique_structures_by_new_atoms_pos_list = []
            for new_atoms in new_saddlepoint_atoms_list:
                
                atoms_list = base_saddlepoint_atoms_list + [new_atoms]
                write(Path(self.results_dir, f'saddlepoint_benchmark_{cluster_object.__str__()}_{new_atoms.positions[1][0]:.2f}.xyz'), atoms_list)
                unique_structures = self.unique_structures_from_list_of_atom_lists(
                    [atoms_list], cluster_object, verbose=0
                )[0]
                unique_structures_by_new_atoms_pos_list.append(unique_structures)
            cluster_object_unique_structures_dict[cluster_object.__str__()] = (
                unique_structures_by_new_atoms_pos_list
            )

        df = self.add_data_to_df(
            filename="saddlepoint_results/saddlepoint_benchmark_results.csv",
            data_dict=cluster_object_unique_structures_dict,
            index_col=[pos.positions[1][0] for pos in new_saddlepoint_atoms_list],
            index_col_name="SaddlePoint",
        )
        df.to_csv("saddlepoint_results/saddlepoint_benchmark_results.csv", index=True)
        return df
    
    def plot_results(self, data: pd.DataFrame):
        plt.figure(figsize=(10, 6))
        for col in data.columns:
            plt.plot(data.index, data[col], label=col)
        plt.xlabel("Central Atom Distance From Edge (Å)")
        plt.ylabel("Unique Structures")
        plt.title("Saddle Point Benchmark Results")
        plt.legend()
        plt.savefig("saddlepoint_benchmark_results.png")
        plt.show()