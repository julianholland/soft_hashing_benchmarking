from matplotlib import pyplot as plt
from numpy.random import f, normal
from readysetgo.structure_clustering.clustering_algorithms import (
    HashingClusteringAlgorithm,
)
from benchmark_core import Benchmark
from tune_clustering_tolerance import generate_tuning_data, tune_ct
from utils import quick_plot_from_csv
from pathlib import Path
from ase.io import read, write
from ase import Atoms

import pandas as pd
import numpy as np
from tqdm import tqdm
from typing import Union


class LJ38Benchmark(Benchmark):
    def load_all_lj38_structure(self, lj38_atoms_path: Path):
        lj38_atoms_list = read(lj38_atoms_path, ":")
        return lj38_atoms_list

    def run_benchmark(
        self,
        fmax: float = 0.05,
        rattle_std: float = 0.1,
        regenerate_data: bool = False,
        bin_search_steps: int = 20,
        rattle_levels: int = 3,
        rattle_step_size: float = 0.001,
        verbose: int = 0,
    ) -> None:
        # read in all lj38 structures
        lj38_atoms_path = Path("lj38_data/all_lj38.xyz")
        lj38_atoms_list = self.load_all_lj38_structure(lj38_atoms_path)[:10]
        
        if isinstance(lj38_atoms_list, list) and all(isinstance(a, Atoms) for a in lj38_atoms_list):
            pass
        elif isinstance(lj38_atoms_list, Atoms):
            lj38_atoms_list = [lj38_atoms_list]
        else:
            raise TypeError("lj38_atoms_list must be a list of Atoms objects")

        if verbose > 0:
            print(f"Loaded {len(lj38_atoms_list)} LJ38 structures.")
            print("Assigning global descriptors and IDs to structures...")
        
        lj38_atoms_list = self.assign_global_descriptor_to_atoms_list(lj38_atoms_list)
        lj38_atoms_list = self.assign_id_to_atoms_list(lj38_atoms_list)

        Path.mkdir(self.results_dir, exist_ok=True)

        # tune cluster tolerances to get the loosest toler
        cluster_tol_dict = self.get_all_cts(
            tuning_atoms_list=lj38_atoms_list,
            bin_search_steps=bin_search_steps,
            target_structures=len(lj38_atoms_list),
            ct_bound='upper',
            verbose=verbose,
        )

        for cluster_object in self.cluster_object_dict.values():
            cluster_object.set_attribute("tolerance", cluster_tol_dict[cluster_object.__str__()])

        # generate tuning data
        for level in range(rattle_levels):
            rattled_lj38_file_path = Path(
                self.results_dir,
                f"{len(lj38_atoms_list)}_lj38_{self.number_of_rattled_strucs}_deformed_level{level}.xyz",
            )
            if not rattled_lj38_file_path.exists() or regenerate_data:
                current_rattle_std = rattle_std + (level * rattle_step_size)
                if verbose > 0:
                    print(
                        f"Generating level {level} tuning data with rattle std: {current_rattle_std}"
                    )
                lj38_rattled_atoms_list = generate_tuning_data(
                    global_descriptor_object=self.global_descriptor,
                    calculator=self.calculator,
                    atoms_list=lj38_atoms_list,
                    output_file_path=rattled_lj38_file_path,
                    save_opt=False,
                    number_of_rattled_strucs=self.number_of_rattled_strucs,
                    rattle_type="rattle",
                    rattle_std=current_rattle_std,
                    read_output_structures=regenerate_data is False,
                    fmax=fmax,
                    verbose=verbose,
                )

                lj38_rattled_atoms_list = self.assign_global_descriptor_to_atoms_list(lj38_rattled_atoms_list)
                lj38_rattled_atoms_list = self.assign_id_to_atoms_list(lj38_rattled_atoms_list, start_id=len(lj38_atoms_list))
                print('start id for rattle list', lj38_rattled_atoms_list[0].info['id'])
                write(rattled_lj38_file_path, lj38_rattled_atoms_list)
                
        glob_dict={}

        
        for level in range(rattle_levels):
            rattled_lj38_file_path = Path(
                self.results_dir,
                f"{len(lj38_atoms_list)}_lj38_{self.number_of_rattled_strucs}_deformed_level{level}.xyz",
            )
            results_dict={}
            read_list=read(rattled_lj38_file_path, ":")
            if read_list is not None and isinstance(read_list, list) and all(isinstance(a, Atoms) for a in read_list):
                lj38_rattled_atoms_list: list[Atoms] = read_list
            temperatures = []

            for i in set(x.info['original_structure_id'] for x in lj38_rattled_atoms_list):
                temperatures.append(self.calculate_temperature_from_rattled_structures([x for x in lj38_rattled_atoms_list if x.info['original_structure_id'] == i]))
            avg_temp = np.mean(temperatures)
            for cluster_object in self.cluster_object_dict.values():
                lj38_rattled_atoms_list = self.assign_id_to_atoms_list(lj38_rattled_atoms_list)
                results_dict[cluster_object.__str__()] = [avg_temp, self.run_clustering_on_atoms_list(cluster_object=cluster_object, atoms_list=lj38_rattled_atoms_list)]

                print(self.evaluate_structure_assignment_for_list(
                    base_atoms_list=lj38_atoms_list,
                    test_atoms_list=lj38_rattled_atoms_list,
                    number_of_tests=len(lj38_rattled_atoms_list),
                    verbose=verbose,
                ))
            glob_dict[f"level_{level}"] = {'standard_deviation': rattle_std + (level * rattle_step_size), 'temperature': avg_temp, 'results': results_dict}
            
        print(glob_dict)


    def evaluate_structure_assignment_for_list(self,
                           base_atoms_list: "list[Atoms]", 
                            test_atoms_list: "list[Atoms]",
                            number_of_tests=100, 
                            verbose=0):
            
        cluster_us_dict = {}
            
        for cluster_object in self.cluster_object_dict.values():
            unique_structures_dict = {}
            cluster_object.set_attribute("atoms_list", base_atoms_list)
            
            if isinstance(cluster_object, HashingClusteringAlgorithm):
                struc_status_dict={}
                all_hash_dicts={}
                fp_record={}
                hash_array = cluster_object.create_preinitialized_hashing_array(size=len(base_atoms_list))
                for atoms in test_atoms_list[:number_of_tests]:
                    cluster_object.set_attribute("atoms_list", base_atoms_list)
                    unique_structure, uniqueness_vote, tmp_hash_array= cluster_object.add_new_atoms(hash_array, atoms)
                    
                    all_hash_dicts[atoms.info['id']]=tmp_hash_array
                   
                    # predicted_unique_structures=np.mean(np.array([len(tmp_hash_array[i][tmp_hash_array[i] != 0]) for i in range(tmp_hash_array.shape[0])]))
                    # unique_structures_dict[atoms.info['id']]=predicted_unique_structures
                    # status_list=[]
                    # fp_list=[]

                    # for normalization in tmp_hash_dict:
                    #     count_change_on_cluster = len(tmp_hash_dict[normalization]) - len(base_atoms_list)
                    #     list_with_test_structure = [i for i in tmp_hash_dict[normalization].values() if [j for j in i if j >= len(base_atoms_list)]][0]
                    #     base_structure_id_list=[int(i) for i in list_with_test_structure if i < len(base_atoms_list)]
                    #     test_structure_id=[int(i) for i in list_with_test_structure if i >= len(base_atoms_list)][0]

                    #     if count_change_on_cluster == 0 and len(list_with_test_structure) == 2:

                    #         # True positive if unique and clustered as new group
                    #         if atoms.info['original_structure_id'] == base_structure_id_list[0]:
                    #             status_list.append('TP')

                    #         # False positive if unique but clustered with wrong group
                    #         else:
                    #             status_list.append('FP')
                    #             if verbose > 0:
                    #                 print('FP:', atoms.info['original_structure_id'], base_structure_id_list[0], tmp_hash_dict[normalization])
                    #             fp_list.append((atoms.info['original_structure_id'], base_structure_id_list[0]))

                    #     # if count change reduces this means that there is premature clustering occuring
                    #     elif count_change_on_cluster <= 0:
                    #         clustered_groups=[tmp_hash_dict[normalization][i] for i in tmp_hash_dict[normalization] if len(tmp_hash_dict[normalization][i])>=2]
                    #         if verbose > 0:
                    #             print(f'warning {len(clustered_groups)} unexpected grouping(s):\n', 
                    #                 clustered_groups,
                    #                 f'for test structure id: {test_structure_id}\n',
                    #                 f'expected clustering with: {atoms.info["original_structure_id"]}\n',
                    #                     'full hash dict:\n',tmp_hash_dict[normalization])
                    #         # fp_list.append((atoms.info['original_structure_id'], int(np.floor(test_structure_id/structure_multiplier))))
                    #         status_list.append('PG')

                    #     elif count_change_on_cluster == 1 and len(list_with_test_structure) == 1:
                    #         # True negative if unique and clustered as new group
                    #         if atoms.info['original_structure_id'] not in [int(a.info['id']) for a in base_atoms_list]:
                    #             status_list.append('TN')
                    #         # False negative if not unique but clustered as new group
                    #         else:
                    #             status_list.append('FN')
                        
                
                    # status_dict={}
                    # for status in ['TP', 'TN', 'FP',  'FN', 'PG']:
                    #     counts=status_list.count(status)
                    #     status_dict[status]=counts/len(status_list)
                    # struc_status_dict[atoms.info['id']]=status_dict

                    # if len(fp_list) > 0:
                    #     fp_record[atoms.info['id']]=fp_list

            # elif isinstance(cluster_object, ClassicClusteringAlgorithm):                

            #     fp_record={}
            #     struc_status_dict={}
            #     all_hash_dicts={}
            #     # raise NotImplementedError("Only HashingClusteringAlgorithm is implemented in this testing function.")
            #     # cluster_object.set_attribute("tolerance", tolerance)
            #     for atoms in test_atoms_list[:number_of_tests]:
            #         new_list=base_atoms_list + [atoms]  
            #         # print(atoms.info['id'])
            #         cluster_object.set_attribute("atoms_list", new_list)
            #         cluster_object.set_attribute("dist_mat", np.array([]))
            #         cluster_object.set_attribute("global_descriptor_array", np.array([]))
            #         group_dict= cluster_object.group()
            #         predicted_unique_structures=len(group_dict)
            #         unique_structures_dict[atoms.info['id']]=group_dict
            #         # print('global_descriptor_array', cluster_object.global_descriptor_array)
            #         all_hash_dicts[atoms.info['id']]=cluster_object.dist_mat
                    

                # cluster_us_dict[str(cluster_object)]=unique_structures_dict
        
        # if verbose > 0:
        #     print('Completed testing addition of new atoms.', len(base_atoms_list), 'base structures,', len(test_atoms_list), 'test structures.')
        # return struc_status_dict

    def hash_dict_check(
        self,
        atoms_list: "list[Atoms]",
        cluster_object: HashingClusteringAlgorithm,
        tolerance: "Union[float, None]" = None,
    ):
        if tolerance is not None:
            cluster_object.set_attribute("tolerance", tolerance)
        else:
            tol = self.target_structure_binary_search(
                cluster_object,
                atoms_list,
                target_structures=int(
                    len(atoms_list) / (self.number_of_rattled_strucs + 1)
                ),
            )
            cluster_object.set_attribute("tolerance", tol)
        cluster_object.set_attribute("atoms_list", atoms_list)
        group_dict = cluster_object.group()

        # Find the maximum number of hash groups across all normalizations
        max_groups = max(
            len(normalization_dict) for normalization_dict in group_dict.values()
        )

        # Create DataFrame with proper structure
        df_data = {}

        for norm_idx in range(len(group_dict)):
            normalization_dict = group_dict[norm_idx]
            # Get all the lists (groups) for this normalization
            groups = list(normalization_dict.values())

            # Pad with empty lists if needed to match max_groups
            while len(groups) < max_groups:
                groups.append([])

            # Add each group as a column
            for col_idx in range(max_groups):
                col_name = f"norm_{norm_idx}_group_{col_idx}"
                df_data[col_name] = len(groups[col_idx]) if col_idx < len(groups) else 0

        # Convert to DataFrame - transpose so we have 10 rows (one per normalization)
        # First create a matrix where each row is a normalization
        matrix_data = []
        for norm_idx in range(len(group_dict)):
            normalization_dict = group_dict[norm_idx]
            groups = list(normalization_dict.values())
            group_num = len(groups)
            separation_score = self.separation_score(normalization_dict)
            completeness_score = self.completeness_score(normalization_dict)

            matrix_data.append((group_num, separation_score, completeness_score))

        # Create column names
        columns = [
            "Number of Groups",
            "Separation Score",
            "Completeness Score",
        ]  # + [f"group_{i}" for i in range(max_groups)]
        # Create DataFrame with normalizations as rows
        group_df = pd.DataFrame(
            matrix_data,
            columns=columns,
            index=[f"normalization_{i}" for i in range(len(group_dict))],
        )

        print(f"DataFrame shape: {group_df.shape}")
        print(group_df)
        return [np.mean(group_df[i]) for i in columns]

    def separation_score(self, normalization_dict):
        """
        Score from 0 to 1 indicating how well the rattled structures of a known number of
        groups are separated from one another.
        1 means perfect separation, 0 means complete mixing."""
        score_list = []
        for group in normalization_dict.values():
            group_array = np.array(group)
            assigned_array = np.floor(group_array / (self.number_of_rattled_strucs + 1))
            values, counts = np.unique(assigned_array, return_counts=True)

            probabilities = counts / len(group_array)
            entropy = -np.sum(
                probabilities * np.log(probabilities + 1e-10)
            )  # Adding a small value to avoid log(0)
            max_entropy = np.log(len(values)) if len(values) > 1 else 0
            if max_entropy > 0:
                score = 1 - (entropy / max_entropy)
            else:
                score = 1.0

            score_list.append(score)
        return np.round(np.mean(score_list), decimals=3) if score_list else 0.0

    def completeness_score(self, normalization_dict):
        """
        Score from 0 to 1 indicating how well the rattled structures of a known number
        of groups are grouped with other members of the same group.
        1 means all structures are grouped with other members of the same group, 0 means complete separation.
        """
        # Get total number of original structures
        all_structures = []
        for group in normalization_dict.values():
            all_structures.extend(group)

        if not all_structures:
            return 0.0

        # Determine which original structure each belongs to
        all_structures = np.array(all_structures)
        original_groups = np.floor(
            all_structures / (self.number_of_rattled_strucs + 1)
        ).astype(int)
        unique_originals = np.unique(original_groups)

        total_score = 0.0
        total_structures = 0

        # For each original structure, calculate how well its rattled versions are grouped together
        for original_id in unique_originals:
            # Find all structures belonging to this original
            original_indices = np.where(original_groups == original_id)[0]
            original_structure_ids = all_structures[original_indices]

            if len(original_structure_ids) <= 1:
                continue  # Skip if only one structure from this original

            # Find which hash groups these structures ended up in
            structure_to_group = {}
            for group_idx, group in enumerate(normalization_dict.values()):
                for struct_id in group:
                    structure_to_group[struct_id] = group_idx

            # Count how many are in the same groups
            group_assignments = [
                structure_to_group.get(struct_id, -1)
                for struct_id in original_structure_ids
            ]
            group_assignments = np.array([g for g in group_assignments if g != -1])

            if len(group_assignments) == 0:
                continue

            # Calculate completeness for this original structure
            # Count structures in each group
            unique_groups, counts = np.unique(group_assignments, return_counts=True)

            # Perfect completeness = all structures in one group
            # Poor completeness = structures spread across many groups
            max_group_size = np.max(counts)
            completeness = max_group_size / len(group_assignments)

            total_score += completeness * len(group_assignments)
            total_structures += len(group_assignments)

        return (
            np.round(total_score / total_structures, decimals=3)
            if total_structures > 0
            else 0.0
        )

    def plot_results(self, df: pd.DataFrame):
        fig, ax = plt.subplots(figsize=(10, 6))

        # Store line objects for toggling
        lines = []
        labels = []

        # Plot data lines
        for col in df.columns:
            (line,) = ax.plot(df.index, np.abs(df[col] - self.struc_cap), label=col)
            lines.append(line)
            labels.append(col)

        # Add reference line
        # ref_line = ax.axhline(
        #     y=self.struc_cap,
        #     color="r",
        #     linestyle="--",
        #     label="Actual Unique Structures",
        # )
        # lines.append(ref_line)
        # labels.append("Actual Unique Structures")

        ax.set_xlabel("Relative Tolerance")
        ax.set_ylabel("Abs Difference from Actual Unique Structures")
        ax.set_title("LJ38 Benchmark Results")

        # Create interactive legend
        legend = ax.legend()

        # Make legend interactive
        def on_legend_click(event):
            if event.inaxes == legend.axes:
                for i, legend_line in enumerate(legend.get_lines()):
                    if legend_line.contains(event)[0]:
                        # Toggle visibility
                        lines[i].set_visible(not lines[i].get_visible())
                        # Update legend line alpha to show state
                        legend_line.set_alpha(1.0 if lines[i].get_visible() else 0.2)
                        fig.canvas.draw()
                        break

        fig.canvas.mpl_connect("button_press_event", on_legend_click)

        plt.savefig(Path(self.results_dir, "lj38_benchmark_results.png"))
        plt.show()
