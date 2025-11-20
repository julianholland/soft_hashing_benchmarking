from matplotlib import pyplot as plt
from numpy.random import f, normal
from readysetgo.structure_clustering.clustering_algorithms import (
    HashingClusteringAlgorithm,
)
from benchmark_core import Benchmark
from tune_clustering_tolerance import generate_tuning_data, tune_ct
from utils import quick_plot_from_csv
from pathlib import Path
from ase.io import read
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
        unique_condition="membership_score",
        fmax=0.05,
        rattle_std=0.1,
        regenerate_data=False,
        bin_search_steps=20,
        rattle_levels=3,
        rattle_step_size=0.001,
        verbose=0,
    ):
        # read in all lj38 structures
        lj38_atoms_path = Path("lj38_data/all_lj38.xyz")
        lj38_atoms_list = self.load_all_lj38_structure(lj38_atoms_path)

        Path.mkdir(self.results_dir, exist_ok=True)

        # tune cluster tolerances
        cluster_tol_dict = self.get_all_cts(
            tuning_atoms_list=lj38_atoms_list,
            bin_search_steps=bin_search_steps,
            unique_condition=unique_condition,
            target_structures=len(lj38_atoms_list),
            target_upper=False,
            verbose=verbose,
        )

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
            else:
                lj38_rattled_atoms_list = read(rattled_lj38_file_path, ":")

            
        
        
        
        if verbose > 0:
            print(
                f"Generating {self.number_of_rattled_strucs} x {len(lj38_atoms_list)} tuning structures with rattle std: {rattle_std}"
            )
        lj38_rattled_atoms_list = generate_tuning_data(
            global_descriptor_object=self.global_descriptor,
            calculator=self.calculator,
            atoms_list=lj38_atoms_list,
            output_file_path=Path(
                self.results_dir,
                f"{len(lj38_atoms_list)}_lj38_{self.number_of_rattled_strucs}_deformed.xyz",
            ),
            save_opt=False,
            number_of_rattled_strucs=self.number_of_rattled_strucs,
            rattle_type="rattle",
            rattle_std=rattle_std,
            read_output_structures=regenerate_data is False,
            fmax=fmax,
            verbose=verbose,
        )

        for cluster_object in self.cluster_object_dict.values():
            print("LJ38 benchmark for", cluster_object.__str__())
            cluster_object.set_attribute("atoms_list", lj38_rattled_atoms_list)

            if range_min_max:
                min_tol = self.target_structure_binary_search(
                    cluster_object,
                    lj38_rattled_atoms_list,
                    target_structures=int(
                        len(lj38_rattled_atoms_list)
                        / (self.number_of_rattled_strucs + 1)
                    )
                    + 20,
                    start_max=1.0,
                    vote=vote,
                )
                max_tol = self.target_structure_binary_search(
                    cluster_object,
                    lj38_rattled_atoms_list,
                    target_structures=int(
                        len(lj38_rattled_atoms_list)
                        / (self.number_of_rattled_strucs + 1)
                    )
                    - 20,
                    start_max=1.0,
                    vote=vote,
                )

                print(f"min_tol {min_tol} max_tol {max_tol}")
                tol_array = np.linspace(min_tol, max_tol, num=steps)
            else:
                tuned_tol = cluster_tol_dict[cluster_object.__str__()]
                tol_array = np.linspace(
                    tuned_tol - (tuned_tol * 0.5),
                    tuned_tol + (tuned_tol * 0.5),
                    num=steps,
                )

            unique_structures_by_tolerance_list = []

            extra_info_list = []
            for tolerance in tqdm(tol_array):
                cluster_object.set_attribute("tolerance", tolerance)
                unique_structures = self.unique_structures_from_list_of_atom_lists(
                    [lj38_rattled_atoms_list], cluster_object, vote, verbose=0
                )[0]
                if isinstance(cluster_object, HashingClusteringAlgorithm):
                    extra_info_list.append(
                        self.hash_dict_check(
                            lj38_rattled_atoms_list,
                            cluster_object=cluster_object,
                            tolerance=tolerance,
                        )
                    )
                # print("tolerance", tolerance, "unique strucs", unique_structures)
                unique_structures_by_tolerance_list.append(unique_structures)

            dict_str = f"{cluster_object.__str__()}_{'vote' if vote else 'ar'}"
            cluster_object_unique_structures_dict[dict_str] = (
                unique_structures_by_tolerance_list
            )
            cluster_object_extra_info_dict[dict_str] = {
                "Average Groups Error": np.abs(
                    np.array(extra_info_list)[:, 0] - self.struc_cap
                )
                / 20,
                "Separation Score": np.array(extra_info_list)[:, 1],
                "Completeness Score": np.array(extra_info_list)[:, 2],
            }

        df = self.add_data_to_df(
            Path(
                self.results_dir, f"{rattled_lj38_file_path.stem}_benchmark_results.csv"
            ),
            cluster_object_unique_structures_dict,
            np.linspace(0, 1, num=steps),
            "Relative Tolerance",
        )
        if cluster_object_extra_info_dict:
            for cluster_object_extra_info in cluster_object_extra_info_dict.values():
                print(cluster_object_extra_info)
                ei_df = pd.DataFrame(cluster_object_extra_info)
                print(ei_df)
                ei_df.insert(0, "Relative Tolerance", np.linspace(0, 1, num=steps))
                ei_df.set_index("Relative Tolerance", inplace=True)
                ei_df.to_csv(
                    Path(
                        self.results_dir,
                        f"{rattled_lj38_file_path.stem}_extra_info.csv",
                    ),
                    index=True,
                )
                quick_plot_from_csv(
                    Path(
                        self.results_dir,
                        f"{rattled_lj38_file_path.stem}_extra_info.csv",
                    )
                )

        df.to_csv(
            Path(
                self.results_dir, f"{rattled_lj38_file_path.stem}_benchmark_results.csv"
            ),
            index=True,
        )
        return df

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
