from tkinter import font
from benchmark_core import Benchmark
from ase import Atoms
from ase.visualize import view
import numpy as np
import pandas as pd
import time
from readysetgo.structure_clustering.clustering_algorithms.hashing_clustering_algorithm import (
    HashingClusteringAlgorithm,
)
import matplotlib.pyplot as plt
from tqdm import tqdm
from pympler import asizeof


class TimingsBenchmark(Benchmark):
    def create_random_structure_dataset(
        self,
        number_of_structures: int,
        number_of_atoms: int = 5,
        density: float = 1.7,
        seed: int = 803,
        assign_global_descriptor: bool = True,
    ) -> list[Atoms]:
        """
        Docstring for create_random_structure_dataset

        :param self: Description
        :param number_of_atoms: Number of atoms in each structure
        :type number_of_atoms: int
        :param density: density of desired cubic structure in gram per cubic centimeter
        :type density: float
        :param number_of_structures: Number of structures to generate
        :type number_of_structures: int
        :param seed: Random seed for reproducibility
        :type seed: int
        :return: List of generated structures
        :rtype: list
        """

        def get_side_length(
            num_atoms: int, density: float, atom_mass: float = 12.011
        ) -> float:
            avogadro_number = 6.022e23  # atoms/mol
            total_weight = (
                atom_mass * num_atoms
            ) / avogadro_number  # weight of one atom in grams
            total_volume = total_weight / density
            side_length = (total_volume ** (1 / 3)) * 1e8  # in angstroms

            return side_length

        side_length = get_side_length(number_of_atoms, density)
        structure_list = []
        rng = np.random.default_rng(seed)
        for _, i in enumerate(list(range(number_of_structures))):
            positions = rng.uniform(0, side_length, size=(number_of_atoms, 3))
            structure = Atoms(
                positions=positions,
                symbols=["C"] * number_of_atoms,
                cell=[side_length] * 3,
                pbc=True,
            )
            structure.info["id"] = i
            if assign_global_descriptor:
                self.global_descriptor.set_attribute("structure", structure)
                structure.info["global_descriptor"] = (
                    self.global_descriptor.make_char_vec()
                )
            structure_list.append(structure)
        return structure_list

    def catch_anomolous_timing(
        self,
        elapsed_time,
        cluster_object,
        step_size,
        partial_list,
        uniqueness_vote_array,
        hash_dict,
    ):
        print("Catching anomolous timing...")
        list_cut = step_size
        list_cut = len(partial_list)
        old_atoms_list = partial_list[:-list_cut]

        cluster_object.set_attribute("atoms_list", [])
        hash_dict = cluster_object.create_hashing_dict()

        for atoms in old_atoms_list:
            unique_structure, uniqueness_vote_array, hash_dict = (
                cluster_object.add_new_atoms(atoms, hash_dict)
            )

        print("tested atoms:", [atoms.info["id"] for atoms in partial_list[-list_cut:]])
        for atoms in partial_list[-list_cut:]:
            start_time = time.time()
            unique_structure, uniqueness_vote_array, hash_dict = (
                cluster_object.add_new_atoms(atoms, hash_dict)
            )
            single_elapsed_time = time.time() - start_time
            # print(f"Time taken to add structure {atoms.info['id']}: {single_elapsed_time:.6f} seconds")
            # print(f"Uniqueness vote array: {uniqueness_vote_array}", unique_structure)
        print(
            f"Total time for batch: {elapsed_time:.6f} seconds for {step_size} structures."
        )

    def double_test(self, dict_of_dicts):
        """checks for scaling by checking the time taken to add N structures vs 2N structures"""
        scaling_factors_dict_of_dicts = {algorithm_name: {} for algorithm_name in dict_of_dicts.keys()}
        for algorithm_name, input_dict in dict_of_dicts.items():
            sizes = list(input_dict.keys())
            inputs = list(input_dict.values())
            for i in range(len(sizes)):
                n = sizes[i]
                if 2 * n in sizes:
                    input_n = inputs[i]
                    input_2n = input_dict[2 * n]
                    scaling_factor = input_2n / input_n
                    print(
                        f"Algorithm: {algorithm_name}, Structures: {n} to {2*n}, Time: {input_n:.6f}s to {input_2n:.6f}s, Scaling factor: {scaling_factor:.2f}"
                    )
                    scaling_factors_dict_of_dicts[algorithm_name][f'{n}:{2*n}'] = scaling_factor

        # plt.bar(
        #     range(len(scaling_factors_dict_of_dicts)),
        #     [np.mean(list(scaling_factors_dict_of_dicts[alg].values())) for alg in scaling_factors_dict_of_dicts.keys()],
        #     tick_label=list(scaling_factors_dict_of_dicts.keys()),
        # )
        # plt.ylabel("Average Scaling Factor (2N/N)")
        # plt.title("Scaling Factor of Duplicate Detection Algorithms")
        # plt.axhline(y=2, color='r', linestyle='--', label='Ideal Scaling')
        # plt.legend()
        # plt.show()

    def run_benchmark(
        self, step_size: int = 10, number_of_structures: int = 5000, seed: int 
        = 803
    ) -> tuple[dict, dict]:
        structure_list = self.create_random_structure_dataset(
            number_of_structures=number_of_structures,
            number_of_atoms=5,
            density=1.6,
            seed=seed,
            assign_global_descriptor=True,
        )

        timings_dict_of_dicts = {}
        memory_dict_of_dicts = {}
        for cluster_object in self.cluster_object_dict.values():
            timings_dict = {}
            memory_dict = {}
            partial_list = []
            print(f"Running benchmark for {str(cluster_object)}")
            if isinstance(cluster_object, HashingClusteringAlgorithm):
                hash_array = cluster_object.create_preinitialised_hashing_array(
                    size=int(number_of_structures * 1.2)
                )
                cluster_object.set_attribute("atoms_list", [])

                for i in tqdm(range(step_size, len(structure_list) + 1, step_size)):
                    new_atoms_list = structure_list[i - step_size : i]
                    partial_list.extend(new_atoms_list)
                    start_time = time.time()
                    for atoms in new_atoms_list:
                        unique_structure, uniqueness_vote_array, hash_array = (
                            cluster_object.add_new_atoms(atoms, hash_array)
                        )
                    elapsed_time = time.time() - start_time
                    memory_dict[len(partial_list)] = asizeof.asizeof(
                        hash_array[hash_array != 0]
                    )
                    # print(f'{elapsed_time/step_size:.6f} seconds per structure for batch ending with id {structure_list[i-1].info["id"]}')
                    if elapsed_time/step_size>0.01 and i > 2*step_size:
                        print("Anomolous timing detected!")
                        if i == step_size:
                            print(f"initialisation time: {elapsed_time:.6f} seconds for {step_size} structures")
                            continue
                        else:
                            self.catch_anomolous_timing(elapsed_time, cluster_object, step_size, partial_list, uniqueness_vote_array, hash_array)
                            raise ValueError("Anomolous timing detected, see above for details.")
                    print(f"Structures in database: {len(partial_list)}, Average time taken: {elapsed_time/step_size:.6f} seconds")
                    timings_dict[len(partial_list)] = elapsed_time / step_size

            else:
                cluster_object.set_attribute("atoms_list", [])
                cluster_object.set_attribute("dist_mat", np.array([]))
                cluster_object.set_attribute("global_descriptor_array", np.array([]))
                for i in tqdm(range(step_size, len(structure_list) + 1, step_size)):
                    new_atoms_list = structure_list[i - step_size : i]
                    start_time = time.time()
                    for atoms in new_atoms_list:
                        partial_list.extend([atoms])
                        cluster_object.set_attribute("atoms_list", partial_list)
                        cluster_object.group()
                    elapsed_time = time.time() - start_time
                    memory_dict[len(partial_list)] = asizeof.asizeof(
                        cluster_object.dist_mat
                    )
                    timings_dict[len(partial_list)] = elapsed_time / step_size

            timings_dict_of_dicts[str(cluster_object)] = timings_dict
            memory_dict_of_dicts[str(cluster_object)] = memory_dict 

        return timings_dict_of_dicts, memory_dict_of_dicts

    def plot_results(self, timings_dict_of_dicts, memory_dict_of_dicts, timings_error: dict = None, memory_error: dict = None):
        chop_front = 0
        fig, (ax_time, ax_mem) = plt.subplots(2, 1, figsize=(10, 10), sharex=True)

        # Plot timing results
        ax_time.set_title("Duplicate Detection Algorithm Timing and Memory Benchmark")
        max_structures = max(max(d.keys()) for d in timings_dict_of_dicts.values())
        extrapolate_to = int(max_structures * 30)  # Extrapolate to 1.5x max
        # extrapolate_to = int(700000)
        x_extrapolate = np.linspace(0, extrapolate_to, 1000)

        for idx, (algorithm_name, timings_dict) in enumerate(
            timings_dict_of_dicts.items()
        ):
            sizes = list(timings_dict.keys())[chop_front:]
            times = list(timings_dict.values())[chop_front:]
            ax_time.errorbar(sizes, times, yerr=list(timings_error[algorithm_name].values())[chop_front:] if timings_error else None, 
                             marker="o", linestyle="-", capsize=4, label='')
            # Add polynomial fit
            z = np.polyfit(
                np.array(sizes[1:]),
                np.array(times[1:]),
                2,
            )
            
            ax_time.plot(x_extrapolate, np.polyval(z, x_extrapolate), linestyle='--', color=['C0', 'C1', 'C2', 'C3'][idx], label=f'{algorithm_name} fit')
            print(
                f"Time fit for {algorithm_name}: y = {z[0]:.6e}x^2 + {z[1]:.6e}x + {z[2]:.6e}"
            )
        ax_time.set_ylabel("Average Time to Check Structure (seconds)")
        # ax_time.legend(loc="upper left")
        ax_time.grid(True)

        # Plot memory results
        scatter_points = []
        for idx, (algorithm_name, memory_dict) in enumerate(
            memory_dict_of_dicts.items()
        ):
            sizes = list(memory_dict.keys())[chop_front:]
            memory = [m/1e9 for m in list(memory_dict.values())[chop_front:]]
            print("max memory for", algorithm_name, max(memory))
            ax_mem.errorbar(sizes, memory, yerr=list(memory_error[algorithm_name].values())[chop_front:] if memory_error else None, 
                             marker="o", linestyle="-", capsize=4, label=algorithm_name)
            # ax_mem.plot(sizes, memory, marker="s", linestyle="-", label=algorithm_name)
            # Add polynomial fit
            if algorithm_name == "ClassicClusteringEuclideanAlgorithmC":
                fit_degree = 2
            else:
                fit_degree = 1
            print("Fitting memory for", algorithm_name, "with degree", fit_degree)
            z = np.polyfit(np.array(sizes[1:]),
                           np.array(memory[1:]),
                           fit_degree,
                           )
            ax_mem.plot(x_extrapolate, np.polyval(z, x_extrapolate), linestyle='--', color=['C0', 'C1', 'C2', 'C3'][idx], label=f'{algorithm_name} fit')
        
            for i in range(1, 11):
                i_gb=2**i
                
                if algorithm_name == "ClassicClusteringEuclideanAlgorithmC":
                    x_at_i = np.roots([z[0], z[1], z[2]-i_gb])
                else:
                    x_at_i = np.roots([z[0], z[1]-i_gb])

                print(f"Memory usage of {i_gb} GB reached at approximately {x_at_i} structures for {algorithm_name}")
                if np.any(x_at_i > 0):
                    scatter_points.append((x_at_i[x_at_i > 0][0],i_gb))
                # ax_mem.scatter(np.polyval(z, i), i, marker='x', color='black')
                # ax_mem.text(i, np.polyval(z, i), f"{algorithm_name} structures")
            
            # print(f"Memory fit for {algorithm_name}: y = {z[0]:.6e}x^2 + {z[1]:.6e}x + {z[2]:.6e}")
        
        ax_mem.scatter(*zip(*scatter_points), marker='x', color='black', label='Estimated Memory Milestones')
        ax_mem.set_xlabel("Number of Structures in Database")
        ax_mem.set_ylabel("Memory Usage (GB)")
        ax_mem.set_xlim(0, extrapolate_to)
        ax_mem.set_ylim(0, 100)

        ax_mem.legend(loc="upper left")
        ax_mem.grid(True)

        plt.tight_layout()
        plt.show()


    def plot_for_slides(self, timings_dict_of_dicts, timings_error: dict = None, extrapolate_to: int = 700000):
        fig, ax_time = plt.subplots(1, 1, figsize=(12, 6))
        plt.rcParams.update({'font.size': 18})
        colours = [ "#006c66", "#a5b631"]
        plot_grid=[True, True]
        # Plot timing results
        # ax_time.set_title("Duplicate Detection Algorithm Timing Benchmark")
        for idx, (algorithm_name, timings_dict) in enumerate(timings_dict_of_dicts.items()):
            sizes = list(timings_dict.keys())
            times = list(timings_dict.values())
            if 'ClassicClustering' in algorithm_name:
                short_algorithm_name = 'distance matrix'
            elif 'HashingClustering' in algorithm_name:
                short_algorithm_name = 'multi hash'
            
            if plot_grid[idx]:
                ax_time.plot(sizes, times, marker="o", linestyle="-", linewidth=4, markersize=4, color=colours[idx], label='')
                ax_time.errorbar(sizes, times, yerr=list(timings_error[algorithm_name].values()) if timings_error else None, 
                                marker="o", linestyle="-", capsize=6, elinewidth=3, color=colours[idx], label=short_algorithm_name)
        ax_time.set_xlabel("Number of Structures in Database", fontsize=16)
        ax_time.set_ylabel("Average Time to Check Structure (seconds)", fontsize=16)
        ax_time.legend(loc="upper left")
        ax_time.set_xlim(400, 5100)
        ax_time.set_ylim(0, 0.178)
        ax_time.tick_params(axis='both', which='major', labelsize=14)
        ax_time.grid(True)

        plt.tight_layout()
        plt.savefig("timings_for_slides_both.png", dpi=300)
        plt.show()