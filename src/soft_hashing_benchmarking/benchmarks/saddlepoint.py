from ase import Atoms
import numpy as np
from ase.io import read, write
from pathlib import Path
from soft_hashing_benchmarking.benchmarks._base import Benchmark
from soft_hashing_benchmarking.common.paths import DATA_DIR
from soft_hashing_benchmarking.common.tuning_data import generate_tuning_data, optimize_structure
from readysetgo.structure_clustering.global_descriptors.utils.format_atoms_list import (
    assign_id_and_global_descriptor_to_atoms_list,
)
from matplotlib import pyplot as plt
import pandas as pd
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm


class SaddlePointBenchmark(Benchmark):
    def get_base_gm_lj_structure(self, lj_cluster_size):
        if lj_cluster_size == 2:
            lj_cluster = Atoms(
                "C2",
                positions=[(1.122, 0, 0), (0, 0, 0)],
            )

        elif lj_cluster_size > 2 and lj_cluster_size <= 150:
            result = read(
                Path(DATA_DIR, "lj_all", "xyz", f"{lj_cluster_size}.xyz"), format="xyz", index=0
            )
            lj_cluster: Atoms = result if isinstance(result, Atoms) else result[0]

        else:
            raise ValueError(
                f"lj_cluster_size must be between 2 and 150. Not {lj_cluster_size}"
            )

        optimized = optimize_structure(
            lj_cluster, calculator=self.calculator, fmax=0.05
        )
        if optimized is not None:
            lj_cluster = optimized
        else:
            raise ValueError("optimize_structure returned None, expected Atoms object.")

        atom_furthest_from_com: int = self.select_atom_furthest_from_com(lj_cluster)

        lj_cluster: Atoms = self.rotate_atom_onto_x_axis(
            lj_cluster, atom_index=atom_furthest_from_com
        )
        lj_cluster: Atoms = self.move_com_to_origin(lj_cluster)

        # swap indexes so largest x atom is first
        if atom_furthest_from_com != 0:
            zero_position = lj_cluster[0].position
            largest_x_atom_position = lj_cluster[atom_furthest_from_com].position
            swapped_atoms = lj_cluster.copy()
            swapped_atoms[0].position = largest_x_atom_position
            swapped_atoms[atom_furthest_from_com].position = zero_position
            swapped_atoms[0].symbol = "O"
            lj_cluster = swapped_atoms

        return lj_cluster.copy()

    def select_atom_furthest_from_com(self, lj_cluster: Atoms) -> int:
        com = lj_cluster.get_center_of_mass()
        distances = np.linalg.norm(lj_cluster.positions - com, axis=1)
        furthest_atom_index = np.argmax(distances)
        return int(furthest_atom_index)

    def move_com_to_origin(self, lj_cluster):
        new_structure = lj_cluster.copy()
        com = new_structure.get_center_of_mass()
        # com = min(lj_cluster.positions[:,0])
        new_structure.positions = new_structure.positions - com
        return new_structure

    def rotate_atom_onto_x_axis(self, lj_cluster, atom_index=0):
        new_structure = lj_cluster.copy()
        moving_atom = new_structure[atom_index]
        ma_norm = moving_atom.position / np.linalg.norm(moving_atom.position)
        axis = np.cross(ma_norm, [1, 0, 0])
        axis_norm = np.linalg.norm(axis)
        angle = np.arccos(np.dot(ma_norm, [1, 0, 0]))
        if axis_norm != 0:
            axis = axis / axis_norm
            rot = R.from_rotvec(angle * axis)
            new_structure.positions = rot.apply(new_structure.positions)

        return new_structure

    def generate_saddlepoint_structures(
        self,
        lj_cluster: Atoms,
        steps: int = 3,
        lj_cluster_width: float | None = None,
        offset: float = 0.0,
        range: tuple | None = None,
        add_mid: bool = False,
    ) -> list[Atoms]:
        base_cell = 10.0

        moving_atom_index = int(np.argmax(lj_cluster.positions[:, 0]))
        moving_atom = lj_cluster[moving_atom_index]
        if lj_cluster_width is None:
            lj_cluster_width = np.max(lj_cluster.positions[:, 0]) - np.min(
                lj_cluster.positions[:, 0]
            )
        assert lj_cluster_width is not None
        this_cell = base_cell + (float(lj_cluster_width) * 2)

        lj_cluster = self.move_com_to_origin(lj_cluster)
        lj_cluster = self.rotate_atom_onto_x_axis(lj_cluster, atom_index=0)

        # remove moving atom from cluster
        lj_cluster_without_moving_atom = lj_cluster.copy()
        lj_cluster_without_moving_atom.pop(moving_atom_index)

        # create mirrored cluster
        opposite_cluster_atoms = lj_cluster_without_moving_atom.copy()
        opposite_cluster_atoms.positions = (
            opposite_cluster_atoms.positions * np.array([-1, 1, 1])
        ) + np.array([this_cell / 2, 0, 0])

        # assemble base structure
        base_atoms = (
            lj_cluster_without_moving_atom + opposite_cluster_atoms + moving_atom
        )
        base_atoms.cell = this_cell * np.ones(3)

        if range is None:
            saddlepoint_atom_pos = np.linspace(
                moving_atom.position[0] - offset,
                (this_cell / 2) - moving_atom.position[0] + offset,
                steps,
            )

        else:
            if add_mid:
                pos_0 = (this_cell / 4) - (range[1] - range[0]) / 2
                pos_1 = (this_cell / 4) + (range[1] - range[0]) / 2
            else:
                pos_0 = range[0]
                pos_1 = range[1]
            saddlepoint_atom_pos = np.linspace(pos_0 - offset, pos_1 + offset, steps)

        saddlepoint_structures = []

        for pos in saddlepoint_atom_pos:
            new_structure = base_atoms.copy()

            new_structure.positions[-1] = (pos, 0, 0)
            saddlepoint_structures.append(new_structure)

        # write(
        #     Path(self.results_dir, "interpolated_structures.xyz"),
        #     saddlepoint_structures,
        #     format="extxyz",
        # )
        return saddlepoint_structures

    def run_benchmark(
        self,
        lj_cluster_size: int = 2,
        fmax: float | None = 0.05,
        md_temp: int = 300,
        rattle_std: float = 0.1,
        regenerate_data: bool = False,
        dummy_run: bool = False,
        interpolation_steps: int = 10000,
        bin_search_steps: int = 50,
        verbose: int = 0,
    ):
        if dummy_run:
            self.number_of_rattled_strucs = 3
            interpolation_steps = 10000
            bin_search_steps = 2

        # retrieve lj cluster and find width
        lj_cluster: Atoms = self.get_base_gm_lj_structure(lj_cluster_size)
        lj_cluster_width = np.max(lj_cluster.positions[:, 0]) - np.min(
            lj_cluster.positions[:, 0]
        )
        if verbose > 1:
            print(f"original x pos: {lj_cluster[0].position[0]:.5f} Å")
        if verbose > 0:
            print(
                f"Generating rattled LJ cluster size {lj_cluster_size} with width {lj_cluster_width:.2f} Å"
            )
        if self.use_default_values:
            cluster_tol_dict = self.default_ct_dict
        else:
            # generate tuning data with given rattle std dev
            lj_deformed_atoms_list_rc = generate_tuning_data(
                global_descriptor_object=self.global_descriptor,
                calculator=self.calculator,
                atoms_list=[lj_cluster],
                output_file_path=Path(self.results_dir, "lj_deformed_tuning_data.xyz"),
                save_opt=True,
                number_of_rattled_strucs=self.number_of_rattled_strucs,
                rattle_type="rattle",
                rattle_std=rattle_std,
                read_output_structures=regenerate_data is False,
                fmax=fmax,
                md_temp=md_temp,
                verbose=verbose,
            )
            
            if verbose > 0:
                print(
                    f"mean x pos after rot center: {np.mean(np.array([atoms[0].position[0] for atoms in lj_deformed_atoms_list_rc]))}"
                )
            if verbose > 1:
                plt.hist(
                    [atoms[0].position[0] for atoms in lj_deformed_atoms_list_rc],
                    bins=300,
                )
                plt.axvline(
                    x=lj_cluster[0].position[0],
                    color="r",
                    linestyle="--",
                    label="Original LJ Atom X Position",
                )
                plt.xlabel("Central Atom x Position (Å)")
                plt.ylabel("Count")
                plt.title(
                    f"Histogram of Central Atom x Positions for Rattle Std Dev {rattle_std} Å"
                )
                plt.legend()
                plt.show()
            write(
                Path(self.results_dir, "lj_deformed_tuning_data.xyz"),
                lj_deformed_atoms_list_rc,
                format="extxyz",
            )

            # generate saddlepoint structures from rattled structures
            saddlepoint_tuning_atoms_list = []
            for lj_deformed_atoms in lj_deformed_atoms_list_rc:
                saddlepoint_tuning_atoms_list.extend(
                    self.generate_saddlepoint_structures(
                        steps=3,
                        lj_cluster=lj_deformed_atoms,
                        lj_cluster_width=lj_cluster_width,
                    )[:2]
                )  # only two structures for tuning first and last should be the same
            saddlepoint_tuning_atoms_list = (
                assign_id_and_global_descriptor_to_atoms_list(
                    self.global_descriptor, saddlepoint_tuning_atoms_list
                )
            )
            write(
                Path(
                    self.results_dir,
                    "saddlepoint_full_tuning_data.xyz",
                ),
                saddlepoint_tuning_atoms_list,
                format="extxyz",
            )

            # find clustering tolerances for each cluster object based on tuning data
            cluster_tol_dict = self.get_all_cts(
                tuning_atoms_list=saddlepoint_tuning_atoms_list,
                bin_search_steps=bin_search_steps,
                verbose=verbose,
                ct_bound="average",
            )

        # create default structures and interpolated structures
        # default structure moving atom x position should occur at the mean of the positions form the tuning structures
        base_saddlepoint_atoms_list = self.generate_saddlepoint_structures(
            steps=3, lj_cluster=lj_cluster
        )[:2]

        moving_atom_index = int(np.argmax(lj_cluster.positions[:, 0]))
        std_dev_x = np.std(
            np.array(
                [
                    atoms[moving_atom_index].position[0]
                    for atoms in lj_deformed_atoms_list_rc
                ]
            )
        )
        mean_x = np.mean(
            np.array(
                [
                    atoms[moving_atom_index].position[0]
                    for atoms in lj_deformed_atoms_list_rc
                ]
            )
        )
        if verbose > 0:
            print(
                f"Saddle Point Benchmark moving atom x position std dev: {std_dev_x:.2f} Å, mean: {mean_x:.2f} Å"
            )
        if verbose > 1:
            print(
                f"difference between tuning data x position and original lj structure {abs(mean_x - lj_cluster[0].position[0]):.5f} Å"
            )
        new_saddlepoint_atoms_list = self.generate_saddlepoint_structures(
            steps=int(interpolation_steps / 2),
            lj_cluster=lj_cluster,
            offset=float(std_dev_x * 1.01),
        )
        new_saddlepoint_atoms_list.extend(
            self.generate_saddlepoint_structures(
                steps=int(interpolation_steps / 4),
                lj_cluster=lj_cluster,
                offset=float(std_dev_x * 1.01),
                range=(mean_x - std_dev_x, mean_x + std_dev_x),
            )
        )
        new_saddlepoint_atoms_list.extend(
            self.generate_saddlepoint_structures(
                steps=int(interpolation_steps / 4),
                lj_cluster=lj_cluster,
                offset=float(std_dev_x * 1.01),
                range=(mean_x - std_dev_x, mean_x + std_dev_x),
                add_mid=True,
            )
        )

        # sort the list by moving atom x position

        new_saddlepoint_atoms_list = sorted(
            new_saddlepoint_atoms_list, key=lambda atoms: atoms[-1].position[0]
        )
        # write(f'fordamian_lj_size_{lj_cluster_size}.xyz', new_saddlepoint_atoms_list, format="extxyz")
        # assign all structures their global descriptors
        base_saddlepoint_atoms_list = assign_id_and_global_descriptor_to_atoms_list(
            self.global_descriptor, base_saddlepoint_atoms_list
        )
        new_saddlepoint_atoms_list = assign_id_and_global_descriptor_to_atoms_list(
            self.global_descriptor, new_saddlepoint_atoms_list
        )

        # base_saddlepoint_atoms_list=self.assign_id_to_atoms_list(base_saddlepoint_atoms_list)
        # new_saddlepoint_atoms_list=self.assign_id_to_atoms_list(new_saddlepoint_atoms_list, start_id=len(base_saddlepoint_atoms_list))

        # perform clustering for each cluster object
        duplicate_detection_object_unique_structures_dict = {}
        for dda in self.duplicate_detection_object_dict.values():
            if verbose > 0:
                print("Saddle Point benchmark for", dda.__str__())
            dda.set_attribute("tolerance", cluster_tol_dict[dda.__str__()])
            og_unique_structures = self.unique_structures_from_list_of_atom_lists(
                [base_saddlepoint_atoms_list],
                dda,
                verbose=verbose,
            )[0]

            if verbose > 0:
                print(
                    "Original unique structures:",
                    og_unique_structures,
                    "with tolerance:",
                    cluster_tol_dict[dda.__str__()],
                )

            unique_structures_by_new_atoms_pos_list = []
            if verbose > 0:
                print(
                    f"Evaluating {len(new_saddlepoint_atoms_list)} new saddlepoint structures"
                )
            for new_atoms in tqdm(new_saddlepoint_atoms_list, disable=verbose == 0):
                atoms_list = base_saddlepoint_atoms_list + [new_atoms]
                atoms_list = assign_id_and_global_descriptor_to_atoms_list(self.global_descriptor, atoms_list)
                atoms_list = self.assign_id_to_atoms_list(atoms_list)
                unique_structures = (
                    self.unique_structures_from_list_of_atom_lists(
                        [atoms_list],
                        dda,
                        verbose=0,
                    )[0]
                    - og_unique_structures
                )
                unique_structures_by_new_atoms_pos_list.append(unique_structures)
            duplicate_detection_object_unique_structures_dict[dda.__str__()] = (
                unique_structures_by_new_atoms_pos_list
            )

        # save results to csv
        # df = self.add_data_to_df(
        #     filename=f"{self.results_dir}/saddlepoint_benchmark_results.csv",
        #     data_dict=duplicate_detection_object_unique_structures_dict,
        #     index_col=[pos.positions[-1][0] for pos in new_saddlepoint_atoms_list],
        #     index_col_name="SaddlePoint",
        #     reset=True,
        #     verbose=verbose,
        # )
        # df.to_csv(f"{self.results_dir}/saddlepoint_benchmark_results.csv", index=True)
        df = pd.DataFrame(
            duplicate_detection_object_unique_structures_dict,
            index=[pos.positions[-1][0] for pos in new_saddlepoint_atoms_list],
        )

        return df

    def plot_results(self, data: pd.DataFrame):
        plt.figure(figsize=(10, 6))
        for col in data.columns:
            plt.plot(data.index, data[col], label=col)
        plt.xlabel("Central Atom Distance From Edge (Å)")
        plt.ylabel("Unique Structures")
        plt.title("Saddle Point Benchmark Results")
        plt.legend()
        plt.savefig(Path(self.results_dir, "saddlepoint_benchmark_results.png"))
        plt.show()
