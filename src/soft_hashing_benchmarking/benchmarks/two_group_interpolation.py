"""Two-group interpolation (the "saddlepoint" benchmark), copied from multi_hash_paper_data
(src/multi_hash_paper_data/benchmarks/two_group_interpolation.py) with its methodology unchanged.

Changes, all for deduplicate_lib >= 1.0 or this repo:
- Tolerance: the paper called the pre-1.0 ``PerturbedDatasetReclustering(tolerance_dataset_array=..., ...)`` with
  ``perturbations_per_vector=1``, i.e. a plain binary search over the given (structure-perturbed) vectors. 1.0 removed
  that argument (its PDR always adds vector noise), so the same search runs through ``common.tuning.PrecomputedTuningSet``
  (deduplicate_lib's binary search, same target / threshold / steps).
- ``get_interpolation_distances_array``: dropped ``compute_hash_vector_dictionary()`` (removed in 1.0; hash tables are
  built by ``pre_dda_processing``).
- Descriptors go through ``common.descriptors`` so readysetgo MBTR / GlobalSOAP work as well as ADV.
- ``interpolation_steps`` / ``binary_search_steps`` are constructor arguments (defaults 10000 / 30, as hard-coded in the
  paper) so tests can run small; ``structure_directory`` defaults to ``data/lj_all/xyz`` (identical files).
- ``compute_temperature``: ``structure.calc = ...`` instead of the deprecated ``set_calculator()``.
- Logger is named ``two_group_interpolation`` (the paper reused ``timings_and_memory_benchmark``);
  ``log_to_console=False`` leaves console output to the caller (e.g. a ``TqdmLogTail``).
- The base-structure set-up at the start of ``run_benchmark`` is ``prepare_base_structure`` (same steps), so
  ``base_isomers`` can return the unrattled LxI / ExI for plotting.
"""

from pathlib import Path
import random
from ase.io import read
from ase import Atom, Atoms
from ase.visualize import view
from ase.calculators.lj import LennardJones
import numpy as np
from tqdm import std
from deduplicate_lib.core.duplicate_detection_algorithm import (
    DuplicateDetectionAlgorithm,
)
from scipy.spatial.transform import Rotation as R
from soft_hashing_benchmarking.common.adv_descriptor import GlobalDescriptor
import matplotlib.pyplot as plt
from brokenaxes import brokenaxes
from deduplicate_lib.plugins.duplicate_detection_algorithms.multi_hashing import (
    MultiHashing,
)
from soft_hashing_benchmarking.common.adv_descriptor import ADVDescriptor
from soft_hashing_benchmarking.common.descriptors import is_paper_style
from soft_hashing_benchmarking.common.logging_utils import setup_logger, time_logger
from soft_hashing_benchmarking.common.paths import DATA_DIR
from soft_hashing_benchmarking.common.tuning import PrecomputedTuningSet

class TwoGroupInterpolation:
    def __init__(
        self,
        global_descriptor: GlobalDescriptor,
        dda_object: DuplicateDetectionAlgorithm,
        number_of_perturbations=10,
        perturbation_magnitude=0.01,
        structure_size=2,
        structure_directory=DATA_DIR / "lj_all" / "xyz",
        plot_results=False,
        pdr_threshold_method="tight",
        output_dir=Path("../results", "two_group_interpolation"),
        interpolation_steps=10000,
        binary_search_steps=30,
        log_to_console=True,
    ):
        self.global_descriptor = global_descriptor
        self.number_of_perturbations = number_of_perturbations
        self.perturbation_magnitude = perturbation_magnitude
        self.structure_size = structure_size
        self.structure_directory = structure_directory
        self.dda_object = dda_object
        self.plot_results = plot_results
        self.pdr_threshold_method = pdr_threshold_method
        self.output_dir = output_dir
        self.interpolation_steps = interpolation_steps
        self.binary_search_steps = binary_search_steps
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        self.logger = setup_logger(self.output_dir / "run.log", "two_group_interpolation", stream=log_to_console)

        self.dda_object = dda_object
        self.global_descriptor = global_descriptor

        methods_to_time = [
            "load_structure",
            "create_perturbed_structures",
            # "compute_mean_of_moving_atom_perturbations",
            "compute_mean_of_global_descriptor_perturbations",
            "assign_global_descriptor_to_structures",
            "create_lxi_and_exi_from_structures",
            "compute_dda_tolerance_with_pdr",
            "create_interpolations_from_lxi_to_exi",
            # "define_exi_and_lxi_ranges",
            "get_interpolation_duplicate_check_array",
            "get_interpolation_distances_array",
            "run_benchmark",
        ]
        for method_name in methods_to_time:
            method = getattr(self, method_name)
            setattr(self, method_name, time_logger(logger=self.logger)(method))

    def load_structure(self):
        if self.structure_size == 2:
            self.structure: Atoms = Atoms(
                "C2",
                positions=[(1.122, 0, 0), (0, 0, 0)],
            )
        elif self.structure_size >= 3 and self.structure_size <= 150:
            read_structure = read(
                self.structure_directory / f"{self.structure_size}.xyz",
                format="xyz",
                index=0,
            )
            if isinstance(read_structure, list):
                self.structure = read_structure[0]
            else:
                self.structure = read_structure
        else:
            raise ValueError(
                f"Invalid structure size {self.structure_size}. Must be between 2 and 150 inclusive."
            )

    def get_outermost_atom_index(self, structure: Atoms) -> int:
        com = structure.get_center_of_mass()
        distances_from_com = np.linalg.norm(structure.get_positions() - com, axis=1)
        outermost_atom_index = int(np.argmax(distances_from_com))
        return outermost_atom_index

    def get_max_x_distance_from_outermost_atom(
        self, structure: Atoms, moving_atom_index: int
    ) -> float:
        moving_atom_position = structure[moving_atom_index].position
        x_distances_from_moving_atom = np.abs(
            structure.get_positions()[:, 0] - moving_atom_position[0]
        )
        max_x_distance = np.max(x_distances_from_moving_atom)
        return max_x_distance

    def set_cell_length(self, max_x_distance: float) -> None:
        self.cell_length = 20 + max_x_distance

    def move_com_to_origin(self, structure: Atoms) -> Atoms:
        new_structure = structure.copy()
        com = new_structure.get_center_of_mass()
        # com = min(lj_cluster.positions[:,0])
        new_structure.positions = new_structure.positions - com
        return new_structure

    def rotate_outer_atom_to_x_axis(
        self, structure: Atoms, moving_atom_index: int
    ) -> Atoms:
        new_structure = structure.copy()
        moving_atom = new_structure[moving_atom_index]
        ma_norm = moving_atom.position / np.linalg.norm(moving_atom.position)
        axis = np.cross(ma_norm, [1, 0, 0])
        axis_norm = np.linalg.norm(axis)
        angle = np.arccos(np.dot(ma_norm, [1, 0, 0]))
        if axis_norm != 0:
            axis = axis / axis_norm
            rot = R.from_rotvec(angle * axis)
            new_structure.positions = rot.apply(new_structure.positions)

        return new_structure

    def create_perturbed_structures(self, structure, moving_atom_index):
        pertrubed_structures = [structure]
        for seed in range(self.number_of_perturbations):
            rattled_structure = structure.copy()
            rattled_structure.rattle(
                stdev=self.perturbation_magnitude, rng=np.random.default_rng(803 + seed)
            )
            rattled_structure = self.rotate_outer_atom_to_x_axis(
                rattled_structure, moving_atom_index=moving_atom_index
            )
            pertrubed_structures.append(rattled_structure)

        return pertrubed_structures

    def compute_mean_of_moving_atom_perturbations(self, structures, moving_atom_index):
        moving_atom_list = [structure[moving_atom_index] for structure in structures]
        x_positions = np.array(
            [moving_atom.position[0] for moving_atom in moving_atom_list]
        )
        std_dev = np.std(x_positions)
        mean = np.mean(x_positions)
        return mean, std_dev
    
    def compute_mean_of_global_descriptor_perturbations(self, structures):
        global_descriptor_array = np.array(
            [structure.info["global_descriptor"] for structure in structures]
        )
        std_dev = np.max(np.std(global_descriptor_array, axis=0))
        mean = np.mean(global_descriptor_array, axis=0)
        return mean, std_dev

    def create_lxi_and_exi_from_structures(self, structures, moving_atom_index):
        atom_index_without_moving_atom = [
            i for i in range(len(structures[0])) if i != moving_atom_index
        ]

        structures_without_moving_atom = [
            structure.copy()[atom_index_without_moving_atom] for structure in structures
        ]
        if isinstance(structures_without_moving_atom[0], Atom):
            opposite_cluster_atoms_list = [
                Atom(
                    "C",
                    position=structure_without_moving_atom.position
                    * np.array([-1, 1, 1])
                    + np.array([self.cell_length / 2, 0, 0]),
                )
                for structure_without_moving_atom in structures_without_moving_atom
            ]
        else:
            opposite_cluster_atoms_list = []
            for structure_without_moving_atom in structures_without_moving_atom:
                opposite_cluster_atoms_position = (
                    structure_without_moving_atom.positions * np.array([-1, 1, 1])
                    + np.array([self.cell_length / 2, 0, 0])
                )
                opposite_cluster_atoms = structure_without_moving_atom.copy()
                opposite_cluster_atoms.positions = opposite_cluster_atoms_position
                opposite_cluster_atoms_list.append(opposite_cluster_atoms)

        lxi_structures = [
            structures[i] + opposite_cluster_atoms_list[i]
            for i in range(len(structures))
        ]

        mid_point = self.cell_length / 4
        exi_structures = []
        for lxi_structure in lxi_structures:
            exi_structure = lxi_structure.copy()
            exi_structure.positions[moving_atom_index] = np.array([mid_point, 0, 0])
            exi_structures.append(exi_structure)

        # save the base lxi and exi structures for plotting ranges
        self.lxi_structure = lxi_structures[0]
        lxi_structures.pop(0)
        self.exi_structure = exi_structures[0]
        exi_structures.pop(0)

        return lxi_structures, exi_structures

    def compute_global_descriptor(self, structure: Atoms) -> np.ndarray:
        if not is_paper_style(self.global_descriptor):  # readysetgo MBTR / GlobalSOAP
            self.global_descriptor.set_attribute("structure", structure)
            return np.asarray(self.global_descriptor.make_char_vec(), dtype=float)
        self.global_descriptor.structure = structure
        return self.global_descriptor.compute_descriptor()

    def assign_global_descriptor_to_structures(self, structures):
        for structure in structures:
            structure.info["global_descriptor"] = self.compute_global_descriptor(
                structure
            )

    def compute_dda_tolerance_with_pdr(self, structures, pdr_target) -> float:
        self.dda_object.max_vector_array_size = len(structures)
        self.dda_object.set_dataset_array(np.array(
            [structure.info["global_descriptor"] for structure in structures]
        ))
        # print(len(structures[0]))
        # print(np.max(structures[0].info["global_descriptor"]))
        # plt.plot(self.dda_object.dataset_array[0])
        # plt.plot(self.dda_object.dataset_array[-1])
        # plt.legend()
        # plt.show()
        
        self.dda_object.pre_dda_processing()

        # randomized_indices = np.random.permutation(len(structures))
        # self.dda_object.dataset_array = self.dda_object.dataset_array[randomized_indices]
        # pre-1.0 PDR with perturbations_per_vector=1 == binary search over these vectors (see module docstring)
        tolerance_calculator = PrecomputedTuningSet(
            self.dda_object,
            tuning_vectors=self.dda_object.dataset_array,
            target_unique_vectors=pdr_target,
            threshold=self.pdr_threshold_method,
            binary_search_steps=self.binary_search_steps,
        )

        return tolerance_calculator.calculate_tolerance()

    def create_interpolations_from_lxi_to_exi(
        self, steps, lxi_range, exi_range, moving_atom_index
    ):

        interpolated_structures = []

        moving_atom_positons = np.linspace(
            lxi_range[0], exi_range[1], steps, endpoint=True
        )

        for moving_atom_position in moving_atom_positons:
            intermediate_structure = self.lxi_structure.copy()
            intermediate_structure.positions[moving_atom_index] = np.array(
                [moving_atom_position, 0, 0]
            )
            interpolated_structures.append(intermediate_structure)

        return interpolated_structures

    def define_exi_and_lxi_ranges(
        self, lxi_perturbed_structures, exi_perturbed_structures, moving_atom_index, sigma
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        lxi_mean, lxi_std_dev = self.compute_mean_of_moving_atom_perturbations(
            lxi_perturbed_structures, moving_atom_index=moving_atom_index
        )
        exi_mean, exi_std_dev = self.compute_mean_of_moving_atom_perturbations(
            lxi_perturbed_structures, moving_atom_index=moving_atom_index
        )
        # self.assign_global_descriptor_to_structures(lxi_perturbed_structures + exi_perturbed_structures)
        # lxi_mean, lxi_std_dev= self.compute_mean_of_global_descriptor_perturbations(lxi_perturbed_structures)
        # exi_mean, exi_std_dev= self.compute_mean_of_global_descriptor_perturbations(exi_perturbed_structures)
        self.computed_std_dev = (lxi_std_dev + exi_std_dev) / 2

        lxi_range = (
            self.structure.positions[moving_atom_index][0] - (lxi_std_dev * sigma),
            self.structure.positions[moving_atom_index][0] + (lxi_std_dev * sigma),
        )  # alternatively use self.structure.positions[moving_atom_index][0]
        exi_range = (
            float(self.cell_length / 4 - (exi_std_dev * sigma)),
            float(self.cell_length / 4 + (exi_std_dev * sigma)),
        )
        # mean_lxi_range = (
        #     mean,
        #     mean + std_dev,
        # )  # alternatively use self.structure.positions[moving_atom_index][0]
        # mean_exi_range = ( self.cell_length / 4 - std_dev, self.cell_length / 4)

        return lxi_range, exi_range

    def compute_q_in_q_out_q2gi(
        self,
        results_array: np.ndarray,
        moving_atom_index: int,
        interpolated_structures: list,
        lxi_range: tuple[float, float],
        exi_range: tuple[float, float],
    ) -> tuple[float, float, float]:

        total_q_in_count = 0
        total_q_out_count = 0
        correct_q_in_count = 0
        correct_q_out_count = 0
        for i, structure in enumerate(interpolated_structures):
            if (
                lxi_range[0]
                <= structure.positions[moving_atom_index][0]
                <= lxi_range[1]
                or exi_range[0]
                <= structure.positions[moving_atom_index][0]
                <= exi_range[1]
            ):
                total_q_in_count += 1
                if not results_array[i]:
                    correct_q_in_count += 1
            else:
                total_q_out_count += 1
                if results_array[i]:
                    correct_q_out_count += 1

        q_in = correct_q_in_count / total_q_in_count if total_q_in_count > 0 else 0
        q_out = correct_q_out_count / total_q_out_count if total_q_out_count > 0 else 0
        q2gi = q_in + q_out - 1

        return q_in, q_out, q2gi

    def plot_q2gi_results(
        self, interpolated_structures, duplicate_bool_array, lxi_ranges, exi_ranges
    ):
        sample_step_conversion = (len(interpolated_structures) - 1) / (
            exi_ranges[1] - lxi_ranges[0]
        )

        fig = plt.figure(figsize=(10, 5))
        bax = brokenaxes(
            xlims=(
                (-10, 1000),
                (
                    len(interpolated_structures) - 1000,
                    len(interpolated_structures) + 10,
                ),
            ),
            hspace=0.05,
            fig=fig,
        )
        bax.plot(duplicate_bool_array)
        bax.axvline(x=0, color="r", label="LXI range")
        bax.axvline(
            x=sample_step_conversion * (lxi_ranges[1] - lxi_ranges[0]),
            color="r",
            label="LXI range",
        )
        bax.axvline(
            x=sample_step_conversion * (exi_ranges[0] - lxi_ranges[0]),
            color="r",
            label="EXI range",
        )
        bax.axvline(
            x=sample_step_conversion * (exi_ranges[1] - lxi_ranges[0]),
            color="r",
            label="LXI range",
        )
        # bax.axvline(x=lxi_ranges[1], color='r', label='LXI range')
        # plt.xlim(-10, 100)
        plt.show()

    def get_interpolation_duplicate_check_array(self, interpolated_structures):
        duplicate_bool_array = np.zeros(len(interpolated_structures), dtype=bool)

        structure_list = [self.lxi_structure, self.exi_structure]
        self.assign_global_descriptor_to_structures(structure_list)
        self.dda_object.max_vector_array_size = 3
        self.dda_object.set_dataset_array(np.array(
            [struct.info["global_descriptor"] for struct in structure_list]
        ))
        
        self.dda_object.pre_dda_processing()

        for i, structure in enumerate(interpolated_structures):
            self.dda_object.input_vector = structure.info[
                "global_descriptor"
            ]  # this is not getting assigned, the input vectors are different
            duplicate_bool_array[i] = self.dda_object.duplicate_check()

        return duplicate_bool_array

    def get_interpolation_distances_array(self, interpolated_structures):
        structure_list = [self.lxi_structure, self.exi_structure]
        self.assign_global_descriptor_to_structures(structure_list)
        distances_array = np.zeros((len(interpolated_structures), len(structure_list)))
        for i, structure in enumerate(interpolated_structures):
            for j in range(len(structure_list)):
                self.dda_object.set_dataset_array(np.array(
                    [structure_list[j].info["global_descriptor"]]
                ))

                self.dda_object.pre_dda_processing()
                self.dda_object.input_vector = structure.info[
                    "global_descriptor"
                ]  # this is not getting assigned, the input vectors are different

                if isinstance(self.dda_object, MultiHashing):
                    distances_array[i, j] = self.dda_object.get_uniqueness_score()

                else:
                    distances_array[i, j] = self.dda_object.calculate_distance(
                        structure_list[j].info["global_descriptor"],
                        structure.info["global_descriptor"],
                    )

        return distances_array
    
    def compute_temperature(self, structures):
        calculator = LennardJones()
        energies = []
        for structure in structures:
            structure.calc = calculator
            energy = structure.get_potential_energy()
            energies.append(energy)
        
        #     T=\frac{2}{3}\frac{\sigma_\varepsilon}{k_B}
        kb_to_ev = 8.617333262145e-5

        return (2/3) * (np.std(energies) / kb_to_ev)
        

    def prepare_base_structure(self) -> int:
        """Load the LJ cluster, centre it, turn its outermost (moving) atom onto the x-axis and set the cell length.
        Returns the moving atom's index."""
        self.load_structure()
        moving_atom_index = self.get_outermost_atom_index(self.structure)
        self.structure = self.move_com_to_origin(self.structure)
        self.structure = self.rotate_outer_atom_to_x_axis(
            self.structure, moving_atom_index
        )
        max_x_distance = self.get_max_x_distance_from_outermost_atom(
            self.structure, moving_atom_index
        )
        self.set_cell_length(max_x_distance)
        return moving_atom_index

    def base_isomers(self) -> tuple[Atoms, Atoms, int]:
        """The unrattled LxI (low-x isomer: the cluster plus its mirror image, moving atom in place) and ExI
        (equidistant-x isomer: the moving atom at the midpoint between the two groups) for ``structure_size``, as
        ``run_benchmark`` builds them, and the moving atom's index."""
        moving_atom_index = self.prepare_base_structure()
        self.create_lxi_and_exi_from_structures([self.structure], moving_atom_index)
        return self.lxi_structure, self.exi_structure, moving_atom_index

    def run_benchmark(self):
        # set up base structure
        moving_atom_index = self.prepare_base_structure()
        if isinstance(self.global_descriptor, ADVDescriptor):
            self.global_descriptor.max_distance = np.linalg.norm(
                np.eye(3) * self.cell_length
            )
        # create lxi and exi structures and compute tolerance
        perturbed_structures = self.create_perturbed_structures(
            self.structure, moving_atom_index
        )
        lxi_structures, exi_structures = self.create_lxi_and_exi_from_structures(
            perturbed_structures, moving_atom_index
        )
        lxi_range, exi_range = self.define_exi_and_lxi_ranges(
            lxi_structures, exi_structures, moving_atom_index, sigma=1
        )
        self.assign_global_descriptor_to_structures(lxi_structures + exi_structures)

        tolerance = self.compute_dda_tolerance_with_pdr(
            lxi_structures + exi_structures, pdr_target=2
        )
        # create interpolations and run through dda
        interpolated_structures = self.create_interpolations_from_lxi_to_exi(
            steps=self.interpolation_steps,
            lxi_range=lxi_range,
            exi_range=exi_range,
            moving_atom_index=moving_atom_index,
        )
        self.assign_global_descriptor_to_structures(interpolated_structures)
        self.dda_object.tolerance = tolerance

        duplicate_bool_array = self.get_interpolation_duplicate_check_array(
            interpolated_structures
        )
        # uniqueness_score_array = self.get_interpolation_distances_array(
        #     interpolated_structures
        # )
        # plt.axhline(self.dda_object.acceptance_threshold)
        # plt.plot(uniqueness_score_array[:,0], label='LXI distance')
        # plt.plot(uniqueness_score_array[:,1], label='EXI distance')
        # plt.show()


        if self.plot_results:
            self.plot_q2gi_results(
                interpolated_structures, duplicate_bool_array, lxi_range, exi_range
            )
        # return q2gi scores
        q_in, q_out, q2gi = self.compute_q_in_q_out_q2gi(
            results_array=~duplicate_bool_array,
            moving_atom_index=moving_atom_index,
            interpolated_structures=interpolated_structures,
            lxi_range=lxi_range,
            exi_range=exi_range,
        )

        temperature = self.compute_temperature(perturbed_structures)
        return q_in, q_out, q2gi, temperature
