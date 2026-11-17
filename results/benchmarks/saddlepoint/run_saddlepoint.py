"""Saddlepoint benchmark: can a global descriptor + DDA combination resolve the uniqueness/similarity
of structures along an atom's path through an LJ cluster, for a given rattle standard deviation?

Writes one folder per (descriptor, std_dev, size) job to ``output/saddlepoint_nb_results_<gd>_avg_tol/``.
Each folder holds lj_data.json, which plot_saddlepoint.py reads.
"""

from pathlib import Path

from ase.calculators.lj import LennardJones
from readysetgo.structure_clustering.global_descriptors.global_soap_descriptor import (
    GlobalSOAPDescriptor,
)
from readysetgo.structure_clustering.global_descriptors.mbtr_descriptor import MBTRDescriptor

from soft_hashing_benchmarking.benchmarks.saddlepoint import SaddlePointBenchmark
from soft_hashing_benchmarking.benchmarks.saddlepoint_q2gi import two_gi_test
from soft_hashing_benchmarking.common.dda_setup import set_up_duplicate_detection_algorithms

OUTPUT_DIR = Path(__file__).resolve().parent / "output"

N_PERTURBATIONS = 200
ALGORITHMS = [f"hash_gauss_{N_PERTURBATIONS}", "hash_gauss_1", "distance_matrix"]
ACCEPTANCE_RATE = 0.5
STD_DEVS = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
SIZES = [3, 4, 5, 6, 7, 8, 9, 10]
DESCRIPTOR_DIMENSIONS = 256
NUMBER_OF_RATTLED_STRUCS = 500
INTERPOLATION_STEPS = 10000
BIN_SEARCH_STEPS = 50


def descriptor_results_dir(global_descriptor, output_dir: Path = OUTPUT_DIR) -> Path:
    return Path(output_dir) / f"saddlepoint_nb_results_{global_descriptor}_avg_tol"


def main(
    output_dir: Path = OUTPUT_DIR,
    global_descriptors: list | None = None,
    sizes: list[int] = SIZES,
    std_devs: list[float] = STD_DEVS,
    algorithms: list[str] = ALGORITHMS,
    descriptor_dimensions: int = DESCRIPTOR_DIMENSIONS,
    number_of_rattled_strucs: int = NUMBER_OF_RATTLED_STRUCS,
    interpolation_steps: int = INTERPOLATION_STEPS,
    bin_search_steps: int = BIN_SEARCH_STEPS,
) -> None:
    """Run every (descriptor, size, std_dev) job. ``global_descriptors=None`` means MBTR + GlobalSOAP."""
    if global_descriptors is None:
        global_descriptors = [MBTRDescriptor(), GlobalSOAPDescriptor()]
    dda_dict = set_up_duplicate_detection_algorithms(AR=ACCEPTANCE_RATE, algorithms=algorithms)

    for global_descriptor in global_descriptors:
        global_descriptor.set_attribute("dimensions", descriptor_dimensions)
        for dda in dda_dict.values():
            dda.set_attribute("global_descriptor_object", global_descriptor)
        base_dir = descriptor_results_dir(global_descriptor, output_dir)

        for size in sizes:
            for std_dev in std_devs:
                working_dir = base_dir / f"std_{std_dev}_size_{size}"
                print(f"{global_descriptor} | size={size} std={std_dev} -> {working_dir}")
                benchmark = SaddlePointBenchmark(
                    input_data_dir=working_dir,  # unused by this benchmark
                    duplicate_detection_object_dict=dda_dict,
                    global_descriptor=global_descriptor,
                    calculator=LennardJones(),
                    results_dir=working_dir,
                    use_default_values=False,
                    struc_cap=0,
                    number_of_rattled_strucs=number_of_rattled_strucs,
                )
                two_gi_test(
                    std_dev=std_dev,
                    size=size,
                    saddlepoint_object=benchmark,
                    working_dir=working_dir,
                    regenerate_data=False,
                    read_json=True,
                    verbose=1,
                    dummy_run=False,
                    interpolation_steps=interpolation_steps,
                    bin_search_steps=bin_search_steps,
                )


if __name__ == "__main__":
    main()
