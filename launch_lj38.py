from lj38 import LJ38Benchmark
from set_up_clustering_algs import set_up_clustering_algorithms
from ase.calculators.lj import LennardJones
from pathlib import Path
from readysetgo.structure_clustering.global_descriptors.atomic_distances_descriptor import (
    AtomicDistancesDescriptor,
)

if __name__ == "__main__":
    n = 200
    alg_list = [
        f"hash_gauss_{n}",
        # "classic_e_c",
    ]
    cluster_object_dict = set_up_clustering_algorithms(AR=0.5, algorithms=alg_list)

    lj38_benchmark_object = LJ38Benchmark(
        cluster_object_dict=cluster_object_dict,
        global_descriptor=AtomicDistancesDescriptor(),
        number_of_rattled_strucs=100,
        use_default_values=False,
        input_data_dir=Path("lj38_data"),
        results_dir=Path("lj38_results"),
        calculator=LennardJones(),
        struc_cap=0,
    )

    lj38_benchmark_object.run_benchmark(unique_condition="ar",
                                        rattle_std=0.001,
                                        rattle_step_size=0.001,
                                        rattle_levels=2,
                                        verbose=1,
                                        regenerate_data=False,
                                        fmax=None)
