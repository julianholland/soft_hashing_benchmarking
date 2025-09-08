from pathlib import Path
from pandas import read_csv
from readysetgo.structure_clustering.clustering_algorithms.classic_clustering_euclidean_algorithm import (
    ClassicClusteringEuclideanAlgorithm,
)
from readysetgo.structure_clustering.clustering_algorithms.hashing_clustering_algorithm import (
    HashingClusteringAlgorithm,
)
from readysetgo.structure_clustering.clustering_algorithms.classic_clustering_algorithm import (
    ClassicClusteringAlgorithm,
)
from readysetgo.structure_clustering.clustering_algorithms.hashing_clustering_gauss_algorithm import (
    HashingClusteringGaussAlgorithm,
)
from readysetgo.structure_clustering.global_descriptors.atomic_distances_descriptor import (
    AtomicDistancesDescriptor,
)
from water_rattle import WaterRattleBenchmark
from lj38 import LJ38Benchmark
from plotting import plot_water_rattle, plot_lj38

from ase.calculators.emt import EMT
from ase.calculators.lj import LennardJones

hash_10 = HashingClusteringAlgorithm(
    tolerance=0.01,
    atoms_list=[],
    normalizations=10,
    acceptance_rate=0.4,
)
hash_100 = HashingClusteringAlgorithm(
    tolerance=0.01,
    atoms_list=[],
    normalizations=100,
    acceptance_rate=0.4,
)

hash_gauss_10 = HashingClusteringGaussAlgorithm(
    tolerance=0.01,
    atoms_list=[],
    normalizations=10,
    acceptance_rate=0.4,
)
hash_gauss_100 = HashingClusteringGaussAlgorithm(
    tolerance=0.01,
    atoms_list=[],
    normalizations=100,
    acceptance_rate=0.4,
)

hash_1 = HashingClusteringAlgorithm(
    tolerance=0.01,
    atoms_list=[],
    normalizations=1,
    acceptance_rate=0.4,
)
classic = ClassicClusteringAlgorithm(
    tolerance=0.01,
    atoms_list=[],
)

classic_euclidean = ClassicClusteringEuclideanAlgorithm(
    tolerance=0.01,
    atoms_list=[],
)

cluster_object_dict = {
    # hash_1.__str__(): hash_1,
    # hash_10.__str__(): hash_10,
    # hash_100.__str__(): hash_100,
    # hash_gauss_10.__str__(): hash_gauss_10,
    # hash_gauss_100.__str__(): hash_gauss_100,
    classic.__str__(): classic,
    # classic_euclidean.__str__(): classic_euclidean,
}

benchmarks_to_run = ["lj38"]  # , "lj38"]

if "water_rattle" in benchmarks_to_run:
    
    water_rattle_object = WaterRattleBenchmark(
        cluster_object_dict=cluster_object_dict,
        global_descriptor=AtomicDistancesDescriptor(),
        number_of_md=4,
        use_default_values=False,
        input_data_dir=Path("water_rattle_data"),
        default_ct_dict={},
        calculator=EMT(),
    )

    water_rattle_df = water_rattle_object.run_benchmark(
        cluster_tuning_file_path=Path(
            "water_rattle_tuning_structures/H2O_rattle_99_4MD.extxyz"
        ),
        input_rattle_file=Path("water_rattle_data/H2O_rattle_99.extxyz"),
        read_csv=False,
    )
    plot_water_rattle(water_rattle_df)

if "lj38" in benchmarks_to_run:
    lj38_object = LJ38Benchmark(
        cluster_object_dict=cluster_object_dict,
        global_descriptor=AtomicDistancesDescriptor(),
        number_of_md=4,
        use_default_values=False,
        input_data_dir=Path("lj38_data"),
        default_ct_dict={},
        calculator=LennardJones(),
    )

    lj38_df = lj38_object.run_benchmark(
        rattled_lj38_file=Path('all_lj38_rattled.xyz'),
        input_data_file_name="all_lj38.xyz",

    )
    print(lj38_df)
    plot_lj38(lj38_df) 