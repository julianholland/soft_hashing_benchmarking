from pathlib import Path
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
from plotting import plot_water_rattle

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
    hash_10.__str__(): hash_10,
    # hash_100.__str__(): hash_100,
    # hash_gauss_10.__str__(): hash_gauss_10,
    # hash_gauss_100.__str__(): hash_gauss_100,
    # hash_1.__str__(): hash_1,
    # classic.__str__(): classic,
    # classic_euclidean.__str__(): classic_euclidean,
}


# water_rattle_object = WaterRattleBenchmark(
#     cluster_object_dict=cluster_object_dict,
#     global_descriptor=AtomicDistancesDescriptor(),
#     number_of_md=4,
#     use_default_values=False,
#     input_data_dir=Path("water_rattle_data"),
#     default_ct_dict={},
#     calculator=EMT(),
# )

# water_rattle_df = water_rattle_object.run_benchmark(
#     cluster_tuning_file_path=Path(
#         "water_rattle_tuning_structures/H2O_rattle_99_4MD.extxyz"
#     ),
#     input_rattle_file=Path("water_rattle_data/H2O_rattle_99.extxyz"),
#     read_csv=False,
# )
# plot_water_rattle(water_rattle_df)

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
    cluster_tuning_file_path=Path("lj38_tuning_structures"),
    input_rattle_file=Path("all_lj38.xyz"),
    # read_csv=False,
)
