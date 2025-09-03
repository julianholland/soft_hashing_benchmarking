from calendar import c
from enum import unique
from ase import atoms
from ase.io import read
from readysetgo.structure_clustering.clustering_algorithms import (
    classic_clustering_algorithm,
)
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
from utils import create_randomized_carbon, run_clustering_on_atoms_list
from plotting import plot_water_rattle
from tune_clustering_tolerance import tune_ct, generate_tuning_data
from water_rattle import run_water_rattle_benchmark, read_water_rattle_data
from ase.calculators.emt import EMT
from pathlib import Path
import numpy as np
import pandas as pd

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
    hash_100.__str__(): hash_100,
    hash_gauss_10.__str__(): hash_gauss_10,
    hash_gauss_100.__str__(): hash_gauss_100,
    hash_1.__str__(): hash_1,
    # classic.__str__(): classic,
    # classic_euclidean.__str__(): classic_euclidean,
}


rattle_tune_file = Path("water_rattle_tuning_structures", "H2O_rattle_99_4MD.extxyz")
number_of_md = 5
if not Path.exists(rattle_tune_file):
    water_rattle_tune = generate_tuning_data(
        global_descriptor_object=AtomicDistancesDescriptor(),
        calculator=EMT(),
        input_filename="water_rattle_data/H2O_rattle_99.extxyz",
        output_dirname="water_rattle_tuning_structures",
        save_opt=True,
        number_of_md=number_of_md - 1,
    )

else:
    water_rattle_tune = read(rattle_tune_file, ":")


def get_all_cts(atoms_list, cluster_object_dict):
    cluster_tol_dict = {}
    for name, cluster_object in cluster_object_dict.items():
        clustering_tolerance = tune_ct(
            cluster_object=cluster_object,
            atoms_list=atoms_list,
            target=len(water_rattle_tune) / number_of_md,
        )
        cluster_tol_dict[name] = clustering_tolerance

    return cluster_tol_dict


# begin water rattle benchmark
# tune cluster for central water rattle
print("Tuning clustering tolerances...")
# cluster_tol_dict = get_all_cts(water_rattle_tune, cluster_object_dict)

cluster_tol_dict = {
    "HashingClusteringAlgorithm_N10": 0.0061,
    "HashingClusteringGaussAlgorithm_N10": 0.0065,
    "HashingClusteringAlgorithm_N1": 0.0061,
    "ClassicClusteringAlgorithm": 0.002,
    "ClassicClusteringEuclideanAlgorithm": 0.0023,
    "HashingClusteringAlgorithm_N100": 0.0061,
    "HashingClusteringGaussAlgorithm_N100": 0.0065,
}
print(cluster_tol_dict)


def water_rattle_benchmark(
    cluster_object_dict, cluster_tol_dict, global_descriptor, read_csv
):
    if read_csv and Path.exists(Path("water_rattle_benchmark_results.csv")):
        df = pd.read_csv("water_rattle_benchmark_results.csv", index_col=0)
    else:
        data_array = np.zeros((100, len(cluster_object_dict)))
        water_rattle_data_lol = read_water_rattle_data(
            "water_rattle_data", global_descriptor
        )
        for i, cluster_object in enumerate(cluster_object_dict.values()):
            print(cluster_object.__str__())
            cluster_object.set_attribute(
                "tolerance", cluster_tol_dict[cluster_object.__str__()]
            )
            unique_structure_num_list = run_water_rattle_benchmark(
                water_rattle_data_lol, cluster_object
            )
            data_array[:, i] = unique_structure_num_list

        if Path.exists(Path("water_rattle_benchmark_results.csv")):
            df = pd.read_csv("water_rattle_benchmark_results.csv", index_col=0)
            for col in cluster_object_dict.keys():
                df[col] = data_array[:, i]
        else:
            df = pd.DataFrame(
                data_array, columns=[name for name in cluster_object_dict.keys()]
            )
        df.to_csv("water_rattle_benchmark_results.csv", index=True)
    return df


water_rattle_df = water_rattle_benchmark(
    cluster_object_dict, cluster_tol_dict, AtomicDistancesDescriptor(), read_csv=False
)
plot_water_rattle(water_rattle_df)
