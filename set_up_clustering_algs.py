from readysetgo.structure_clustering.clustering_algorithms.classic_clustering_euclidean_algorithm import (
    ClassicClusteringEuclideanAlgorithm,
)
from readysetgo.structure_clustering.clustering_algorithms.classic_clustering_euclidean_algorithm_c import (
    ClassicClusteringEuclideanAlgorithmC,
)
from readysetgo.structure_clustering.clustering_algorithms.hashing_clustering_algorithm import (
    HashingClusteringAlgorithm,
)
from readysetgo.structure_clustering.clustering_algorithms.classic_clustering_algorithm import (
    ClassicClusteringAlgorithm,
)
from readysetgo.structure_clustering.clustering_algorithms.classic_clustering_algorithm_c import (
    ClassicClusteringAlgorithmC,
)
from readysetgo.structure_clustering.clustering_algorithms.hashing_clustering_gauss_algorithm import (
    HashingClusteringGaussAlgorithm,
)
from readysetgo.structure_clustering.clustering_algorithms.experimental.hashing_clustering_rand_algorithm import (
    HashingClusteringRandAlgorithm,
)
from readysetgo.structure_clustering.clustering_algorithms.experimental.piecemeal_hashing_clustering_algorithm import (
    PiecemealHashingClusteringAlgorithm,
)
from readysetgo.structure_clustering.global_descriptors.atomic_distances_descriptor import AtomicDistancesDescriptor
from scipy import cluster

def set_up_clustering_algorithms(AR=0.4, algorithms=None):
    if algorithms is None:
        algorithms = ['classic_c', 'hash_10']

    alg_list = []
    for alg in algorithms:
        if 'hash' in alg:
            normalizations = int(alg.split('_')[-1])
        if 'rand' in alg:
            cluster_object = HashingClusteringRandAlgorithm(
                tolerance=0.01,
                atoms_list=[],
                normalizations=normalizations,
                acceptance_rate=AR,
            )
        elif 'piecemeal' in alg:
            pieces = int(alg.split('_')[-2])
            cluster_object = PiecemealHashingClusteringAlgorithm(
                tolerance=0.01,
                atoms_list=[],
                normalizations=normalizations,
                acceptance_rate=AR,
                pieces=pieces,
            )
        elif 'gauss' in alg:
            cluster_object = HashingClusteringGaussAlgorithm(
                tolerance=0.01,
                atoms_list=[],
                normalizations=normalizations,
                acceptance_rate=AR,
            )
        elif 'hash' in alg:
            
            cluster_object = HashingClusteringAlgorithm(
                tolerance=0.01,
                atoms_list=[],
                normalizations=normalizations,
                acceptance_rate=AR,
            )
        elif 'classic_e_c' in alg:
            cluster_object = ClassicClusteringEuclideanAlgorithmC(
                tolerance=0.01,
                atoms_list=[],
            )
        elif 'classic_e' in alg:
            cluster_object = ClassicClusteringEuclideanAlgorithm(
                tolerance=0.01,
                atoms_list=[],
            )
        elif 'classic_c' in alg:
            cluster_object = ClassicClusteringAlgorithmC(
                tolerance=0.01,
                atoms_list=[],
            )
        elif 'classic' in alg:
            cluster_object = ClassicClusteringAlgorithm(
                tolerance=0.01,
                atoms_list=[],
            )
        cluster_object.set_attribute("global_descriptor_object", AtomicDistancesDescriptor())
        alg_list.append(cluster_object)


    return {
        alg.__str__(): alg for alg in alg_list
    }
