from readysetgo.structure_clustering.duplicate_detection_algorithms.distance_matrix_duplicate_detection import DistanceMatrixDuplicateDetection
from readysetgo.structure_clustering.duplicate_detection_algorithms.hashing_duplicate_detection import HashingDuplicateDetection
from readysetgo.structure_clustering.global_descriptors.atomic_distances_descriptor import AtomicDistancesDescriptor
from scipy import cluster

def set_up_duplicate_detection_algorithms(AR=0.4, algorithms=None):
    if algorithms is None:
        algorithms = ['hash_200', 'dist']

    alg_list = []
    for alg in algorithms:
        if 'hash' in alg:
            perturbations = int(alg.split('_')[-1])
        if 'gauss' in alg:
            cluster_object = HashingDuplicateDetection(
                tolerance=0.01,
                global_descriptor_object=AtomicDistancesDescriptor(),
                atoms_list=[],
                perturbations=perturbations,
                acceptance_rate=AR,
            )
        elif 'dist' in alg:
            cluster_object = DistanceMatrixDuplicateDetection(
                tolerance=0.01,
                atoms_list=[],
                global_descriptor_object=AtomicDistancesDescriptor(),
            )
        
        alg_list.append(cluster_object)


    return {
        alg.__str__(): alg for alg in alg_list
    }
