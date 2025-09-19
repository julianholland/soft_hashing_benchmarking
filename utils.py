from tqdm import tqdm
from ase import Atoms, atoms
from ase.optimize import BFGS
import numpy as np
from ase.units import mol
from readysetgo.structure_clustering.clustering_algorithms.hashing_clustering_algorithm import (
    HashingClusteringAlgorithm,
)
from readysetgo.structure_clustering.clustering_algorithms.core import (
    ClusteringAlgorithm,
)
from benchmark_core import Benchmark
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

def create_randomized_carbon(
    carbons=5, calculator=None, number_of_structures=1, density=1.0
):
    atoms_list = []
    box_side_length = (carbons * 1e-24 * mol) / density
    for _ in tqdm(range(number_of_structures)):
        atoms = Atoms(
            f"C{carbons}",
            positions=np.random.rand(carbons, 3) * box_side_length,
            cell=np.eye(3) * box_side_length,
            pbc=True,
        )
        atoms.calc = calculator
        opt = BFGS(atoms, logfile=None)
        opt.run(fmax=0.05, steps=200)
        atoms_list.append(atoms)
    return atoms_list


def target_structure_binary_search(
    cluster_object : ClusteringAlgorithm,
    benchmark_object: Benchmark,
    atoms_list: "list[Atoms]",
    steps: int = 20,
    target_structures: int = 100,
    start_min: float = 0.0,
    start_max: float = 5.0,
    vote: bool = False,
):
    """
    Perform a binary search to find the optimal tolerance for the clustering algorithm
    that results in a number of unique structures close to the target number.
    """
    cluster_object.set_attribute("atoms_list", atoms_list)
    tolerance = start_max / 2
    best_min = start_min
    best_max = start_max

    for _ in range(steps):
        cluster_object.set_attribute("tolerance", tolerance)
        unique_structures = benchmark_object.unique_structures_from_list_of_atom_lists(
            [atoms_list],
            cluster_object,
            vote=vote,
            verbose=0,
        )[0]
        exact_list=[]
        # more tolerance means less unique structures
        if unique_structures < target_structures: # if unique structures is less than target we need to decrease tolerance
            # decrease tolerance by moving max down
            print(f"{unique_structures} found for tolerance: {tolerance}. Decreasing tolerance")
            best_max = tolerance
        elif unique_structures > target_structures: # if unique structures is more than target we need to increase tolerance
            # increase tolerance by moving min up
            print(f"{unique_structures} found for tolerance: {tolerance}. Increasing tolerance")
            best_min = tolerance
        else: # we found the exact number of unique structures save and continue searching
            exact_list.append(tolerance)
            if target_structures == 1: # if target is 1 lower the tolerance until we find more than 1
                print(f"{unique_structures} found for tolerance: {tolerance}. Decreasing tolerance")
                best_max = tolerance
            elif target_structures == len(atoms_list): # if target is max increase tolerance until we find less than max
                print(f"{unique_structures} found for tolerance: {tolerance}. Increasing tolerance")
                best_min = tolerance
            
        tolerance = (best_min + best_max) / 2
    if len(exact_list) > 0:
        tolerance = exact_list[-1]
    
    return tolerance

def quick_plot_from_csv(file_path: Path):
    df = pd.read_csv(file_path, index_col=0)
    for col in df.columns:
        plt.plot(df.index, df[col], label=col)
    plt.legend()
    plt.xlabel(df.index.name)
    plt.title("Unique Structures vs. Tolerance")
    plt.show()
