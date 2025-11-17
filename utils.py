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



def quick_plot_from_csv(file_path: Path):
    df = pd.read_csv(file_path, index_col=0)
    for col in df.columns:
        plt.plot(df.index, df[col], label=col)
    plt.legend()
    plt.xlabel(df.index.name)
    plt.title("Unique Structures vs. Tolerance")
    plt.show()
