import pandas as pd
import pytest
from readysetgo.structure_clustering.global_descriptors.atomic_distances_descriptor import (
    AtomicDistancesDescriptor,
)

from soft_hashing_benchmarking.applications.felix import save_atoms_list_as_hdf5
from soft_hashing_benchmarking.benchmarks.timings import create_random_structure_dataset

from .conftest import load_script, pngs

pytestmark = pytest.mark.workflow


@pytest.fixture
def small_h5(tmp_path):
    """30 random structures + 1 exact copy, standing in for the 2.9 GB data/Felix_repo/subset.h5."""
    structures = create_random_structure_dataset(AtomicDistancesDescriptor(), number_of_structures=30, seed=7)
    structures.append(structures[0].copy())
    for atoms in structures:
        atoms.info = {}  # the real file holds raw structures
    path = tmp_path / "subset.h5"
    save_atoms_list_as_hdf5(structures, path)
    return path


def test_felix_run_and_plot(tmp_path, small_h5):
    output_dir = tmp_path / "output"
    run = load_script("applications/felix/run_felix.py")
    run.main(
        input_h5=small_h5,
        output_dir=output_dir,
        tuning_structures=10,
        sweep_structures=31,
        sweep_steps=3,
        bin_search_steps=10,
    )
    df = pd.read_csv(output_dir / run.SWEEP_CSV_NAME)
    assert list(df.columns) == ["tolerance", "unique_structures", "eliminations"]
    assert len(df) == 3
    assert df["unique_structures"].iloc[0] <= 30  # the exact copy is always caught

    plot = load_script("applications/felix/plot_felix.py")
    plot.main(output_dir=output_dir)
    assert pngs(output_dir) == ["tolerance_effect_on_uniqueness.png"]
