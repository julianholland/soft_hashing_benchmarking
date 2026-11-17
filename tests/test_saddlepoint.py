import numpy as np
import pandas as pd
import pytest
from ase.cluster import Icosahedron

from soft_hashing_benchmarking.benchmarks.saddlepoint import SaddlePointBenchmark
from soft_hashing_benchmarking.benchmarks.saddlepoint_q2gi import load_lj_data_from_json, save_to_json
from soft_hashing_benchmarking.common.dda_setup import set_up_duplicate_detection_algorithms


@pytest.fixture
def benchmark(tmp_path):
    from readysetgo.structure_clustering.global_descriptors.atomic_distances_descriptor import (
        AtomicDistancesDescriptor,
    )

    return SaddlePointBenchmark(
        duplicate_detection_object_dict=set_up_duplicate_detection_algorithms(algorithms=["hash_10"]),
        global_descriptor=AtomicDistancesDescriptor(),
        number_of_rattled_strucs=1,
        use_default_values=False,
        input_data_dir=tmp_path,
        results_dir=tmp_path,
    )


@pytest.fixture
def cluster():
    atoms = Icosahedron("Ar", noshells=2)
    atoms.positions += np.array([3.0, -1.0, 2.0])
    return atoms


def test_move_com_to_origin(benchmark, cluster):
    moved = benchmark.move_com_to_origin(cluster)
    assert np.allclose(moved.get_center_of_mass(), 0.0, atol=1e-8)


def test_rotate_atom_onto_x_axis(benchmark, cluster):
    centred = benchmark.move_com_to_origin(cluster)
    rotated = benchmark.rotate_atom_onto_x_axis(centred, atom_index=1)
    position = rotated.positions[1]
    assert np.allclose(position[1:], 0.0, atol=1e-6)
    assert position[0] > 0


def test_json_round_trip(tmp_path, cluster):
    lj_data = {
        "df": pd.DataFrame({"algorithm": ["a", "b"], "unique": [1, 2]}),
        "atoms": [cluster, cluster.copy()],
        "mean_displacement": [0.1, 0.01],
        "temperature": 12.5,
        "cell_length": 10.0,
        "q2gi": {"a": 0.5},
    }
    save_to_json(lj_data, tmp_path)
    loaded = load_lj_data_from_json(tmp_path / "lj_data.json")
    assert loaded["temperature"] == pytest.approx(12.5)
    assert loaded["mean_displacement"] == pytest.approx([0.1, 0.01])
    assert len(loaded["atoms"]) == 2
