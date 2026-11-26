import pytest
from soft_hashing_benchmarking.common.adv_descriptor import ADVDescriptor

from soft_hashing_benchmarking.benchmarks.timings import (
    create_random_structure_dataset,
    run_timings_benchmark,
    scaling_factors,
)
from soft_hashing_benchmarking.common.dda_setup import set_up_duplicate_detection_algorithms


def test_random_dataset_has_descriptors():
    structures = create_random_structure_dataset(ADVDescriptor(structure=None, gd_dimensions=16), number_of_structures=4, seed=1)
    assert len(structures) == 4
    assert all("global_descriptor" in s.info for s in structures)


def test_tiny_timings_run():
    ddas = set_up_duplicate_detection_algorithms(algorithms=["hash_5", "distance_matrix"])
    timings, memory = run_timings_benchmark(
        ddas, ADVDescriptor(structure=None, gd_dimensions=16), step_size=5, number_of_structures=20, seed=1
    )
    assert set(timings) == {"MultiHashing_N5", "DistanceMatrix"}
    for name in ddas:
        assert sorted(timings[name]) == [5, 10, 15, 20]
        assert all(t >= 0 for t in timings[name].values())
        assert sorted(memory[name]) == [5, 10, 15, 20]
    # the distance matrix grows as n^2 (8 bytes per entry)
    assert memory["DistanceMatrix"][20] == 8 * 20 * 20
    assert ddas["DistanceMatrix"].vector_count == 0  # templates are never filled


def test_scaling_factors():
    assert scaling_factors({"x": {5: 1.0, 10: 2.0, 15: 3.0}}) == {"x": {"5:10": 2.0}}


def test_dataset_creation_time_sums_batches():
    import pandas as pd

    from soft_hashing_benchmarking.plotting.timings import dataset_creation_time

    df = pd.DataFrame({"Number of Structures": [500, 1000, 1500], "Average Time per Vector": [1e-3, 2e-3, 4e-3]})
    assert dataset_creation_time(df) == pytest.approx(500 * (1e-3 + 2e-3 + 4e-3))


def test_hybrid_flushes_only_every_n_vectors(tmp_path, monkeypatch):
    import numpy as np
    from deduplicate_lib.plugins.duplicate_detection_algorithms.multi_hashing import MultiHashing

    from soft_hashing_benchmarking.benchmarks.timings import time_dda

    flushed_at = []
    original = MultiHashing.flush

    def counting_flush(self):
        flushed_at.append(self.vector_count)
        original(self)

    monkeypatch.setattr(MultiHashing, "flush", counting_flush)
    template = next(iter(set_up_duplicate_detection_algorithms(["hash_index_20"]).values()))
    vectors = np.random.default_rng(0).normal(size=(35, 8))
    timings, memory = time_dda(template, vectors, step_size=5, index_root=tmp_path, hybrid_flush_every=15)
    assert flushed_at == [15, 30, 35]  # every 15 vectors, then after the last batch
    assert sorted(timings) == [5, 10, 15, 20, 25, 30, 35]
    assert all(memory[n] > 0 for n in memory)  # pending hashes count too between flushes
