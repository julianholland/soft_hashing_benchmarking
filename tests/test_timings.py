from readysetgo.structure_clustering.global_descriptors.atomic_distances_descriptor import (
    AtomicDistancesDescriptor,
)

from soft_hashing_benchmarking.benchmarks.timings import (
    create_random_structure_dataset,
    run_timings_benchmark,
    scaling_factors,
)
from soft_hashing_benchmarking.common.dda_setup import set_up_duplicate_detection_algorithms


def test_random_dataset_has_descriptors():
    structures = create_random_structure_dataset(AtomicDistancesDescriptor(), number_of_structures=4, seed=1)
    assert len(structures) == 4
    assert all("global_descriptor" in s.info for s in structures)


def test_tiny_timings_run():
    ddas = set_up_duplicate_detection_algorithms(algorithms=["hash_5", "distance_matrix"])
    timings, memory = run_timings_benchmark(
        ddas, AtomicDistancesDescriptor(), step_size=5, number_of_structures=20, seed=1
    )
    for name in ddas:
        assert sorted(timings[name]) == [5, 10, 15, 20]
        assert all(t >= 0 for t in timings[name].values())
        assert sorted(memory[name]) == [5, 10, 15, 20]


def test_scaling_factors():
    assert scaling_factors({"x": {5: 1.0, 10: 2.0, 15: 3.0}}) == {"x": {"5:10": 2.0}}
