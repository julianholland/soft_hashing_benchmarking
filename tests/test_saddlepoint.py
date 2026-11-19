"""Unit tests for the two-group interpolation (saddlepoint) benchmark."""

import numpy as np
import pytest
from ase import Atoms
from deduplicate_lib.plugins.duplicate_detection_algorithms.distance_matrix import DistanceMatrix
from deduplicate_lib.plugins.duplicate_detection_algorithms.multi_hashing import MultiHashing

from soft_hashing_benchmarking.benchmarks.two_group_interpolation import TwoGroupInterpolation
from soft_hashing_benchmarking.common.adv_descriptor import ADVDescriptor


@pytest.fixture
def benchmark(tmp_path):
    return TwoGroupInterpolation(
        global_descriptor=ADVDescriptor(structure=None),
        dda_object=DistanceMatrix(),
        number_of_perturbations=5,
        perturbation_magnitude=0.01,
        structure_size=3,
        output_dir=tmp_path,
        interpolation_steps=200,
    )


def test_loads_lj_minimum_and_aligns_outer_atom(benchmark):
    benchmark.load_structure()
    assert len(benchmark.structure) == 3
    index = benchmark.get_outermost_atom_index(benchmark.structure)
    aligned = benchmark.rotate_outer_atom_to_x_axis(benchmark.move_com_to_origin(benchmark.structure), index)
    assert np.allclose(aligned.get_center_of_mass(), 0.0, atol=1e-8)
    assert np.allclose(aligned.positions[index][1:], 0.0, atol=1e-8)
    assert aligned.positions[index][0] > 0


def test_q_scores_count_correct_classifications(benchmark):
    """Q_in = share of in-band points classed duplicate, Q_out = share of out-of-band points classed unique."""
    xs = [0.0, 0.5, 1.0, 1.5, 5.0]  # in-band: 0.0, 0.5 (LXI) and 5.0 (EXI)
    structures = [Atoms("C2", positions=[(x, 0, 0), (9, 0, 0)]) for x in xs]
    unique = np.array([False, True, True, False, False])  # results_array: True = classified unique
    q_in, q_out, q2gi = benchmark.compute_q_in_q_out_q2gi(
        results_array=unique, moving_atom_index=0, interpolated_structures=structures,
        lxi_range=(-0.1, 0.6), exi_range=(4.9, 5.1),
    )
    assert q_in == pytest.approx(2 / 3)
    assert q_out == pytest.approx(1 / 2)
    assert q2gi == pytest.approx(2 / 3 + 1 / 2 - 1)


@pytest.mark.parametrize("dda", [DistanceMatrix(), MultiHashing(perturbations=20, seed=803)], ids=["DM", "MH"])
def test_run_benchmark_returns_valid_scores(benchmark, dda):
    benchmark.dda_object = dda
    q_in, q_out, q2gi, temperature = benchmark.run_benchmark()
    assert 0 <= q_in <= 1 and 0 <= q_out <= 1
    assert q2gi == pytest.approx(q_in + q_out - 1)
    assert temperature >= 0
    assert benchmark.computed_std_dev > 0
