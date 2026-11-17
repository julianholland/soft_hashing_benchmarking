import math

import pytest
from readysetgo.structure_clustering.global_descriptors.atomic_distances_descriptor import (
    AtomicDistancesDescriptor,
)

from soft_hashing_benchmarking.benchmarks.saddlepoint_q2gi import load_lj_data_from_json

from .conftest import load_script, pngs

pytestmark = pytest.mark.workflow

ALGORITHMS = ["hash_gauss_20", "hash_gauss_1", "distance_matrix"]
EXPECTED_DDAS = {
    "HashingDuplicateDetection_N20",
    "HashingDuplicateDetection_N1",
    "DistanceMatrixDuplicateDetection",
}


def test_saddlepoint_run_and_plot(tmp_path):
    run = load_script("benchmarks/saddlepoint/run_saddlepoint.py")
    run.main(
        output_dir=tmp_path,
        global_descriptors=[AtomicDistancesDescriptor()],
        sizes=[3],
        std_devs=[1e-3],
        algorithms=ALGORITHMS,
        descriptor_dimensions=64,
        number_of_rattled_strucs=5,
        interpolation_steps=200,
        bin_search_steps=5,
    )

    results_dir = tmp_path / "saddlepoint_nb_results_AtomicDistances_avg_tol"
    json_path = results_dir / "std_0.001_size_3" / "lj_data.json"
    assert json_path.is_file()
    lj_data = load_lj_data_from_json(json_path)
    assert set(lj_data["q2gi"]["Q_2GI"]) == EXPECTED_DDAS
    assert all(math.isfinite(q) for q in lj_data["q2gi"]["Q_2GI"].values())
    assert len(lj_data["df"]) > 0

    plot = load_script("benchmarks/saddlepoint/plot_saddlepoint.py")
    plot.main(output_dir=tmp_path, sizes=[3], line_std_devs=[1e-3], n_perturbations=20)
    assert pngs(results_dir) == sorted(
        [
            "saddlepoint_q2gi_bars_slides_size_3.png",
            "temp_interpolation_path_size_3.png",
            "temp_interpolation_path_size_3_zoom.png",
            "saddlepoint_q2gi_lines.png",
        ]
    )
