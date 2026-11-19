import pandas as pd
import pytest

from .conftest import load_script, pngs

pytestmark = pytest.mark.workflow

LABELS = ["MultiHashing_1", "MultiHashing_200", "DistanceMatrix"]  # what the paper plots glob for


def test_timings_run_and_plot(tmp_path):
    run = load_script("benchmarks/timings/run_timings.py")
    run.main(
        output_dir=tmp_path,
        algorithms=["hash_1", "hash_200", "distance_matrix"],
        seeds=[803, 804],
        step_size=5,
        number_of_structures=20,
    )
    for label in LABELS:
        for seed in (803, 804):
            df = pd.read_csv(run.results_csv(tmp_path, label, seed))
            assert list(df.columns) == ["Number of Structures", "Average Time per Vector", "Memory Usage (Bytes)"]
            assert list(df["Number of Structures"]) == [5, 10, 15, 20]
            assert (df["Average Time per Vector"] > 0).all()

    plot = load_script("benchmarks/timings/plot_timings.py")
    plot.main(output_dir=tmp_path)
    assert pngs(tmp_path) == ["memory_addition.png", "timings_addition.png"]
