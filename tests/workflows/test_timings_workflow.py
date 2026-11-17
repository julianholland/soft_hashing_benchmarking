import pandas as pd
import pytest

from .conftest import load_script, pngs

pytestmark = pytest.mark.workflow

DDAS = ["HashingDuplicateDetection_N5", "DistanceMatrixDuplicateDetection"]


def test_timings_run_and_plot(tmp_path):
    run = load_script("benchmarks/timings/run_timings.py")
    run.main(
        output_dir=tmp_path,
        algorithms=["hash_5", "distance_matrix"],
        sample_size=2,
        step_size=5,
        number_of_structures=20,
    )
    for name in ("timings_mean", "timings_std", "memory_mean", "memory_std"):
        df = pd.read_csv(tmp_path / f"{name}.csv", index_col=0)
        assert list(df.index) == [5, 10, 15, 20], name
        assert sorted(df.columns) == sorted(DDAS), name
    assert (pd.read_csv(tmp_path / "timings_mean.csv", index_col=0) > 0).all().all()

    plot = load_script("benchmarks/timings/plot_timings.py")
    plot.main(output_dir=tmp_path)
    assert pngs(tmp_path) == ["timings_and_memory.png", "timings_for_slides.png"]
