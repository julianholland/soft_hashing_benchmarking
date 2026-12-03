import pandas as pd
import pytest

from .conftest import load_script, pngs

pytestmark = pytest.mark.workflow

LABELS = ["MultiHashing_1", "MultiHashing_200", "MultiHashing_200_index", "DistanceMatrix"]


def test_timings_run_and_plot(tmp_path):
    from deduplicate_lib.core import hash_index

    fsync_before = hash_index.FSYNC
    run = load_script("benchmarks/timings/run_timings.py")
    run.main(
        output_dir=tmp_path,
        algorithms=["hash_1", "hash_200", "hash_index_200", "distance_matrix"],
        seeds=[803, 804],
        step_size=5,
        number_of_structures=20,
        index_fsync=False,
        hybrid_flush_every=10,
    )
    assert hash_index.FSYNC == fsync_before  # the setting is restored after the run
    for label in LABELS:
        for seed in (803, 804):
            df = pd.read_csv(run.results_csv(tmp_path, label, seed))
            assert list(df.columns) == ["Number of Structures", "Average Time per Vector", "Memory Usage (Bytes)"]
            assert list(df["Number of Structures"]) == [5, 10, 15, 20]
            assert (df["Average Time per Vector"] > 0).all()

    assert not any((tmp_path / "hash_index").iterdir())  # MH-hybrid's temporary indexes are cleaned up

    plot = load_script("benchmarks/timings/plot_timings.py")
    plot.main(output_dir=tmp_path)
    assert pngs(tmp_path) == ["paper_timings_and_memory_addition.png", "timings_and_memory_addition.png", "timings_and_memory_addition_hybrid.png"]
