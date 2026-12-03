import pandas as pd
import pytest

from soft_hashing_benchmarking.benchmarks.large_scale_hashing import STEP_COLUMNS, table_gb

from .conftest import load_script, pngs

pytestmark = pytest.mark.workflow


def test_large_scale_hashing_run_and_plot(tmp_path):
    run = load_script("benchmarks/large_scale_hashing/run_large_scale_hashing.py")
    statuses = run.main(
        output_dir=tmp_path,
        base_vectors=2000,
        step_vectors=500,
        max_vectors=3000,
        memory_max_gb=None,  # no cgroup in tests
        streaming_samples=20,
        add_chunk=200,
        build_budget_gb=0.01,
        save_schedule_memory_limit="4MB",  # an index save / in-memory merge every ~62 k hashes = ~300 vectors
        in_memory_memory_limit="1GB",
        isolate=False,
        show_progress=False,
    )
    assert statuses == {"MultiHashing_200": "completed", "MultiHashing_200_index": "completed"}

    for variant in statuses:
        steps = pd.read_csv(tmp_path / f"steps_{variant}.csv")
        assert list(steps.columns) == STEP_COLUMNS
        assert list(steps["Vectors"]) == [2500, 3000]
        assert (steps["Amortised ms per Vector"] > 0).all()
        assert not pd.read_csv(tmp_path / f"saves_{variant}.csv").empty
    hybrid = pd.read_csv(tmp_path / "steps_MultiHashing_200_index.csv")
    assert (hybrid["Index Disk GB"] > 0).all()
    assert not any((tmp_path / "hash_index").iterdir())  # the hybrid's index is deleted afterwards

    plot = load_script("benchmarks/large_scale_hashing/plot_large_scale_hashing.py")
    plot.main(output_dir=tmp_path)
    assert pngs(tmp_path) == ["large_scale_hashing.png", "paper_large_scale_hashing.png"]

    # MH killed for memory: the plot draws the "MH reaches ... RAM" line at its status vector count
    pd.DataFrame([{"Variant": "MultiHashing_200", "Status": "killed: out of memory", "Vectors": 2700,
                   "Table GB": table_gb(2700, 200)}]).to_csv(tmp_path / "status_MultiHashing_200.csv", index=False)
    plot.main(output_dir=tmp_path, memory_max_gb=32)
    assert pngs(tmp_path) == ["large_scale_hashing.png", "paper_large_scale_hashing.png"]
