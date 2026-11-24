import numpy as np
import pandas as pd
import pytest
from deduplicate_lib.core import resources

from soft_hashing_benchmarking.benchmarks import large_scale_hashing as lsh


def test_synthetic_store_is_deterministic_across_blocks():
    store = lsh.SyntheticVectorStore(200_000, 4, seed=7)
    whole = store.read(65_530, 65_545)  # spans a block boundary
    assert whole.shape == (15, 4)
    assert np.array_equal(whole[:6], store.read(65_530, 65_536))
    assert np.array_equal(whole[6:], store.read(65_536, 65_545))
    assert np.array_equal(whole, lsh.SyntheticVectorStore(200_000, 4, seed=7).read(65_530, 65_545))
    assert not np.array_equal(whole, lsh.SyntheticVectorStore(200_000, 4, seed=8).read(65_530, 65_545))


def test_synthetic_store_append_keeps_rows_aligned():
    store = lsh.SyntheticVectorStore(10, 3)
    new = store.generate(10, 14)  # rows beyond the current length
    store.append(new)
    assert len(store) == 14
    assert np.array_equal(store.read(10, 14), new)
    with pytest.raises(ValueError):
        store.append(np.zeros((1, 5)))


def test_table_size_helpers():
    assert lsh.table_gb(25_000_000, 200) == pytest.approx(40.0)
    assert lsh.vectors_for_table_gb(40, 200) == 25_000_000


def test_build_budget_overrides_and_restores():
    batch, chunk = resources.perturbation_batch, resources.chunk_rows
    with lsh.build_budget(8 * 1000 * 10):  # 80 kB
        assert resources.perturbation_batch(1000, 200, 10**12) == 5  # 40 kB of hashes / 8 kB per perturbation
        assert resources.chunk_rows(10, 10**12) == 250  # 20 kB of rows / 80 B per row
    assert (resources.perturbation_batch, resources.chunk_rows) == (batch, chunk)


def tiny_variant(tmp_path, **overrides):
    return dict(
        variant="MultiHashing_200_index", output_dir=tmp_path, use_index=True, base_vectors=500, step_vectors=100,
        max_vectors=700, memory_limit="1GB", flush_threshold=10**9, build_budget_bytes=10**7, streaming_samples=5,
        add_chunk=50, dim=8, perturbations=10, index_root=tmp_path / "idx", show_progress=False,
    ) | overrides


def test_step_targets():
    assert lsh.step_targets(500, 100, 750) == [600, 700]
    assert lsh.step_targets(500, 100, 500) == []


def test_scope_command():
    assert lsh.scope_command(["python", "x"], None) == ["python", "x"]
    command = lsh.scope_command(["python", "x"], 32 * 10**9)
    assert command[:4] == ["systemd-run", "--user", "--scope", "--quiet"]
    assert "MemoryMax=32000000000" in command and "MemorySwapMax=0" in command
    assert command[-2:] == ["python", "x"]


def test_memory_usage_outside_a_cgroup(monkeypatch):
    monkeypatch.delenv(lsh.CGROUP_ENV, raising=False)
    usage = lsh.memory_usage()
    assert set(usage) == {"Anon GB", "File GB", "Peak GB"}
    assert usage["Anon GB"] > 0 and usage["Peak GB"] >= usage["Anon GB"]


def test_killed_child_is_recorded_as_out_of_memory(tmp_path):
    kwargs = tiny_variant(tmp_path)
    lsh.write_progress(tmp_path, kwargs["variant"], 612)
    (tmp_path / "idx" / "MultiHashing_200_index_abc").mkdir(parents=True)  # a killed hybrid's leftover index
    assert lsh.status_of_finished_child(kwargs, -9) == lsh.OUT_OF_MEMORY_STATUS
    status = pd.read_csv(tmp_path / "status_MultiHashing_200_index.csv")
    assert status["Status"].iloc[0] == lsh.OUT_OF_MEMORY_STATUS and status["Vectors"].iloc[0] == 612
    assert not any((tmp_path / "idx").iterdir())
    assert lsh.status_of_finished_child(kwargs, 1) == "killed (exit code 1)"


def test_hybrid_variant_records_steps_and_incremental_saves(tmp_path, monkeypatch):
    from deduplicate_lib.plugins.duplicate_detection_algorithms.multi_hashing import MultiHashing

    monkeypatch.setattr(MultiHashing, "_pending_limit", lambda self: 300)  # several saves per step
    assert lsh.run_variant(**tiny_variant(tmp_path)) == "completed"
    steps = pd.read_csv(tmp_path / "steps_MultiHashing_200_index.csv")
    assert list(steps.columns) == lsh.STEP_COLUMNS and list(steps["Vectors"]) == [600, 700]
    assert (steps["Amortised ms per Vector"] > 0).all() and (steps["Streaming ms Median"] > 0).all()
    saves = pd.read_csv(tmp_path / "saves_MultiHashing_200_index.csv")
    assert list(saves.columns) == lsh.SAVE_COLUMNS and len(saves) > 2
    # deltas, not whole-index rewrites: most saves write far less than the 500-vector base table
    assert saves["GB Written"].median() < lsh.table_gb(500, 10) / 2
    assert lsh.read_progress(tmp_path, "MultiHashing_200_index") == 700


def test_step_time_limit_stops_variant(tmp_path):
    status = lsh.run_variant(**tiny_variant(tmp_path, use_index=False, step_seconds_limit=0))
    assert status.startswith("stopped: step time limit")
    steps = pd.read_csv(tmp_path / "steps_MultiHashing_200_index.csv")
    assert list(steps["Vectors"]) == [505]  # streaming samples only, then stopped


def test_regime_means_split_at_mh_limit():
    from soft_hashing_benchmarking.plotting.large_scale_hashing import regime_means

    def frames(vectors, ms):
        return {"steps": pd.DataFrame({"Vectors": vectors, "Amortised ms per Vector": ms})}

    results = {
        "MultiHashing_200": frames([100, 200], [1.0, 3.0]),
        "MultiHashing_200_index": frames([100, 200, 300, 400], [2.0, 4.0, 10.0, 20.0]),
    }
    means = regime_means(results, split_vectors=200)
    assert means["MultiHashing_200"][0] == 2.0 and np.isnan(means["MultiHashing_200"][1])
    assert means["MultiHashing_200_index"] == (3.0, 15.0)
    # no out-of-memory point: every step is "within"
    assert regime_means(results, None)["MultiHashing_200_index"][0] == 9.0
    assert np.isnan(regime_means(results, None)["MultiHashing_200_index"][1])
    # missing step values (empty in the CSV) are ignored
    results["MultiHashing_200"] = frames([100, 200], [1.0, None])
    assert regime_means(results, 200)["MultiHashing_200"][0] == 1.0
