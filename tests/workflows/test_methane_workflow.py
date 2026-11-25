import numpy as np
import pandas as pd
import pytest
from ase.io import read

from ..conftest import require_data
from .conftest import load_script, pngs

pytestmark = [pytest.mark.workflow, require_data("methane", "dummy_methane.extxyz")]

SMALL = dict(subset_size=200, sweep_steps=4, n_trials=20, perturbations=50, chunk_size=8, workers=2, top_n=5)
LABEL = "N50_tol0.05_r3_n20"
SWEEP_CSV = "tolerance_probe_results_MultiHashing_perturbations_50.csv"


def test_methane_run_and_plot_on_dummy_set(tmp_path):
    run = load_script("applications/methane/run_methane.py")
    written = run.main(output_dir=tmp_path, dummy=True, scoring_tolerance=0.05, **SMALL)

    descriptor_dir = tmp_path / "ADV"
    dims = run.GD_DIMENSIONS
    assert written["vectors"] == descriptor_dir / f"dummy_methane_ADV_{dims}_vector_array.npy"
    vectors = np.load(written["vectors"])
    assert vectors.shape[1] == dims and len(vectors) > 200

    assert "sweep" not in written and not (descriptor_dir / SWEEP_CSV).exists()  # tolerance given: no sweep

    pure = read(written["pure_methane"])
    assert written["pure_methane"].name == "pure_methane.extxyz"
    assert written["pure_methane_vector"].name == f"pure_methane_ADV_{dims}.npy"
    np.testing.assert_allclose(sorted(pure.get_distances(0, [1, 2, 3, 4])), [run.PURE_CH_DISTANCE] * 4)
    assert np.load(written["pure_methane_vector"]).shape == (dims,)

    table = pd.read_csv(written["trials_csv"])
    assert written["trials_csv"].name == f"trial_uniqueness_{LABEL}.csv"
    assert list(table.columns) == ["Rank", "Trial", "Uniqueness Score", "Clash Percentage"]
    assert len(table) == 20 and table["Uniqueness Score"].is_monotonic_decreasing
    assert table["Uniqueness Score"].between(0, 1).all()
    assert len(list(written["chunks"].glob("chunk_*.npz"))) == 3

    positions, trial_vectors = np.load(written["trial_positions"]), np.load(written["trial_vectors"])
    assert positions.shape == (20, 5, 3) and trial_vectors.shape == (20, dims)
    trials = read(written["trials_extxyz"], index=":")  # the 5 most unique, most unique first
    assert [a.info["trial"] for a in trials] == list(table["Trial"][:5])
    assert [a.info["uniqueness_score"] for a in trials] == pytest.approx(list(table["Uniqueness Score"][:5]))
    np.testing.assert_allclose(trials[0].positions, positions[0], atol=1e-6)
    from soft_hashing_benchmarking.applications.methane import descriptor_vectors, methane_descriptor
    np.testing.assert_allclose(trial_vectors[:5], descriptor_vectors(methane_descriptor(dims), trials, progress=False),
                               atol=1e-6)

    assert written["trials_png"].name == f"trial_overview_{LABEL}.png"
    assert written["regions_png"].name == f"trial_regions_{LABEL}.png"

    plot = load_script("applications/methane/plot_methane.py")
    assert plot.main(output_dir=tmp_path, dummy=True, pca_subset_size=200, top_n=5, histogram_bins=10,
                     pca_gridsize=15) == [written["trials_extxyz"]]
    assert pngs(tmp_path) == [f"trial_overview_{LABEL}.png", f"trial_regions_{LABEL}.png"]


def test_methane_prompts_for_missing_tolerance(tmp_path):
    run = load_script("applications/methane/run_methane.py")
    answers = iter(["nope", "0.05"])
    written = run.main(output_dir=tmp_path, dummy=True, scoring_tolerance=None, interactive=True,
                       input_fn=lambda _prompt: next(answers), **SMALL)
    assert written["sweep"].name == SWEEP_CSV  # no tolerance: swept first, then asked
    assert written["trials_csv"].name == f"trial_uniqueness_{LABEL}.csv"


def test_methane_stops_after_sweep_without_terminal(tmp_path):
    run = load_script("applications/methane/run_methane.py")
    written = run.main(output_dir=tmp_path, dummy=True, scoring_tolerance=None, interactive=False, **SMALL)
    assert set(written) == {"vectors", "pure_methane", "pure_methane_vector", "sweep"}
    sweep = pd.read_csv(written["sweep"])
    assert written["sweep"].name == SWEEP_CSV
    assert list(sweep.columns) == ["Tolerance", "Unique Structures", "New Eliminations", "Relative Tolerance"]
    assert len(sweep) == 4
    assert sweep["Relative Tolerance"].iloc[-1] == pytest.approx(1.0)
    assert sweep["Unique Structures"].iloc[-1] < 0.05 * 200
    plot = load_script("applications/methane/plot_methane.py")
    assert plot.main(output_dir=tmp_path, dummy=True) == [written["sweep"]]
    assert pngs(tmp_path) == [SWEEP_CSV.replace(".csv", ".png")]
    assert not list((tmp_path / "ADV").glob("trial_*"))
