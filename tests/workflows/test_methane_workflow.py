import numpy as np
import pandas as pd
import pytest
from ase.io import read

from ..conftest import require_data
from .conftest import load_script, pngs

pytestmark = [pytest.mark.workflow, require_data("methane", "dummy_methane.extxyz")]

SMALL = dict(subset_size=200, sweep_steps=4, n_trials=20, perturbations=50)
SWEEP_CSV = "tolerance_probe_results_MultiHashing_perturbations_50.csv"


def test_methane_run_and_plot_on_dummy_set(tmp_path):
    run = load_script("applications/methane/run_methane.py")
    written = run.main(output_dir=tmp_path, dummy=True, scoring_tolerance=0.05, **SMALL)

    descriptor_dir = tmp_path / "ADV"
    dims = run.GD_DIMENSIONS
    assert written["vectors"] == descriptor_dir / f"dummy_methane_ADV_{dims}_vector_array.npy"
    vectors = np.load(written["vectors"])
    assert vectors.shape[1] == dims and len(vectors) > 200

    sweep = pd.read_csv(written["sweep"])
    assert written["sweep"].name == SWEEP_CSV
    assert list(sweep.columns) == ["Tolerance", "Unique Structures", "New Eliminations", "Relative Tolerance"]
    assert len(sweep) == 4
    assert sweep["Relative Tolerance"].iloc[-1] == pytest.approx(1.0)
    assert sweep["Unique Structures"].iloc[-1] < 0.05 * 200

    pure = read(written["reference"])
    assert written["reference"].name == "dummy_methane_lowest_energy.extxyz"
    assert 0 <= pure.info["frame_index"] < len(vectors)

    table = pd.read_csv(written["trials_csv"])
    assert written["trials_csv"].name == "trial_uniqueness_N50_tol0.05.csv"
    assert list(table.columns) == ["Rank", "Trial", "Uniqueness Score", "Clash Percentage"]
    assert len(table) == 20 and table["Uniqueness Score"].is_monotonic_decreasing
    assert table["Uniqueness Score"].between(0, 1).all()
    trials = read(written["trials_extxyz"], index=":")
    assert [a.info["trial"] for a in trials] == list(table["Trial"])

    assert written["trials_png"].name == "trial_overview_N50_tol0.05.png"

    plot = load_script("applications/methane/plot_methane.py")
    assert plot.main(output_dir=tmp_path, dummy=True, pca_subset_size=200, top_n=5, histogram_bins=10,
                     pca_gridsize=15) == [
        written["sweep"], written["trials_extxyz"]]
    assert pngs(tmp_path) == [SWEEP_CSV.replace(".csv", ".png"), "trial_overview_N50_tol0.05.png"]


def test_methane_prompts_for_missing_tolerance(tmp_path):
    run = load_script("applications/methane/run_methane.py")
    answers = iter(["nope", "0.05"])
    written = run.main(output_dir=tmp_path, dummy=True, scoring_tolerance=None, interactive=True,
                       input_fn=lambda _prompt: next(answers), **SMALL)
    assert written["trials_csv"].name == "trial_uniqueness_N50_tol0.05.csv"


def test_methane_stops_after_sweep_without_terminal(tmp_path):
    run = load_script("applications/methane/run_methane.py")
    written = run.main(output_dir=tmp_path, dummy=True, scoring_tolerance=None, interactive=False, **SMALL)
    assert set(written) == {"vectors", "reference", "sweep"}
    assert not list((tmp_path / "ADV").glob("trial_*"))
