import polars as pl
import pytest

from ..conftest import require_data
from .conftest import load_script, pngs

pytestmark = [pytest.mark.workflow, require_data("methane", "dummy_methane.extxyz")]


def test_methane_run_and_plot_on_dummy_set(tmp_path):
    run = load_script("applications/methane/run_methane.py")
    csv_paths = run.main(output_dir=tmp_path, dummy=True, steps=4)
    assert [p.name for p in csv_paths] == ["tolerance_probe_results_MultiHashing_perturbations_1.csv"]

    descriptor_dir = tmp_path / "ADV"
    assert (descriptor_dir / "methane_ADV_128_vector_array.npy").is_file()
    df = pl.read_csv(csv_paths[0])
    assert df.columns == ["Tolerance", "Unique Structures", "New Eliminations"]
    assert df.height == 4
    assert df["Unique Structures"].is_sorted(descending=True)

    plot = load_script("applications/methane/plot_methane.py")
    assert plot.main(output_dir=tmp_path) == csv_paths
    assert pngs(tmp_path) == ["tolerance_probe_results_MultiHashing_perturbations_1.png"]
