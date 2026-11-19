import pandas as pd
import pytest

from ..conftest import require_data
from .conftest import load_script, pngs

pytestmark = [pytest.mark.workflow, require_data("C-VII", "10GPa")]


def test_c_vii_run_and_plot(tmp_path):
    run = load_script("applications/c_vii/run_c_vii.py")
    run.main(tuning_structures=10, sweep_structures=20, sweep_steps=3, output_dir=tmp_path, bin_search_steps=20)

    df = pd.read_csv(tmp_path / run.SWEEP_CSV_NAME)
    assert list(df.columns) == ["Tolerance", "Unique Structures", "New Eliminations"]
    assert len(df) == 3
    # 20 structures + 1 deliberate copy: even the smallest tolerance must remove the copy
    assert df["Unique Structures"].iloc[0] <= 20
    assert df["Unique Structures"].is_monotonic_decreasing

    plot = load_script("applications/c_vii/plot_c_vii.py")
    plot.main(output_dir=tmp_path)
    assert pngs(tmp_path) == ["tolerance_probe_results_MultiHashing_perturbations_200.png"]
