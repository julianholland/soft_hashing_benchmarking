import pandas as pd
import pytest

from ..conftest import require_data
from .conftest import load_script, pngs

pytestmark = [pytest.mark.workflow, require_data("C-VII", "10GPa")]


def test_c_vii_run_and_plot(tmp_path):
    run = load_script("applications/c_vii/run_c_vii.py")
    run.main(tuning_structures=10, sweep_structures=20, sweep_steps=3, output_dir=tmp_path, bin_search_steps=10)

    df = pd.read_csv(tmp_path / run.SWEEP_CSV_NAME)
    assert list(df.columns) == ["tolerance", "unique_structures", "eliminations"]
    assert len(df) == 3
    # 20 structures + 1 deliberate copy: even the smallest tolerance must remove the copy
    assert df["unique_structures"].iloc[0] <= 20
    assert df["unique_structures"].is_monotonic_decreasing

    plot = load_script("applications/c_vii/plot_c_vii.py")
    plot.main(output_dir=tmp_path)
    assert pngs(tmp_path) == ["tolerance_effect_on_uniqueness.png"]
