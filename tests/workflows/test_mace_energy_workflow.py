import pandas as pd
import pytest
from ase.calculators.emt import EMT

from ..conftest import require_data
from .conftest import load_script

pytestmark = [pytest.mark.workflow, require_data("methane", "dummy_methane.extxyz")]


def test_mace_energy_script_with_a_stand_in_calculator(tmp_path):
    """The pure-CH4 calibration on the dummy set, with ASE's EMT standing in for MACE (not a dependency)."""
    run = load_script("applications/methane_graph/run_mace_energy.py")
    summary = run.main(output_dir=tmp_path, dummy=True, model="emt", calibration_size=20, calculator=EMT())
    table = pd.read_csv(tmp_path / "mace_pure_ch4_energy_emt.csv")
    sample = pd.read_csv(tmp_path / "mace_calibration_emt.csv")
    assert len(table) == 1 and list(sample.columns) == ["Frame Index", "DFT Energy", "Model Energy"]
    assert summary["lowest_frame"] in set(sample["Frame Index"]) and 20 <= len(sample) <= 21
    assert summary["estimate_offset"] == pytest.approx(summary["model_pure"] + summary["calibration_offset"])
    assert summary["estimate_difference"] == pytest.approx(
        summary["dft_lowest"] + summary["model_pure"] - summary["model_lowest"])
