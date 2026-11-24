import pandas as pd
import pytest

from ..conftest import require_data
from .conftest import load_script, pngs

pytestmark = [pytest.mark.workflow, require_data("C-VII", "10GPa")]


def test_c_vii_run_and_plot(tmp_path):
    run = load_script("applications/c_vii/run_c_vii.py")
    run.main(global_descriptors=("ADV", "GlobalSOAP"), algorithms=("hash_1", "hash_200", "distance_matrix"),
             tuning_structures=10, sweep_structures=20, sweep_steps=3, output_dir=tmp_path, bin_search_steps=10,
             dimensions=128)

    tolerances = pd.read_csv(tmp_path / "tolerances.csv")
    assert set(zip(tolerances["Descriptor"], tolerances["DDA"])) == {
        (gd, dda) for gd in ("ADV", "GlobalSOAP") for dda in ("MultiHashing_1", "MultiHashing_200", "DistanceMatrix")
    }
    assert (tolerances["Tuned Tolerance"] > 0).all()
    # each pair has its own sweep maximum
    assert tolerances["Sweep Max Tolerance"].nunique() == len(tolerances)
    for gd, dda, max_tol in zip(tolerances["Descriptor"], tolerances["DDA"], tolerances["Sweep Max Tolerance"]):
        df = pd.read_csv(tmp_path / gd / f"tolerance_probe_results_{dda}.csv")
        assert list(df.columns) == ["Tolerance", "Unique Structures", "New Eliminations", "Relative Tolerance"]
        assert len(df) == 3
        assert df["Tolerance"].iloc[-1] == pytest.approx(max_tol)
        assert df["Relative Tolerance"].iloc[-1] == pytest.approx(1.0)
        assert df["Unique Structures"].iloc[-1] < 0.05 * 21, (gd, dda)
        # 20 structures + 1 deliberate copy: even the smallest tolerance must remove the copy
        assert df["Unique Structures"].iloc[0] <= 20
        assert df["Unique Structures"].iloc[-1] <= df["Unique Structures"].iloc[0]
        if dda == "DistanceMatrix":  # hashing grids shift with the tolerance, so only DM is strictly monotonic
            assert df["Unique Structures"].is_monotonic_decreasing, (gd, dda)

    # a later run with one pair keeps the other pairs' rows
    run.main(global_descriptors=("ADV",), algorithms=("hash_200",), tuning_structures=10, sweep_structures=20,
             sweep_steps=3, output_dir=tmp_path, bin_search_steps=10, dimensions=128)
    assert len(pd.read_csv(tmp_path / "tolerances.csv")) == 6
    assert len(list((tmp_path / "ADV").glob("sweep_vectors_*.npy"))) == 1  # descriptors cached and reused

    plot = load_script("applications/c_vii/plot_c_vii.py")
    plot.main(output_dir=tmp_path)
    assert pngs(tmp_path) == ["c_vii_tolerance_probe.png"]
