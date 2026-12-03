import numpy as np
import pandas as pd
import pytest

from ..conftest import require_data
from .conftest import load_script, pngs

pytestmark = [pytest.mark.workflow, require_data("lj38_data", "all_lj38.xyz")]


def test_structure_reclustering_run_and_plot(tmp_path):
    run = load_script("benchmarks/structure_reclustering/run_structure_reclustering.py")
    n_structures, n_removed, n_rattled = 12, 3, 2
    run.main(
        output_dir=tmp_path,
        n_structures=n_structures,
        n_removed=n_removed,
        n_rattled=n_rattled,
        rattle_stds=[0.001, 0.05],
        tolerance_fractions=(1.0, 0.5),
        global_descriptors=run.all_global_descriptors(),
        binary_search_steps=30,
        show_progress=False,
    )
    gd_dir = tmp_path / "ADV"
    tolerances = pd.read_csv(gd_dir / "tolerances.csv")
    confusion = pd.read_csv(gd_dir / "confusion.csv")
    assert list(tolerances.columns) == ["DDA", "Ceiling"]
    assert list(confusion.columns) == [
        "DDA", "Tolerance Fraction", "Tolerance", "Rattle Std", "Temperature", "TP", "FN", "FP", "TN"
    ]
    assert set(tolerances["DDA"]) == {"MultiHashing_1", "MultiHashing_200", "DistanceMatrix"}
    assert len(confusion) == 3 * 2 * 2  # every DDA at every tolerance fraction and rattle std
    ceilings = tolerances.set_index("DDA")["Ceiling"]
    expected = confusion["Tolerance Fraction"].values * ceilings[confusion["DDA"]].values  # each DDA's own ceiling
    assert np.allclose(confusion["Tolerance"].values, expected)
    assert set(confusion["Tolerance Fraction"]) == {1.0, 0.5}
    temperatures = confusion.groupby("Rattle Std")["Temperature"].first()
    assert 0 < temperatures[0.001] < temperatures[0.05]
    assert ((confusion["TP"] + confusion["FN"]) == n_rattled * (n_structures - n_removed)).all()
    assert ((confusion["FP"] + confusion["TN"]) == n_rattled * n_removed).all()
    assert (gd_dir / "lj38_rattled_std_0.001.xyz").exists() and (gd_dir / "lj38_rattled_std_0.05.xyz").exists()
    assert (tmp_path / "run.log").exists()

    plot = load_script("benchmarks/structure_reclustering/plot_structure_reclustering.py")
    plot.main(output_dir=tmp_path)
    assert pngs(tmp_path) == sorted(
        [f"structure_reclustering_{kind}{fraction}.png"
         for kind in ("tolerance_", "confusion_tolerance_", "q_lj38_tolerance_") for fraction in ("0.5", "1")]
        + [f"paper_structure_reclustering_q_lj38_tolerance_{fraction}.png" for fraction in ("0.5", "1")]
    )
    # every descriptor ran, on the same rattled structures (so one temperature per rattle std)
    temperatures = [pd.read_csv(tmp_path / gd / "confusion.csv").groupby("Rattle Std")["Temperature"].first()
                    for gd in ("ADV", "MBTR", "GlobalSOAP")]
    assert all(np.allclose(t, temperatures[0]) for t in temperatures)
