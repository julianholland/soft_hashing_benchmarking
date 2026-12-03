import numpy as np
import polars as pl
import pytest
from readysetgo.structure_clustering.global_descriptors.global_soap_descriptor import GlobalSOAPDescriptor
from readysetgo.structure_clustering.global_descriptors.mbtr_descriptor import MBTRDescriptor

from soft_hashing_benchmarking.common.adv_descriptor import ADVDescriptor
from soft_hashing_benchmarking.common.descriptors import set_descriptor_dimensions

from .conftest import load_script, pngs

pytestmark = pytest.mark.workflow

TINY = dict(
    sizes=[2, 3],
    perturbation_magnitudes=[1e-2, 1e-3],
    seeds=[803, 804],
    perturbed_structure_counts=[10, 20],
    mh_perturbations=50,
    interpolation_steps=300,
)


def test_saddlepoint_run_and_plot(tmp_path):
    run = load_script("benchmarks/saddlepoint/run_saddlepoint.py")
    run.main(output_dir=tmp_path, global_descriptors=[ADVDescriptor(structure=None)], **TINY)

    adv_dir = tmp_path / "ADV"
    df = pl.read_csv(run.results_csv(adv_dir, 0.01, 3))
    assert df.columns == run.COLUMNS
    assert df["number_of_perturbed_structures"].to_list() == [10, 20]
    for prefix in ("sh", "mh", "dm"):
        q2gi = df[f"{prefix}_q2gi"]
        assert ((q2gi >= -1) & (q2gi <= 1)).all(), prefix
    size_data = pl.read_csv(adv_dir / "size_data.csv")
    assert size_data["size"].to_list() == [2, 3]
    assert "mh_q2gi 0.001" in size_data.columns

    # resuming: a second run finds every row already computed and leaves the CSV unchanged
    before = df
    run.main(output_dir=tmp_path, global_descriptors=[ADVDescriptor(structure=None)], **TINY)
    assert pl.read_csv(run.results_csv(adv_dir, 0.01, 3)).equals(before)

    plot = load_script("benchmarks/saddlepoint/plot_saddlepoint.py")
    plot.main(output_dir=tmp_path, sizes=[2, 3])
    assert pngs(adv_dir) == sorted(
        ["cumulative_q2gi_bar_chart_all_sizes.png", "final_q2gi_bar_chart_size_2.png", "final_q2gi_bar_chart_size_3.png"]
        + [f"perturbation_magnitude_{m}_size_{s}.png" for m in (0.01, 0.001) for s in (2, 3)]
    )
    assert (tmp_path / "saddlepoint_mean_q2gi.png").is_file()
    assert (tmp_path / "paper_saddlepoint_mean_q2gi.png").is_file()
    assert (tmp_path / "saddlepoint_isomers.png").is_file()
    assert (tmp_path / "saddlepoint_cartoon_isomers.png").is_file()


def test_default_descriptors():
    run = load_script("benchmarks/saddlepoint/run_saddlepoint.py")
    descriptors = run.default_global_descriptors()
    assert [str(gd) for gd in descriptors] == ["ADV", "MBTR", "GlobalSOAP"]
    assert descriptors[0].gd_dimensions is None  # natural size, as in the paper
    selected = run.default_global_descriptors(run.RUN_DESCRIPTORS)
    assert [str(gd) for gd in selected] == ["MBTR", "GlobalSOAP"]
    assert all(gd.dimensions == run.MBTR_SOAP_DIMENSIONS for gd in selected)


@pytest.mark.parametrize("make_descriptor", [MBTRDescriptor, GlobalSOAPDescriptor], ids=["MBTR", "GlobalSOAP"])
def test_readysetgo_descriptors_run(tmp_path, make_descriptor):
    gd = make_descriptor()
    set_descriptor_dimensions(gd, 32)
    run = load_script("benchmarks/saddlepoint/run_saddlepoint.py")
    run.main(output_dir=tmp_path, global_descriptors=[gd], sizes=[2], perturbation_magnitudes=[1e-2],
             seeds=[803], perturbed_structure_counts=[10], mh_perturbations=20, interpolation_steps=200)
    assert (tmp_path / str(gd) / "size_data.csv").is_file()


def test_base_isomers_mirror_and_midpoint(tmp_path):
    from soft_hashing_benchmarking.benchmarks.two_group_interpolation import TwoGroupInterpolation

    benchmark = TwoGroupInterpolation(None, None, structure_size=5, output_dir=tmp_path, log_to_console=False)
    lxi, exi, moving = benchmark.base_isomers()
    assert len(lxi) == len(exi) == 2 * 5 - 1  # the cluster plus its mirror image without the moving atom
    assert np.allclose(exi.positions[moving], [benchmark.cell_length / 4, 0, 0])
    others = [i for i in range(len(lxi)) if i != moving]
    assert np.allclose(lxi.positions[others], exi.positions[others])
