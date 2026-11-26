import numpy as np
import pandas as pd
import pytest
from ase.io import read
from PIL import Image

from ..conftest import require_data
from .conftest import load_script, pngs

pytestmark = [pytest.mark.workflow, require_data("methane", "dummy_methane.extxyz")]

SMALL = dict(subset_size=-1, end_frame=None, hash_tolerance=0.06, perturbations=50, min_shared=5, max_bucket=200, max_shard_pairs=20_000,
             landscape_bins=(20, 20, 15),
             gif_frames=6, gif_dpi=60)
LABEL = "N50_tol0.06_min5_cap200"


def test_methane_graph_run_and_plot_on_dummy_set(tmp_path):
    run = load_script("applications/methane_graph/run_methane_graph.py")
    with pytest.raises(ValueError, match="PURE_CH4_ENERGY"):
        run.main(None, output_dir=tmp_path, dummy=True, **SMALL)

    only = run.main(None, output_dir=tmp_path, dummy=True, hashes_only=True, **SMALL)
    assert only == {"hashes": tmp_path / "hashes_N50_tol0.06_cap200_s803.npy"}
    assert np.load(tmp_path / "hashes_N50_tol0.06_cap200_s803_extra.npy").shape == (50, 1)  # pure CH4
    n = len(np.load(only["hashes"], mmap_mode="r")[0])
    assert np.load(only["hashes"], mmap_mode="r").shape == (50, n) and n > 1000

    files = run.main(-40.0, output_dir=tmp_path, dummy=True, **SMALL)
    assert files["edges"].name == f"edges_{LABEL}.npz" and not files["shards"].exists()

    paths = pd.read_csv(files["paths"])
    assert list(paths.columns) == ["Path", "Step", "Node", "Frame Index", "Energy", "Shared With Previous", "Bridge",
                                   "ADV Distance From Previous"]
    nodes = {name: rows.sort_values("Step")["Node"].tolist() for name, rows in paths.groupby("Path")}
    assert set(nodes) == {"most_connected", "smoothest", "lowest_barrier"}
    assert {path[0] for path in nodes.values()} == {n}  # all start at pure CH4 (node n)
    assert len({path[-1] for path in nodes.values()}) == 1  # and end at the same structure
    assert (paths.loc[paths["Step"] > 0, "ADV Distance From Previous"] > 0).all()
    starts = paths[paths["Step"] == 0]
    assert (starts["Frame Index"] == -1).all() and (starts["Energy"] == -40.0).all()
    hops = paths[(paths["Step"] > 0) & ~paths["Bridge"]]
    assert (hops["Shared With Previous"] >= SMALL["min_shared"]).all()

    for name, path in nodes.items():
        frames = read(files[f"{name}_extxyz"], index=":")
        assert [a.info["node"] for a in frames] == path
        assert all(np.allclose(a.positions[0], 0) for a in frames)
        assert Image.open(files[f"{name}_gif"]).n_frames == SMALL["gif_frames"]  # fixed, whatever the path length
    coords = np.load(files["paths_3d"])  # PC1, PC2, energy relative to pure CH4
    assert coords.shape == (len(paths), 3)
    np.testing.assert_allclose(coords[:, 2], paths["Energy"] + 40.0)

    assert pngs(tmp_path) == [f"path_energy_{LABEL}.png", f"paths_3d_{LABEL}.png"]
    plot = load_script("applications/methane_graph/plot_methane_graph.py")
    assert plot.main(output_dir=tmp_path, dummy=True, landscape_bins=(20, 20, 15), gif_frames=6,
                     gif_dpi=60) == [LABEL]
