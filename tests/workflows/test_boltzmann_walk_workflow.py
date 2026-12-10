import numpy as np
import pandas as pd
import pytest
from ase.io import read

from ..conftest import require_data
from .conftest import load_script

pytestmark = [pytest.mark.workflow, require_data("methane", "dummy_methane.extxyz")]

GRAPH = dict(subset_size=-1, end_frame=None, hash_tolerance=0.06, perturbations=50, min_shared=5, max_bucket=200,
             landscape_bins=(20, 20, 15), gif_frames=2, gif_dpi=40)
WALK = dict(subset_size=-1, end_frame=None, hash_tolerance=0.06, perturbations=50, min_shared=5, max_bucket=200,
            min_degree=3, n_walkers=20, max_steps=20_000, visit_max_iter=2_000, pca_gridsize=15)


def test_boltzmann_walk_on_the_dummy_graph(tmp_path):
    graph = load_script("applications/methane_graph/run_methane_graph.py").main(output_dir=tmp_path, dummy=True,
                                                                                 **GRAPH)
    end = int(pd.read_csv(graph["paths"]).sort_values("Step")["Frame Index"].iloc[-1])
    run = load_script("applications/methane_graph/run_boltzmann_walk.py")
    files = run.main(output_dir=tmp_path, dummy=True, **WALK)

    paths = pd.read_csv(files["paths"])
    assert list(paths.columns) == ["Path", "Step", "Node", "Frame Index", "Energy", "Shared With Previous",
                                   "Move Probability"]
    assert set(paths["Path"]) == {"dijkstra_lowest_barrier", "boltzmann_most_probable"}
    nodes = np.load(files["core"])
    for name, rows in paths.groupby("Path"):
        rows = rows.sort_values("Step")
        assert rows["Frame Index"].iloc[0] == end  # from the end point
        assert rows["Energy"].iloc[-1] == pytest.approx(paths["Energy"].min())  # to the core's lowest energy
        frames = read(files[f"{name}_extxyz"], index=":")
        assert [a.info["frame_index"] for a in frames] == list(rows["Frame Index"])
    assert set(paths["Frame Index"]) <= set(nodes)
    walks = pd.read_csv(files["walks"])
    assert len(walks) == WALK["n_walkers"]
    visits = np.load(files["visits"])
    assert visits.shape == nodes.shape and visits.max() > 0
    assert files["png"].exists()
    assert load_script("applications/methane_graph/plot_boltzmann_walk.py").main(
        output_dir=tmp_path, dummy=True, subset_size=-1, pca_gridsize=15) == [files["png"].stem.removeprefix(
            "boltzmann_walk_")]
    assert files["structures_png"].exists()
    files["structures_png"].unlink()
    assert load_script("applications/methane_graph/plot_path_structures.py").main(output_dir=tmp_path) == [
        files["structures_png"]]
    assert files["structures_png"].exists()
