import numpy as np
import pytest
from scipy import sparse
from scipy.spatial.transform import Rotation

from soft_hashing_benchmarking.applications.methane import pure_methane, scan_frames
from soft_hashing_benchmarking.applications.methane_graph import (
    align_path,
    best_match,
    check_hashes,
    connect_pure_methane,
    edge_costs,
    hash_matrix,
    lowest_barrier_path,
    minimax_barrier,
    most_connected_path,
    perturbation_array,
    random_far_node,
    read_frame_positions,
    shared_hash_graph,
    edge_distances,
    shared_with,
    smoothest_path,
    split_labels,
    write_hash_npy,
)
from soft_hashing_benchmarking.common.paths import DATA_DIR
from soft_hashing_benchmarking.plotting.methane_graph import (
    best_view,
    bin_centroids,
    coarsen,
    density_fog,
    gif_step,
    glyph_segments,
    point_cells,
    screen_axes,
    plane_centre,
    turned_plane,
)

from .conftest import require_data


def brute_shared(hashes, max_bucket):
    """Shared hash counts of every pair, skipping buckets of more than ``max_bucket``."""
    n = hashes.shape[1]
    shared = np.zeros((n, n), dtype=int)
    for row in hashes:
        values, counts = np.unique(row, return_counts=True)
        for value in values[(counts >= 2) & (counts <= max_bucket)]:
            members = np.flatnonzero(row == value)
            shared[np.ix_(members, members)] += 1
    np.fill_diagonal(shared, 0)
    return shared


def random_hashes(n=300, perturbations=40, seed=0):
    rng = np.random.default_rng(seed)
    hashes = rng.integers(0, 25, size=(perturbations, n)).astype(np.uint64)
    hashes[0] = 7  # a giant bucket (everyone), skipped by the cap
    return hashes


@pytest.mark.parametrize("max_shard_pairs", [10**9, 2_000])  # one shard / many shards
def test_blocked_counting_matches_brute_force(tmp_path, max_shard_pairs):
    hashes = random_hashes()
    shared = shared_hash_graph(hashes, tmp_path / "shards", min_shared=4, max_bucket=30,
                               max_shard_pairs=max_shard_pairs, progress=False)
    brute = brute_shared(hashes, max_bucket=30)
    np.testing.assert_array_equal(shared.toarray(), np.where(brute >= 4, brute, 0))
    assert shared.dtype == np.uint8 and not (tmp_path / "shards").exists()


def test_blocked_counting_resumes(tmp_path):
    import json

    hashes = random_hashes()
    expected = shared_hash_graph(hashes, tmp_path / "full", 4, 30, 2_000, progress=False).toarray()
    shards = tmp_path / "resumed"
    with pytest.raises(KeyboardInterrupt):  # stop after a few perturbations, with half-written keys on disk
        calls = {"n": 0}

        class Interrupting:
            shape = hashes.shape

            def __getitem__(self, p):
                calls["n"] += 1
                if calls["n"] > hashes.shape[0] + 5:  # past the planning pass and 5 perturbations of pass 1
                    for shard in shards.glob("shard_*.bin"):
                        with open(shard, "ab") as f:
                            f.write(b"\x00" * 16)  # junk an interrupted write would leave
                    raise KeyboardInterrupt
                return hashes[p]

        shared_hash_graph(Interrupting(), shards, 4, 30, 2_000, progress=False)
    assert json.loads((shards / "progress.json").read_text())["done"] == 5
    resumed = shared_hash_graph(hashes, shards, 4, 30, 2_000, progress=False).toarray()
    np.testing.assert_array_equal(resumed, expected)


def test_counting_refuses_too_many_pairs(tmp_path):
    with pytest.raises(RuntimeError, match="finer tolerance"):
        shared_hash_graph(random_hashes(), tmp_path / "shards", 4, 30, max_pair_disk_gb=1e-9, progress=False)


def test_shared_with_matches_brute_force():
    hashes = random_hashes()
    query = hashes[:, 3]
    counts = shared_with(hashes, query, max_bucket=30)
    expected = sum((row == value) & ((row == value).sum() <= 30) for row, value in zip(hashes, query))
    np.testing.assert_array_equal(counts, expected)
    assert counts[3] == hashes.shape[0] - 1  # itself, in every bucket but the giant one


def chain_graph(n=6, weight=20):
    """A path graph 0 - 1 - ... - n-1 with ``weight`` shared hashes per edge."""
    rows = np.arange(n - 1)
    edges = sparse.coo_matrix((np.full(n - 1, weight, np.uint8), (rows, rows + 1)), shape=(n, n))
    return (edges + edges.T).tocsr()


def test_connect_pure_methane_cases(tmp_path):
    vectors = np.arange(12, dtype=float).reshape(6, 2)
    descriptor_npy = tmp_path / "vectors.npy"
    np.save(descriptor_npy, vectors)
    shared = chain_graph()
    hashes = np.arange(6 * 30, dtype=np.uint64).reshape(30, 6)  # nobody shares anything
    query = hashes[:, 4].copy()
    graph, how, neighbours = connect_pure_methane(shared, hashes, query, descriptor_npy, vectors[4], 10)
    assert how == "shared" and list(neighbours) == [4] and graph[6, 4] == 30 and graph.shape == (7, 7)

    query[:25] = 10**9  # shares 5 hashes with structure 4: below min_shared, so a bridge
    graph, how, neighbours = connect_pure_methane(shared, hashes, query, descriptor_npy, vectors[4], 10, bridge_k=2)
    assert how == "bridge_shared" and list(neighbours) == [4] and graph[6, 4] == 5

    query[:] = 10**9  # shares nothing: the nearest by descriptor distance
    graph, how, neighbours = connect_pure_methane(shared, hashes, query, descriptor_npy, vectors[2] + 0.1, 10,
                                                  bridge_k=2)
    assert how == "bridge_distance" and sorted(neighbours) == [2, 3] and graph[6, 2] == 1


def test_random_far_node_respects_quantile():
    graph = chain_graph(20)
    ends = {random_far_node(graph, 0, quantile=0.75, seed=s) for s in range(30)}
    assert min(ends) >= np.quantile(np.arange(1, 20), 0.75) and len(ends) > 1
    assert random_far_node(graph, 0, 0.75, seed=3) == random_far_node(graph, 0, 0.75, seed=3)


def toy_graph():
    """0 - 1 - 3 (1 high energy) and 0 - 2 - 4 - 3 (all low): the lowest barrier path avoids node 1."""
    edges = {(0, 1): 150, (1, 3): 150, (0, 2): 40, (2, 4): 40, (4, 3): 40}
    rows, cols, data = zip(*[(i, j, w) for (i, j), w in edges.items()])
    shared = sparse.coo_matrix((data, (rows, cols)), shape=(5, 5))
    shared = (shared + shared.T).tocsr()
    return shared, np.array([0.0, 5.0, 1.0, 0.5, 1.5])


def test_paths_on_toy_graph():
    shared, energies = toy_graph()
    costs = edge_costs(shared, 200)
    assert np.all(costs.data > 0)
    assert most_connected_path(costs, 0, 3) == [0, 1, 3]
    assert minimax_barrier(shared, energies, 0, 3) == 1.5
    path, barrier = lowest_barrier_path(shared, costs, energies, 0, 3)
    assert path == [0, 2, 4, 3] and barrier == 1.5


def test_write_and_check_hashes(tmp_path):
    vectors = np.random.default_rng(2).normal(size=(53, 6))
    descriptor_npy = tmp_path / "vectors.npy"
    np.save(descriptor_npy, vectors)
    out = write_hash_npy(descriptor_npy, tmp_path / "hashes.npy", 0.3, perturbations=20, max_bucket=None,
                         extra_vectors=vectors[:2], progress=False)
    assert not (tmp_path / "hashes.partial.npy").exists()
    hashes = np.load(out)
    np.testing.assert_array_equal(hashes, hash_matrix(vectors, perturbation_array(20), 0.3))  # no splitting
    extra = check_hashes(out, 53, 0.3, 20, 803, None)
    np.testing.assert_array_equal(extra, hashes[:, :2])  # extra rows labelled like the dataset
    with pytest.raises(ValueError, match="other settings"):
        check_hashes(out, 53, 0.31, 20, 803, None)
    with pytest.raises(ValueError, match="shape"):
        check_hashes(out, 54, 0.3, 20, 803, None)


def test_split_labels_caps_buckets_and_only_splits_big_ones():
    rng = np.random.default_rng(4)
    dense = rng.normal(0, 0.01, size=(300, 4))  # one crowded region
    sparse_points = rng.normal(0, 3.0, size=(40, 4))
    vectors = np.vstack([dense, sparse_points])
    plain = split_labels(vectors, 1.0, 0.5, None)
    labels = split_labels(vectors, 1.0, 0.5, max_bucket=50)
    _, counts = np.unique(labels, return_counts=True)
    assert counts.max() <= 50 < np.unique(plain, return_counts=True)[1].max()
    _, plain_counts = np.unique(plain, return_inverse=True, return_counts=True)[1:]
    small = plain_counts[np.unique(plain, return_inverse=True)[1]] <= 50
    np.testing.assert_array_equal(labels[small], plain[small])  # buckets under the cap are untouched
    # sharing a split label implies sharing the plain one (splits only ever divide a bucket)
    for value in np.unique(labels):
        assert len(np.unique(plain[labels == value])) == 1


def test_align_path_undoes_rotation_and_relabelling():
    start = pure_methane().positions + np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.2, 0], [0, 0, 0.3], [0.1, 0.1, 0]])
    rotated = start @ Rotation.from_euler("xyz", [40, -70, 15], degrees=True).as_matrix().T
    moved = rotated[[0, 3, 1, 4, 2]] + 2.0  # relabel the H atoms and shift off the origin
    aligned = align_path(np.stack([start, moved]))
    np.testing.assert_allclose(aligned[1], start, atol=1e-8)
    _, rmsd = best_match(start, start)
    assert rmsd == pytest.approx(0, abs=1e-10)


def test_alignment_never_reflects():
    start = pure_methane().positions
    matched, _ = best_match(start * np.array([-1, 1, 1]), start)
    # tetrahedral CH4 is achiral: relabelling the H atoms makes the mirror image match with a proper rotation
    np.testing.assert_allclose(matched, start, atol=1e-8)
    chiral = np.array([[0, 0, 0], [1, 0, 0], [0, 1.3, 0], [0, 0, 1.6], [-0.5, -0.6, -0.7]])
    _, rmsd = best_match(chiral * np.array([-1, 1, 1]), chiral)
    assert rmsd > 0.05  # a chiral frame and its mirror image cannot be matched by a rotation


@require_data("methane", "dummy_methane.extxyz")
def test_scan_and_read_frames(tmp_path):
    from ase.io import read

    extxyz = DATA_DIR / "methane" / "dummy_methane.extxyz"
    frames = scan_frames(extxyz, tmp_path / "frames.npz", progress=False)
    assert (tmp_path / "frames.npz").exists()
    cached = scan_frames(extxyz, tmp_path / "frames.npz", progress=False)
    np.testing.assert_array_equal(cached["energies"], frames["energies"])
    indices = np.array([0, 7, len(frames["offsets"]) - 1])
    positions = read_frame_positions(extxyz, frames["offsets"], indices)
    for row, index in enumerate(indices):
        atoms = read(extxyz, index=int(index))
        np.testing.assert_allclose(positions[row], atoms.positions)
        assert frames["energies"][index] == pytest.approx(atoms.get_potential_energy())


def test_bin_centroids_and_coarsen():
    points = np.array([[0.1, 0.1, 0.1], [0.2, 0.2, 0.2], [0.9, 0.9, 0.9], [5.0, 0, 0]])  # last one outside
    limits = np.array([[0, 1], [0, 1], [0, 1]], dtype=float)
    centroids, counts, cells = bin_centroids(points, (2, 2, 2), limits)
    np.testing.assert_allclose(counts, [2, 1])
    np.testing.assert_allclose(centroids, [[0.15, 0.15, 0.15], [0.9, 0.9, 0.9]])
    assert list(cells) == [0, 7]
    landscape = {"centroids": centroids, "counts": counts, "cells": cells, "limits": limits,
                 "bins": np.array([2, 2, 2]), "factor": np.array(1)}
    merged = coarsen(landscape, 2)
    np.testing.assert_allclose(merged["counts"], [3])
    np.testing.assert_allclose(merged["centroids"], [[(0.3 + 0.9) / 3] * 3])  # count-weighted mean of all points


def test_best_view_shows_the_path_side_on_and_left_to_right():
    limits = np.array([[0, 1], [0, 1], [0, 1]], dtype=float)
    path = np.array([[0.1, 0.5, 0.5], [0.5, 0.5, 0.6], [0.9, 0.5, 0.5]])  # runs along PC1
    elev, azim = best_view([path], limits)
    assert 2 <= elev <= 10  # looking slightly down: the PC1-PC2 plane is the floor
    right, up = screen_axes(elev, azim)
    assert abs(right @ [1, 0, 0]) >= np.cos(np.radians(20)) - 1e-9  # PC1 across the screen, PC2 not edge-on
    azim_mod = azim % 90
    assert min(azim_mod, 90 - azim_mod) >= 20
    assert path[0] @ right < path[-1] @ right  # start on the left
    assert up[2] >= np.cos(np.radians(10))  # energy axis within 10 degrees of vertical


def test_glyph_faces_the_camera():
    limits = np.array([[0, 1], [0, 1], [0, 1]], dtype=float)
    outline, fill = glyph_segments(np.array([0.5, 0.5, 0.5]), "diamond", (5.0, 40.0), limits)
    right, up = screen_axes(5.0, 40.0)
    towards = np.cross(right, up)
    np.testing.assert_allclose((outline - 0.5) @ towards, 0, atol=1e-12)  # flat in the screen plane
    assert len(fill) > 5 and np.allclose(outline[0], outline[-1])


def test_smoothest_path_takes_many_short_hops(tmp_path):
    # nodes on a line: 0 -> 3 directly (one long hop, many shared hashes) or 0-1-2-3 (short hops, fewer shared)
    vectors = np.array([[0.0], [1.0], [2.0], [3.0]])
    descriptor_npy = tmp_path / "vectors.npy"
    np.save(descriptor_npy, vectors[:3])  # node 3 is an extra vector (as pure CH4 would be)
    edges = {(0, 3): 150, (0, 1): 20, (1, 2): 20, (2, 3): 20}
    rows, cols, data = zip(*[(i, j, w) for (i, j), w in edges.items()])
    shared = sparse.coo_matrix((data, (rows, cols)), shape=(4, 4))
    shared = (shared + shared.T).tocsr()
    distances = edge_distances(shared, descriptor_npy, vectors[3])
    assert distances[0, 3] == pytest.approx(9.0) and distances[1, 2] == pytest.approx(1.0)
    assert smoothest_path(distances, 0, 3) == [0, 1, 2, 3]  # 3 x 1 < 9
    assert most_connected_path(edge_costs(shared, 200), 0, 3) == [0, 3]


def test_edge_distances_match_brute_force(tmp_path):
    rng = np.random.default_rng(5)
    vectors = rng.normal(size=(12, 4))
    descriptor_npy = tmp_path / "vectors.npy"
    np.save(descriptor_npy, vectors[:11])
    graph = sparse.random(12, 12, density=0.4, random_state=1, format="csr")
    graph = ((graph + graph.T) > 0).astype(np.uint8)
    distances = edge_distances(graph, descriptor_npy, vectors[11], chunk=7)
    coo = distances.tocoo()
    expected = ((vectors[coo.row] - vectors[coo.col]) ** 2).sum(axis=1)
    np.testing.assert_allclose(coo.data, expected + 1e-12, rtol=1e-5)
    assert distances.nnz == graph.nnz


def test_turned_plane_turns_about_the_centre_of_mass():
    landscape = {"limits": np.array([[0.0, 4.0], [0.0, 2.0], [-1.0, 1.0]]),
                 "centroids": np.array([[1.0, 1.0, 0.0], [3.0, 1.0, 0.0], [3.0, 1.0, 0.5]]), "counts": np.ones(3)}
    np.testing.assert_allclose(plane_centre(landscape), [7 / 3, 1.0])
    centre = np.array([[7 / 3, 1.0, 0.2]])
    for turn in (0.0, 37.0, 180.0):  # the centre of mass never moves
        np.testing.assert_allclose(turned_plane(landscape, centre, turn), [[0.0, 0.0, 0.2]], atol=1e-12)


def test_turned_plane_keeps_pca_units_and_turns_only_the_plane():
    landscape = {"limits": np.array([[0.0, 4.0], [0.0, 2.0], [-1.0, 1.0]]),
                 "centroids": np.array([[2.0, 1.0, 0.0]]), "counts": np.ones(1)}  # centre of mass (2, 1)
    points = np.array([[4.0, 1.0, 0.3], [2.0, 2.0, -0.5]])
    np.testing.assert_allclose(turned_plane(landscape, points, 0.0), [[2.0, 0.0, 0.3], [0.0, 1.0, -0.5]])
    np.testing.assert_allclose(turned_plane(landscape, points, 90.0), [[0.0, 2.0, 0.3], [-1.0, 0.0, -0.5]],
                               atol=1e-12)  # no rescaling; energy untouched



def test_density_fog_is_densest_where_the_data_is_and_reproducible():
    rng = np.random.default_rng(6)
    centroids = np.vstack([rng.normal(0, 0.05, size=(500, 3)), rng.uniform(-1, 1, size=(50, 3))])
    landscape = {"centroids": centroids, "counts": np.ones(len(centroids)),
                 "limits": np.array([[-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0]])}
    points, density = density_fog(landscape, bins=(20, 20, 20), smoothing=1.0, threshold=0.05)
    assert density.max() == pytest.approx(1.0) and (density > 0.05).all()
    assert np.linalg.norm(points[np.argmax(density)]) < 0.2  # the peak sits in the dense blob
    assert np.all(np.abs(points) <= 1.0)
    again, _ = density_fog(landscape, bins=(20, 20, 20), smoothing=1.0, threshold=0.05)
    np.testing.assert_array_equal(points, again)  # fixed jitter: no flicker between GIF frames


def test_gif_step_spreads_the_path_over_a_fixed_number_of_frames():
    long_path = [gif_step(k, 180, 500) for k in range(180)]  # more steps than frames: some skipped
    short_path = [gif_step(k, 180, 5) for k in range(180)]  # fewer: each held for several frames
    for shown, n_steps in ((long_path, 500), (short_path, 5)):
        assert shown[0] == 0 and shown[-1] == n_steps - 1
        assert all(b >= a for a, b in zip(shown, shown[1:]))  # never goes backwards
    assert set(short_path) == {0, 1, 2, 3, 4}
