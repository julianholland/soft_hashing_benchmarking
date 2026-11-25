import numpy as np
import pytest
from ase.io import read, write

from soft_hashing_benchmarking.applications.methane import (
    load_trial_chunks,
    methane_atoms,
    random_methane_positions,
    rank_table,
    ranked_atoms,
    run_trials,
    score_trial_chunk,
    lowest_energy_frame,
    pure_methane,
    write_pure_methane,
    ask_tolerance,
    build_reference_dda,
    compute_descriptor_npy,
    count_frames,
    descriptor_vectors,
    generate_trial_structures,
    methane_descriptor,
    random_methane,
    rank_trials,
    score_trials,
    subset_indices,
)
from soft_hashing_benchmarking.common.paths import DATA_DIR

from .conftest import require_data


def pair_distances(atoms):
    d = atoms.get_all_distances()
    return d[np.triu_indices(len(atoms), k=1)]


def test_trial_structures_respect_constraints():
    trials = generate_trial_structures(300, seed=1, max_radius=3.0, min_distance=0.5)
    for atoms in trials:
        assert atoms.get_chemical_symbols() == ["C", "H", "H", "H", "H"]
        assert np.allclose(atoms.positions[0], 0.0)
        assert np.all(np.linalg.norm(atoms.positions[1:], axis=1) <= 3.0)
        assert pair_distances(atoms).min() >= 0.5
        assert not atoms.pbc.any()


def test_trial_structures_reproducible_from_seed():
    a = generate_trial_structures(5, seed=7)
    b = generate_trial_structures(5, seed=7)
    c = generate_trial_structures(5, seed=8)
    assert all(np.array_equal(x.positions, y.positions) for x, y in zip(a, b))
    assert not np.array_equal(a[0].positions, c[0].positions)


def test_tight_min_distance_is_enforced():
    rng = np.random.default_rng(0)
    for _ in range(50):
        assert pair_distances(random_methane(rng, max_radius=1.0, min_distance=0.8)).min() >= 0.8


def test_subset_indices():
    assert np.array_equal(subset_indices(10, -1), np.arange(10))
    assert np.array_equal(subset_indices(10, 50), np.arange(10))
    idx = subset_indices(100, 20, seed=3)
    assert len(idx) == 20 and len(set(idx)) == 20 and np.all(np.diff(idx) > 0)


@require_data("methane", "dummy_methane.extxyz")
def test_descriptor_npy_matches_per_structure_descriptor(tmp_path):
    source = DATA_DIR / "methane" / "dummy_methane.extxyz"
    frames = read(source, index=":5")
    small = tmp_path / "small.extxyz"
    write(small, frames, format="extxyz")
    assert count_frames(small) == 5
    gd = methane_descriptor(16)
    npy = compute_descriptor_npy(small, gd, tmp_path / "v.npy", progress=False)
    assert not (tmp_path / "v.partial.npy").exists()
    np.testing.assert_allclose(np.load(npy), descriptor_vectors(methane_descriptor(16), frames))


def test_scores_dataset_vector_zero_and_far_vector_one(tmp_path):
    rng = np.random.default_rng(0)
    dataset = rng.random((200, 8))
    np.save(tmp_path / "v.npy", dataset)
    dda = build_reference_dda(tmp_path / "v.npy", tolerance=0.05, perturbations=50, index_dir=tmp_path / "index")
    scores = score_trials(dda, np.vstack([dataset[3], dataset[3] + 100.0]), progress=False)
    assert scores[0] == pytest.approx(0.0)
    assert scores[1] == pytest.approx(1.0)


def test_rank_trials_sorted_most_unique_first():
    trials = generate_trial_structures(4, seed=0)
    table, sorted_atoms = rank_trials(trials, np.array([0.2, 0.9, 0.5, 0.9]))
    assert list(table["Trial"]) == [1, 3, 2, 0]
    assert list(table["Rank"]) == [1, 2, 3, 4]
    assert table["Uniqueness Score"].is_monotonic_decreasing
    assert list(table["Clash Percentage"]) == pytest.approx([10, 10, 50, 80])
    assert [a.info["trial"] for a in sorted_atoms] == [1, 3, 2, 0]
    assert np.array_equal(sorted_atoms[0].positions, trials[1].positions)
    assert "trial" not in trials[1].info  # originals untouched


def test_ask_tolerance_reprompts_until_positive_float():
    answers = iter(["abc", "-1", "0", "0.05"])
    assert ask_tolerance(lambda _prompt: next(answers)) == 0.05


def test_pca_2d_finds_dominant_direction():
    from soft_hashing_benchmarking.plotting.methane import pca_2d

    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(500, 5)) * np.array([10, 3, 0.1, 0.1, 0.1])
    mean, axes, explained, coordinates = pca_2d(vectors)
    assert axes.shape == (2, 5) and coordinates.shape == (500, 2)
    assert abs(axes[0, 0]) == pytest.approx(1, abs=1e-2) and abs(axes[1, 1]) == pytest.approx(1, abs=1e-2)
    assert explained[0] > explained[1] > 0


def test_pca_2d_streamed_matches_in_memory():
    from soft_hashing_benchmarking.plotting.methane import pca_2d

    rng = np.random.default_rng(1)
    vectors = rng.normal(size=(1000, 6)) * np.arange(1, 7) + 3.0
    mean, axes, explained, coordinates = pca_2d(vectors, chunk_rows=1000)
    mean_c, axes_c, explained_c, coordinates_c = pca_2d(vectors, chunk_rows=37)
    np.testing.assert_allclose(mean_c, mean)
    np.testing.assert_allclose(np.abs(axes_c), np.abs(axes), atol=1e-10)
    np.testing.assert_allclose(explained_c, explained)
    np.testing.assert_allclose(np.abs(coordinates_c), np.abs(coordinates), atol=1e-8)
    np.testing.assert_allclose(np.cov(vectors, rowvar=False)[5, 5] / np.trace(np.cov(vectors, rowvar=False)),
                               explained[0], rtol=0.2)
    idx = np.arange(0, 1000, 3)
    np.testing.assert_allclose(pca_2d(vectors, indices=idx)[0], vectors[idx].mean(axis=0))


def test_lowest_energy_frame_found_and_cached(tmp_path):
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator

    rng = np.random.default_rng(0)
    frames = []
    for energy in (-39.5, -40.25, -39.9):
        atoms = Atoms("CH4", positions=np.vstack([np.zeros(3), rng.normal(size=(4, 3))]), pbc=False)
        atoms.calc = SinglePointCalculator(atoms, energy=energy, forces=np.zeros((5, 3)))
        frames.append(atoms)
    dataset, cache = tmp_path / "set.extxyz", tmp_path / "set_lowest_energy.extxyz"
    write(dataset, frames, format="extxyz")

    pure = lowest_energy_frame(dataset, cache, progress=False)
    assert pure.info["frame_index"] == 1
    assert pure.info["dataset_energy"] == pytest.approx(-40.25)
    np.testing.assert_allclose(pure.positions, frames[1].positions, atol=1e-6)
    assert cache.exists()

    dataset.unlink()  # the second call reads the cache only
    cached = lowest_energy_frame(dataset, cache, progress=False)
    assert cached.info["frame_index"] == 1
    np.testing.assert_allclose(cached.positions, pure.positions)


def test_dataset_pca_matches_pca_2d(tmp_path):
    from soft_hashing_benchmarking.plotting.methane import dataset_pca, pca_2d

    vectors = np.random.default_rng(2).normal(size=(300, 5)) * np.arange(1, 6)
    np.save(tmp_path / "v.npy", vectors)
    pca = dataset_pca(tmp_path / "v.npy")
    np.testing.assert_allclose(pca.coordinates, pca_2d(vectors)[3])
    np.testing.assert_allclose(pca.project(vectors), pca.coordinates, atol=1e-10)
    assert len(dataset_pca(tmp_path / "v.npy", pca_subset_size=50).coordinates) == 50


def test_trial_regions_recomputes_and_caches_trial_vectors(tmp_path):
    from soft_hashing_benchmarking.plotting.methane import plot_trial_regions

    gd = methane_descriptor(16)
    dataset = descriptor_vectors(gd, generate_trial_structures(60, seed=3), progress=False)
    np.save(tmp_path / "dataset.npy", dataset)
    trials = generate_trial_structures(10, seed=4)
    _, ranked = rank_trials(trials, np.linspace(0, 1, 10))
    write(tmp_path / "trial_structures_x.extxyz", ranked, format="extxyz")

    cache = tmp_path / "trial_vectors_x.npy"
    png = plot_trial_regions(tmp_path / "trial_structures_x.extxyz", tmp_path / "dataset.npy", cache,
                             pca_gridsize=8)
    assert png.name == "trial_regions_x.png" and png.exists()
    np.testing.assert_allclose(np.load(cache), descriptor_vectors(gd, ranked, progress=False))


def test_region_masks_and_hex_counts():
    from soft_hashing_benchmarking.plotting.methane import hex_counts, region_masks

    dataset = np.array([[3, 0], [1, 0]])
    trials = np.array([[2, 5], [0, 0]])
    masks = region_masks(dataset, trials)
    np.testing.assert_array_equal(masks["both"], [[True, False], [False, False]])
    np.testing.assert_array_equal(masks["trials_only"], [[False, True], [False, False]])
    np.testing.assert_array_equal(masks["dataset_only"], [[False, False], [True, False]])

    rng = np.random.default_rng(0)
    extent = (0.0, 1.0, 0.0, 1.0)
    a_centres, a_counts = hex_counts(rng.random((500, 2)), 6, extent)
    b_centres, b_counts = hex_counts(rng.random((40, 2)) * 0.5, 6, extent)
    np.testing.assert_array_equal(a_centres, b_centres)  # same grid, empty hexagons included
    assert a_counts.sum() == 500 and b_counts.sum() == 40 and (b_counts == 0).any()
    # a hexagon's centre lands in that hexagon, which is how the panels redraw chosen hexagons
    _, recount = hex_counts(a_centres, 6, extent)
    np.testing.assert_array_equal(recount, np.ones(len(a_centres)))


def test_random_methane_positions_respect_constraints():
    rng = np.random.default_rng(5)
    for _ in range(300):
        positions = random_methane_positions(rng, max_radius=1.5, min_distance=0.5)
        assert positions.shape == (5, 3) and np.all(positions[0] == 0)
        assert np.linalg.norm(positions[1:], axis=1).max() <= 1.5
        assert np.linalg.norm(positions[:, None] - positions[None], axis=-1)[np.triu_indices(5, k=1)].min() >= 0.5


def _reference(tmp_path):
    dataset = descriptor_vectors(methane_descriptor(16), generate_trial_structures(80, seed=6), progress=False)
    np.save(tmp_path / "v.npy", dataset)
    return build_reference_dda(tmp_path / "v.npy", tolerance=0.05, perturbations=20, index_dir=tmp_path / "index")


def test_score_trial_chunk_matches_atoms_pipeline_and_is_reproducible(tmp_path):
    dda = _reference(tmp_path)
    chunk = score_trial_chunk(2, 7, 11, 3.0, 0.5, 16, dda=dda)
    again = score_trial_chunk(2, 7, 11, 3.0, 0.5, 16, dda=dda)
    for key in ("positions", "vectors", "scores"):
        np.testing.assert_array_equal(chunk[key], again[key])
    atoms = [methane_atoms(p) for p in chunk["positions"]]
    np.testing.assert_allclose(chunk["vectors"], descriptor_vectors(methane_descriptor(16), atoms, progress=False))
    np.testing.assert_allclose(chunk["scores"], score_trials(dda, chunk["vectors"], progress=False))
    assert not np.array_equal(chunk["positions"], score_trial_chunk(3, 7, 11, 3.0, 0.5, 16, dda=dda)["positions"])


def test_run_trials_parallel_matches_serial_and_resumes(tmp_path):
    dda = _reference(tmp_path)
    settings = dict(n_trials=20, chunk_size=8, seed=11, gd_dimensions=16, progress=False)
    serial = load_trial_chunks(run_trials(dda, tmp_path / "serial", workers=1, **settings), 20, 8)
    parallel_dir = run_trials(dda, tmp_path / "parallel", workers=2, **settings)
    parallel = load_trial_chunks(parallel_dir, 20, 8)
    for key in ("positions", "vectors", "scores"):
        np.testing.assert_array_equal(serial[key], parallel[key])
    assert serial["positions"].shape == (20, 5, 3) and serial["vectors"].shape == (20, 16)

    chunks = sorted(parallel_dir.glob("chunk_*.npz"))
    assert len(chunks) == 3
    times = {path.name: path.stat().st_mtime_ns for path in chunks}
    chunks[1].unlink()
    run_trials(dda, parallel_dir, workers=2, **settings)
    assert {p.name: p.stat().st_mtime_ns for p in parallel_dir.glob("chunk_*.npz") if p.name != chunks[1].name} == {
        name: t for name, t in times.items() if name != chunks[1].name}
    resumed = load_trial_chunks(parallel_dir, 20, 8)
    np.testing.assert_array_equal(resumed["scores"], serial["scores"])


def test_ranked_atoms_most_unique_first():
    positions = np.array([random_methane_positions(np.random.default_rng(i)) for i in range(5)])
    table = rank_table(np.array([0.2, 0.9, 0.0, 0.5, 0.9]))
    atoms = ranked_atoms(positions, table, 3)
    assert [a.info["trial"] for a in atoms] == [1, 4, 3]
    assert [a.info["uniqueness_score"] for a in atoms] == [0.9, 0.9, 0.5]
    np.testing.assert_allclose(atoms[2].positions, positions[3])


def test_pure_methane_is_a_regular_tetrahedron(tmp_path):
    atoms = pure_methane(1.09)
    assert atoms.get_chemical_formula() == "CH4" and np.all(atoms.positions[0] == 0)
    np.testing.assert_allclose(atoms.get_distances(0, [1, 2, 3, 4]), 1.09)
    angles = [atoms.get_angle(i, 0, j) for i in range(1, 5) for j in range(i + 1, 5)]
    np.testing.assert_allclose(angles, np.degrees(np.arccos(-1 / 3)))

    npy = write_pure_methane(tmp_path / "pure_methane.extxyz", 16)
    assert npy.name == "pure_methane_ADV_16.npy"
    np.testing.assert_allclose(read(tmp_path / "pure_methane.extxyz").positions, atoms.positions, atol=1e-8)
    np.testing.assert_allclose(np.load(npy), descriptor_vectors(methane_descriptor(16), [atoms], progress=False)[0])
