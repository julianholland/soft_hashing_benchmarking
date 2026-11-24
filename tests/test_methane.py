import numpy as np
import pytest
from ase.io import read, write

from soft_hashing_benchmarking.applications.methane import (
    lowest_energy_frame,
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
