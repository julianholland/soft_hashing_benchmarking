from ase import Atoms

from .conftest import require_data
from soft_hashing_benchmarking.applications.c_vii import load_c24_structures, make_default_dda, make_default_descriptor


@require_data("C-VII", "10GPa")
def test_load_c24_subset_is_reproducible():
    first = load_c24_structures(seed=1, number_of_structures=3)
    second = load_c24_structures(seed=1, number_of_structures=3)
    assert len(first) == 3 and all(isinstance(a, Atoms) for a in first)
    assert [a.get_chemical_formula() for a in first] == [a.get_chemical_formula() for a in second]
    assert all(abs(a.positions - b.positions).max() < 1e-12 for a, b in zip(first, second))


def test_default_dda_and_descriptor():
    assert make_default_dda(perturbations=20).perturbations == 20
    assert make_default_descriptor(dimensions=64).gd_dimensions == 64
