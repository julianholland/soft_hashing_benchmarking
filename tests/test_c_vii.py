from ase import Atoms

from .conftest import require_data
from soft_hashing_benchmarking.applications.c_vii import load_c24_structures, make_default_dda


@require_data("C-VII", "10GPa")
def test_load_c24_subset_is_reproducible():
    first = load_c24_structures(seed=1, number_of_structures=3)
    second = load_c24_structures(seed=1, number_of_structures=3)
    assert len(first) == 3 and all(isinstance(a, Atoms) for a in first)
    assert [a.get_chemical_formula() for a in first] == [a.get_chemical_formula() for a in second]
    assert all(abs(a.positions - b.positions).max() < 1e-12 for a, b in zip(first, second))


def test_default_dda():
    dda = make_default_dda(dimensions=64, perturbations=20)
    assert dda.perturbations == 20
    assert dda.global_descriptor_object.dimensions == 64
