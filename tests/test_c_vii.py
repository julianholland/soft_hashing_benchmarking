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


def test_global_descriptor_choices():
    import pytest

    from soft_hashing_benchmarking.applications.c_vii import make_global_descriptor
    from soft_hashing_benchmarking.common.descriptors import descriptor_dimensions

    for name in ("ADV", "MBTR", "GlobalSOAP"):
        assert descriptor_dimensions(make_global_descriptor(name, dimensions=64)) == 64
    with pytest.raises(ValueError, match="Unknown global descriptor"):
        make_global_descriptor("Coulomb")


def test_tolerances_csv_keeps_other_pairs(tmp_path):
    import pandas as pd

    from soft_hashing_benchmarking.applications.c_vii import read_tolerances, write_tolerances

    row = {"Descriptor": "ADV", "DDA": "MultiHashing_200", "Tuned Tolerance": 0.1, "Unique In Tuning Set": 10}
    write_tolerances(tmp_path, row)
    write_tolerances(tmp_path, {**row, "Descriptor": "MBTR"})
    write_tolerances(tmp_path, {**row, "Tuned Tolerance": 0.2})  # replaces the ADV row
    table = read_tolerances(tmp_path)
    assert len(table) == 2
    assert table.set_index("Descriptor").loc["ADV", "Tuned Tolerance"] == 0.2
    assert isinstance(table, pd.DataFrame)
