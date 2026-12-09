"""Every descriptor the studies use must compute through common.descriptors.

ADV is multi_hash_paper_data's ADVDescriptor (paper-style interface); MBTR and GlobalSOAP (common.dscribe_descriptors)
go through dscribe, which breaks with ASE >= 3.27 (Atoms' positional signature changed), hence the ase<3.27 pin.
"""

import numpy as np
import pytest
from ase.cluster import Icosahedron

from soft_hashing_benchmarking.common.dscribe_descriptors import GlobalSOAPDescriptor, MBTRDescriptor
from soft_hashing_benchmarking.common.adv_descriptor import ADVDescriptor
from soft_hashing_benchmarking.common.descriptors import (
    compute_descriptor_matrix,
    descriptor_dimensions,
    set_descriptor_dimensions,
)


@pytest.mark.parametrize(
    "make_descriptor",
    [lambda: ADVDescriptor(structure=None), MBTRDescriptor, GlobalSOAPDescriptor],
    ids=["ADV", "MBTR", "GlobalSOAP"],
)
def test_descriptor_computes(make_descriptor):
    gd = make_descriptor()
    set_descriptor_dimensions(gd, 64)
    assert descriptor_dimensions(gd) == 64
    cluster = Icosahedron("Ar", noshells=2)
    rattled = cluster.copy()
    rattled.rattle(stdev=0.05, rng=np.random.default_rng(0))
    matrix = compute_descriptor_matrix(gd, [cluster, cluster.copy(), rattled])
    assert matrix.shape == (3, 64)
    assert np.isfinite(matrix).all() and matrix.any()
    assert np.allclose(matrix[0], matrix[1])  # identical structures -> identical descriptors
    assert not np.allclose(matrix[0], matrix[2])


def test_adv_natural_size_is_one_sorted_distance_per_pair():
    gd = ADVDescriptor(structure=None, max_distance=10.0)  # gd_dimensions=None -> natural size
    cluster = Icosahedron("Ar", noshells=2)  # 13 atoms -> 78 pairs
    vector = compute_descriptor_matrix(gd, [cluster])[0]
    assert vector.shape == (78,)
    assert np.all(np.diff(vector) >= 0)  # sorted
    assert np.isclose(vector.max(), cluster.get_all_distances().max() / 10.0)


@pytest.mark.parametrize("name", ["MBTR", "GlobalSOAP"])
def test_dscribe_descriptors_fit_dimensions_for_periodic_multi_element(name):
    from ase.build import bulk

    from soft_hashing_benchmarking.common.dscribe_descriptors import GlobalSOAPDescriptor, MBTRDescriptor

    gd = {"MBTR": MBTRDescriptor, "GlobalSOAP": GlobalSOAPDescriptor}[name](dimensions=100)
    assert str(gd) == name
    with pytest.raises(TypeError):
        gd.set_attribute("dimensions", 1.5)
    matrix = compute_descriptor_matrix(gd, [bulk("NaCl", "rocksalt", a=5.6)])
    assert matrix.shape == (1, 100) and np.isfinite(matrix).all() and matrix.any()
