"""MBTR and GlobalSOAP global descriptors, built on dscribe.

Both turn one ``ase.Atoms`` into a fixed-length vector of ``dimensions`` floats:

* ``MBTRDescriptor``: dscribe's k=2 MBTR on inverse distances (grid 0..1, Gaussian broadening sigma 0.1,
  exponential weighting with scale 0.5 and cutoff 1e-3, l2-normalised). The grid size is the largest that
  fits in ``dimensions`` for the structure's number of elements; the rest is zero-padded.
* ``GlobalSOAPDescriptor``: dscribe's SOAP averaged over atoms (``average="inner"``, r_cut 6 Å), with the
  (n_max, l_max) whose output is largest without exceeding ``dimensions``, zero-padded, then divided by its maximum.

Species and periodicity are taken from each structure. The interface (``set_attribute("structure", atoms)``,
``make_char_vec()``, ``dimensions``) is the one ``common.descriptors`` expects for non-ADV descriptors.
"""

import numpy as np
from ase import Atoms
from dscribe.descriptors import MBTR, SOAP


class _DscribeDescriptor:
    """Holds the structure and the output size; subclasses compute the vector."""

    name = ""
    _allowed = {"structure": (Atoms, type(None)), "dimensions": int, "verbose": int}

    def __init__(self, structure: Atoms | None = None, dimensions: int = 128, verbose: int = 0):
        self.structure = structure
        self.dimensions = dimensions
        self.verbose = verbose

    def __str__(self) -> str:
        return self.name

    def set_attribute(self, name: str, value) -> None:
        if name not in self._allowed:
            raise AttributeError(f"{self} has no settable attribute {name!r}.")
        if not isinstance(value, self._allowed[name]):
            raise TypeError(f"{name} must be {self._allowed[name]}, got {type(value).__name__}.")
        setattr(self, name, value)

    def _n_elements(self) -> int:
        return len(set(self.structure.get_chemical_symbols()))

    def _check_structure(self) -> None:
        if self.structure is None:
            raise ValueError("Structure is not set for the global descriptor object.")

    def make_char_vec(self, max_distance: float = 1.0) -> np.ndarray:
        raise NotImplementedError


class MBTRDescriptor(_DscribeDescriptor):
    name = "MBTR"

    @staticmethod
    def predict_shape(n_elements: int, n_grid: int, k: int = 2) -> int:
        """Length of dscribe's MBTR output for ``n_elements`` species and ``n_grid`` grid points."""
        if k == 1:
            return n_elements * n_grid
        if k == 2:
            return int(n_elements * (n_elements + 1) / 2 * n_grid)
        if k == 3:
            return int(n_elements * n_elements * (n_elements + 1) / 2 * n_grid)
        raise ValueError(f"k must be 1, 2 or 3, got {k}.")

    def grid_size(self, n_elements: int, k: int = 2) -> int:
        """Largest grid whose MBTR output fits in ``dimensions``."""
        best = None
        for n in range(1, self.dimensions):
            if self.predict_shape(n_elements, n, k) > self.dimensions:
                break
            best = n
        if best is None:
            raise ValueError(f"{self.dimensions} dimensions are too few for {n_elements} elements.")
        return best

    def make_char_vec(self, max_distance: float = 1.0) -> np.ndarray:
        """MBTR vector of the current structure (``max_distance`` is unused; kept for the shared interface)."""
        if self.dimensions <= 1:
            raise ValueError("MBTR needs more than one dimension.")
        self._check_structure()
        mbtr = MBTR(
            species=self.structure.get_chemical_symbols(),
            geometry={"function": "inverse_distance"},
            grid={"min": 0, "max": 1, "n": self.grid_size(self._n_elements()), "sigma": 0.1},
            weighting={"function": "exp", "scale": 0.5, "threshold": 1e-3},
            periodic=bool(self.structure.pbc.any()),
            normalization="l2",
        )
        values = mbtr.create(self.structure)
        vector = np.zeros(self.dimensions)
        vector[: len(values)] = values
        return vector


class GlobalSOAPDescriptor(_DscribeDescriptor):
    name = "GlobalSOAP"
    r_cut = 6.0

    @staticmethod
    def predict_shape(n_max: int, l_max: int, n_elements: int) -> int:
        """Length of dscribe's averaged SOAP output."""
        n_radial = n_elements * n_max
        return int(n_radial * (n_radial + 1) / 2 * (l_max + 1))

    def basis_size(self, n_elements: int) -> tuple[int, int]:
        """(n_max, l_max) whose SOAP output is ``dimensions`` long, else the longest one below it."""
        below = []
        for l_max in range(20):
            for n_max in range(1, self.dimensions):
                shape = self.predict_shape(n_max, l_max, n_elements)
                if shape == self.dimensions:
                    return n_max, l_max
                if shape < self.dimensions:
                    below.append((shape, n_max, l_max))
        if not below:
            raise ValueError(f"{self.dimensions} dimensions are too few for {n_elements} elements.")
        _, n_max, l_max = max(below, key=lambda entry: entry[0])
        return n_max, l_max

    def make_char_vec(self, max_distance: float = 1.0) -> np.ndarray:
        """Averaged SOAP vector of the current structure, divided by its maximum (``max_distance`` is unused)."""
        self._check_structure()
        n_max, l_max = self.basis_size(self._n_elements())
        soap = SOAP(
            species=self.structure.get_chemical_symbols(),
            r_cut=self.r_cut,
            n_max=n_max,
            l_max=l_max,
            periodic=bool(self.structure.pbc.any()),
            average="inner",
            sparse=False,
        )
        values = soap.create(self.structure)
        vector = np.zeros(self.dimensions)
        vector[: len(values)] = values
        return vector / np.max(vector)
