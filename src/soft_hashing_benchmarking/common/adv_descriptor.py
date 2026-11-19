"""ADV (atomic distance vector) descriptor, copied verbatim from multi_hash_paper_data
(src/multi_hash_paper_data/vector_production/global_descriptor.py). Replaces readysetgo's AtomicDistancesDescriptor.

Interface: set ``descriptor.structure = atoms`` then call ``compute_descriptor()``. ``gd_dimensions=None`` gives the
natural size (one sorted, ``max_distance``-normalised distance per atom pair); otherwise the sorted distances are
interpolated/downsampled to ``gd_dimensions``.
"""

from abc import ABC, abstractmethod

import numpy as np
from ase import Atoms
from ase.geometry.geometry import get_distances


class GlobalDescriptor(ABC):
    def __init__(self,
                 structure: Atoms | None = None,
                 gd_dimensions: int | None = None,):
        self.structure = structure
        self.gd_dimensions = gd_dimensions

    @abstractmethod
    def compute_descriptor(self) -> np.ndarray:
        # Compute the global descriptor for the structure
        pass


class ADVDescriptor(GlobalDescriptor):
    def __init__(self,
                 structure: Atoms | None = None,
                 max_distance: float = 10.0,
                 gd_dimensions: int | None = None
                 ):
        super().__init__(structure, gd_dimensions)
        self.max_distance = max_distance
       

    def __str__(self) -> str:
        return "ADV"
    def compute_descriptor(self) -> np.ndarray:
        # Compute the ADV descriptor for the structure using the specified cutoff
        if self.structure is None:
            raise ValueError("Structure must be provided to compute the descriptor.")
        
        dist_mat = np.array(
                            get_distances(
                                self.structure.positions,
                                cell=self.structure.cell,
                                pbc=self.structure.pbc,
                            )[1])
        upper = np.triu(dist_mat)
        flat = upper.flatten()
        no_zeroes = flat[flat != 0]  # Remove zero distances (self-distances)
        char_vec = np.sort(no_zeroes)  # Normalize by the maximum distance
        normalized_char_vec = char_vec / self.max_distance

        if self.gd_dimensions is None:
            self.gd_dimensions = len(self.structure) * (len(self.structure) - 1) // 2
            return normalized_char_vec
        
        else:
            if len(normalized_char_vec) < self.gd_dimensions:
                # Interpolate to the desired dimension
                x_old = np.linspace(0, 1, len(normalized_char_vec))
                x_new = np.linspace(0, 1, self.gd_dimensions)
                scaled_char_vec = np.interp(x_new, x_old, normalized_char_vec)
            else:
                # Downsample to the desired dimension
                indices = np.linspace(
                    0, len(normalized_char_vec) - 1, self.gd_dimensions
                ).astype(int)
                scaled_char_vec = normalized_char_vec[indices]

            return scaled_char_vec
