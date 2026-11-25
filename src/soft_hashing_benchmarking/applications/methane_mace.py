"""Energy of pure (ideal tetrahedral) CH4 on the methane dataset's energy scale, estimated with a machine-learned
potential (MACE-MP "medium" by default), for ``PURE_CH4_ENERGY`` in the methane graph study.

The dataset's DFT reference is not the potential's (MACE-MP is trained on PBE(+U) Materials Project data), so the
potential's absolute energies are not used directly. Instead it is calibrated against the dataset's own energies:

- the potential's energy of pure CH4 (C-H 1.09 Å, the geometry the graph study uses), and of CH4 relaxed with it
  (for reference: how far 1.09 Å is from the potential's minimum);
- the potential's and the dataset's energies of a random sample of dataset frames, and of the lowest-energy frame.

Two estimates of pure CH4 on the dataset's scale (:func:`pure_methane_estimates`):

- ``offset``: E_model(pure) + mean(E_DFT - E_model) over the sample (the sample's spread after the offset is the
  uncertainty: ``calibration_mae`` / ``calibration_rmse``);
- ``difference``: E_DFT(lowest frame) + E_model(pure) - E_model(lowest frame), i.e. the potential's energy
  difference between pure CH4 and the dataset's lowest structure, put on the dataset's scale.

The calculator is passed in (any ASE calculator), so this module does not import MACE; :func:`mace_calculator`
does, lazily (``mace-torch`` is not a project dependency: run with ``uv run --with mace-torch``).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from ase.optimize import BFGS

from soft_hashing_benchmarking.applications.methane import methane_atoms, pure_methane, subset_indices
from soft_hashing_benchmarking.applications.methane_graph import read_frame_positions


def mace_calculator(model: str = "medium", device: str = "cpu", dtype: str = "float64"):
    """MACE-MP foundation model ``model`` ("small" / "medium" / "large" or a path; cached in ``~/.cache/mace``)."""
    from mace.calculators import mace_mp

    return mace_mp(model=model, device=device, default_dtype=dtype)


def model_energies(calculator, positions: np.ndarray) -> np.ndarray:
    """The calculator's energy of each ``(5, 3)`` CH4 (C first) in ``positions`` (``(k, 5, 3)``)."""
    energies = np.empty(len(positions))
    for k, frame in enumerate(positions):
        atoms = methane_atoms(frame)
        atoms.calc = calculator
        energies[k] = atoms.get_potential_energy()
    return energies


def relaxed_methane(calculator, fmax: float = 1e-4, steps: int = 500):
    """Pure CH4 relaxed with ``calculator`` (BFGS to ``fmax`` eV/Å); returns ``(atoms, energy, mean C-H)``."""
    atoms = pure_methane()
    atoms.calc = calculator
    BFGS(atoms, logfile=None).run(fmax=fmax, steps=steps)
    return atoms, float(atoms.get_potential_energy()), float(atoms.get_distances(0, [1, 2, 3, 4]).mean())


def pure_methane_estimates(
    calculator,
    extxyz_path: Path,
    frames: dict[str, np.ndarray],
    sample_size: int = 1000,
    seed: int = 803,
) -> tuple[dict[str, float], pd.DataFrame]:
    """``(summary, sample)``: pure CH4's energy on the dataset's scale, two ways (see the module docstring), with the
    calibration on ``sample_size`` random frames (``frames`` from ``applications.methane.scan_frames``); ``sample``
    has ``Frame Index, DFT Energy, Model Energy`` per sampled frame (the lowest-energy frame included)."""
    dft = frames["energies"]
    lowest = int(np.argmin(dft))
    indices = np.union1d(subset_indices(len(dft), sample_size, seed), [lowest])
    model = model_energies(calculator, read_frame_positions(extxyz_path, frames["offsets"], indices))
    sample = pd.DataFrame({"Frame Index": indices, "DFT Energy": dft[indices], "Model Energy": model})

    residual = sample["DFT Energy"] - sample["Model Energy"]
    offset = float(residual.mean())
    pure = float(model_energies(calculator, pure_methane().positions[None])[0])
    _, relaxed, relaxed_ch = relaxed_methane(calculator)
    lowest_model = float(sample.loc[sample["Frame Index"] == lowest, "Model Energy"].iloc[0])
    summary = {
        "model_pure": pure,
        "model_relaxed": relaxed,
        "relaxed_ch_distance": relaxed_ch,
        "lowest_frame": lowest,
        "dft_lowest": float(dft[lowest]),
        "model_lowest": lowest_model,
        "model_pure_minus_lowest": pure - lowest_model,
        "calibration_frames": len(sample),
        "calibration_offset": offset,
        "calibration_mae": float(np.abs(residual - offset).mean()),
        "calibration_rmse": float(np.sqrt(((residual - offset) ** 2).mean())),
        "estimate_offset": pure + offset,
        "estimate_difference": float(dft[lowest]) + pure - lowest_model,
    }
    return summary, sample
