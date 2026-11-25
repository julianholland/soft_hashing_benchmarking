"""Energy of pure (ideal tetrahedral) CH4 on the methane dataset's energy scale, from MACE-MP (``MODEL``, default
"medium"), to replace the placeholder ``PURE_CH4_ENERGY`` in ``run_methane_graph.py``.

MACE's absolute energies are on a different DFT reference from the dataset, so it is calibrated on
``CALIBRATION_SIZE`` random dataset frames (plus the lowest-energy one); see
``soft_hashing_benchmarking.applications.methane_mace`` for the two estimates.

Outputs in ``output/``: ``mace_pure_ch4_energy_<model>.csv`` (one row: the estimates and the calibration) and
``mace_calibration_<model>.csv`` (Frame Index, DFT Energy, Model Energy per sampled frame). Prints the value to put in
``PURE_CH4_ENERGY``.

``mace-torch`` is not a project dependency; run with
``env -u VIRTUAL_ENV uv run --with mace-torch python results/applications/methane_graph/run_mace_energy.py``.
The model is read from ``~/.cache/mace`` (downloaded there on first use).
"""

import argparse
from pathlib import Path

import pandas as pd

from soft_hashing_benchmarking.applications.methane import scan_frames
from soft_hashing_benchmarking.applications.methane_mace import mace_calculator, pure_methane_estimates
from soft_hashing_benchmarking.common.paths import DATA_DIR

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
METHANE_DIR = DATA_DIR / "methane"

MODEL = "medium"  # MACE-MP foundation model
DEVICE = "cpu"  # or "cuda"
CALIBRATION_SIZE = 10  # random dataset frames the model is compared with
SEED = 803


def main(output_dir: Path = OUTPUT_DIR, dummy: bool = False, model: str = MODEL, device: str = DEVICE,
         calibration_size: int = CALIBRATION_SIZE, seed: int = SEED, calculator=None) -> dict[str, float]:
    """``calculator`` replaces the MACE model (e.g. for tests)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    extxyz = METHANE_DIR / ("dummy_methane.extxyz" if dummy else "methane.extxyz")
    frames = scan_frames(extxyz, output_dir / f"{extxyz.stem}_frames.npz")
    calculator = calculator or mace_calculator(model, device)
    summary, sample = pure_methane_estimates(calculator, extxyz, frames, calibration_size, seed)
    name = Path(str(model)).stem
    pd.DataFrame([summary]).to_csv(output_dir / f"mace_pure_ch4_energy_{name}.csv", index=False)
    sample.to_csv(output_dir / f"mace_calibration_{name}.csv", index=False)

    print(f"Model {model}: pure CH4 (C-H 1.09 Å) {summary['model_pure']:.4f} eV; relaxed "
          f"{summary['model_relaxed']:.4f} eV at C-H {summary['relaxed_ch_distance']:.4f} Å")
    print(f"Lowest dataset frame {summary['lowest_frame']}: DFT {summary['dft_lowest']:.4f} eV, model "
          f"{summary['model_lowest']:.4f} eV; model E(pure) - E(lowest) = {summary['model_pure_minus_lowest']:+.4f} eV")
    print(f"Calibration on {summary['calibration_frames']} frames: offset {summary['calibration_offset']:+.4f} eV, "
          f"MAE {summary['calibration_mae']:.4f} eV, RMSE {summary['calibration_rmse']:.4f} eV after the offset")
    print(f"Pure CH4 on the dataset scale: {summary['estimate_offset']:.4f} eV (offset), "
          f"{summary['estimate_difference']:.4f} eV (difference to the lowest frame)")
    print(f"-> PURE_CH4_ENERGY = {summary['estimate_offset']:.4f}  "
          f"({summary['estimate_offset'] - summary['dft_lowest']:+.4f} eV vs the dataset's lowest structure)")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dummy", action="store_true", help="use data/methane/dummy_methane.extxyz")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument("--calibration-size", type=int, default=CALIBRATION_SIZE)
    args = parser.parse_args()
    main(dummy=args.dummy, model=args.model, device=args.device, calibration_size=args.calibration_size)
