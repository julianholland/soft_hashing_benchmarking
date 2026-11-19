"""Methane application: find holes in a dataset, via a tolerance probe over 7.7M methane structures.

Copied from multi_hash_paper_data (workflows/methane_probe.py). Same logic: compute the ADV descriptor array once
(cached as .npy), then run DatabaseAnalyser's tolerance probe (1e-8 .. MAX_TOLERANCE in PROBE_STEPS steps) for each
DDA and plot it with plot_tolerance_probe. Changes for this repo only: data/output paths, a main() with overrides
(so tests can run the small dummy set), and the logger is created inside main() instead of at import.

Inputs: data/methane/methane.extxyz (4.7 GB) or data/methane/dummy_methane.extxyz (``--dummy``).
Outputs: output/<descriptor>/methane_<descriptor>_<dims>_vector_array.npy,
         tolerance_probe_results_<DDA>[_perturbations_<N>].csv/.png, run.log
"""

import argparse
from pathlib import Path

import numpy as np
from ase.io import read
from deduplicate_lib.plugins.duplicate_detection_algorithms.multi_hashing import MultiHashing

from soft_hashing_benchmarking.common.adv_descriptor import ADVDescriptor, GlobalDescriptor
from soft_hashing_benchmarking.common.dataset_duplicate_analysis import DatabaseAnalyser
from soft_hashing_benchmarking.common.logging_utils import (
    setup_logger,
    time_logger,
    write_used_memory_of_object_to_logger,
)
from soft_hashing_benchmarking.common.paths import DATA_DIR
from soft_hashing_benchmarking.plotting.plot_benchmark_results import plot_tolerance_probe

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
METHANE_DIR = DATA_DIR / "methane"
MAX_TOLERANCE = 0.2
PROBE_STEPS = 30


def load_methane_structures(seed=803, number_of_structures=-1, dummy=False) -> list:
    if dummy:
        atoms_list = read(METHANE_DIR / "dummy_methane.extxyz", index=":")
    else:
        atoms_list = read(METHANE_DIR / "methane.extxyz", index=":")

    if number_of_structures < 0:
        number_of_structures = len(atoms_list)
    rng = np.random.default_rng(seed)
    subset_atoms = rng.choice(len(atoms_list), size=number_of_structures, replace=False)

    return [atoms_list[i] for i in subset_atoms]


def generate_vector_array_for_global_descriptor(global_descriptor: GlobalDescriptor, atoms_list: list) -> np.ndarray:
    vector_array = np.zeros((len(atoms_list), global_descriptor.gd_dimensions))
    for i, atoms in enumerate(atoms_list):
        global_descriptor.structure = atoms
        vector_array[i] = global_descriptor.compute_descriptor()
    return vector_array


def write_vector_array_to_csv(vector_array: np.ndarray, output_path: Path):
    np.save(output_path.with_suffix(".npy"), vector_array)


def run_tolerance_probe(dda, vector_array, output_dir, subset_size, logger, max_tolerance, steps):
    db_object = DatabaseAnalyser(
        vector_array=vector_array,
        dda_object=dda,
        output_dir=output_dir,
        subset_size=subset_size,
    )
    write_used_memory_of_object_to_logger(logger, dda)
    db_object.tolerance_probe(max_tolerance, steps)
    file_path = db_object.get_file_path()
    plot_tolerance_probe(file_path)
    return file_path


def main(
    output_dir: Path = OUTPUT_DIR,
    dummy: bool = False,
    dda_list: list | None = None,
    max_tolerance: float = MAX_TOLERANCE,
    steps: int = PROBE_STEPS,
) -> list[Path]:
    """Run the probe; returns the tolerance-probe CSVs written. ``dda_list=None`` = [MultiHashing(perturbations=1)]
    (the paper workflow's active setting; MultiHashing(perturbations=200) was commented out there)."""
    global_descriptor = ADVDescriptor(structure=None, max_distance=10.0, gd_dimensions=128)
    descriptor_dir = Path(output_dir, str(global_descriptor).split("(")[0])
    descriptor_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(descriptor_dir / "run.log", "methane_probe")
    logger.info("Starting methane probe workflow")
    timed = time_logger(logger=logger)

    npy_file_path = Path(
        descriptor_dir,
        f"methane_{str(global_descriptor).split('(')[0]}_{global_descriptor.gd_dimensions}_vector_array.npy",
    )
    if not npy_file_path.exists():
        vector_array = timed(generate_vector_array_for_global_descriptor)(
            global_descriptor, timed(load_methane_structures)(803, -1, dummy=dummy)
        )
        timed(write_vector_array_to_csv)(vector_array, npy_file_path)

    if dda_list is None:
        dda_list = [MultiHashing(perturbations=1)]  # , MultiHashing(perturbations=200)]
    written = []
    for dda in dda_list:
        logger.info("Running tolerance probe for %s", dda)
        written.append(
            timed(run_tolerance_probe)(
                dda, np.load(npy_file_path), descriptor_dir, subset_size=-1, logger=logger,
                max_tolerance=max_tolerance, steps=steps,
            )
        )
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dummy", action="store_true", help="use data/methane/dummy_methane.extxyz")
    args = parser.parse_args()
    main(dummy=args.dummy)
