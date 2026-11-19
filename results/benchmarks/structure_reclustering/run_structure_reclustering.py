"""Structure reclustering (LJ38) benchmark: rattled copies of the 100 LJ38 minima are queried against the minima
with ``N_REMOVED`` of them dropped. Each DDA works at fractions (``TOLERANCE_FRACTIONS``) of its own ceiling (the
largest tolerance keeping all minima unique), and each query is counted as TP/FN/FP/TN for every rattle std in
``RATTLE_STDS``. The method is in
``soft_hashing_benchmarking.benchmarks.structure_reclustering``.

Outputs per descriptor in ``output/<descriptor>/``: ``tolerances.csv`` (DDA, Ceiling), ``confusion.csv`` (DDA,
Tolerance Fraction, Tolerance, Rattle Std, Temperature, TP, FN, FP, TN; read by plot_structure_reclustering.py) and
``lj38_rattled_std_<std>.xyz``. All messages go to ``output/run.log``.
"""

import logging
from pathlib import Path

from ase.io import read
from readysetgo.structure_clustering.global_descriptors.global_soap_descriptor import GlobalSOAPDescriptor
from readysetgo.structure_clustering.global_descriptors.mbtr_descriptor import MBTRDescriptor
from tqdm import tqdm

from soft_hashing_benchmarking.benchmarks.structure_reclustering import (
    LOGGER_NAME,
    run_structure_reclustering_benchmark,
)
from soft_hashing_benchmarking.common.adv_descriptor import ADVDescriptor
from soft_hashing_benchmarking.common.dda_setup import set_up_duplicate_detection_algorithms
from soft_hashing_benchmarking.common.descriptors import set_descriptor_dimensions
from soft_hashing_benchmarking.common.logging_utils import TqdmLogTail, setup_logger
from soft_hashing_benchmarking.common.paths import DATA_DIR

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
LJ38_FILE = DATA_DIR / "lj38_data" / "all_lj38.xyz"

ALGORITHMS = ["hash_1", "hash_200", "distance_matrix"]  # SH, MH, DM
SIGMA_ACCEPTANCE_THRESHOLD = 1
N_STRUCTURES = None  # None = all 100
N_REMOVED = 10
N_RATTLED = 20
RATTLE_STDS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05]  # ASE rattle std of the atom positions (LJ reduced units)
TOLERANCE_FRACTIONS = [1.0]  # each DDA at its ceiling and at half of it
REMOVAL_SEED = 803
BINARY_SEARCH_STEPS = 30
MBTR_SOAP_DIMENSIONS = 256
LOG_TAIL_LINES = 3


def default_global_descriptors() -> list:
    """ADV only (natural size: 703 for LJ38). Pass ``all_global_descriptors()`` for MBTR and GlobalSOAP too."""
    return [ADVDescriptor(structure=None)]


def all_global_descriptors() -> list:
    mbtr, soap = MBTRDescriptor(), GlobalSOAPDescriptor()
    for gd in (mbtr, soap):
        set_descriptor_dimensions(gd, MBTR_SOAP_DIMENSIONS)
    return [ADVDescriptor(structure=None), mbtr, soap]


def main(
    output_dir: Path = OUTPUT_DIR,
    global_descriptors: list | None = None,
    algorithms: list[str] = ALGORITHMS,
    n_structures: int | None = N_STRUCTURES,
    n_removed: int = N_REMOVED,
    n_rattled: int = N_RATTLED,
    rattle_stds: list[float] = RATTLE_STDS,
    tolerance_fractions: tuple[float, ...] = TOLERANCE_FRACTIONS,
    removal_seed: int = REMOVAL_SEED,
    binary_search_steps: int = BINARY_SEARCH_STEPS,
    show_progress: bool = True,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if global_descriptors is None:
        global_descriptors = default_global_descriptors()
    atoms_list = read(LJ38_FILE, ":")[:n_structures]
    dda_dict = set_up_duplicate_detection_algorithms(algorithms, SIGMA_ACCEPTANCE_THRESHOLD)
    logger = setup_logger(output_dir / "run.log", LOGGER_NAME, stream=not show_progress)

    options = dict(leave=True, dynamic_ncols=True, disable=not show_progress)
    gd_bar = tqdm(total=len(global_descriptors), desc="descriptors", position=0, **options)
    dda_bar = tqdm(total=0, desc="DDAs", position=1, **options)
    rattle_bar = tqdm(total=0, desc="rattle stds", position=2, **options)
    tail = TqdmLogTail(n_lines=LOG_TAIL_LINES, position=3) if show_progress else None
    try:
        if tail is not None:
            tail.__enter__()
            tail.attach(logger, logging.getLogger("deduplicate_lib"))
        for gd in global_descriptors:
            gd_bar.set_description_str(f"descriptors ({gd})")
            descriptor_dir = output_dir / str(gd)
            logger.info("Descriptor %s: %d structures, %d removed, %d rattles each at stds %s",
                        gd, len(atoms_list), n_removed, n_rattled, rattle_stds)
            tolerances, confusion = run_structure_reclustering_benchmark(
                dda_dict, gd, atoms_list, descriptor_dir, rattle_stds, tolerance_fractions=tolerance_fractions,
                n_removed=n_removed, n_rattled=n_rattled, removal_seed=removal_seed,
                binary_search_steps=binary_search_steps, dda_bar=dda_bar, rattle_bar=rattle_bar,
            )
            tolerances.to_csv(descriptor_dir / "tolerances.csv", index=False)
            confusion.to_csv(descriptor_dir / "confusion.csv", index=False)
            gd_bar.update(1)
    finally:
        if tail is not None:
            tail.__exit__(None, None, None)
        for bar in (gd_bar, dda_bar, rattle_bar):
            bar.close()
    print(f"Wrote results to {output_dir}")


if __name__ == "__main__":
    main(global_descriptors=all_global_descriptors())
