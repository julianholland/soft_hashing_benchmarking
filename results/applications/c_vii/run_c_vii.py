"""C-VII application: find duplicates in a real dataset (C24 structures at 10 GPa), for a choice of global
descriptors (``GLOBAL_DESCRIPTORS``: ADV, MBTR, GlobalSOAP) and DDAs (``ALGORITHMS``: hash_1 = SH, hash_200 = MH,
distance_matrix = DM). For every pair:

1. tune the tolerance on a ``TUNING_STRUCTURES`` subset (its rattled copies must collapse back to the subset);
2. find the pair's sweep maximum, the tolerance at which fewer than ``UNIQUE_FRACTION`` (5%) of the full dataset
   (plus one deliberate duplicate) is left unique, then sweep from ``MIN_RELATIVE`` to 1 times it and record how many
   structures are unique / eliminated at each step.

Outputs in ``output/``: ``tolerances.csv`` (Descriptor, DDA, Tuned Tolerance, Unique In Tuning Set, Sweep Max
Tolerance; rows of earlier runs with other pairs are kept), and per descriptor ``<descriptor>/tolerance_probe_results_
<MultiHashing_N|DistanceMatrix>.csv`` (Tolerance, Unique Structures, New Eliminations, Relative Tolerance) and
``c24_rattled_structures.xyz``.
Each descriptor's matrices are cached there too (``tuning_vectors_*.npy``, ``sweep_vectors_*.npy``; the name
encodes the settings) and reused by later runs: MBTR takes ~3 s per periodic C24 structure, ~9 h for the dataset.
The method is in ``soft_hashing_benchmarking.applications.c_vii``.

Example: ``python run_c_vii.py --descriptors ADV MBTR --algorithms hash_200 distance_matrix``
"""

import argparse
from pathlib import Path

from soft_hashing_benchmarking.applications.c_vii import ALGORITHMS, GLOBAL_DESCRIPTORS, LOGGER_NAME, run_c_vii
from soft_hashing_benchmarking.common.logging_utils import setup_logger

OUTPUT_DIR = Path(__file__).resolve().parent / "output"

TUNING_STRUCTURES = 100
SWEEP_STRUCTURES = -1  # -1 = whole dataset (11375 structures)
SWEEP_STEPS = 30
UNIQUE_FRACTION = 0.05  # each pair's sweep ends where fewer than this fraction of structures is unique
MIN_RELATIVE = 0.01  # and starts at this fraction of that tolerance
BINARY_SEARCH_STEPS = 20
DIMENSIONS = 128  # length of every descriptor


def main(
    global_descriptors: tuple[str, ...] = GLOBAL_DESCRIPTORS,
    algorithms: tuple[str, ...] = ALGORITHMS,
    tuning_structures: int = TUNING_STRUCTURES,
    sweep_structures: int = SWEEP_STRUCTURES,
    sweep_steps: int = SWEEP_STEPS,
    unique_fraction: float = UNIQUE_FRACTION,
    min_relative: float = MIN_RELATIVE,
    output_dir: Path = OUTPUT_DIR,
    bin_search_steps: int = BINARY_SEARCH_STEPS,
    dimensions: int = DIMENSIONS,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_logger(output_dir / "run.log", LOGGER_NAME)
    tolerances = run_c_vii(
        output_dir, global_descriptors=tuple(global_descriptors), algorithms=tuple(algorithms),
        tuning_structures=tuning_structures, sweep_structures=sweep_structures, sweep_steps=sweep_steps,
        unique_fraction=unique_fraction, min_relative=min_relative, binary_search_steps=bin_search_steps, dimensions=dimensions,
    )
    print(tolerances.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--descriptors", nargs="+", default=list(GLOBAL_DESCRIPTORS), choices=GLOBAL_DESCRIPTORS)
    parser.add_argument("--algorithms", nargs="+", default=list(ALGORITHMS),
                        help="DDA names for dda_setup.make_dda, e.g. hash_1 hash_200 distance_matrix")
    parser.add_argument("--tuning-structures", type=int, default=TUNING_STRUCTURES)
    parser.add_argument("--sweep-structures", type=int, default=SWEEP_STRUCTURES, help="-1 = whole dataset")
    parser.add_argument("--sweep-steps", type=int, default=SWEEP_STEPS)
    parser.add_argument("--unique-fraction", type=float, default=UNIQUE_FRACTION)
    parser.add_argument("--min-relative", type=float, default=MIN_RELATIVE)
    args = parser.parse_args()
    main(args.descriptors, args.algorithms, args.tuning_structures, args.sweep_structures, args.sweep_steps,
         args.unique_fraction, args.min_relative)
