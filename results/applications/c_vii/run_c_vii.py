"""C-VII application: find duplicates in a real dataset (C24 structures at 10 GPa).

1. tune the tolerance on a 100-structure subset (rattled copies must collapse back to 100);
2. sweep the tolerance over the full dataset (plus one deliberate duplicate) and record how many
   structures are unique / eliminated at each tolerance -> output/unique_structures_per_tol.csv.
"""

import argparse
from pathlib import Path

from readysetgo.structure_clustering.global_descriptors.utils.format_atoms_list import (
    assign_id_and_global_descriptor_to_atoms_list,
)

from soft_hashing_benchmarking.applications.c_vii import load_c24_structures, make_default_dda
from soft_hashing_benchmarking.common.tuning import quick_tune, tolerance_sweep

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
SWEEP_CSV_NAME = "unique_structures_per_tol.csv"


def main(
    tuning_structures: int = 100,
    sweep_structures: int = -1,
    sweep_steps: int = 30,
    output_dir: Path = OUTPUT_DIR,
    bin_search_steps: int = 20,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dda = make_default_dda()

    tuning_atoms = load_c24_structures(seed=803, number_of_structures=tuning_structures)
    tuning_atoms = assign_id_and_global_descriptor_to_atoms_list(dda.global_descriptor_object, tuning_atoms)
    dda.set_attribute("atoms_list", tuning_atoms)
    tol = quick_tune(
        dda, tuning_atoms, rattled_output_path=output_dir / "c24_rattled_structures.xyz",
        rattle_std=0.001, number_of_rattled_strucs=5, tune_type="average", bin_search_steps=bin_search_steps,
    )
    print(f"Tuned tolerance: {tol:.6f}")
    dda.set_attribute("tolerance", tol)
    print(f"Unique in tuning subset: {dda.detect_duplicates_in_atoms_list(reset_indexing=True)}")

    sweep_atoms = load_c24_structures(seed=803, number_of_structures=sweep_structures)
    sweep_atoms = sweep_atoms + [sweep_atoms[0].copy()]  # one known duplicate as a sanity check
    dda.set_attribute("atoms_list", sweep_atoms)
    df = tolerance_sweep(dda, min_tol=1e-8, max_tol=0.2, steps=sweep_steps)
    df.to_csv(output_dir / SWEEP_CSV_NAME, index=False)
    print(f"Wrote {output_dir / SWEEP_CSV_NAME}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tuning-structures", type=int, default=100)
    parser.add_argument("--sweep-structures", type=int, default=-1, help="-1 = whole dataset")
    parser.add_argument("--sweep-steps", type=int, default=30)
    args = parser.parse_args()
    main(args.tuning_structures, args.sweep_structures, args.sweep_steps)
