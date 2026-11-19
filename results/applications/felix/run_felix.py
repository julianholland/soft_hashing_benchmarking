"""Felix application (PROTOTYPE): demonstrate handling a high volume of structures.

Ported from the old process_database.py. Not a finished study yet - see ROADMAP.md.
Reads data/Felix_repo/subset.h5, tunes on a random subset, then sweeps the tolerance over
the first SWEEP_STRUCTURES structures -> output/tolerance_probe_results_MultiHashing_perturbations_200.csv.
"""

from pathlib import Path
from time import time


from soft_hashing_benchmarking.applications.felix import (
    FELIX_DIR,
    create_dda,
    fast_read_atoms_list_from_hdf5,
    random_select_structures,
    save_atoms_list_as_hdf5,
)
from soft_hashing_benchmarking.common.adv_descriptor import ADVDescriptor
from soft_hashing_benchmarking.common.descriptors import assign_descriptors, descriptor_matrix
from soft_hashing_benchmarking.common.tuning import quick_tune, tolerance_sweep

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
SWEEP_CSV_NAME = "tolerance_probe_results_MultiHashing_perturbations_200.csv"  # paper tolerance-probe naming
INPUT_H5 = FELIX_DIR / "subset.h5"
TUNING_STRUCTURES = 500
SWEEP_STRUCTURES = 10000
SWEEP_STEPS = 50
BIN_SEARCH_STEPS = 20


def main(
    input_h5: Path = INPUT_H5,
    output_dir: Path = OUTPUT_DIR,
    tuning_structures: int = TUNING_STRUCTURES,
    sweep_structures: int = SWEEP_STRUCTURES,
    sweep_steps: int = SWEEP_STEPS,
    bin_search_steps: int = BIN_SEARCH_STEPS,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    gd_object = ADVDescriptor(structure=None, max_distance=10.0, gd_dimensions=128)
    dda = create_dda(dda_type="hashing")

    t0 = time()
    all_atoms = fast_read_atoms_list_from_hdf5(Path(input_h5))
    t1 = time()
    print(f"Loaded {len(all_atoms)} structures in {t1 - t0:.2f} s")
    all_atoms = assign_descriptors(gd_object, all_atoms)
    t2 = time()
    print(f"Assigned global descriptors in {t2 - t1:.2f} s")
    save_atoms_list_as_hdf5(all_atoms, output_dir / f"{gd_object}_subset.h5")
    print(f"Saved descriptor-tagged dataset in {time() - t2:.2f} s")

    tuning_atoms = random_select_structures(all_atoms, seed=803, number_of_structures=tuning_structures)
    tol = quick_tune(
        dda, gd_object, tuning_atoms, rattled_output_path=output_dir / "subset_rattled.xyz",
        rattle_std=0.001, number_of_rattled_strucs=5, threshold="average", binary_search_steps=bin_search_steps,
    )
    print(f"Tuned tolerance: {tol:.6f}")
    sweep_vectors = descriptor_matrix(all_atoms[:sweep_structures])
    df = tolerance_sweep(dda, sweep_vectors, min_tol=tol * 0.1, max_tol=tol * 10, steps=sweep_steps)
    df.to_csv(output_dir / SWEEP_CSV_NAME, index=False)
    print(f"Wrote {output_dir / SWEEP_CSV_NAME}")


if __name__ == "__main__":
    main()
