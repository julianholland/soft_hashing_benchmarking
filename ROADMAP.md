# Roadmap

## Goals

1. **Neater repository.** Package code in `src/soft_hashing_benchmarking/`, thin run/plot scripts in
   `results/`, raw inputs in `data/`, old material in `legacy/`. *(Restructure done 2026-11-16; keep it that way.)*
2. **Retire the odd class inheritance.** *(Done 2026-11-17: `benchmarks/_base.py` deleted;
   `SaddlePointBenchmark` is a standalone class.)*
3. **Port to the new `deduplicate_lib`** (`>=1.0.0`). *(Done 2026-11-17: all DDAs and tolerance searches come
   from deduplicate_lib; readysetgo is used only for descriptors.)* Follow-ups:
   - MultiHashing's acceptance is now a sigma band (68.3% by default) instead of readysetgo's 0.5, so
     results are not directly comparable with the legacy ones.
   - Felix could use deduplicate_lib's out-of-core datasets (`dataset=` .npy/HDF5, `index_dir`) instead of
     loading all descriptors in memory.
4. **Move global descriptors to their own repo.** AtomicDistances / GlobalSOAP / MBTR currently live in
   `readysetgo.structure_clustering.global_descriptors`. Create a standalone descriptor package, depend on it
   here, and drop the `readysetgo` dependency once goals 3 and 4 are done.

## TODO

### Benchmarks
- [x] Saddlepoint methodology: adopted multi_hash_paper_data's two-group interpolation on deduplicate_lib 1.0
      (2026-11-17). Old-method outputs are in `legacy/results/saddlepoint_old_method/`.
- [ ] Saddlepoint: full run (`run_saddlepoint.py`: sizes 2-10, 6 rattle magnitudes, 250-2250 perturbed structures,
      5 seeds, ADV/MBTR/GlobalSOAP). This is large: each row is 11 benchmark runs of 10000 interpolated structures.
- [ ] `common/tuning_data.py`: `generate_tuning_data` / `optimize_structure` / `run_md` were only used by the old
      saddlepoint benchmark. Delete them, or reuse them for structure reclustering.
- [x] Structure reclustering: LJ38 benchmark and plots written (2026-11-18).
- [ ] deduplicate_lib: MultiHashing's `duplicate_check` (duplicate if >= acceptance of hashes clash) and
      `get_dataset_unique_structures` (duplicate if > 1 - acceptance clash) disagree. Structure reclustering works
      around it (`benchmarks.structure_reclustering.is_duplicate` applies the dataset rule to queries); decide in
      deduplicate_lib which rule is intended.
- [ ] Timings: rerun with the rewritten timings code (results not comparable with the old CSVs in `legacy/results/timings/`).

### Applications
- [ ] C-VII: full rerun (`run_c_vii.py` with defaults).
- [ ] Felix (high volume): turn the prototype (`applications/felix.py`, `run_felix.py`) into a proper study.
      The old per-structure timing plots were dropped because `detect_duplicates_in_atoms_list` no longer
      returns timings, so add timing back. Raw inputs in `data/Felix_repo/` are mixed with old outputs;
      separate them.
- [x] Methane (finding holes in datasets): ported from multi_hash_paper_data's `methane_probe.py` (2026-11-17).
- [ ] Methane: full run on `data/methane/methane.extxyz` (7.7M structures, 4.7 GB).
- [ ] Consolidate the two tolerance probes: `common.tuning.tolerance_sweep` (C-VII, Felix) and the paper's
      `DatabaseAnalyser.tolerance_probe` (methane) do the same sweep.

### Plotting
- [ ] Every benchmark and application has a `plot_*.py` producing figures into its `output/`.
      Plotting is multi_hash_paper_data's `plot_benchmark_results.py`. Missing: structure reclustering and
      Felix-specific high-volume plots.

### Housekeeping
- [x] Remove `_base.py` (goal 2).
- [x] Replace `readysetgo` DDA imports with `deduplicate_lib` (goal 3).
- [ ] Replace `readysetgo` descriptor imports with the new descriptor repo (goal 4).
- [ ] Decide which `legacy/` material can be deleted outright (`legacy/archive/` alone is ~114 GB).
