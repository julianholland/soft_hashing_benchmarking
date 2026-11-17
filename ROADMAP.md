# Roadmap

## Goals

1. **Neater repository.** Package code in `src/soft_hashing_benchmarking/`, thin run/plot scripts in
   `results/`, raw inputs in `data/`, old material in `legacy/`. *(Restructure done 2026-11-16; keep it that way.)*
2. **Retire the odd class inheritance.** `benchmarks/_base.py` (the old `Benchmark` ABC) is private and only
   `SaddlePointBenchmark` still inherits from it. Replace it with plain functions/small dataclasses and delete it.
   `benchmarks/timings.py` already shows the target style.
3. **Port to the new `deduplicate_lib`** (`../deduplicate`, v0.1.3+). Every DDA currently comes from
   `readysetgo.structure_clustering.duplicate_detection_algorithms`. `deduplicate_lib` works on plain numpy
   vectors, so descriptor computation must happen before the DDA call. Do goal 2 at the same time, since
   both rewrite the same code.
4. **Move global descriptors to their own repo.** AtomicDistances / GlobalSOAP / MBTR currently live in
   `readysetgo.structure_clustering.global_descriptors`. Create a standalone descriptor package, depend on it
   here, and drop the `readysetgo` dependency once goals 3 and 4 are done.

## TODO

### Benchmarks
- [ ] Saddlepoint: rerun all descriptor/DDA combinations from scratch into `results/benchmarks/saddlepoint/output/`.
- [ ] Structure reclustering: write the benchmark (`benchmarks/structure_reclustering.py`, currently a stub)
      and its plots.
- [ ] Timings: rerun with the rewritten timings code (results not comparable with the old CSVs in `legacy/results/timings/`).

### Applications
- [ ] C-VII: full rerun (`run_c_vii.py` with defaults).
- [ ] Felix (high volume): turn the prototype (`applications/felix.py`, `run_felix.py`) into a proper study.
      The old per-structure timing plots were dropped because `detect_duplicates_in_atoms_list` no longer
      returns timings, so add timing back. Raw inputs in `data/Felix_repo/` are mixed with old outputs;
      separate them.
- [ ] Methane (finding holes in datasets): write the application (`applications/methane.py`, stub) and its plots.

### Plotting
- [ ] Every benchmark and application has a `plot_*.py` producing figures into its `output/`.
      Missing: structure reclustering, methane, and Felix-specific high-volume plots.

### Housekeeping
- [ ] Remove `_base.py` (goal 2).
- [ ] Replace `readysetgo` imports with `deduplicate_lib` + the descriptor repo (goals 3 and 4).
- [ ] Decide which `legacy/` material can be deleted outright (`legacy/archive/` alone is ~114 GB).
