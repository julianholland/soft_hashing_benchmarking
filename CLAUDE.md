# CLAUDE.md

Benchmarks and application studies for global descriptor + duplicate detection algorithm (DDA)
combinations (multi-hash vs distance matrix). See `README.md`, `results/README.md` and `ROADMAP.md`.

## Environment (important)

- Use **only the project-local `.venv`**, managed by uv. Run everything as
  `env -u VIRTUAL_ENV uv run <cmd>`.
- **Never** pass `--active` to uv and never touch `~/.venvs/*` or the global pip environment. The user's
  shell may have an unrelated venv active; `uv run --active` once deleted and recreated one.
- Add dependencies with `uv add <pkg>` (dev-only: `uv add --dev`). `deduplicate_lib>=1.1.0`
  (`../deduplicate`) is an editable path source in `pyproject.toml`. After the
  deduplicate checkout changes version, run `env -u VIRTUAL_ENV uv sync --reinstall-package deduplicate-lib`
  (hatch-vcs records the version only at install time).
- **deduplicate_lib** provides all DDAs and tolerance search. **ADV** comes from `common/adv_descriptor.py` (copied
  from `../multi_hash_paper_data`); **MBTR / GlobalSOAP** come from `common/dscribe_descriptors.py`
  (moved out of ReadySetGO, numerically identical). Don't depend on or mention ReadySetGO: it is not public.
- Plotting is `plotting/plot_benchmark_results.py`, a **verbatim copy** of multi_hash_paper_data's plotting module
  (polars, SH/MH/DM palette `#004C97/#E87722/#009B77`). Don't edit it to fit our data. Instead, make the
  run/plot scripts write the CSV layouts it reads (see "Paper CSV layouts" below), and record any change in its
  module docstring.
- **`ase` is pinned `<3.27`.** ASE 3.27 made `Atoms(calculator=...)` keyword-only. dscribe 2.1.2 (the latest)
  still builds `System(...)` positionally, so with newer ASE every MBTR/GlobalSOAP descriptor fails with
  `TypeError: Use only one of "momenta" and "velocities"`. Only lift the pin once dscribe is fixed;
  `tests/test_descriptors.py` guards this.

## Layout and rules

- `src/soft_hashing_benchmarking/`: all logic.
  - `common/`: `paths.py` (`REPO_ROOT`, `DATA_DIR`), `descriptors.py` (structures -> descriptor arrays; handles both
    the paper-style ADV interface and the dscribe one), `adv_descriptor.py`, `dscribe_descriptors.py` (MBTR, GlobalSOAP), `dataset_duplicate_analysis.py`
    (the paper's `DatabaseAnalyser` tolerance probe, no longer used by any study), `logging_utils.py` (both copied from the paper repo),
    `dda_setup.py` (deduplicate_lib DDAs from names like `hash_gauss_200` / `distance_matrix`; stable labels via
    `dda_name()`), `tuning.py` (`PrecomputedTuningSet`, `tune_tolerance`, `quick_tune`, `count_unique`,
    `tolerance_sweep`, `collapse_tolerance` / `relative_tolerance_sweep`: sweep up to where <5% is unique), `tuning_data.py` (rattle/MD tuning structures).
  - `benchmarks/`: `two_group_interpolation.py` (the saddlepoint benchmark: multi_hash_paper_data's
    `TwoGroupInterpolation`, methodology unchanged, adapted to deduplicate_lib 1.0; its docstring lists every change),
    `timings.py`, `hash_convergence.py` (how many hashes N before the shared-hash fraction x reads off the
    Euclidean distance: x is a Monte Carlo estimate of a kernel K = P(s < s_0) + E_s[prod_c (1 - s|Δ_c|/t)_+; s >= s_0],
    computed parameter-free by quadrature (`model_shared_fraction`; s_0 = the origin-cell floor), and
    mu_N = 1 + ln(x + 1/N)/ln N is ~linear in ln D; random-walk chains of small N(0, scale^2) nudges, per scale, L, N;
    Hamming was dropped: MH does not approximate it), `structure_reclustering.py` (LJ38: each DDA at fractions of its own ceiling, TP/FN/FP/TN per rattle std),
    `large_scale_hashing.py` (MH vs MH-hybrid under the same hard memory budget: each variant in its own
    `systemd-run --user --scope -p MemoryMax=...` process, OOM kills recorded from a progress file; synthetic
    never-stored vectors; needs deduplicate_lib's incremental index saves; patches two deduplicate_lib `resources`
    functions, see its docstring).
  - `applications/`: `c_vii.py` (any of ADV/MBTR/GlobalSOAP x any DDAs: tune each pair on rattled copies, sweep the
    full dataset up to that pair's own tolerance where fewer than 5% of structures are unique; descriptor matrices cached as `.npy`, MBTR took ~6.5 h for the 11,371 sweep structures (23 Nov 2026 run; ADV ~10 s, GlobalSOAP ~2 min)),
    `methane_walk.py` (Boltzmann exploration of a finished methane graph: its k-core (`k_core`, `MIN_DEGREE`), the
    part holding the end point; moves P(i->j) ∝ exp(-[max(0, dE) + alpha (1 - shared/N)] / kT); from the end point to
    the core's lowest-energy structure: exact expected visits (absorbing chain, iterated distribution) and edge flux,
    the most probable path (Dijkstra on -log P), a few sampled loop-erased walkers for the spread, and the Dijkstra
    lowest-barrier path. Sampled walkers rarely hit one exact structure among millions, hence the exact
    calculation), `methane_mace.py` (no longer used by the graph study, which now starts at the dataset's lowest-energy structure:
    pure CH4's energy on the dataset's scale from an ML potential, MACE-MP medium by
    default: the potential calibrated on random dataset frames, two estimates; `mace-torch` is not a dependency, run
    `run_mace_energy.py` with `uv run --with mace-torch`), `felix.py` (prototype), `methane.py` (ADV + MultiHashing N=200 only: streamed descriptor `.npy` of all 7.7M
    structures, tolerance sweep on a 100K subset, random trial CH4 structures scored against the full set with an
    on-disk hash index, sorted by uniqueness; the sweep runs only when no scoring tolerance is given, and the run script then prompts for one after the sweep plot).
    Trials are generated, described and scored in chunks (`run_trials`) on forked worker processes that inherit the
    opened index, each chunk saved as an `.npz` as it finishes (rerunning resumes); trials stay as arrays, never as
    millions of `Atoms` (~1.4 KB each), so 14M trials fit in RAM.
    `methane_graph.py` (hash graph over all 7.7M structures: a `(N, n)` uint64 hash file, written from the methane
    descriptor `.npy` if missing; edges = pairs sharing at least `MIN_SHARED` hashes, weighted by the count, found by
    blocked counting on disk (sort each perturbation's hashes, write every in-bucket pair key `i n + j` to the shard of
    `i`'s block, then `np.unique` per shard; resumable); buckets larger than `MAX_BUCKET` are split: their members are re-hashed at
    half the tolerance, repeatedly (`split_labels`), so dense regions get finer cells; settings in `<hash stem>.json`. `SUBSET_SIZE` runs a random subset as its own
    extxyz + descriptor files (a trial run). Paths start at the lowest-energy structure connected to the end point
    (`lowest_energy_start`; the dataset's own minimum unless it is not connected) and go to a fixed end point (`END_DATASET_FRAME`, a dataset frame; mapped to subset rows in trial runs) or a
    random node beyond a hop-distance quantile: most connected (Dijkstra, cost log((N+1)/shared)),
    smoothest (cost the squared ADV distance of each hop, so many short hops) and lowest barrier (numba minimax
    energy, then most connected below it); frames aligned by Kabsch over the 24 H
    relabellings. No graph layout: paths are drawn in a 3D (PC1, PC2, energy) landscape).
  - `plotting/`: `plot_benchmark_results.py` (paper plotting, verbatim) + `saddlepoint.py` (`saddlepoint_mean_q2gi.png` in the study's `output/`: Q2GI averaged over LJ sizes vs rattle std, a panel per descriptor, a line per DDA, styled like the Q_LJ38 plot; y-axis "Average Transition Point Accuracy for LJ Clusters 2-10"; `paper_saddlepoint_mean_q2gi.png` the same with large text; `saddlepoint_isomers.png`: table of the unrattled LxI / ExI per LJ size from `TwoGroupInterpolation.base_isomers`, moving atom in orange, large text; `saddlepoint_cartoon_isomers.png`: `latex_files/images/2gi_cartoon.png` left, the isomer table right) + `structure_reclustering.py` (LJ38 hatched stacked bars, confusion matrices with $Q_{LJ38}$ = (TP+TN)/total, $Q_{LJ38}$ vs rattle std, y-axis "Fraction of correct assignments", plus a `paper_` copy with large text (`PAPER_STYLE`, shared with the saddlepoint paper line graph)). + `timings.py` (`timings_and_memory_addition.png` without MH-hybrid, `timings_and_memory_addition_hybrid.png` with it: paper timing curve, an "average time to create dataset" bar panel, paper memory curve; the curves redrawn on axes; `paper_timings_and_memory_addition.png`: the SH/MH/DM figure, all panels, large text). + `hash_convergence.py` (log-log x vs distance with the kernel model; mu_N vs ln D grids per scale with the model and the log fit; Spearman / log-fit R^2 / x and mu RMSE vs the model against N, a row per scale; paper figures `paper_mh_distance_vs_euclidean.png` (MH distance 1 - mu_N vs Euclidean, all L, N=200, scale 0.01, model lines) and `paper_rank_rmse_vs_hashes.png` (normalised-rank RMSE vs N per L, N=5000 per L as dashed floors), paper style: 6x4 in, 300 dpi, mean + std band, linear axes; one hue of orange per L (`PAPER_ORANGES`); the distance figure has one panel per L with the model in black). + `large_scale_hashing.py` (single-addition time vs number of vectors with a line where MH runs out of RAM; bars of mean bulk time per vector within / beyond MH's RAM limit; RAM per variant with the hybrid's storage stacked on top and the RAM budget; `paper_large_scale_hashing.png`: the time and memory panels only, large text). + `c_vii.py` (C-VII tolerance probes: a panel per DDA (black titles Single Hashing / Multi Hashing / Distance Matrix), lines in the DDA colour, a line style per descriptor with one shared key on the right, x = relative tolerance, benchmark paper text size). + `methane.py` (methane sweep vs relative tolerance, absolute tolerance on the top axis; trial overview (titles "Uniqueness distribution" / "Most unique structure found" (C-H distances, score and trial ID underneath) / "PCA of most unique structures", benchmark paper text size, PCA key right of the panel): uniqueness-score histogram, most unique trial drawn with ASE, 2D PCA of the dataset with the 100 most unique trials and pure methane (ideal tetrahedral CH4); trial regions (no figure title, benchmark paper text size): three panels of PCA hexagons (same grid as the overview) visited by both the dataset and the trials / only the trials / only the dataset, sharing one PCA via `dataset_pca`). + `methane_graph.py` (3D energy landscape drawn with GLPlot (`glplot`; headless `savefig` uses its matplotlib-based renderer, `--interactive` opens a GL window): x = PC1, y = PC2, z = energy relative to the start; the dataset binned on a fine 3D grid, drawn as a see-through density fog (`density_fog`: a smoothed log-density grid, one jittered sample per cell, opacity rising with density, GLPlot `volume3d`) (cached as `landscape_*.npz`); the three paths shown from the view with the most path length, energy axis vertical, elevation 2-10° (the PCA plane stays the floor). The camera itself never turns (`CAMERA_AZIM`: energy axis on the left, "PCA" along the bottom, no grid); the data is turned about the energy axis instead (`turned_plane`, about the centre of mass, PCA units kept; `plane_box` sizes the square plane to the largest extent), including the GIFs' 360° turn. No graph connections are drawn (they hid the paths); the PCA plane has one "PCA" label and no ticks. GLPlot ignores dash styles and draws 3D points only as discs, so the start / the end point are screen-facing filled glyphs (white diamond / gold star, `glyph_segments`); its headless export has fixed large fonts and no label pad, so `_export_style` sets both while saving. GIF frames are quantised without dithering so gold and orange stay apart. Path energies + ADV hop length per step; one GIF per path: aligned molecule above the energy profile, and the landscape turning 360° over the path).
- `results/<benchmarks|applications>/<study>/`: thin `run_<study>.py` / `plot_<study>.py` scripts.
  Keep logic out of them. They write only to their own `output/` via
  `Path(__file__).resolve().parent / "output"`. Only the `.png` plots in `output*/` dirs (incl. dated copies
  like `output_2026_11_24/`) are tracked by git; data, caches and logs there stay ignored. Plot scripts import constants from the sibling run script.
- `data/`: raw inputs only (C-VII, Felix_repo, methane, lj_all, lj38_data, optimized_structures). `data/methane/` is
  hard-linked from `../multi_hash_paper_data/data/methane` (same filesystem, no extra space). Reference via
  `DATA_DIR`, never cwd-relative strings.
- `legacy/`: read-only reference (old scripts, notebooks, ~114 GB `archive/`). Don't import from it or edit it.
- Move tracked files with `git mv` to keep history. Don't commit unless asked.

## Conventions

- Plain functions / small classes; no base-class hierarchies (the old `Benchmark` ABC is gone).
- Pipeline: structures -> `compute_descriptor_matrix(gd, atoms)` -> `(n, dim)` array -> deduplicate_lib.
- DDAs from `dda_setup` are **templates**: never fill them. Work on `dda.tuning_copy(vectors)`
  (an independent copy sized to the data), or use `count_unique(dda, vectors)` / `tolerance_sweep`. Key
  results by `dda_name(dda)`, not `str(dda)` (which includes the tolerance).
- Streaming (timings): `dda.input_vector = v; dda.duplicate_check(); dda.add_input_vector_to_dda()`.
- Tolerance tuning: build the tuning set by perturbing *structures* (rattle/MD in `tuning_data.py`), then
  `tune_tolerance(dda, vectors, target)`, which uses deduplicate_lib's binary search. Thresholds are
  `"loose"` / `"tight"` / `"average"`. deduplicate_lib's `PerturbedDatasetReclustering` perturbs vectors
  instead, which is not what these studies measure.
- MultiHashing acceptance is `sigma_accepatnce_threshold` (sic) in {1..4} = 68.3/95.4/99.7/99.99% of hashes.
  There is no free acceptance rate any more (the legacy code used 0.5).
- `DistanceMatrix` preallocates `max_vector_array_size`² floats. Never rely on deduplicate_lib's default of 10000.
- Placeholders raise `NotImplementedError`; tests assert that.
- Long runs: show nested tqdm bars that persist (create once, `reset()` per loop; see `Progress` in
  `run_saddlepoint.py`) and route console logging through `common.logging_utils.TqdmLogTail` (last 3 messages
  under the bars). Full logs always go to the study's `run.log`. Give each benchmark its own logger name.

## Paper CSV layouts (what `plot_benchmark_results` reads)

- Saddlepoint (2GI): `run_saddlepoint.py` writes them directly, as the paper workflow did: per descriptor
  `output/<gd>/perturbation_magnitude_<m>_size_<n>.csv` (`COLUMNS`; one row per number of perturbed structures;
  `sh_*` = MultiHashing N=1, `mh_*` = MultiHashing N=200, both mean/std over seeds; `dm_*` = DistanceMatrix) and
  `size_data.csv` (last row per size and magnitude). Rows already present are skipped (resume).
- 2GI tolerance: the paper's pre-1.0 `PerturbedDatasetReclustering(tolerance_dataset_array=X)` with
  `perturbations_per_vector=1` was a plain binary search over X. On 1.0 that is `common.tuning.PrecomputedTuningSet`
  (target 2, `"tight"`, 30 steps). Don't swap in 1.0's PDR: it adds vector noise, which is a different method.
- Timings: `<MultiHashing_1|MultiHashing_200|DistanceMatrix>_timings_and_memory_addition_<seed>.csv` (labels via
  `dda_setup.paper_label`). The plots only pick up those three labels.
- Hash convergence: `output/pair_distances_s<scale>_L<L>.csv` (`Change Scale, Vector I, Vector J, Euclidean Distance,
  Seed, Hashes, Shared Fraction, Mu, Model Shared Fraction, Model Mu`; reference N included, Mu NaN at N=1) and
  `output/summary.csv` (`Change Scale, Length, Hashes, Seed, Spearman, Rank RMSE, Log Fit R2, Log Fit Slope, Log Fit Intercept,
  Model MAE, Model RMSE, Mu Model RMSE`).
- Structure reclustering (LJ38): our own layout, not a paper one. `output/<gd>/tolerances.csv` (`DDA, Ceiling`)
  and `output/<gd>/confusion.csv` (`DDA, Tolerance Fraction, Tolerance, Rattle Std, Temperature, TP, FN, FP, TN`).
  Each DDA runs at fractions (1 and 1/2) of its own ceiling (largest tolerance keeping all LJ38 minima unique);
  tolerances are never shared between DDAs. Temperature uses the 2GI definition, (2/3) std(E_LJ) / k_B.
- C-VII: `output/tolerances.csv` (Descriptor, DDA, Tuned Tolerance, Unique In Tuning Set, Sweep Max Tolerance; rows
  merged across runs) and `output/<descriptor>/tolerance_probe_results_<MultiHashing_<N>|DistanceMatrix>.csv` (columns
  below), plotted by `plotting/c_vii.py` (panel per DDA, line style per descriptor, x = relative tolerance).
- Relative sweeps (C-VII, methane): each GD/DDA pair is swept from 0.01 to 1 times its own "Sweep Max Tolerance", the
  tolerance at which fewer than 5% of the swept structures are unique; the CSV gets a 4th column `Relative Tolerance`
  (tolerance / that maximum), which is the plots' x-axis.
- Tolerance probes (C-VII, Felix, methane): `tolerance_probe_results_<DDA>[_perturbations_<N>].csv` with columns
  `Tolerance`, `Unique Structures`, `New Eliminations` (+ `Relative Tolerance` for C-VII and methane).
- Methane trials (`output/ADV/`, `<label>` = `N<N>_tol<tol>_r<radius>_n<trials>`): `trial_uniqueness_<label>.csv`
  (`Rank, Trial, Uniqueness Score, Clash Percentage`, every trial, most unique first), `trial_positions_<label>.npy`
  (n, 5, 3) and `trial_vectors_<label>.npy` (n, dims) in the same ranked order, `trial_structures_<label>.extxyz` (only
  the `TOP_N` most unique, most unique first, scores in `atoms.info`), and the resumable chunks in
  `trial_chunks_<label>_s<seed>_c<chunk size>/chunk_<i>.npz`. The hash index `hash_index_N<N>_tol<tol>/` is shared
  by every run at that tolerance. Pure methane is ideal tetrahedral CH4 (C-H 1.09 Å), kept in its own files
  `pure_methane.extxyz` and `pure_methane_ADV_<dims>.npy` (its ADV vector, projected onto the PCA plots). It is not
  the dataset's lowest-energy frame: the dataset is random H positions within 3 Å and has no near-tetrahedral
  structure (`lowest_energy_frame` finds that frame; it is no longer plotted). Runs from
  before the chunked layout have `trial_*_N<N>_tol<tol>.*` names and every trial in the extxyz; the plots still read
  them (trial descriptors are recomputed and saved once if missing).
- Methane graph (`results/applications/methane_graph/output/`, `<label>` = `N<N>_tol<tol>_min<min shared>_cap<max
  bucket>`): `hashes_N<N>_tol<tol>_s<seed>.npy` (`(N, n)` uint64, rows = descriptor / frame order, ~12 GB at 7.7M),
  `edges_<label>.npz` (scipy sparse uint8 shared counts between structures, node id = frame index), `paths_<label>.csv`
  (`Path, Step, Node, Frame Index, Energy, Shared With Previous, ADV Distance From Previous`; paths `most_connected` / `smoothest` / `lowest_barrier`), `path_<path>_<label>.extxyz` (aligned frames), `paths_3d_<label>.npy/.png` (path coordinates PC1, PC2,
  E - E(start) / the landscape plot), `path_energy_<label>.png`, `path_<path>_<label>.gif`, and the caches
  `<dataset>_frames.npz` (frame offsets and energies) and `landscape_<descriptor stem>_<bins>.npz`. `shards_<label>/` holds the counting's on-disk pair
  keys while it runs. Descriptors are read from the methane study's `output/ADV/` cache.
- Methane Boltzmann walk (same folder, `run_boltzmann_walk.py`, `<wlabel>` = `<graph label>_k<min degree>_kT<kT>_a<alpha>`):
  `walk_paths_<wlabel>.csv` (`Path, Step, Node, Frame Index, Energy, Shared With Previous, Move Probability`; Node =
  core row; paths `dijkstra_lowest_barrier` / `boltzmann_most_probable`), `walks_<wlabel>.csv` (`Walker, Arrived, Steps,
  Loop Erased Length, Barrier, Uphill Steps, Uphill Total`), `walk_visits_<wlabel>.npy` (expected visits per core row), `walk_core_<wlabel>.npy`
  (core rows -> frame indices), `walk_flux_<wlabel>.npz` (strongest edges' expected traffic), `walk_profiles_<wlabel>.npy`
  (arrived walks' energies on 101 path fractions), `path_<path>_<wlabel>.extxyz` and `boltzmann_walk_<wlabel>.png`
  (PCA hexes of the core + sampled walks + the most probable path; the Dijkstra path is saved but not drawn (`PLOTTED_PATHS`); text at the benchmark paper size, `WALK_STYLE`; energy profiles rescaled to the same length, legend: uphill steps and their summed rise); `boltzmann_path_structures_<wlabel>.png`: every structure on the most probable path in snaking rows of `STRIP_COLUMNS` (row ends turn down through the margin), arrows with ΔE (red uphill / blue downhill) and $\nu_{ij}$ = shared hashes, key values (`path_key_values`) underneath; drawn by `plot_boltzmann_walk.py` and on its own, in seconds, by `plot_path_structures.py`).

## Testing

`env -u VIRTUAL_ENV uv run pytest -q` runs everything (~20 s). Use `-m "not workflow"` for the unit tests only.

- `tests/`: unit tests for the package.
- `tests/workflows/`: one end-to-end test per results/ workflow (`@pytest.mark.workflow`). Each loads the
  `run_*.py` / `plot_*.py` scripts with `load_script()`, calls `main(output_dir=tmp_path, <tiny settings>)`, and
  checks the CSV/JSON/PNG outputs. A new workflow needs a test here.
- Every `run_*.py` / `plot_*.py` keeps full-scale settings as module constants and takes keyword overrides
  (including `output_dir`) in `main()`. Keep it that way so the tests can run them small.
- Tests needing large data use `tests.conftest.require_data(...)` and skip if it's missing. The Felix test builds a
  synthetic HDF5 instead of reading the 2.9 GB `data/Felix_repo/subset.h5`. Never run full-scale benchmarks as a test.
