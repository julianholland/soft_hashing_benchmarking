# CLAUDE.md

Benchmarks and application studies for global descriptor + duplicate detection algorithm (DDA)
combinations (multi-hash vs distance matrix). See `README.md`, `results/README.md` and `ROADMAP.md`.

## Environment (important)

- Use **only the project-local `.venv`**, managed by uv. Run everything as
  `env -u VIRTUAL_ENV uv run <cmd>`.
- **Never** pass `--active` to uv and never touch `~/.venvs/*` or the global pip environment. The user's
  shell may have an unrelated venv active; `uv run --active` once deleted and recreated one.
- Add dependencies with `uv add <pkg>` (dev-only: `uv add --dev`). `readysetgo` (`../ReadySetGO`) and
  `deduplicate_lib>=1.0.0` (`../deduplicate`) are editable path sources in `pyproject.toml`. After the
  deduplicate checkout changes version, run `env -u VIRTUAL_ENV uv sync --reinstall-package deduplicate-lib`
  (hatch-vcs records the version only at install time).
- **deduplicate_lib** provides all DDAs and tolerance search. **ADV** comes from `common/adv_descriptor.py` (copied
  from `../multi_hash_paper_data`); **readysetgo** provides only MBTR / GlobalSOAP (until descriptors move to their
  own repo). Never import `readysetgo...duplicate_detection_algorithms` or readysetgo's `AtomicDistancesDescriptor`.
- Plotting is `plotting/plot_benchmark_results.py`, a **verbatim copy** of multi_hash_paper_data's plotting module
  (polars, SH/MH/DM palette `#004C97/#E87722/#009B77`). Don't edit it to fit our data. Instead, make the
  run/plot scripts write the CSV layouts it reads (see "Paper CSV layouts" below), and record any change in its
  module docstring.
- ReadySetGO's own pyproject declares no dependencies, so its runtime deps (e.g. `dscribe`, `numba`)
  must be listed here.
- **`ase` is pinned `<3.27`.** ASE 3.27 made `Atoms(calculator=...)` keyword-only. dscribe 2.1.2 (the latest)
  still builds `System(...)` positionally, so with newer ASE every MBTR/GlobalSOAP descriptor fails with
  `TypeError: Use only one of "momenta" and "velocities"`. Only lift the pin once dscribe is fixed;
  `tests/test_descriptors.py` guards this.

## Layout and rules

- `src/soft_hashing_benchmarking/`: all logic.
  - `common/`: `paths.py` (`REPO_ROOT`, `DATA_DIR`), `descriptors.py` (structures -> descriptor arrays; handles both
    the paper-style ADV interface and readysetgo's), `adv_descriptor.py`, `dataset_duplicate_analysis.py`
    (`DatabaseAnalyser` tolerance probe, used by methane), `logging_utils.py` (both copied from the paper repo),
    `dda_setup.py` (deduplicate_lib DDAs from names like `hash_gauss_200` / `distance_matrix`; stable labels via
    `dda_name()`), `tuning.py` (`PrecomputedTuningSet`, `tune_tolerance`, `quick_tune`, `count_unique`,
    `tolerance_sweep`), `tuning_data.py` (rattle/MD tuning structures).
  - `benchmarks/`: `two_group_interpolation.py` (the saddlepoint benchmark: multi_hash_paper_data's
    `TwoGroupInterpolation`, methodology unchanged, adapted to deduplicate_lib 1.0; its docstring lists every change),
    `timings.py`, `structure_reclustering.py` (LJ38: each DDA at fractions of its own ceiling, TP/FN/FP/TN per rattle std).
  - `applications/`: `c_vii.py`, `felix.py` (prototype). Methane lives entirely in `results/applications/methane/`.
  - `plotting/`: `plot_benchmark_results.py` (paper plotting, verbatim) + `structure_reclustering.py` (LJ38 hatched stacked bars).
- `results/<benchmarks|applications>/<study>/`: thin `run_<study>.py` / `plot_<study>.py` scripts.
  Keep logic out of them. They write only to their own `output/` (gitignored) via
  `Path(__file__).resolve().parent / "output"`. Plot scripts import constants from the sibling run script.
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
  There is no free acceptance rate any more (readysetgo used 0.5).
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
- Structure reclustering (LJ38): our own layout, not a paper one. `output/<gd>/tolerances.csv` (`DDA, Ceiling`)
  and `output/<gd>/confusion.csv` (`DDA, Tolerance Fraction, Tolerance, Rattle Std, Temperature, TP, FN, FP, TN`).
  Each DDA runs at fractions (1 and 1/2) of its own ceiling (largest tolerance keeping all LJ38 minima unique);
  tolerances are never shared between DDAs. Temperature uses the 2GI definition, (2/3) std(E_LJ) / k_B.
- Tolerance probes (C-VII, Felix, methane): `tolerance_probe_results_<DDA>[_perturbations_<N>].csv` with columns
  `Tolerance`, `Unique Structures`, `New Eliminations`.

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
