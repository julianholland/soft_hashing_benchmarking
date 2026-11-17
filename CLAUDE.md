# CLAUDE.md

Benchmarks and application studies for global descriptor + duplicate detection algorithm (DDA)
combinations (multi-hash vs distance matrix). See `README.md`, `results/README.md` and `ROADMAP.md`.

## Environment (important)

- Use **only the project-local `.venv`**, managed by uv. Run everything as
  `env -u VIRTUAL_ENV uv run <cmd>`.
- **Never** pass `--active` to uv and never touch `~/.venvs/*` or the global pip environment. The user's
  shell may have an unrelated venv active; `uv run --active` once deleted and recreated one.
- Add dependencies with `uv add <pkg>` (dev-only: `uv add --dev`). `readysetgo` (`../ReadySetGO`) and
  `deduplicate_lib` (`../deduplicate`) are editable path sources in `pyproject.toml`.
- ReadySetGO's own pyproject declares no dependencies, so its runtime deps (e.g. `dscribe`, `numba`)
  must be listed here.

## Layout and rules

- `src/soft_hashing_benchmarking/`: all logic.
  - `common/`: `paths.py` (`REPO_ROOT`, `DATA_DIR`), `dda_setup.py` (DDA objects from names like
    `hash_gauss_200` / `distance_matrix`), `tuning.py` (`quick_tune`, `tolerance_sweep`),
    `tuning_data.py` (rattle/MD tuning data).
  - `benchmarks/`: `saddlepoint.py` + `saddlepoint_q2gi.py`, `timings.py`, `structure_reclustering.py` (stub).
  - `applications/`: `c_vii.py`, `felix.py` (prototype), `methane.py` (stub).
  - `plotting/`: one module per study, plus the shared `tolerance_sweep.py`.
- `results/<benchmarks|applications>/<study>/`: thin `run_<study>.py` / `plot_<study>.py` scripts.
  Keep logic out of them. They write only to their own `output/` (gitignored) via
  `Path(__file__).resolve().parent / "output"`. Plot scripts import constants from the sibling run script.
- `data/`: raw inputs only (C-VII, Felix_repo, lj_all, lj38_data, optimized_structures). Reference via
  `DATA_DIR`, never cwd-relative strings.
- `legacy/`: read-only reference (old scripts, notebooks, ~114 GB `archive/`). Don't import from it or edit it.
- Move tracked files with `git mv` to keep history. Don't commit unless asked.

## Conventions

- New benchmark code: plain functions / small dataclasses, not subclasses of `benchmarks/_base.py`
  (`Benchmark` ABC, kept only for `SaddlePointBenchmark` and scheduled for removal).
- DDA API (readysetgo): incremental use is `preinitialise_global_descriptor_array(size)`, then per
  structure `get_input_global_descriptor` -> `duplicate_check` -> `add_to_global_descriptor_array`.
  Atoms need `info["clustering_id"]` and `info["global_descriptor"]`; use
  `assign_id_and_global_descriptor_to_atoms_list`.
- Placeholders raise `NotImplementedError`; tests assert that.

## Testing

`env -u VIRTUAL_ENV uv run pytest -q`. The tests are fast; ones needing large data use
`conftest.require_data(...)` and skip if the data is missing. Never run full benchmarks as a test.
For a quick end-to-end check: `run_c_vii.py --tuning-structures 10 --sweep-structures 20 --sweep-steps 3`
(then delete that `output/`).
