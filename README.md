# soft-hashing-benchmarking

Benchmarks and application studies for combinations of global descriptor and duplicate detection
algorithm (DDA), in particular soft/multi-hashing versus distance-matrix duplicate detection.

```
src/soft_hashing_benchmarking/   package: common/, benchmarks/, applications/, plotting/
results/                         run_*.py / plot_*.py per study; outputs in each study's output/
tests/                           basic pytest suite
data/                            raw input datasets (large ones are gitignored)
legacy/                          old scripts, notebooks and results, kept for reference only
```

## Setup

Expects `../ReadySetGO` and `../deduplicate` checkouts next to this repo (linked as editable uv sources).

```bash
uv sync
uv run pytest                      # all tests incl. tiny end-to-end runs of every workflow (~20 s)
uv run pytest -m "not workflow"    # unit tests only
uv run python results/applications/c_vii/run_c_vii.py
```

See `results/README.md` for what each study does and `ROADMAP.md` for planned work.
