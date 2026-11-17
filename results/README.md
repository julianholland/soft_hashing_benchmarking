# results

Thin scripts that call the `soft_hashing_benchmarking` package. Each study folder has:

- `run_<study>.py`: computes results into `output/` (gitignored, so rerun to regenerate)
- `plot_<study>.py`: reads `output/` and writes figures next to it

Run from anywhere with the project venv, e.g. `uv run python results/benchmarks/saddlepoint/run_saddlepoint.py`.

## Benchmarks

| Study | What it measures | Status |
|---|---|---|
| `benchmarks/saddlepoint` | How well a descriptor + DDA combination resolves the uniqueness/similarity of structures along an atom's path, for a given rattle standard deviation | working |
| `benchmarks/structure_reclustering` | How well a descriptor + DDA combination re-clusters structures correctly after a given perturbation | placeholder |
| `benchmarks/timings` | How fast structures can be added to a growing dataset, plus memory use | working |

## Applications

Test sets that show specific aspects of a DDA + global descriptor combination.

| Study | Demonstrates | Status |
|---|---|---|
| `applications/c_vii` | Finding duplicates in a real dataset (C24 structures, `data/C-VII`) | working |
| `applications/felix` | Handling a high volume of structures (`data/Felix_repo`) | prototype |
| `applications/methane` | Finding holes in datasets | placeholder |
