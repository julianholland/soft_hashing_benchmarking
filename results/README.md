# results

Thin scripts that call the `soft_hashing_benchmarking` package. Each study folder has:

- `run_<study>.py`: computes results into `output/` (gitignored, so rerun to regenerate)
- `plot_<study>.py`: reads `output/` and writes figures next to it

Run from anywhere with the project venv, e.g. `uv run python results/benchmarks/saddlepoint/run_saddlepoint.py`.

## Benchmarks

| Study | What it measures | Status |
|---|---|---|
| `benchmarks/saddlepoint` | Two-group interpolation (Q2GI, from multi_hash_paper_data): can a descriptor + DDA combination tell when an atom moving between two mirrored LJ clusters is the same structure, per rattle magnitude and cluster size. Descriptors: ADV (natural size), MBTR, GlobalSOAP | working |
| `benchmarks/structure_reclustering` | LJ38: rattled copies of the 100 LJ38 minima queried against the minima with 10 removed; TP/FN/FP/TN per DDA and rattle std (with its LJ temperature), each DDA at its own ceiling (largest tolerance keeping all minima unique) and at half of it | working |
| `benchmarks/timings` | How fast structures can be added to a growing dataset, plus memory use (SH, MH, MH-hybrid, DM) | working |
| `benchmarks/large_scale_hashing` | N200 MultiHashing with tables in RAM (MH) vs in an on-disk index (MH-hybrid), each in a 32 GB memory scope, from 16 M to 30 M vectors (MH until it runs out of memory): time to add a vector, memory, save times. Synthetic vectors, never stored | working |
| `benchmarks/hash_convergence` | How many hashes N MultiHashing needs before its shared-hash fraction x (and mu_N = 1 + ln(x + 1/N)/ln N) reads off Euclidean distance: x against a parameter-free kernel model (the N -> infinity limit), Spearman and log-distance fit vs N. 100-vector random-walk chains of small component nudges (std 0.01/0.03/0.1, tolerance 0.1), L in {64,128,256,512}, N in {1,10,50,100,200,500} + 5000 | working |

## Applications

Test sets that show specific aspects of a DDA + global descriptor combination.

| Study | Demonstrates | Status |
|---|---|---|
| `applications/c_vii` | Finding duplicates in a real dataset (C24 structures, `data/C-VII`), per descriptor and DDA | working |
| `applications/felix` | Handling a high volume of structures (`data/Felix_repo`) | prototype |
| `applications/methane` | Finding holes in datasets: ADV + MH (N=200) sweep on a 100K subset of 7.7M methane structures, then random trial CH4 structures ranked by uniqueness against the full set (`data/methane`; `--dummy` for the small set) | working |
