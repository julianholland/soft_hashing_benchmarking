"""Hash-count convergence benchmark: how many hashes N MultiHashing needs before its shared-hash fraction
x = shared / N (and its log transform mu_N = 1 + ln(x + 1/N) / ln N) reads off the Euclidean distance between two
vectors. Each chain of ``N_VECTORS`` random vectors per length L nudges a few components per step by N(0, scale^2),
scales in ``CHANGE_SCALES`` at or below the tolerance (the near-duplicate regime). Convergence is measured against
the parameter-free kernel model K = E_s[prod_c (1 - s|Δ_c|/t)_+] (the N -> infinity shared fraction);
``REFERENCE_HASHES`` is run as one more N to show where the model's own approximation error takes over. Method and
derivation: ``soft_hashing_benchmarking.benchmarks.hash_convergence``.

Outputs in ``output/``:

- ``pair_distances_s<scale>_L<L>.csv``: every pair i < j, with columns Change Scale, Vector I, Vector J, Euclidean
  Distance, Seed, Hashes, Shared Fraction, Mu, Model Shared Fraction, Model Mu (Mu is NaN for N = 1).
- ``summary.csv``: one row per Change Scale, Length, Hashes and Seed, with columns Spearman (x vs -distance), Log Fit
  R2 / Slope / Intercept (mu = a + b ln D), Model MAE, Model RMSE (x - K) and Mu Model RMSE (mu_N - mu_model,N).

Both are read by plot_hash_convergence.py. All messages go to ``output/run.log``.
"""

import logging
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from soft_hashing_benchmarking.benchmarks.hash_convergence import LOGGER_NAME, run_length
from soft_hashing_benchmarking.common.logging_utils import TqdmLogTail, setup_logger

OUTPUT_DIR = Path(__file__).resolve().parent / "output"

N_VECTORS = 100
LENGTHS = [64, 128, 256, 512]
HASHES = [1, 10, 50, 100, 200, 500]
REFERENCE_HASHES = 5000  # one more N, drawn as the reference in the plots
SEEDS = [803, 804, 805, 806, 807]  # perturbation-array seeds
VECTOR_SEED = 803  # vector chain seed (combined with L)
TOLERANCE = 0.1
STEP_FRACTION = 0.03  # components changed per chain step: ~95% of components changed at least once over 100 steps
CHANGE_SCALES = [0.01, 0.03, 0.1]  # std of each component change (TOLERANCE = 0.1)
LOG_TAIL_LINES = 3


def pairs_csv(output_dir: Path, change_scale: float, length: int) -> Path:
    return Path(output_dir) / f"pair_distances_s{change_scale:g}_L{length}.csv"


def summary_csv(output_dir: Path) -> Path:
    return Path(output_dir) / "summary.csv"


def main(
    output_dir: Path = OUTPUT_DIR,
    n_vectors: int = N_VECTORS,
    lengths: list[int] = LENGTHS,
    hashes: list[int] = HASHES,
    reference_hashes: int = REFERENCE_HASHES,
    seeds: list[int] = SEEDS,
    vector_seed: int = VECTOR_SEED,
    tolerance: float = TOLERANCE,
    step_fraction: float = STEP_FRACTION,
    change_scales: list[float] = CHANGE_SCALES,
    show_progress: bool = True,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(output_dir / "run.log", LOGGER_NAME, stream=not show_progress)
    all_hashes = sorted({*hashes, reference_hashes})
    logger.info(
        "Hash convergence: %d vectors, L %s, N %s, seeds %s, tolerance %g, step fraction %g, change scales %s",
        n_vectors, lengths, all_hashes, seeds, tolerance, step_fraction, change_scales,
    )

    options = dict(leave=True, dynamic_ncols=True, disable=not show_progress)
    scale_bar = tqdm(total=len(change_scales), desc="change scales", position=0, **options)
    length_bar = tqdm(total=0, desc="lengths", position=1, **options)
    seed_bar = tqdm(total=0, desc="seeds", position=2, **options)
    tail = TqdmLogTail(n_lines=LOG_TAIL_LINES, position=3) if show_progress else None
    summaries = []
    try:
        if tail is not None:
            tail.__enter__()
            tail.attach(logger, logging.getLogger("deduplicate_lib"))
        for change_scale in change_scales:
            scale_bar.set_description_str(f"change scales ({change_scale:g})")
            length_bar.reset(total=len(lengths))
            for length in lengths:
                length_bar.set_description_str(f"lengths (L={length})")
                pairs, summary = run_length(
                    length, all_hashes, seeds, n_vectors, tolerance, step_fraction, vector_seed,
                    change_scale=change_scale, seed_bar=seed_bar,
                )
                pairs.to_csv(pairs_csv(output_dir, change_scale, length), index=False)
                summaries.append(summary)
                length_bar.update(1)
            scale_bar.update(1)
    finally:
        if tail is not None:
            tail.__exit__(None, None, None)
        for bar in (scale_bar, length_bar, seed_bar):
            bar.close()
    pd.concat(summaries, ignore_index=True).to_csv(summary_csv(output_dir), index=False)
    print(f"Wrote results to {output_dir}")


if __name__ == "__main__":
    main()
