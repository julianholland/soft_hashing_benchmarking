r"""Hash-count convergence: how many hashes N MultiHashing needs before its shared-hash fraction reads off a distance.

**Why the shared fraction measures distance (a log-transformed kernel similarity).** A hash with scale factor s
rounds every component onto a grid of cell width t/s (t = tolerance). A component whose two values differ by
|Δ_c| lands in the same cell with probability (1 - s|Δ_c|/t)_+ (the cell boundaries fall at a random place relative
to the values). The hash is shared only if *every* component lands together:

    P(shared | s) = prod_c (1 - s|Δ_c|/t)_+  ~  exp(-s ||Δ||_1 / t)

and averaging over MultiHashing's scales s ~ |N(0, 1)| gives the expected shared fraction

    K(i, j) = E_s[prod_c (1 - s|Δ_c|/t)_+]          (``model_shared_fraction``; no fitted parameters)

i.e. the Laplace transform of the scale distribution at the distance. One exact correction: the grid is anchored at
0, so for s < s_0 = t / (2 max|v|) every component of both vectors rounds to 0 and the hash is shared by every pair.
That adds a floor P(s < s_0) (a few %) under which x never falls, however far apart the vectors are. K is a kernel (a similarity between 1 and 0),
the construction of "random binning features" (Rahimi & Recht, NIPS 2007) with one cell width for all components.
Because the half-normal has density at s = 0, K falls off as a power law, ~ sqrt(2/pi) t / ||Δ||_1, so the
log-transformed similarity

    mu_N = 1 + ln(x + 1/N) / ln N,     x = shared hashes / N

is close to linear in ln(distance) until x reaches the floor. The 1/N keeps ln finite when nothing is shared and ln N
maps [1/N, 1] to [0, 1] (mu is undefined at N = 1). For many small, similar component changes ||Δ||_1 is proportional to the
Euclidean distance, which is the distance reported here.

Method:

1. **Vectors.** A chain of ``n_vectors`` vectors of length L (``make_variant_chain``): v_0 uniform in [0, 1], v_{m+1}
   = v_m with ``round(step_fraction * L)`` random components nudged by N(0, ``change_scale``^2) (or drawn again
   uniformly with ``change_scale=None``), so the pair distances grow with the step gap.
2. **Hashes.** deduplicate_lib's own ``fast_quantise_and_hash`` and the perturbation array that
   ``MultiHashing(perturbations=N, seed=seed)`` generates (``make_dda``); x = shared hashes / N per pair.
3. **Model.** K per pair by quadrature over the half-normal (``model_shared_fraction``), and mu_model,N, the same
   transform of K.
4. **Per N and seed, over all pairs i < j:**
   - Spearman of x with -Euclidean distance, and the RMSE between the pairs' normalised ranks by Euclidean distance
     and by MH distance 1 - mu_N (x and mu rank pairs identically, so N = 1 is included);
   - the log fit mu_N = a + b ln D: its R^2, slope and intercept;
   - convergence to the model: MAE and RMSE of x - K, and RMSE of mu_N - mu_model,N. The sampling error shrinks as
     1/sqrt(N) (x is a mean of N Bernoulli draws) until the model's own approximation error is reached.
"""

import logging

import numpy as np
import pandas as pd
from deduplicate_lib.plugins.duplicate_detection_algorithms.multi_hashing import fast_quantise_and_hash
from scipy.special import erf
from scipy.stats import rankdata, spearmanr

from soft_hashing_benchmarking.common.dda_setup import make_dda

LOGGER_NAME = "hash_convergence"
logger = logging.getLogger(LOGGER_NAME)

PAIR_COLUMNS = [
    "Change Scale", "Vector I", "Vector J", "Euclidean Distance", "Seed", "Hashes",
    "Shared Fraction", "Mu", "Model Shared Fraction", "Model Mu",
]
SUMMARY_COLUMNS = [
    "Change Scale", "Length", "Hashes", "Seed", "Spearman", "Rank RMSE", "Log Fit R2", "Log Fit Slope", "Log Fit Intercept",
    "Model MAE", "Model RMSE", "Mu Model RMSE",
]
QUADRATURE_NODES = 200
MAX_SCALE = 8.0  # half-normal mass beyond this is ~1e-15


def make_variant_chain(
    n_vectors: int, length: int, step_fraction: float, rng: np.random.Generator, change_scale: float | None = None
) -> np.ndarray:
    """``(n_vectors, length)`` random walk of component changes, starting uniform in [0, 1]. Each step changes
    ``max(1, round(step_fraction * length))`` randomly chosen components: by N(0, change_scale^2), or, with
    ``change_scale=None``, by drawing them again uniformly in [0, 1]."""
    n_changed = max(1, round(step_fraction * length))
    vectors = np.empty((n_vectors, length))
    vectors[0] = rng.uniform(size=length)
    for m in range(1, n_vectors):
        vectors[m] = vectors[m - 1]
        changed = rng.choice(length, size=n_changed, replace=False)
        if change_scale is None:
            vectors[m, changed] = rng.uniform(size=n_changed)
        else:
            vectors[m, changed] += rng.normal(0.0, change_scale, size=n_changed)
    return vectors


def euclidean_distances(vectors: np.ndarray) -> np.ndarray:
    """``(X, X)`` Euclidean distances."""
    diff = vectors[:, None, :] - vectors[None, :, :]
    return np.sqrt((diff**2).sum(axis=2))


def perturbation_array(hashes: int, tolerance: float, seed: int) -> np.ndarray:
    """The perturbation scale factors ``MultiHashing(perturbations=hashes, seed=seed)`` uses."""
    dda = make_dda(f"hash_{hashes}", tolerance=tolerance, seed=seed)
    dda.set_perturbation_array()
    return dda.perturbation_array


def shared_hash_counts(hash_table: np.ndarray, chunk: int = 256) -> np.ndarray:
    """``(X, X)`` number of hashes (rows of the ``(N, X)`` ``hash_table``) that each pair of vectors shares."""
    n_vectors = hash_table.shape[1]
    shared = np.zeros((n_vectors, n_vectors), dtype=np.int64)
    for start in range(0, hash_table.shape[0], chunk):
        rows = hash_table[start : start + chunk]
        shared += (rows[:, :, None] == rows[:, None, :]).sum(axis=0)
    return shared


def shared_fractions(vectors: np.ndarray, hashes: int, tolerance: float, seed: int) -> np.ndarray:
    """``(X, X)`` fraction of hashes shared, with deduplicate_lib's hashing and perturbation array."""
    hash_table = fast_quantise_and_hash(
        np.ascontiguousarray(vectors, dtype=np.float64), perturbation_array(hashes, tolerance, seed), tolerance
    )
    return shared_hash_counts(hash_table) / hashes


def mu(shared_fraction: np.ndarray, hashes: int) -> np.ndarray:
    """mu_N = 1 + ln(x + 1/N) / ln N: ~1 for identical pairs, 0 when nothing is shared. NaN for N = 1."""
    if hashes < 2:
        return np.full(np.shape(shared_fraction), np.nan)
    return 1.0 + np.log(np.asarray(shared_fraction) + 1.0 / hashes) / np.log(hashes)


def model_shared_fraction(vectors: np.ndarray, tolerance: float, nodes: int = QUADRATURE_NODES) -> np.ndarray:
    """``(X, X)`` expected shared fraction (N -> infinity), s ~ |N(0, 1)|:

        K = P(s < s_0) + E_s[prod_c (1 - s|Δ_c|/t)_+ ; s >= s_0],   s_0 = t / (2 max_c max(|v_ic|, |v_jc|))

    Below s_0 every component of both vectors rounds to the origin cell, so the hash is shared whatever the
    distance (the floor on x). Above it the cell boundaries fall at effectively random places relative to the
    values. The integrand is smooth on [s_0, s_max], s_max = t / max_c |Δ_c| (capped at ``MAX_SCALE``), and zero
    beyond, so Gauss-Legendre on that interval is accurate.
    """
    n_vectors = vectors.shape[0]
    u, w = np.polynomial.legendre.leggauss(nodes)
    u, w = (u + 1) / 2, w / 2  # on [0, 1]
    model = np.eye(n_vectors)
    for i in range(n_vectors - 1):
        delta = np.abs(vectors[i + 1 :] - vectors[i]) / tolerance  # (pairs, L), in units of the tolerance
        # origin cell: below s_0 every component of both vectors rounds to 0, so the hash is always shared
        reach = np.maximum(np.abs(vectors[i + 1 :]), np.abs(vectors[i])).max(axis=1) / tolerance
        s_0 = np.minimum(0.5 / np.where(reach > 0, reach, 1.0), MAX_SCALE) * (reach > 0) + MAX_SCALE * (reach == 0)
        biggest = delta.max(axis=1)
        s_max = np.where(biggest > 0, np.minimum(1.0 / np.where(biggest > 0, biggest, 1.0), MAX_SCALE), MAX_SCALE)
        s_max = np.maximum(s_max, s_0)
        s = s_0[:, None] + (s_max - s_0)[:, None] * u[None, :]  # (pairs, nodes) on [s_0, s_max]
        log_prod = np.log1p(-np.minimum(s[:, :, None] * delta[:, None, :], 1.0 - 1e-15)).sum(axis=2)
        density = np.sqrt(2 / np.pi) * np.exp(-(s**2) / 2)
        k = erf(s_0 / np.sqrt(2)) + (s_max - s_0) * (np.exp(log_prod) * density * w).sum(axis=1)
        model[i, i + 1 :] = model[i + 1 :, i] = k
    return model


def log_fit(distance: np.ndarray, mu_values: np.ndarray) -> tuple[float, float, float]:
    """Least squares mu = a + b ln D over pairs with D > 0 and finite mu: ``(R^2, b, a)``; NaNs if undefined."""
    ok = (distance > 0) & np.isfinite(mu_values)
    if ok.sum() < 3 or np.ptp(mu_values[ok]) == 0:
        return np.nan, np.nan, np.nan
    x, y = np.log(distance[ok]), mu_values[ok]
    slope, intercept = np.polyfit(x, y, 1)
    residual = y - (intercept + slope * x)
    return float(1 - residual.var() / y.var()), float(slope), float(intercept)


def mh_distance(shared_fraction: np.ndarray, hashes: int) -> np.ndarray:
    """The converted MH distance 1 - mu_N = -ln(x + 1/N) / ln N: ~0 for identical pairs, 1 when nothing is shared."""
    return 1.0 - mu(shared_fraction, hashes)


def rank_rmse(distance: np.ndarray, shared_fraction: np.ndarray) -> float:
    """RMSE between the pairs' normalised ranks (rank / number of pairs, ties averaged) by Euclidean distance and by
    MH distance (descending shared fraction; the same order as 1 - mu_N). 0 = identical ordering."""
    n = len(distance)
    by_distance = rankdata(distance) / n
    by_hashes = rankdata(-shared_fraction) / n
    return float(np.sqrt(((by_distance - by_hashes) ** 2).mean()))


def compare(distance: np.ndarray, shared: np.ndarray, model: np.ndarray, hashes: int) -> dict:
    """Summary metrics over pairs i < j (``SUMMARY_COLUMNS`` without the keys)."""
    upper = np.triu_indices(distance.shape[0], k=1)
    d, x, k = distance[upper], shared[upper], model[upper]
    mu_x, mu_k = mu(x, hashes), mu(k, hashes)
    r2, slope, intercept = log_fit(d, mu_x)
    return {
        "Spearman": np.nan if np.ptp(x) == 0 else float(spearmanr(x, -d).statistic),
        "Rank RMSE": rank_rmse(d, x),
        "Log Fit R2": r2,
        "Log Fit Slope": slope,
        "Log Fit Intercept": intercept,
        "Model MAE": float(np.abs(x - k).mean()),
        "Model RMSE": float(np.sqrt(((x - k) ** 2).mean())),
        "Mu Model RMSE": float(np.sqrt(((mu_x - mu_k) ** 2).mean())) if hashes > 1 else np.nan,
    }


def pair_frame(
    distance: np.ndarray, shared: np.ndarray, model: np.ndarray, seed: int, hashes: int, change_scale: float | None
) -> pd.DataFrame:
    i, j = np.triu_indices(distance.shape[0], k=1)
    return pd.DataFrame(
        {
            "Change Scale": change_scale,
            "Vector I": i,
            "Vector J": j,
            "Euclidean Distance": distance[i, j],
            "Seed": seed,
            "Hashes": hashes,
            "Shared Fraction": shared[i, j],
            "Mu": mu(shared[i, j], hashes),
            "Model Shared Fraction": model[i, j],
            "Model Mu": mu(model[i, j], hashes),
        },
        columns=PAIR_COLUMNS,
    )


def run_length(
    length: int,
    hashes: list[int],
    seeds: list[int],
    n_vectors: int,
    tolerance: float,
    step_fraction: float,
    vector_seed: int,
    change_scale: float | None = None,
    seed_bar=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """All seeds and hash counts for one vector length and change scale.

    Returns:
        ``(pairs, summary)`` with ``PAIR_COLUMNS`` and ``SUMMARY_COLUMNS`` (one summary row per seed and hash count).
    """
    vectors = make_variant_chain(
        n_vectors, length, step_fraction, np.random.default_rng([vector_seed, length]), change_scale
    )
    distance = euclidean_distances(vectors)
    model = model_shared_fraction(vectors, tolerance)
    upper = np.triu_indices(n_vectors, k=1)
    logger.info(
        "change scale %s, L=%d: %d vectors, Euclidean distance min %.3g / median %.3g / max %.3g, "
        "model shared fraction min %.3f / median %.3f",
        change_scale, length, n_vectors, distance[upper].min(), np.median(distance[upper]), distance[upper].max(),
        model[upper].min(), np.median(model[upper]),
    )

    pairs, rows = [], []
    if seed_bar is not None:
        seed_bar.reset(total=len(seeds))
    for seed in seeds:
        for n in hashes:
            shared = shared_fractions(vectors, n, tolerance, seed)
            pairs.append(pair_frame(distance, shared, model, seed, n, change_scale))
            metrics = compare(distance, shared, model, n)
            rows.append({"Change Scale": change_scale, "Length": length, "Hashes": n, "Seed": seed, **metrics})
            logger.info(
                "scale %s L=%d seed=%d N=%d: Spearman %.3f, log-fit R2 %.3f, model RMSE %.4f",
                change_scale, length, seed, n, metrics["Spearman"], metrics["Log Fit R2"], metrics["Model RMSE"],
            )
        if seed_bar is not None:
            seed_bar.update(1)
    return pd.concat(pairs, ignore_index=True), pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
