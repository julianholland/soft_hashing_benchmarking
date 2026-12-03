r"""Plots for the hash-count convergence benchmark (``benchmarks.hash_convergence``).

- ``hash_convergence_model.png``: one row per change scale, one column per vector length L. Log-log shared fraction
  x (at the largest N, one seed) against Euclidean distance for every pair, with the parameter-free kernel model K
  (median per log-distance bin) as a black line: the kernel similarity itself.
- ``hash_convergence_mu_s<scale>.png`` (one per change scale): one row per L, one column per N >= 2 (the largest,
  the reference, last). mu_N = 1 + ln(x + 1/N) / ln N against Euclidean distance (log axis), the model's mu (black)
  and the least-squares line mu = a + b ln D (dashed, R^2 in the panel).
- ``hash_convergence_summary.png``: one row per change scale, four panels against N (log axis), one line per L,
  mean +- std over seeds: Spearman of x with -distance, R^2 of the log fit, RMSE of x against the model (with a
  1/sqrt(N) guide), RMSE of mu_N against the model's mu.

Paper figures (style of ``plot_benchmark_results``: one 6 x 4 in axes, 300 dpi, mean line with a +- std band;
hues of orange from amber to red-orange (``PAPER_ORANGES``), one per L, the MH orange among them; linear axes):

- ``paper_mh_distance_vs_euclidean.png``: the converted MH distance 1 - mu_N = -ln(x + 1/N) / ln N against
  Euclidean distance for every pair at one change scale and N: one panel per L (16 x 4 in, shared y, like
  ``all_dda_descriptor_comparison``), points in that L's orange, the kernel model in black.
- ``paper_rank_rmse_vs_hashes.png``: RMSE between the pairs' normalised ranks by Euclidean distance and by MH
  distance, against N (the run's hash list), one line per L at one change scale; the reference N's value per L as
  a dashed horizontal line (the floor more hashes approach).

Lines use shades of the MH colour of ``plot_benchmark_results``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb

from soft_hashing_benchmarking.benchmarks.hash_convergence import mh_distance
from soft_hashing_benchmarking.plotting.plot_benchmark_results import get_hex_color_from_shorthand

MH_COLOUR = get_hex_color_from_shorthand("MH")
MODEL_BINS = 25
# Paper figures: hues of orange from amber to red-orange, one per L (shortest first); the MH orange is among them
PAPER_ORANGES = ["#F2A33A", MH_COLOUR, "#D4502A", "#A8321E"]


def length_colours(lengths: list[int]) -> dict[int, tuple]:
    """Shades of the MH colour, light (short vectors) to dark (long vectors)."""
    base = np.array(to_rgb(MH_COLOUR))
    shades = np.linspace(-0.5, 0.45, len(lengths)) if len(lengths) > 1 else [0.0]
    colours = {}
    for length, shade in zip(sorted(lengths), shades):
        # negative = mix with white, positive = mix with black
        colour = base + (1 - base) * -shade if shade < 0 else base * (1 - shade)
        colours[length] = tuple(colour)
    return colours


def binned_median(distance: np.ndarray, values: np.ndarray, bins: int = MODEL_BINS) -> tuple[np.ndarray, np.ndarray]:
    """Median of ``values`` in log-spaced distance bins (empty bins dropped): a line through per-pair model values."""
    ok = (distance > 0) & np.isfinite(values)
    distance, values = distance[ok], values[ok]
    if len(distance) == 0:
        return np.array([]), np.array([])
    edges = np.geomspace(distance.min(), distance.max() * (1 + 1e-9), bins + 1)
    which = np.digitize(distance, edges) - 1
    centres, medians = [], []
    for b in range(bins):
        inside = which == b
        if inside.any():
            centres.append(np.sqrt(edges[b] * edges[b + 1]))
            medians.append(np.median(values[inside]))
    return np.array(centres), np.array(medians)


def binned_linear(distance: np.ndarray, values: np.ndarray, bins: int = MODEL_BINS) -> tuple[np.ndarray, np.ndarray]:
    """Median of ``values`` in equal-width distance bins (empty bins dropped)."""
    ok = np.isfinite(values)
    distance, values = distance[ok], values[ok]
    if len(distance) == 0:
        return np.array([]), np.array([])
    edges = np.linspace(distance.min(), distance.max() * (1 + 1e-9), bins + 1)
    which = np.digitize(distance, edges) - 1
    centres = [(edges[b] + edges[b + 1]) / 2 for b in range(bins) if (which == b).any()]
    medians = [np.median(values[which == b]) for b in range(bins) if (which == b).any()]
    return np.array(centres), np.array(medians)


def _read(pair_files: dict[int, Path]) -> dict[int, pd.DataFrame]:
    return {length: pd.read_csv(path) for length, path in sorted(pair_files.items())}


def plot_model(pair_files: dict[float, dict[int, Path]], output_path: Path) -> Path:
    scales = sorted(pair_files)
    lengths = sorted(next(iter(pair_files.values())))
    colours = length_colours(lengths)
    fig, axes = plt.subplots(
        len(scales), len(lengths), figsize=(3.2 * len(lengths), 3.0 * len(scales)), squeeze=False
    )
    for row, scale in enumerate(scales):
        for col, (length, df) in enumerate(_read(pair_files[scale]).items()):
            ax = axes[row, col]
            n = df["Hashes"].max()
            sub = df[(df["Hashes"] == n) & (df["Seed"] == df["Seed"].min())]
            floor = 0.5 / n
            ax.scatter(sub["Euclidean Distance"], np.maximum(sub["Shared Fraction"], floor), s=3, alpha=0.3,
                       color=colours[length], edgecolors="none", rasterized=True, label=f"hashes (N = {n})")
            centres, medians = binned_median(sub["Euclidean Distance"].to_numpy(),
                                             sub["Model Shared Fraction"].to_numpy())
            ax.plot(centres, medians, "k-", lw=1.2, label="kernel model")
            ax.set_xscale("log")
            ax.set_yscale("log")
            if row == 0:
                ax.set_title(f"L = {length}", fontsize=10)
            if col == 0:
                ax.set_ylabel(rf"$\sigma = {scale:g}$"
                              "\nshared fraction x")
            if row == len(scales) - 1:
                ax.set_xlabel("Euclidean distance")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Shared-hash fraction vs distance, with the parameter-free kernel model")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_mu(pair_files: dict[int, Path], output_path: Path, change_scale: float, seed: int | None = None) -> Path:
    frames = _read(pair_files)
    first = next(iter(frames.values()))
    if seed is None:
        seed = int(first["Seed"].min())
    hashes = [n for n in sorted(first["Hashes"].unique()) if n >= 2]
    colours = length_colours(list(frames))

    fig, axes = plt.subplots(
        len(frames), len(hashes), figsize=(2.3 * len(hashes), 2.2 * len(frames)), sharex="row", sharey=True,
        squeeze=False,
    )
    for row, (length, df) in enumerate(frames.items()):
        df = df[df["Seed"] == seed]
        for col, n in enumerate(hashes):
            ax = axes[row, col]
            sub = df[(df["Hashes"] == n) & (df["Euclidean Distance"] > 0)]
            d, m = sub["Euclidean Distance"].to_numpy(), sub["Mu"].to_numpy()
            ax.scatter(d, m, s=3, alpha=0.3, color=colours[length], edgecolors="none", rasterized=True)
            centres, medians = binned_median(d, sub["Model Mu"].to_numpy())
            ax.plot(centres, medians, "k-", lw=1)
            ok = np.isfinite(m)
            if ok.sum() > 2 and np.ptp(m[ok]) > 0:
                slope, intercept = np.polyfit(np.log(d[ok]), m[ok], 1)
                fit = intercept + slope * np.log(d[ok])
                r2 = 1 - (m[ok] - fit).var() / m[ok].var()
                line = np.geomspace(d.min(), d.max(), 50)
                ax.plot(line, intercept + slope * np.log(line), "--", color="0.4", lw=1)
                ax.text(0.97, 0.95, f"$R^2$ = {r2:.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=8)
            ax.set_xscale("log")
            ax.set_ylim(-0.05, 1.05)
            if row == 0:
                ax.set_title(f"N = {n}" + (" (reference)" if col == len(hashes) - 1 else ""), fontsize=10)
            if col == 0:
                ax.set_ylabel(f"L = {length}\n" + r"$\mu_N$")
            if row == len(frames) - 1:
                ax.set_xlabel("Euclidean distance")
    fig.suptitle(
        rf"$\mu_N = 1 + \ln(x + 1/N)/\ln N$ vs distance ($\sigma = {change_scale:g}$, seed {seed}); "
        "black: kernel model, dashed: fit $a + b \\ln D$"
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_summary(summary_file: Path, output_path: Path) -> Path:
    df = pd.read_csv(summary_file)
    lengths = sorted(df["Length"].unique())
    scales = sorted(df["Change Scale"].unique())
    colours = length_colours(lengths)
    stats = df.groupby(["Change Scale", "Length", "Hashes"]).agg(["mean", "std"]).reset_index()
    hashes = np.array(sorted(df["Hashes"].unique()), dtype=float)
    panels = [
        ("Spearman", r"Spearman $\rho$ (x vs $-D$)", False),
        ("Log Fit R2", r"$R^2$ of $\mu_N = a + b \ln D$", False),
        ("Model RMSE", "RMSE of x vs kernel model", True),
        ("Mu Model RMSE", r"RMSE of $\mu_N$ vs model $\mu$", True),
    ]

    fig, axes = plt.subplots(
        len(scales), len(panels), figsize=(4.0 * len(panels), 3.3 * len(scales)), sharex=True, squeeze=False
    )
    for row, scale in enumerate(scales):
        at_scale = stats[stats["Change Scale"] == scale]
        for ax, (column, label, log_y) in zip(axes[row], panels):
            for length in lengths:
                s = at_scale[at_scale["Length"] == length]
                ax.errorbar(s["Hashes"], s[(column, "mean")], yerr=s[(column, "std")].fillna(0), marker="o", ms=4,
                            capsize=3, color=colours[length], label=f"L = {length}")
            ax.set_xscale("log")
            if log_y:
                ax.set_yscale("log")
            ax.set_ylabel(label)
            if row == len(scales) - 1:
                ax.set_xlabel("Number of hashes N")
        axes[row, 0].set_title(rf"$\sigma = {scale:g}$", loc="left", fontsize=10)
        for ax in axes[row, :2]:
            ax.set_ylim(top=1.0)
        top = at_scale[at_scale["Hashes"] == hashes[0]][("Model RMSE", "mean")].max()
        if np.isfinite(top) and top > 0:
            axes[row, 2].plot(hashes, top * np.sqrt(hashes[0] / hashes), "k:", lw=1, label=r"$\propto 1/\sqrt{N}$")
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[0, 2].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def paper_length_colours(lengths: list[int]) -> dict[int, str]:
    """``PAPER_ORANGES``, one per vector length (shortest first)."""
    return {length: PAPER_ORANGES[i % len(PAPER_ORANGES)] for i, length in enumerate(sorted(lengths))}


def plot_paper_mh_distance(
    pair_files: dict[int, Path], output_path: Path, change_scale: float, hashes: int, seed: int | None = None
) -> Path:
    frames = _read(pair_files)
    colours = paper_length_colours(list(frames))
    fig, axes = plt.subplots(ncols=len(frames), sharey=True, dpi=300, figsize=(4 * len(frames), 4), squeeze=False)
    for ax, (length, df) in zip(axes[0], frames.items()):
        if seed is None:
            seed = int(df["Seed"].min())
        sub = df[(df["Hashes"] == hashes) & (df["Seed"] == seed)].sort_values("Euclidean Distance")
        d = sub["Euclidean Distance"].to_numpy()
        ax.scatter(d, mh_distance(sub["Shared Fraction"].to_numpy(), hashes), s=4, alpha=0.3,
                   color=colours[length], edgecolors="none", rasterized=True, label=f"pairs (N = {hashes})")
        centres, medians = binned_linear(d, mh_distance(sub["Model Shared Fraction"].to_numpy(), hashes))
        ax.plot(centres, medians, color="black", linewidth=1.5, label="kernel model")
        ax.set_xlim(left=0)
        ax.set_ylim(0, 1)
        ax.set_title(f"L = {length}")
        ax.set_xlabel("Euclidean Distance")
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel(r"MH Distance $-\ln(x + 1/N)\,/\,\ln N$")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="upper left", markerscale=3)
    fig.suptitle(rf"$N = {hashes}$, $\sigma = {change_scale:g}$")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_paper_rank_rmse(
    summary_file: Path, output_path: Path, change_scale: float, hashes: list[int], reference_hashes: int
) -> Path:
    df = pd.read_csv(summary_file)
    df = df[np.isclose(df["Change Scale"], change_scale)]
    lengths = sorted(df["Length"].unique())
    colours = paper_length_colours(lengths)
    stats = df.groupby(["Length", "Hashes"])["Rank RMSE"].agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(dpi=300, figsize=(6, 4))
    for length in lengths:
        at_length = stats[stats["Length"] == length]
        s = at_length[at_length["Hashes"].isin(hashes)].sort_values("Hashes")
        std = s["std"].fillna(0)
        ax.plot(s["Hashes"], s["mean"], marker="o", markersize=4, linewidth=2, color=colours[length],
                label=f"L = {length}")
        ax.fill_between(s["Hashes"], s["mean"] - std, s["mean"] + std, color=colours[length], alpha=0.2)
        floor = at_length.loc[at_length["Hashes"] == reference_hashes, "mean"]
        if len(floor):
            ax.axhline(float(floor.iloc[0]), color=colours[length], linestyle="--", linewidth=1.2)
    ax.plot([], [], color="0.3", linestyle="--", linewidth=1.2, label=f"N = {reference_hashes}")
    ax.set_xlim(0, max(hashes) * 1.02)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Number of Multi-Hash Perturbations N")
    ax.set_ylabel("Rank RMSE (MH vs Euclidean)")
    ax.set_title(rf"$\sigma = {change_scale:g}$")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_hash_convergence_results(
    output_dir: Path, pair_files: dict[float, dict[int, Path]], summary_file: Path
) -> list[Path]:
    """``pair_files``: change scale -> {L: pair CSV}."""
    output_dir = Path(output_dir)
    paths = [plot_model(pair_files, output_dir / "hash_convergence_model.png")]
    paths += [
        plot_mu(files, output_dir / f"hash_convergence_mu_s{scale:g}.png", scale)
        for scale, files in pair_files.items()
    ]
    return [*paths, plot_summary(summary_file, output_dir / "hash_convergence_summary.png")]


def plot_paper_figures(
    output_dir: Path, pair_files: dict[int, Path], summary_file: Path, change_scale: float, hashes: int,
    convergence_hashes: list[int], reference_hashes: int,
) -> list[Path]:
    """The two paper figures; ``pair_files``: {L: pair CSV} at ``change_scale``."""
    output_dir = Path(output_dir)
    return [
        plot_paper_mh_distance(pair_files, output_dir / "paper_mh_distance_vs_euclidean.png", change_scale, hashes),
        plot_paper_rank_rmse(summary_file, output_dir / "paper_rank_rmse_vs_hashes.png", change_scale,
                             convergence_hashes, reference_hashes),
    ]
