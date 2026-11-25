"""Plot for the large-scale hashing benchmark (``benchmarks.large_scale_hashing``).

Panels:

1. **Time to add a vector**: the median time of a single (streaming) addition against the number of vectors in the
   dataset (millions), log scale. A dotted vertical line marks where MH ran out of RAM ("MH reaches 32 GB RAM").
2. **Average time per vector**: bars of the mean bulk time per vector (``add_vectors``, saves and merges included)
   over the steps within MH's RAM limit and beyond it (split at MH's out-of-memory point; see :func:`regime_means`).
3. **Memory used**: against the number of vectors (millions). "MH RAM" and "MH-hybrid RAM" are the memory each
   process owns (anon; the hybrid's page cache, a reclaimable copy of its index, is left out). "MH-hybrid Storage"
   (its index on disk) is a band stacked on its RAM, so the band's top edge is RAM + storage. The horizontal line is
   the RAM budget.

MH (tables in RAM) solid / plain bars, MH-hybrid (tables in an on-disk index) dashed / hatched bars, both in MH's
colour (as in the timings plot). Per-save timings stay in ``saves_<variant>.csv``; they are not plotted.
"""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from soft_hashing_benchmarking.plotting.plot_benchmark_results import get_hex_color_from_shorthand, get_shorthand_name

VARIANTS = ("MultiHashing_200", "MultiHashing_200_index")
OUT_OF_MEMORY_PREFIX = "killed: out of memory"


def is_hybrid(variant: str) -> bool:
    return "_index" in variant


def variant_name(variant: str) -> str:
    """MH / MH-hybrid."""
    return f"{get_shorthand_name(variant)}-hybrid" if is_hybrid(variant) else get_shorthand_name(variant)


def load_results(results_dir: Path) -> dict[str, dict[str, pd.DataFrame]]:
    """Per variant with results: its ``build``, ``steps``, ``saves`` and ``status`` tables (missing ones empty)."""
    results = {}
    for variant in VARIANTS:
        frames = {}
        for kind in ("build", "steps", "saves", "status"):
            path = Path(results_dir) / f"{kind}_{variant}.csv"
            frames[kind] = pd.read_csv(path) if path.exists() else pd.DataFrame()
        if any(not frames[kind].empty for kind in ("build", "steps")):
            results[variant] = frames
    return results


def out_of_memory_vectors(frames: dict[str, pd.DataFrame]) -> int | None:
    """Vectors at which a variant was killed for memory, or None."""
    status = frames["status"]
    if not status.empty and str(status["Status"].iloc[0]).startswith(OUT_OF_MEMORY_PREFIX):
        return int(status["Vectors"].iloc[0])
    return None


def regime_means(results: dict[str, dict[str, pd.DataFrame]], split_vectors: int | None) -> dict[str, tuple]:
    """Per variant: mean ``Amortised ms per Vector`` over steps with ``Vectors <= split_vectors`` (within MH's RAM
    limit) and over the later ones (beyond it). NaN where a variant has no such steps; without a split every step is
    "within"."""
    means = {}
    for variant, frames in results.items():
        steps = frames["steps"]
        if steps.empty:
            means[variant] = (math.nan, math.nan)
            continue
        ms = pd.to_numeric(steps["Amortised ms per Vector"], errors="coerce")
        within = steps["Vectors"] <= split_vectors if split_vectors is not None else pd.Series(True, index=steps.index)
        before, after = ms[within].dropna(), ms[~within].dropna()
        means[variant] = (before.mean() if len(before) else math.nan, after.mean() if len(after) else math.nan)
    return means


def _memory_frame(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    columns = ["Vectors", "Anon GB", "Index Disk GB"]
    parts = [frames[kind][columns] for kind in ("build", "steps") if not frames[kind].empty]
    return pd.concat(parts).sort_values("Vectors") if parts else pd.DataFrame(columns=columns)


def plot_large_scale_hashing(results_dir: Path, memory_max_gb: float | None = None) -> Path:
    """Write ``large_scale_hashing.png`` in ``results_dir``; ``memory_max_gb`` is each variant's RAM budget."""
    results_dir = Path(results_dir)
    results = load_results(results_dir)
    if not results:
        raise FileNotFoundError(f"No large-scale hashing results in {results_dir}.")

    fig, (ax_time, ax_bars, ax_memory) = plt.subplots(1, 3, figsize=(16, 4.8))
    ax_time.set_yscale("log")
    budget = f"{memory_max_gb:g} GB RAM" if memory_max_gb is not None else "its RAM budget"
    mh_limit = next(
        (out_of_memory_vectors(frames) for variant, frames in results.items() if not is_hybrid(variant)), None
    )
    memory_top = memory_max_gb or 0.0

    for variant, frames in results.items():
        colour = get_hex_color_from_shorthand(get_shorthand_name(variant))
        hybrid = is_hybrid(variant)
        name = variant_name(variant)
        steps = frames["steps"]

        # 1: single additions
        if not steps.empty:
            ax_time.plot(steps["Vectors"] / 1e6, steps["Streaming ms Median"], "--s" if hybrid else "-o",
                         color=colour, markersize=4, markerfacecolor="none" if hybrid else colour, label=name)

        # 3: RAM (and the hybrid's storage stacked on it)
        memory = _memory_frame(frames)
        if not memory.empty:
            millions = memory["Vectors"] / 1e6
            ax_memory.plot(millions, memory["Anon GB"], "--" if hybrid else "-", color=colour, label=f"{name} RAM")
            if hybrid:
                top = memory["Anon GB"] + memory["Index Disk GB"]
                ax_memory.fill_between(millions, memory["Anon GB"], top, color=colour, alpha=0.25, linewidth=0,
                                       label=f"{name} Storage")
                memory_top = max(memory_top, float(top.max()))
            else:
                memory_top = max(memory_top, float(memory["Anon GB"].max()))

    if mh_limit is not None:
        ax_time.axvline(mh_limit / 1e6, color="grey", linestyle=":", linewidth=1.2)
        ax_time.text(mh_limit / 1e6, ax_time.get_ylim()[1], f" MH reaches {budget}", va="top", ha="right",
                     fontsize=7, color="grey", rotation=90)
    if memory_max_gb is not None:
        ax_memory.axhline(memory_max_gb, color="grey", linestyle="--", linewidth=1, label="RAM budget")
    ax_memory.set_ylim(0, 1.05 * memory_top if memory_top > 0 else None)

    # 2: average bulk time per vector, within and beyond MH's RAM limit
    means = regime_means(results, mh_limit)
    if mh_limit is not None:
        groups = [f"Within MH's RAM limit\n(≤ {mh_limit / 1e6:.3g} M vectors)", f"Beyond it\n(> {mh_limit / 1e6:.3g} M)"]
    else:
        groups = ["All steps"]
    width = 0.38
    for slot, variant in enumerate(v for v in VARIANTS if v in results):
        colour = get_hex_color_from_shorthand(get_shorthand_name(variant))
        hybrid = is_hybrid(variant)
        for group in range(len(groups)):
            x = group + (slot - 0.5) * width
            value = means[variant][group]
            if math.isnan(value):
                if not hybrid and group == 1:
                    ax_bars.text(x, 0, "MH:\nout of\nmemory", ha="center", va="bottom", fontsize=7, color="grey")
                continue
            ax_bars.bar(x, value, width, color=colour if not hybrid else "none", edgecolor=colour,
                        hatch="//" if hybrid else None, linewidth=1.2,
                        label=variant_name(variant) if group == 0 or math.isnan(means[variant][0]) else None)
            ax_bars.text(x, value, f"{value:.2g} ms", ha="center", va="bottom", fontsize=7)
    ax_bars.set_xticks(range(len(groups)), groups, fontsize=8)
    ax_bars.margins(y=0.15)

    ax_time.set_xlabel("Number of vectors in dataset (millions)")
    ax_time.set_ylabel("Time to add a single vector (ms)")
    ax_time.set_title("Time to add a vector")
    ax_memory.set_xlabel("Number of vectors in dataset (millions)")
    ax_memory.set_ylabel("Memory (GB)")
    ax_memory.set_title("Memory used")
    ax_bars.set_ylabel("ms per vector (bulk add_vectors, saves included)")
    ax_bars.set_title("Average time per vector")
    for ax in (ax_time, ax_memory, ax_bars):
        ax.legend(fontsize=7)
    fig.tight_layout()
    output_path = results_dir / "large_scale_hashing.png"
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path
