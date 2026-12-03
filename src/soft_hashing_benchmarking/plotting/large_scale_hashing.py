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

``paper_large_scale_hashing.png``: panels 1 and 3 only, with much larger text (``PAPER_FONT_SIZE``).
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


def _mh_limit(results: dict[str, dict[str, pd.DataFrame]]) -> int | None:
    """Vectors at which in-memory MH ran out of RAM, or None."""
    return next((out_of_memory_vectors(frames) for variant, frames in results.items() if not is_hybrid(variant)), None)


def _budget_label(memory_max_gb: float | None) -> str:
    return f"{memory_max_gb:g} GB RAM" if memory_max_gb is not None else "its RAM budget"


def draw_time_panel(ax, results, memory_max_gb: float | None, annotation_size: float = 7, marker_size: float = 4):
    """Panel 1: median single-addition time against vectors (millions), log y, with MH's out-of-memory line."""
    ax.set_yscale("log")
    for variant, frames in results.items():
        steps = frames["steps"]
        if steps.empty:
            continue
        colour = get_hex_color_from_shorthand(get_shorthand_name(variant))
        hybrid = is_hybrid(variant)
        ax.plot(steps["Vectors"] / 1e6, steps["Streaming ms Median"], "--s" if hybrid else "-o", color=colour,
                markersize=marker_size, markerfacecolor="none" if hybrid else colour, label=variant_name(variant))
    mh_limit = _mh_limit(results)
    if mh_limit is not None:
        ax.axvline(mh_limit / 1e6, color="grey", linestyle=":", linewidth=1.2)
        ax.text(mh_limit / 1e6, ax.get_ylim()[1], f" MH reaches {_budget_label(memory_max_gb)}", va="top",
                ha="right", fontsize=annotation_size, color="grey", rotation=90)
    ax.set_xlabel("Number of vectors in dataset (millions)")
    ax.set_ylabel("Time to add a single vector (ms)")


def draw_memory_panel(ax, results, memory_max_gb: float | None, line_width: float | None = None):
    """Panel 3: RAM per variant against vectors (millions), the hybrid's storage stacked on it, and the RAM budget."""
    memory_top = memory_max_gb or 0.0
    for variant, frames in results.items():
        memory = _memory_frame(frames)
        if memory.empty:
            continue
        colour = get_hex_color_from_shorthand(get_shorthand_name(variant))
        hybrid = is_hybrid(variant)
        name = variant_name(variant)
        millions = memory["Vectors"] / 1e6
        ax.plot(millions, memory["Anon GB"], "--" if hybrid else "-", color=colour, linewidth=line_width,
                label=f"{name} RAM")
        if hybrid:
            top = memory["Anon GB"] + memory["Index Disk GB"]
            ax.fill_between(millions, memory["Anon GB"], top, color=colour, alpha=0.25, linewidth=0,
                            label=f"{name} Storage")
            memory_top = max(memory_top, float(top.max()))
        else:
            memory_top = max(memory_top, float(memory["Anon GB"].max()))
    if memory_max_gb is not None:
        ax.axhline(memory_max_gb, color="grey", linestyle="--", linewidth=1, label="RAM budget")
    ax.set_ylim(0, 1.05 * memory_top if memory_top > 0 else None)
    ax.set_xlabel("Number of vectors in dataset (millions)")
    ax.set_ylabel("Memory (GB)")


def draw_bars_panel(ax, results, annotation_size: float = 7, tick_size: float | None = 8,
                    ylabel: str = "ms per vector (bulk add_vectors, saves included)"):
    """Panel 2: mean bulk time per vector within and beyond MH's RAM limit (MH filled, MH-hybrid hatched)."""
    mh_limit = _mh_limit(results)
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
                    ax.text(x, 0, "MH:\nout of\nmemory", ha="center", va="bottom", fontsize=annotation_size,
                            color="grey")
                continue
            ax.bar(x, value, width, color=colour if not hybrid else "none", edgecolor=colour,
                   hatch="//" if hybrid else None, linewidth=1.2,
                   label=variant_name(variant) if group == 0 or math.isnan(means[variant][0]) else None)
            ax.text(x, value, f"{value:.2g} ms", ha="center", va="bottom", fontsize=annotation_size)
    ax.set_xticks(range(len(groups)), groups, fontsize=tick_size)
    ax.margins(y=0.15)
    ax.set_ylabel(ylabel)


def plot_large_scale_hashing(results_dir: Path, memory_max_gb: float | None = None) -> Path:
    """Write ``large_scale_hashing.png`` in ``results_dir``; ``memory_max_gb`` is each variant's RAM budget."""
    results_dir = Path(results_dir)
    results = load_results(results_dir)
    if not results:
        raise FileNotFoundError(f"No large-scale hashing results in {results_dir}.")

    fig, (ax_time, ax_bars, ax_memory) = plt.subplots(1, 3, figsize=(16, 4.8))
    draw_time_panel(ax_time, results, memory_max_gb)
    draw_bars_panel(ax_bars, results)
    draw_memory_panel(ax_memory, results, memory_max_gb)

    ax_time.set_title("Time to add a vector")
    ax_memory.set_title("Memory used")
    ax_bars.set_title("Average time per vector")
    for ax in (ax_time, ax_memory, ax_bars):
        ax.legend(fontsize=7)
    fig.tight_layout()
    output_path = results_dir / "large_scale_hashing.png"
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


PAPER_FONT_SIZE = 24


def plot_paper_large_scale_hashing(results_dir: Path, memory_max_gb: float | None = None) -> Path:
    """Write ``paper_large_scale_hashing.png`` in ``results_dir``: only the time-to-add and memory panels of
    ``large_scale_hashing.png``, with much larger text (``PAPER_FONT_SIZE``) and thicker lines."""
    results_dir = Path(results_dir)
    results = load_results(results_dir)
    if not results:
        raise FileNotFoundError(f"No large-scale hashing results in {results_dir}.")
    style = {"font.size": PAPER_FONT_SIZE, "legend.fontsize": PAPER_FONT_SIZE - 3, "lines.linewidth": 2.5}
    with plt.rc_context(style):
        fig, (ax_time, ax_memory) = plt.subplots(1, 2, figsize=(16, 7.5))
        draw_time_panel(ax_time, results, memory_max_gb, annotation_size=PAPER_FONT_SIZE - 4, marker_size=7)
        draw_memory_panel(ax_memory, results, memory_max_gb)
        ax_time.set_title("Time to add a vector")
        ax_memory.set_title("Memory used")
        ax_time.legend(loc="lower right")
        ax_memory.legend(loc="upper left")  # the free corner above MH's RAM, clear of the budget line
        fig.tight_layout()
        output_path = results_dir / "paper_large_scale_hashing.png"
        fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path
