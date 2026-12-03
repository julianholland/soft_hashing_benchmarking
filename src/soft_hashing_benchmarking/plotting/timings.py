"""Timings and memory plot, three panels side by side.

1. multi_hash_paper_data's ``plot_timings_addition`` (mean +/- std over seeds of the time to add one vector against
   dataset size, in milliseconds here instead of the paper's seconds).
2. "Average time to create dataset": a bar per DDA of the total time to add all vectors (sum over batches of
   per-vector time x batch size), mean over seeds with the standard deviation as error bars.
3. multi_hash_paper_data's ``plot_memory_addition`` (mean +/- std over seeds of the memory used, GB).

The paper functions draw on the current pyplot figure and cannot share one, so panels 1 and 3 are redrawn here on
explicit axes.

``plot_timings_and_memory(..., include_hybrid=...)`` draws the figure with or without MH-hybrid:
``timings_and_memory_addition_hybrid.png`` / ``timings_and_memory_addition.png``. ``paper=True`` writes the same
figure with much larger text as ``paper_timings_and_memory_addition[_hybrid].png``.

Reads the paper CSV layout ``<label>_timings_and_memory_addition_<seed>.csv`` (``Number of Structures``,
``Average Time per Vector``) and uses the paper's SH/MH/DM palette. MH-hybrid (``MultiHashing_200_index``: MultiHashing
with its hash tables in an on-disk storage index) is drawn in MH's colour, dashed line and striped bar.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from soft_hashing_benchmarking.plotting.plot_benchmark_results import get_hex_color_from_shorthand, get_shorthand_name

# SH, MH, MH-hybrid, DM. ``MultiHashing_200_`` + ``timings...`` never matches the ``_index`` files, so the globs stay apart.
LABELS = ("MultiHashing_1", "MultiHashing_200", "MultiHashing_200_index", "DistanceMatrix")
HYBRID_SUFFIX = "_index"


def display_name(label: str) -> str:
    """SH / MH / DM, or MH-hybrid for the storage-index MultiHashing."""
    shorthand = get_shorthand_name(label)
    return f"{shorthand}-hybrid" if label.endswith(HYBRID_SUFFIX) else shorthand


def load_timings(results_dir: Path, labels: tuple[str, ...] = LABELS) -> dict[str, list[pd.DataFrame]]:
    """Per DDA label, one DataFrame per seed (labels without CSVs are left out)."""
    runs = {}
    for label in labels:
        files = sorted(Path(results_dir).glob(f"{label}_timings_and_memory_addition_*.csv"))
        if files:
            runs[label] = [pd.read_csv(file) for file in files]
    return runs


def dataset_creation_time(df: pd.DataFrame) -> float:
    """Total seconds to add every vector of one run: per-vector time of each batch x the batch size."""
    sizes = df["Number of Structures"].to_numpy()
    batch_sizes = np.diff(sizes, prepend=0)
    return float(np.sum(df["Average Time per Vector"].to_numpy() * batch_sizes))


def _mean_std(dfs: list[pd.DataFrame], column: str) -> tuple[np.ndarray, np.ndarray]:
    values = np.array([df[column].to_numpy() for df in dfs])
    return values.mean(axis=0), values.std(axis=0)


PAPER_FONT_SIZE = 24
PAPER_STYLE = {"font.size": PAPER_FONT_SIZE, "axes.titlesize": PAPER_FONT_SIZE, "legend.fontsize": PAPER_FONT_SIZE - 3,
               "lines.linewidth": 2.5}


def output_name(include_hybrid: bool, paper: bool = False) -> str:
    return ("paper_" if paper else "") + "timings_and_memory_addition" + ("_hybrid" if include_hybrid else "") + ".png"


def plot_timings_and_memory(results_dir: Path, include_hybrid: bool = True, paper: bool = False) -> Path:
    """Write ``timings_and_memory_addition[_hybrid].png``: addition timings, dataset-creation bars, memory usage.
    Without ``include_hybrid``, MH-hybrid is left out (SH, MH, DM only). ``paper``: the same three panels with much
    larger text (``PAPER_STYLE``), saved as ``paper_timings_and_memory_addition[_hybrid].png``."""
    with plt.rc_context(PAPER_STYLE if paper else {}):
        return _plot_timings_and_memory(Path(results_dir), include_hybrid, paper)


def _plot_timings_and_memory(results_dir: Path, include_hybrid: bool, paper: bool) -> Path:
    labels = LABELS if include_hybrid else tuple(label for label in LABELS if not label.endswith(HYBRID_SUFFIX))
    runs = load_timings(results_dir, labels)
    if not runs:
        raise FileNotFoundError(f"No timings CSVs in {results_dir}.")

    fig, (ax_line, ax_bar, ax_memory) = plt.subplots(1, 3, figsize=(24, 8) if paper else (15, 4.2),
                                                     gridspec_kw={"width_ratios": [2, 1, 2]})
    names, means, stds, colours, hybrid = [], [], [], [], []
    for label, dfs in runs.items():
        colour = get_hex_color_from_shorthand(get_shorthand_name(label))
        is_hybrid = label.endswith(HYBRID_SUFFIX)
        linestyle = "--" if is_hybrid else "-"
        sizes = dfs[0]["Number of Structures"].to_numpy()

        # 1: time to add one vector
        mean, std = _mean_std(dfs, "Average Time per Vector")
        mean, std = mean * 1e3, std * 1e3  # milliseconds
        ax_line.plot(sizes, mean, label=display_name(label), color=colour, linestyle=linestyle)
        ax_line.fill_between(sizes, mean - std, mean + std, alpha=0.2, color=colour)

        # 2: total time to create the dataset
        totals = [dataset_creation_time(df) for df in dfs]
        names.append(display_name(label))
        means.append(np.mean(totals))
        stds.append(np.std(totals))
        colours.append(colour)
        hybrid.append(is_hybrid)

        # 3: memory (the paper's plot_memory_addition, on this axis and with MH-hybrid)
        mean, std = _mean_std(dfs, "Memory Usage (Bytes)")
        mean, std = mean / 1024**3, std / 1024**3
        ax_memory.plot(sizes, mean, label=display_name(label), color=colour, linestyle=linestyle)
        ax_memory.fill_between(sizes, mean - std, mean + std, alpha=0.2, color=colour)

    ax_line.set_xlabel("Number of Vectors in Dataset")
    ax_line.set_ylabel("Time to add Vector (ms)")
    ax_line.set_title("Addition to Dataset Timings")
    ax_line.legend()

    n_vectors = int(next(iter(runs.values()))[0]["Number of Structures"].max())
    bars = ax_bar.bar(names, means, yerr=stds, color=colours, capsize=4,
                      error_kw={"ecolor": "black", "elinewidth": 1.2, "capthick": 1.2})
    for bar, is_hybrid in zip(bars, hybrid):
        if is_hybrid:  # striped: MH's colour with white stripes
            bar.set_hatch("///")
            bar.set_hatchcolor("white")
            bar.set_edgecolor(bar.get_facecolor())
    ax_bar.set_ylabel(f"Time to add {n_vectors} vectors" + ("\n" if paper else " ") + "(seconds)")
    ax_bar.set_title("Average time to create dataset")

    ax_memory.set_xlabel("Number of Vectors in Dataset")
    ax_memory.set_ylabel("Memory Usage (GB)")
    ax_memory.set_title("Addition to Dataset Memory Usage")
    ax_memory.legend()

    fig.tight_layout()
    output_path = results_dir / output_name(include_hybrid, paper)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path
