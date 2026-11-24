"""Timings plot with a dataset-creation panel.

Left: multi_hash_paper_data's ``plot_timings_addition`` panel (mean +/- std over seeds of the time to add one vector
against dataset size, in milliseconds here instead of the paper's seconds), redrawn here on an explicit axis because
the paper function draws on the current pyplot figure and cannot take a second panel. Right: "Average time to create dataset", a bar per DDA of the total time to
add all vectors (sum over batches of per-vector time x batch size), mean over seeds with the standard deviation as
error bars.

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


def load_timings(results_dir: Path) -> dict[str, list[pd.DataFrame]]:
    """Per DDA label, one DataFrame per seed (labels without CSVs are left out)."""
    runs = {}
    for label in LABELS:
        files = sorted(Path(results_dir).glob(f"{label}_timings_and_memory_addition_*.csv"))
        if files:
            runs[label] = [pd.read_csv(file) for file in files]
    return runs


def dataset_creation_time(df: pd.DataFrame) -> float:
    """Total seconds to add every vector of one run: per-vector time of each batch x the batch size."""
    sizes = df["Number of Structures"].to_numpy()
    batch_sizes = np.diff(sizes, prepend=0)
    return float(np.sum(df["Average Time per Vector"].to_numpy() * batch_sizes))


def plot_timings_with_dataset_time(results_dir: Path) -> Path:
    """Write ``timings_addition.png``: the paper's addition-timing curve plus the dataset-creation bar panel."""
    results_dir = Path(results_dir)
    runs = load_timings(results_dir)
    if not runs:
        raise FileNotFoundError(f"No timings CSVs in {results_dir}.")

    fig, (ax_line, ax_bar) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [2, 1]})
    names, means, stds, colours, hybrid = [], [], [], [], []
    for label, dfs in runs.items():
        colour = get_hex_color_from_shorthand(get_shorthand_name(label))
        is_hybrid = label.endswith(HYBRID_SUFFIX)
        sizes = dfs[0]["Number of Structures"].to_numpy()
        per_vector = np.array([df["Average Time per Vector"].to_numpy() for df in dfs])
        mean, std = per_vector.mean(axis=0) * 1e3, per_vector.std(axis=0) * 1e3  # milliseconds
        ax_line.plot(sizes, mean, label=display_name(label), color=colour, linestyle="--" if is_hybrid else "-")
        ax_line.fill_between(sizes, mean - std, mean + std, alpha=0.2, color=colour)

        totals = [dataset_creation_time(df) for df in dfs]
        names.append(display_name(label))
        means.append(np.mean(totals))
        stds.append(np.std(totals))
        colours.append(colour)
        hybrid.append(is_hybrid)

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
    ax_bar.set_ylabel(f"Time to add {n_vectors} vectors (seconds)")
    ax_bar.set_title("Average time to create dataset")

    fig.tight_layout()
    output_path = results_dir / "timings_addition.png"
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path
