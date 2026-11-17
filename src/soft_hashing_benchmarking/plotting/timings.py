"""Plots for the timings benchmark (formerly TimingsBenchmark.plot_results / plot_for_slides)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def short_dda_name(name: str) -> str:
    if "DistanceMatrix" in name:
        return "distance matrix"
    if "Hashing" in name:
        return "multi hash"
    return name


def _uses_quadratic_memory(name: str) -> bool:
    return "DistanceMatrix" in name


def plot_timings_and_memory(
    timings_by_dda: dict[str, dict[int, float]],
    memory_by_dda: dict[str, dict[int, float]],
    output_path: Path,
    timings_error: dict | None = None,
    memory_error: dict | None = None,
    extrapolation_factor: int = 30,
    dpi: int = 300,
) -> None:
    """Two panels: time per structure and memory vs dataset size, with polynomial fits extrapolated
    to ``extrapolation_factor`` x the largest measured size and markers where memory hits 2..1024 GB."""
    fig, (ax_time, ax_mem) = plt.subplots(2, 1, figsize=(10, 10), sharex=True)
    ax_time.set_title("Duplicate Detection Algorithm Timing and Memory Benchmark")
    max_structures = max(max(d.keys()) for d in timings_by_dda.values())
    extrapolate_to = int(max_structures * extrapolation_factor)
    x_extrapolate = np.linspace(0, extrapolate_to, 1000)

    for idx, (name, timings) in enumerate(timings_by_dda.items()):
        sizes, times = list(timings.keys()), list(timings.values())
        yerr = list(timings_error[name].values()) if timings_error else None
        ax_time.errorbar(sizes, times, yerr=yerr, marker="o", linestyle="-", capsize=4, color=f"C{idx}")
        z = np.polyfit(np.array(sizes[1:]), np.array(times[1:]), 2)
        ax_time.plot(x_extrapolate, np.polyval(z, x_extrapolate), linestyle="--", color=f"C{idx}",
                     label=f"{short_dda_name(name)} fit")
        print(f"Time fit for {name}: y = {z[0]:.6e}x^2 + {z[1]:.6e}x + {z[2]:.6e}")
    ax_time.set_ylabel("Average Time to Check Structure (seconds)")
    ax_time.grid(True)

    milestones = []
    for idx, (name, memory) in enumerate(memory_by_dda.items()):
        sizes = list(memory.keys())
        memory_gb = [m / 1e9 for m in memory.values()]
        yerr = [m / 1e9 for m in memory_error[name].values()] if memory_error else None
        ax_mem.errorbar(sizes, memory_gb, yerr=yerr, marker="o", linestyle="-", capsize=4,
                        color=f"C{idx}", label=short_dda_name(name))
        degree = 2 if _uses_quadratic_memory(name) else 1
        z = np.polyfit(np.array(sizes[1:]), np.array(memory_gb[1:]), degree)
        ax_mem.plot(x_extrapolate, np.polyval(z, x_extrapolate), linestyle="--", color=f"C{idx}",
                    label=f"{short_dda_name(name)} fit")
        for i in range(1, 11):
            target_gb = 2**i
            roots = np.roots(np.append(z[:-1], z[-1] - target_gb))
            positive = roots[np.isreal(roots) & (roots.real > 0)].real
            if positive.size:
                milestones.append((positive[0], target_gb))

    if milestones:
        ax_mem.scatter(*zip(*milestones), marker="x", color="black", label="Estimated Memory Milestones")
    ax_mem.set_xlabel("Number of Structures in Database")
    ax_mem.set_ylabel("Memory Usage (GB)")
    ax_mem.set_xlim(0, extrapolate_to)
    ax_mem.set_ylim(0, 100)
    ax_mem.legend(loc="upper left")
    ax_mem.grid(True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def plot_timings_for_slides(
    timings_by_dda: dict[str, dict[int, float]],
    output_path: Path,
    timings_error: dict | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    dpi: int = 300,
) -> None:
    """Presentation version: time per structure vs dataset size only."""
    plt.rcParams.update({"font.size": 18})
    colours = ["#006c66", "#a5b631", "#29485d", "#37947a"]
    fig, ax = plt.subplots(figsize=(12, 6))
    for idx, (name, timings) in enumerate(timings_by_dda.items()):
        sizes, times = list(timings.keys()), list(timings.values())
        colour = colours[idx % len(colours)]
        yerr = list(timings_error[name].values()) if timings_error else None
        ax.plot(sizes, times, marker="o", linestyle="-", linewidth=4, markersize=4, color=colour)
        ax.errorbar(sizes, times, yerr=yerr, marker="o", linestyle="-", capsize=6, elinewidth=3,
                    color=colour, label=short_dda_name(name))
    ax.set_xlabel("Number of Structures in Database", fontsize=16)
    ax.set_ylabel("Average Time to Check Structure (seconds)", fontsize=16)
    ax.legend(loc="upper left")
    if xlim:
        ax.set_xlim(*xlim)
    if ylim:
        ax.set_ylim(*ylim)
    ax.tick_params(axis="both", which="major", labelsize=14)
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
