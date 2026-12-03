"""Plots for the saddlepoint (2GI) benchmark with multi_hash_paper_data's plotting, for each ``output/<descriptor>/``:
  - ``perturbation_magnitude_<m>_size_<n>.png``: Q2GI vs number of perturbed structures (convergence)
  - ``final_q2gi_bar_chart_size_<n>.png``: Q2GI per rattle magnitude, relative q_in/q_out stacked
  - ``cumulative_q2gi_bar_chart_all_sizes.png``: mean Q2GI over sizes, stacked per size
and across descriptors ``output/saddlepoint_mean_q2gi.png``: mean Q2GI over sizes vs rattle magnitude, a panel per
descriptor, a line per DDA (styled like the structure reclustering Q_LJ38 plot), and ``paper_saddlepoint_mean_q2gi.png``
(the same, larger text), ``output/saddlepoint_isomers.png``: a table of the unrattled LxI / ExI per LJ size, and
``output/saddlepoint_cartoon_isomers.png``: the 2GI cartoon (left) beside that table (right).
"""

from pathlib import Path

import matplotlib.pyplot as plt
from run_saddlepoint import OUTPUT_DIR, SIZES

from soft_hashing_benchmarking.common.paths import REPO_ROOT

from soft_hashing_benchmarking.plotting.plot_benchmark_results import (
    plot_bar_chart_for_perturbation_magnitude_change,
    plot_convergence_of_perturbed_structures,
    plot_size_cumulative_bar_chart_for_perturbation_magnitude_change,
)
from soft_hashing_benchmarking.plotting.saddlepoint import (
    CARTOON_ISOMERS_PNG,
    ISOMERS_PNG,
    plot_cartoon_and_isomers,
    plot_isomer_table,
    plot_mean_q2gi,
)

CARTOON_PNG = REPO_ROOT / "latex_files" / "images" / "2gi_cartoon.png"


def parse_csv_name(path: Path) -> tuple[float, int]:
    """``perturbation_magnitude_0.01_size_3.csv`` -> ``(0.01, 3)``."""
    parts = path.stem.split("_")
    return float(parts[2]), int(parts[4])


def main(output_dir: Path = OUTPUT_DIR, sizes: list[int] = SIZES, cartoon: Path = CARTOON_PNG) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Wrote {plot_isomer_table(sizes, output_dir / ISOMERS_PNG)}")
    print(f"Wrote {plot_cartoon_and_isomers(cartoon, output_dir / ISOMERS_PNG, output_dir / CARTOON_ISOMERS_PNG)}")
    descriptor_dirs = sorted(d.parent for d in output_dir.glob("*/size_data.csv"))
    if not descriptor_dirs:
        raise FileNotFoundError(f"No finished results (size_data.csv) in {output_dir}; run run_saddlepoint.py first.")

    for descriptor_dir in descriptor_dirs:
        print(f"Plotting {descriptor_dir.name}")
        csv_paths = sorted(descriptor_dir.glob("perturbation_magnitude_*_size_*.csv"))
        for csv_path in csv_paths:
            plot_convergence_of_perturbed_structures(csv_path)
            plt.close("all")
        parsed = [parse_csv_name(p) for p in csv_paths]
        for size in sorted({size for _, size in parsed}):
            plot_bar_chart_for_perturbation_magnitude_change(descriptor_dir, size)
            plt.close("all")
        plot_size_cumulative_bar_chart_for_perturbation_magnitude_change(
            descriptor_dir, sorted({magnitude for magnitude, _ in parsed})
        )
        plt.close("all")
    print(f"Wrote {plot_mean_q2gi(output_dir)}")
    print(f"Wrote {plot_mean_q2gi(output_dir, paper=True)}")


if __name__ == "__main__":
    main()
