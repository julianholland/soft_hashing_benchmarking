"""Plots for the saddlepoint benchmark, read from the lj_data.json files written by run_saddlepoint.py."""

from pathlib import Path

from run_saddlepoint import N_PERTURBATIONS, OUTPUT_DIR, SIZES

from soft_hashing_benchmarking.plotting.saddlepoint import (
    plot_q2gi_bars_slides,
    plot_q2gi_lines,
    plot_temp_weighted_interpolation_paths,
)

DPI = 300
LINE_PLOT_STD_DEVS = [1e-5, 1e-4, 1e-3, 1e-2]


def main(
    output_dir: Path = OUTPUT_DIR,
    sizes: list[int] = SIZES,
    line_std_devs: list[float] = LINE_PLOT_STD_DEVS,
    n_perturbations: int = N_PERTURBATIONS,
) -> None:
    results_dirs = sorted(Path(output_dir).glob("saddlepoint_nb_results_*"))
    if not results_dirs:
        raise FileNotFoundError(f"No results in {output_dir}; run run_saddlepoint.py first.")

    for base_dir in results_dirs:
        print(f"Plotting {base_dir.name}")
        for size in sizes:
            plot_q2gi_bars_slides(
                fig_file_name=f"saddlepoint_q2gi_bars_slides_size_{size}.png",
                working_dir=base_dir, size=size, dpi=DPI, N=n_perturbations,
            )
            plot_temp_weighted_interpolation_paths(
                working_dir=base_dir, fig_file_name=f"temp_interpolation_path_size_{size}.png",
                size=size, dpi=DPI, N=n_perturbations,
            )
            plot_temp_weighted_interpolation_paths(
                working_dir=base_dir, fig_file_name=f"temp_interpolation_path_size_{size}_zoom.png",
                size=size, dpi=DPI, zoom=True, N=n_perturbations,
            )
        plot_q2gi_lines(
            fig_file_name="saddlepoint_q2gi_lines.png",
            working_dir=base_dir, std_devs=line_std_devs, dpi=DPI, N=n_perturbations,
        )


if __name__ == "__main__":
    main()
