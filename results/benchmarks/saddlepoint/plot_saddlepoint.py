"""Plots for the saddlepoint benchmark, read from the lj_data.json files written by run_saddlepoint.py."""

from run_saddlepoint import N_PERTURBATIONS, OUTPUT_DIR, SIZES, STD_DEVS

from soft_hashing_benchmarking.plotting.saddlepoint import (
    plot_q2gi_bars_slides,
    plot_q2gi_lines,
    plot_temp_weighted_interpolation_paths,
)

DPI = 300
LINE_PLOT_STD_DEVS = [1e-5, 1e-4, 1e-3, 1e-2]


def main() -> None:
    results_dirs = sorted(OUTPUT_DIR.glob("saddlepoint_nb_results_*"))
    if not results_dirs:
        raise FileNotFoundError(f"No results in {OUTPUT_DIR}; run run_saddlepoint.py first.")

    for base_dir in results_dirs:
        print(f"Plotting {base_dir.name}")
        for size in SIZES:
            plot_q2gi_bars_slides(
                fig_file_name=f"saddlepoint_q2gi_bars_slides_size_{size}.png",
                working_dir=base_dir, size=size, dpi=DPI, N=N_PERTURBATIONS,
            )
            plot_temp_weighted_interpolation_paths(
                working_dir=base_dir, fig_file_name=f"temp_interpolation_path_size_{size}.png",
                size=size, dpi=DPI, N=N_PERTURBATIONS,
            )
            plot_temp_weighted_interpolation_paths(
                working_dir=base_dir, fig_file_name=f"temp_interpolation_path_size_{size}_zoom.png",
                size=size, dpi=DPI, zoom=True, N=N_PERTURBATIONS,
            )
        plot_q2gi_lines(
            fig_file_name="saddlepoint_q2gi_lines.png",
            working_dir=base_dir, std_devs=LINE_PLOT_STD_DEVS, dpi=DPI, N=N_PERTURBATIONS,
        )


if __name__ == "__main__":
    main()
