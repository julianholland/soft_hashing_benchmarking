import enum

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import polars as pl
from pathlib import Path
import numpy as np


def get_hex_color_from_shorthand(shorthand: str) -> str:
    if shorthand == "SH":
        return "#004C97"
    elif shorthand == "MH":
        return "#E87722"
    elif shorthand == "DM":
        return "#009B77"
    else:
        raise ValueError(f"Unknown shorthand: {shorthand}")


def get_shorthand_name(dda_string):
    if "MultiHashing" in dda_string:
        split_string = dda_string.split("_")
        if  "1" in split_string:
            return "SH"
        else:
            return "MH"
    elif "DistanceMatrix" in dda_string:
        return "DM"
    else:
        raise ValueError(f"Unknown DDA string: {dda_string}")


def get_hex_alpha_color(color_hex, alpha):
    return color_hex + format(int(alpha * 255), "02x")


def plot_convergence_of_perturbed_structures(results_file_path: Path):
    df = pl.read_csv(results_file_path)
    fig, ax = plt.subplots(dpi=300, figsize=(6, 4))
    ax.plot(df["number_of_perturbed_structures"], df["mh_q2gi"], label="MH Q_2GI")
    ax.plot(df["number_of_perturbed_structures"], df["sh_q2gi"], label="SH Q_2GI")
    ax.plot(df["number_of_perturbed_structures"], df["dm_q2gi"], label="DM Q_2GI")

    ax.fill_between(
        df["number_of_perturbed_structures"],
        df["mh_q2gi"] - df["mh_q2gi_std_dev"],
        df["mh_q2gi"] + df["mh_q2gi_std_dev"],
        alpha=0.2,
    )
    ax.fill_between(
        df["number_of_perturbed_structures"],
        df["sh_q2gi"] - df["sh_q2gi_std_dev"],
        df["sh_q2gi"] + df["sh_q2gi_std_dev"],
        alpha=0.2,
    )
    ax.set_xlabel("Number of Perturbed Structures")
    ax.set_ylabel("Q_2GI")

    ax2 = ax.twinx()
    ax2.set_xlabel("Number of Perturbed Structures")
    ax2.set_ylabel("Standard Deviation of Position Along x-axis")
    ax2.plot(
        df["number_of_perturbed_structures"],
        df["std_dev of position along x-axis"],
        label="Std Dev of Position Along x-axis",
        linestyle="--",
        color="green",
    )

    ax.legend()
    ax2.legend(loc="upper left", bbox_to_anchor=(0.3, 1.1), borderaxespad=0)

    fig.subplots_adjust(top=0.85, right=0.85)
    fig.savefig(results_file_path.parent / f"{results_file_path.stem}.png")


def plot_convergence_of_multi_hash_perturbations(results_file_path: Path):
    df = pl.read_csv(results_file_path)
    fig, ax = plt.subplots(dpi=300, figsize=(6, 4))
    ax.plot(df["multi_hash_perturbations"], df["mh_q2gi"], label="MH Q_2GI")
    ax.set_xlabel("Number of Multi-Hash Perturbations")
    ax.set_ylabel("Q_2GI")

    ax2 = ax.twinx()
    ax2.set_xlabel("Number of Multi-Hash Perturbations")

    fig.subplots_adjust(top=0.85, right=0.85)
    fig.savefig(results_file_path.parent / f"{results_file_path.stem}.png")


def plot_all_convergence_of_multi_hash_perturbations(
    results_dir_path: Path,
    size: int,
    perturbation_magnitude_list: list,
    pdr_method: str = "average",
):
    fig, ax = plt.subplots(dpi=300, figsize=(6, 4))
    all_files_of_size = list(results_dir_path.glob(f"*_{size}.csv"))

    for j in perturbation_magnitude_list:
        matching_files = [file for file in all_files_of_size if str(j) in file.stem]
        if not matching_files:
            continue

        combined_df = pl.concat(
            [
                pl.read_csv(file).select(["multi_hash_perturbations", "mh_q2gi"])
                for file in matching_files
            ],
            how="vertical",
        )

        averaged_df = (
            combined_df.group_by("multi_hash_perturbations")
            .agg(
                pl.col("mh_q2gi").mean().alias("mean_mh_q2gi"),
                pl.col("mh_q2gi").std().alias("std_mh_q2gi"),
            )
            .sort("multi_hash_perturbations")
        )

        ax.plot(
            averaged_df["multi_hash_perturbations"],
            averaged_df["mean_mh_q2gi"],
            label=str(j),
        )
        ax.fill_between(
            averaged_df["multi_hash_perturbations"],
            averaged_df["mean_mh_q2gi"] - averaged_df["std_mh_q2gi"],
            averaged_df["mean_mh_q2gi"] + averaged_df["std_mh_q2gi"],
            alpha=0.2,
        )

    ax.legend(title="Tolerance Tuning Perturbation Magnitude")
    ax.set_xlabel("Number of Multi-Hash Perturbations")
    ax.set_ylabel("Q_2GI")
    ax.set_title(f"Size {size} with {pdr_method} PDR Method")
    fig.savefig(results_dir_path / f"all_multi_hash_convergence_size_{size}.png")


def plot_bar_chart_for_perturbation_magnitude_change(results_dir: Path, size: int):
    all_files_of_size = list(results_dir.glob(f"*_{size}.csv"))
    perturbation_magnitude_to_q2gi = {}

    for file in all_files_of_size:
        perturbation_magnitude_str = file.stem.split("_")[2]
        perturbation_magnitude = float(perturbation_magnitude_str)
        df = pl.read_csv(file)
        sh_q2gi = df["sh_q2gi"].tail(1).item()
        sh_qin = df["sh_q_in"].tail(1).item()
        sh_qout = df["sh_q_out"].tail(1).item()
        sh_q2gi_std_dev = df["sh_q2gi_std_dev"].tail(1).item()

        mh_q2gi = df["mh_q2gi"].tail(1).item()
        mh_qin = df["mh_q_in"].tail(1).item()
        mh_qout = df["mh_q_out"].tail(1).item()
        mh_q2gi_std_dev = df["mh_q2gi_std_dev"].tail(1).item()

        dm_q2gi = df["dm_q2gi"].tail(1).item()
        dm_qin = df["dm_q_in"].tail(1).item()
        dm_qout = df["dm_q_out"].tail(1).item()

        temperature = df["temperature"].tail(1).item()

        perturbation_magnitude_to_q2gi[perturbation_magnitude] = [
            sh_q2gi,
            sh_qin,
            sh_qout,
            sh_q2gi_std_dev,
            mh_q2gi,
            mh_qin,
            mh_qout,
            mh_q2gi_std_dev,
            dm_q2gi,
            dm_qin,
            dm_qout,
            temperature,
        ]

    sorted_perturbations = sorted(perturbation_magnitude_to_q2gi.keys())

    sh_values = [perturbation_magnitude_to_q2gi[pm][0] for pm in sorted_perturbations]
    sh_qin_values = [
        perturbation_magnitude_to_q2gi[pm][1] for pm in sorted_perturbations
    ]
    sh_qout_values = [
        perturbation_magnitude_to_q2gi[pm][2] for pm in sorted_perturbations
    ]
    sh_q2gi_std_dev_values = [
        perturbation_magnitude_to_q2gi[pm][3] for pm in sorted_perturbations
    ]

    mh_values = [perturbation_magnitude_to_q2gi[pm][4] for pm in sorted_perturbations]
    mh_qin_values = [
        perturbation_magnitude_to_q2gi[pm][5] for pm in sorted_perturbations
    ]
    mh_qout_values = [
        perturbation_magnitude_to_q2gi[pm][6] for pm in sorted_perturbations
    ]
    mh_q2gi_std_dev_values = [
        perturbation_magnitude_to_q2gi[pm][7] for pm in sorted_perturbations
    ]

    dm_values = [perturbation_magnitude_to_q2gi[pm][8] for pm in sorted_perturbations]
    dm_qin_values = [
        perturbation_magnitude_to_q2gi[pm][9] for pm in sorted_perturbations
    ]
    dm_qout_values = [
        perturbation_magnitude_to_q2gi[pm][10] for pm in sorted_perturbations
    ]
    temperature_values = [
        perturbation_magnitude_to_q2gi[pm][11] for pm in sorted_perturbations
    ]

    x = np.arange(len(sorted_perturbations))
    width = 0.25

    err_style = {
        "ecolor": "black",
        "elinewidth": 1.2,
        "capthick": 1.2,
        "capsize": 4,
    }

    fig, ax = plt.subplots(dpi=300, figsize=(6, 4))

    def get_relative_qin_qout_values(qin_values, qout_values, q2gi_values):
        relative_qin_values = [
            (qin / (qin + qout)) * q2gi
            for qin, qout, q2gi in zip(qin_values, qout_values, q2gi_values)
        ]
        relative_qout_values = [
            (qout / (qin + qout)) * q2gi
            for qin, qout, q2gi in zip(qin_values, qout_values, q2gi_values)
        ]
        return relative_qin_values, relative_qout_values

    relative_sh_qin_values, relative_sh_qout_values = get_relative_qin_qout_values(
        sh_qin_values, sh_qout_values, sh_values
    )
    relative_mh_qin_values, relative_mh_qout_values = get_relative_qin_qout_values(
        mh_qin_values, mh_qout_values, mh_values
    )
    relative_dm_qin_values, relative_dm_qout_values = get_relative_qin_qout_values(
        dm_qin_values, dm_qout_values, dm_values
    )
    print(relative_sh_qin_values, relative_sh_qout_values)

    ax.bar(
        x - width,
        sh_values,
        width=width,
        yerr=sh_q2gi_std_dev_values,
        error_kw=err_style,
        color="#FFFFFF",
    )
    ax.bar(
        x - width,
        relative_sh_qin_values,
        width=width,
        color=get_hex_color_from_shorthand("SH"),
        label=R"SH $q_{{in}}$",
    )
    ax.bar(
        x - width,
        relative_sh_qout_values,
        width=width,
        bottom=relative_sh_qin_values,
        color=get_hex_alpha_color(get_hex_color_from_shorthand("SH"), 0.5),
        label=r"SH $q_{{out}}$",
    )

    ax.bar(
        x,
        mh_values,
        width=width,
        yerr=mh_q2gi_std_dev_values,
        error_kw=err_style,
        color="#FFFFFF",
    )
    ax.bar(
        x,
        relative_mh_qin_values,
        width=width,
        color=get_hex_color_from_shorthand("MH"),
        label=r"MH $q_{{in}}$",
    )
    ax.bar(
        x,
        relative_mh_qout_values,
        width=width,
        bottom=relative_mh_qin_values,
        color=get_hex_alpha_color(get_hex_color_from_shorthand("MH"), 0.5),
        label=r"MH $q_{{out}}$",
    )
    # ax.bar(x - width, sh_qout_values, width=width, bottom=sh_qout_values, label="SH")
    # ax.bar(x, mh_qout_values, width=width, bottom=mh_qin_values, label="MH")
    # ax.bar(x + width, dm_qout_values, width=width, bottom=dm_qin_values, label="DM")

    ax.bar(x + width, dm_values, width=width, color="#FFFFFF")
    ax.bar(
        x + width,
        relative_dm_qin_values,
        width=width,
        color=get_hex_color_from_shorthand("DM"),
        label=r"DM $q_{{in}}$",
    )
    ax.bar(
        x + width,
        relative_dm_qout_values,
        width=width,
        bottom=relative_dm_qin_values,
        color=get_hex_alpha_color(get_hex_color_from_shorthand("DM"), 0.5),
        label=r"DM $q_{{out}}$",
    )

    def _format_temp_label(t: float) -> str:
        # scientific notation if value has more than 5 digits (>= 100000 in magnitude)
        return f"{t:.1e}" if abs(t) >= 1e5 else f"{t:.1f}"

    ax_top = ax.twiny()
    ax_top.set_xlim(ax.get_xlim())
    ax_top.set_xticks(x)
    ax_top.set_xticklabels([_format_temp_label(t) for t in temperature_values])
    ax_top.tick_params(axis="x", labelsize=8)
    ax_top.set_xlabel("Lennard-Jones Temperature (K)")

    ax.set_xticks(x)
    ax.set_xticklabels([str(pm) for pm in sorted_perturbations])
    ax.set_xlabel(r"Rattle Magnitude ($\sigma$)")
    ax.set_ylabel(r"$Q_{{2GI}}$")
    # ax.set_title(f"Size {size}")

    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", borderaxespad=0.0)

    fig.tight_layout()
    fig.savefig(
        results_dir / f"final_q2gi_bar_chart_size_{size}.png",
        bbox_inches="tight",
    )


def plot_size_cumulative_bar_chart_for_perturbation_magnitude_change(
    results_dir: Path, perturbation_magnitudes: list
):
    perturbation_magnitudes = sorted(perturbation_magnitudes, reverse=False)
    df = pl.read_csv(Path(results_dir, "size_data.csv"))
    df = df.sort("size")
    fig, ax = plt.subplots(dpi=300, figsize=(6, 4))
    x = np.arange(len(perturbation_magnitudes))
    width = 0.25

    means = df.mean().to_dict(as_series=False)
    print(means)
    cum_dict = {
        j: {i: 0 for i in perturbation_magnitudes}
        for j in ["sh_q2gi", "mh_q2gi", "dm_q2gi"]
    }

    for s in ["SH", "MH", "DM"]:
        ax.bar(
            x,
            [0 for y in perturbation_magnitudes],
            width=width,
            color=get_hex_color_from_shorthand(s),
            label=s,
        )

    sizes = df["size"].to_list()
    n_sizes = len(sizes)
    for i, size in enumerate(sizes):
        sh_values = [df[f"sh_q2gi {j}"][i] / n_sizes for j in perturbation_magnitudes]
        ax.bar(
            x - width,
            sh_values,
            width=width,
            color=get_hex_alpha_color(
                get_hex_color_from_shorthand("SH"), (i + 1) / len(df)
            ),
            bottom=[cum_dict["sh_q2gi"][y] for y in perturbation_magnitudes],
        )
        cum_dict["sh_q2gi"] = {
            y: cum_dict["sh_q2gi"][y] + sh_values[j]
            for j, y in enumerate(perturbation_magnitudes)
        }
        mh_values = [df[f"mh_q2gi {j}"][i] / n_sizes for j in perturbation_magnitudes]
        ax.bar(
            x,
            mh_values,
            width=width,
            color=get_hex_alpha_color(
                get_hex_color_from_shorthand("MH"), (i + 1) / len(df)
            ),
            bottom=[cum_dict["mh_q2gi"][y] for y in perturbation_magnitudes],
        )
        cum_dict["mh_q2gi"] = {
            y: cum_dict["mh_q2gi"][y] + mh_values[j]
            for j, y in enumerate(perturbation_magnitudes)
        }
        dm_values = [df[f"dm_q2gi {j}"][i] / n_sizes for j in perturbation_magnitudes]
        ax.bar(
            x + width,
            dm_values,
            width=width,
            color=get_hex_alpha_color(
                get_hex_color_from_shorthand("DM"), (i + 1) / len(df)
            ),
            bottom=[cum_dict["dm_q2gi"][y] for y in perturbation_magnitudes],
        )
        cum_dict["dm_q2gi"] = {
            y: cum_dict["dm_q2gi"][y] + dm_values[j]
            for j, y in enumerate(perturbation_magnitudes)
        }
        # ax.bar(x, [df[f"mh_q2gi {y}"][size][0]/len(df) for y in perturbation_magnitudes], width=width, label="MH Q_2GI", bottom=[cum_dict['mh_q2gi'][y] for y in perturbation_magnitudes])
        # ax.bar(x + width, [df[f"dm_q2gi {y}"][size][0]/len(df) for y in perturbation_magnitudes], width=width, label="DM Q_2GI", bottom=[cum_dict['dm_q2gi'][y] for y in perturbation_magnitudes])

    ax.set_xticks(x)
    ax.set_xticklabels([str(pm) for pm in perturbation_magnitudes])

    ax.set_yticks(np.round(np.arange(0, 1.1, 1 / n_sizes), 2))
    ax.set_xlabel(r"Rattle Magnitude ($\sigma$)")
    ax.set_ylabel(r"$\mu Q_{2GI}$")

    ax.grid(axis="y", linestyle="--", alpha=0.7)
    handles_main, labels_main = ax.get_legend_handles_labels()
    main_legend = ax.legend(
        handles_main,
        labels_main,
        title=r"$Q_{2GI}$",
        loc="upper left",
        bbox_to_anchor=(1.02, 1.00),
    )
    ax.add_artist(main_legend)

    size_handles = []
    reverse_sizes = sizes[::-1]
    for i, size in enumerate(reverse_sizes):
        alpha = 0.25 + 0.65 * ((n_sizes - i) / n_sizes)
        size_handles.append(
            Patch(facecolor=(0, 0, 0, alpha), edgecolor="none", label=f"{size}")
        )

    ax.legend(
        handles=size_handles,
        title="LJ cluster size",
        loc="upper left",
        bbox_to_anchor=(1.02, 0.7),
        frameon=True,
    )

    fig.tight_layout()
    fig.savefig(
        results_dir / "cumulative_q2gi_bar_chart_all_sizes.png",
        bbox_inches="tight",
    )


def plot_tolerance_probe(
    file_path: Path,
):
    df = pl.read_csv(file_path)
    plt.clf()
    plt.plot(df["Tolerance"], df["Unique Structures"], label="Unique Structures")
    plt.plot(df["Tolerance"], df["New Eliminations"], label="New Eliminations")
    plt.xlabel("Tolerance")
    plt.ylabel("Count")
    plt.title("Tolerance Probe Results")
    plt.legend()
    plt.savefig(file_path.parent / f"{file_path.stem}.png")


def plot_gd_probe_comparison(dir_path: Path, dda_str_list: list):
    plt.clf()
    fig, ax = plt.subplots(ncols=3, sharey=True, dpi=300, figsize=(16, 4))
    for i, dda_str in enumerate(dda_str_list):
        print(dda_str, dir_path)
        gd_files = dir_path.glob(f"*/*{dda_str}.csv")
        dtype_list = ["-", "--", "-.", ":"]
        for j, csv in enumerate(gd_files):
            print(csv)
            df = pl.read_csv(csv)
            ax[i].plot(
                df["Tolerance"] / df["Tolerance"].max(),
                df["New Eliminations"],
                linestyle=dtype_list[j % len(dtype_list)],
                color=get_hex_color_from_shorthand(get_shorthand_name(dda_str)),
                linewidth=2,
            )
        ax[i].set_xlabel("Relative Tolerance")
        ax[i].grid(True, which="both", ls="--", alpha=0.8)
        ax[i].set_title(get_shorthand_name(dda_str))

    fig.supylabel("New Eliminations")
    
    gd_list=['ADV', 'MBTR', 'GlobalSOAP']
    for i, gd in enumerate(gd_list):
        ax[0].plot([], [], color="black", linestyle=dtype_list[i % len(dtype_list)], label=gd)

    fig.legend(
        title="Global Descriptor",
        loc="upper right",
        bbox_to_anchor=(0.98, 0.9),
    )
    
    fig.tight_layout()
    fig.savefig(Path(dir_path, "all_dda_descriptor_comparison.png"), dpi=300)


def plot_timings_addition(results_file_dir: Path):

    sh_files = list(
        results_file_dir.glob("MultiHashing_1_timings_and_memory_addition_*.csv")
    )
    mh_files = list(
        results_file_dir.glob("MultiHashing_200_timings_and_memory_addition_*.csv")
    )
    dm_files = list(
        results_file_dir.glob("DistanceMatrix_timings_and_memory_addition_*.csv")
    )
    plt.clf()

    for files in [sh_files, mh_files, dm_files]:
        if not files:
            continue
        all_addition_times = []
        for file in files:
            df = pl.read_csv(file)
            all_addition_times.append(df["Average Time per Vector"].to_list())
        mean_addition_times = np.mean(np.array(all_addition_times), axis=0)
        std_addition_times = np.std(np.array(all_addition_times), axis=0)
        print(df["Number of Structures"].to_list())
        print(mean_addition_times)
        plt.plot(
            df["Number of Structures"],
            mean_addition_times,
            label=get_shorthand_name(
                file.stem.split("_timings_and_memory_addition")[0]
            ),
            color=get_hex_color_from_shorthand(
                get_shorthand_name(file.stem.split("_timings_and_memory_addition")[0])
            ),
        )
        plt.fill_between(
            df["Number of Structures"],
            mean_addition_times - std_addition_times,
            mean_addition_times + std_addition_times,
            alpha=0.2,
            color=get_hex_color_from_shorthand(
                get_shorthand_name(file.stem.split("_timings_and_memory_addition")[0])
            ),
        )

    ax = plt.gca()
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
    plt.xlabel("Number of Vectors in Dataset")
    plt.ylabel("Time to add Vector (seconds)")
    plt.title("Addition to Dataset Timings")

    plt.legend()
    plt.savefig(results_file_dir / "timings_addition.png", dpi=300)


def plot_memory_addition(results_file_dir: Path):
    sh_files = list(
        results_file_dir.glob("MultiHashing_1_timings_and_memory_addition_*.csv")
    )
    mh_files = list(
        results_file_dir.glob("MultiHashing_200_timings_and_memory_addition_*.csv")
    )
    dm_files = list(
        results_file_dir.glob("DistanceMatrix_timings_and_memory_addition_*.csv")
    )
    plt.clf()
    for files in [sh_files, mh_files, dm_files]:
        if not files:
            continue
        all_addition_mem = []
        for file in files:
            df = pl.read_csv(file)
            all_addition_mem.append(df["Memory Usage (Bytes)"].to_list())
        mean_addition_mem = np.mean(np.array(all_addition_mem), axis=0)
        std_addition_mem = np.std(np.array(all_addition_mem), axis=0)
        print(df["Number of Structures"].to_list())
        print(mean_addition_mem)
        plt.plot(
            df["Number of Structures"],
            mean_addition_mem / (1024**3),
            label=get_shorthand_name(
                file.stem.split("_timings_and_memory_addition")[0]
            ),
            color=get_hex_color_from_shorthand(
                get_shorthand_name(file.stem.split("_timings_and_memory_addition")[0])
            ),
        )
        plt.fill_between(
            df["Number of Structures"],
            (mean_addition_mem - std_addition_mem) / (1024**3),
            (mean_addition_mem + std_addition_mem) / (1024**3),
            alpha=0.2,
            color=get_hex_color_from_shorthand(
                get_shorthand_name(file.stem.split("_timings_and_memory_addition")[0])
            ),
        )

    plt.xlabel("Number of Vectors in Dataset")
    plt.ylabel("Memory Usage (GB)")

    plt.title("Addition to Dataset Memory Usage")
    plt.legend()
    plt.savefig(results_file_dir / "memory_addition.png", dpi=300)
