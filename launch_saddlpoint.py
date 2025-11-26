from matplotlib import lines
from readysetgo.structure_clustering import clustering_algorithms
from saddlepoint import SaddlePointBenchmark
from readysetgo.structure_clustering.global_descriptors.atomic_distances_descriptor import (
    AtomicDistancesDescriptor,
)
from ase.calculators.lj import LennardJones
from set_up_clustering_algs import set_up_clustering_algorithms
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from ase.io import read, write
import matplotlib.image as mpimg
import numpy as np
import pandas as pd
from tqdm import std, tqdm
import json
import io
import os
import ast
from ase.visualize import view
# from ase.visualize import view


def two_gi_test(
    size_list: list,
    std_dev_list: list,
    working_dir: Path,
    regenerate_data: bool = False,
    read_json: bool = True,
    verbose: int = 0,
    dummy_run: bool = False,
):
    if working_dir.exists() is False:
        working_dir.mkdir(parents=True, exist_ok=True)
    if verbose > 0:
        print(str(working_dir))
    n = 200
    alg_list = [
        f"hash_gauss_{n}",
        "classic_e_c",
    ]
    cluster_object_dict = set_up_clustering_algorithms(AR=0.5, algorithms=alg_list)

    sp_benchmark_obj = SaddlePointBenchmark(
        input_data_dir=Path("saddlepoint_data"),
        cluster_object_dict=cluster_object_dict,
        global_descriptor=AtomicDistancesDescriptor(),
        calculator=LennardJones(),
        results_dir=Path(working_dir),
        use_default_values=False,
        struc_cap=0,
        number_of_rattled_strucs=500,
    )

    if len(size_list) > len(std_dev_list):
        variable_list = size_list
        variable_base_name = "size"
    else:
        variable_list = std_dev_list
        variable_base_name = "std_dev"

    completed_variable_list = []
    if read_json and len(list(Path.glob((Path(working_dir)), "*_lj_data.json"))) > 0:
        for i in variable_list:
            if test_json_load(Path(working_dir, f"{i}_lj_data.json")):
                completed_variable_list.append(i)

    for i in tqdm(variable_list):
        variable_name = f"{variable_base_name}_{'_'.join(str(i).split('.'))}"
        if i not in completed_variable_list:
            i_lj_data_dict = {}
            if variable_base_name == "size":
                if verbose > 0:
                    print(f"Running benchmark for LJ cluster size: {i}")
                df = sp_benchmark_obj.run_benchmark(
                    lj_cluster_size=i,
                    unique_condition="ar",
                    fmax=None,
                    md_temp=30000,
                    variable_name=variable_name,
                    regenerate_data=regenerate_data,
                    verbose=verbose,
                    rattle_std=std_dev_list[0],
                    dummy_run=dummy_run,
                )
            else:
                if verbose > 0:
                    print(f"Running benchmark for standard deviation: {i}")
                df = sp_benchmark_obj.run_benchmark(
                    lj_cluster_size=size_list[0],
                    unique_condition="ar",
                    fmax=None,
                    md_temp=30000,
                    variable_name=variable_name,
                    regenerate_data=regenerate_data,
                    rattle_std=i,
                    verbose=verbose,
                    dummy_run=dummy_run,
                )

            i_lj_data_dict["df"] = df
            i_lj_data_dict["atoms"] = [
                read(
                    Path(
                        working_dir, f"saddlepoint_full_{variable_name}_tuning_data.xyz"
                    ),
                    index="1",
                ),
                read(
                    Path(
                        working_dir, f"saddlepoint_full_{variable_name}_tuning_data.xyz"
                    ),
                    index="0",
                ),
            ]
            tuning_data = read(
                Path(working_dir, f"lj_deformed_{variable_name}_tuning_data.xyz"),
                index=":",
            )
            moving_atom_tuning_x_pos = [atoms[0].position[0] for atoms in tuning_data]

            i_lj_data_dict["mean_displacement"] = [
                np.mean(moving_atom_tuning_x_pos),
                np.std(moving_atom_tuning_x_pos),
            ]
            i_lj_data_dict["temperature"] = (
                calculate_temperature_from_rattled_structures(tuning_data)
            )
            
            if verbose > 0:
                print(
                    f"Mean displacement of moving atom for {variable_name}: {i_lj_data_dict['mean_displacement'][0]} +/- {i_lj_data_dict['mean_displacement'][1]}"
                )
            i_lj_data_dict["cell_length"] = read(
                Path(working_dir, f"saddlepoint_full_{variable_name}_tuning_data.xyz"),
                index=0,
            ).cell[0, 0]
            i_lj_data_dict["q2gi"] = calculate_q2gi(i_lj_data_dict)
            # print(i_lj_data_dict["q2gi"])
        else:
            i_lj_data_dict = load_i_lj_data_from_json(
                Path(working_dir, f"{i}_lj_data.json")
            )[i]

        save_to_json(
            i_lj_data_dict, i, variable_name, working_dir
        )

    return i_lj_data_dict


def calculate_temperature_from_rattled_structures(rattled_structures):
    calc = LennardJones()
    ev_per_atom_list = []
    for atoms in rattled_structures:
        atoms.calc = calc
        atoms.get_potential_energy()
        ev_per_atom = atoms.get_total_energy() / len(atoms)
        ev_per_atom_list.append(ev_per_atom)
    
    std_dev_ev_per_atom = np.std(np.array(ev_per_atom_list))
    temperature = (2 / 3) * (std_dev_ev_per_atom / (8.617333e-5))
    return temperature


def save_to_json(
    i_lj_data_dict, i, variable_name, working_dir: Path = Path(".")
):
    json_path = Path(working_dir, f"{i}_lj_data.json")

    # Prepare JSON-serializable payload for this variable, embedding the DataFrame
    # convert df index into a column named 'x' and produce list-of-records
    df = i_lj_data_dict["df"]
    df_reset = df.reset_index()
    # ensure first column is named 'x'
    col0 = df_reset.columns[0]
    df_reset = df_reset.rename(columns={col0: "x"})
    df_records = df_reset.to_dict(orient="records")

    def pyify(obj):
        if isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        if isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: pyify(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [pyify(x) for x in obj]
        return obj

    # convert all values in records to plain python types
    df_records_py = []
    for row in df_records:
        rd = {k: pyify(v) for k, v in row.items()}
        df_records_py.append(rd)

    # serialize the two atoms snapshots into XYZ strings to include in JSON
    atoms_mid_xyz = None
    atoms_left_xyz = None
    try:
        buf_mid = io.StringIO()
        buf_left = io.StringIO()
        i_lj_data_dict["atoms"][0].write(buf_mid, format="xyz")
        i_lj_data_dict["atoms"][1].write(buf_left, format="xyz")
        atoms_mid_xyz = buf_mid.getvalue()
        atoms_left_xyz = buf_left.getvalue()
    except Exception:
        # best-effort; leave as None if it fails
        pass
    
    new_dict = {}
    new_dict[str(i)] = {
        "variable": i,
        "variable_name": variable_name,
        "temperature": float(i_lj_data_dict["temperature"]),
        "q2gi": i_lj_data_dict["q2gi"],
        "mean_disp_mean": float(i_lj_data_dict["mean_displacement"][0]),
        "mean_disp_std": float(i_lj_data_dict["mean_displacement"][1]),
        "cell_length": float(i_lj_data_dict["cell_length"]),
        "df": df_records_py,
        "atoms_mid_xyz": atoms_mid_xyz,
        "atoms_left_xyz": atoms_left_xyz,
    }

    # save single JSON that contains per-variable metadata and the full DataFrame data

    with open(json_path, "w") as jf:
        json.dump(pyify(new_dict), jf, indent=2)

def load_i_lj_data_from_json(json_input):
    """
    Accepts a path (str/Path) to the saved JSON or a dict already loaded from JSON.
    Returns a dict keyed by the original variable (int/float/str) where each value is a dict:
        {
        "variable": original scalar,
        "variable_name": str,
        "mean_disp_mean": float,
        "mean_disp_std": float,
        "cell_length": float,
        "df": pandas.DataFrame (with index restored from 'x'),
        "atoms": [mid_atoms or None, left_atoms or None],
        }
    """
    # load JSON if a path was given
    if isinstance(json_input, (str, Path)):
        with open(json_input, "r") as f:
            j = json.load(f)
    else:
        j = json_input

    def _try_parse_key(k):
        # try to recover numeric keys (int/float) if appropriate
        try:
            if isinstance(k, str) and "." in k:
                return float(k)
            return int(k)
        except Exception:
            try:
                return float(k)
            except Exception:
                return k

    reconstructed = {}
    for sk, rec in j.items():
        key = _try_parse_key(sk)

        # reconstruct DataFrame from list-of-records
        df = None
        try:
            records = rec.get("df", None)
            if records is not None:
                df = pd.DataFrame(records)
                # restore index column named 'x' if present
                if "x" in df.columns:
                    df = df.set_index("x")
                    # convert index to numeric
                    df.index = pd.to_numeric(df.index, errors="coerce").astype(float)
                # convert other columns to numeric where possible
                for c in df.columns:
                    df[c] = pd.to_numeric(df[c], errors="ignore")
        except Exception:
            df = None

        # reconstruct ASE Atoms from embedded XYZ strings (best-effort)
        atoms_mid = None
        atoms_left = None
        try:
            if rec.get("atoms_mid_xyz", None):
                atoms_mid = read(
                    io.StringIO(rec["atoms_mid_xyz"]), format="xyz", index=0
                )
        except Exception:
            atoms_mid = None
        try:
            if rec.get("atoms_left_xyz", None):
                atoms_left = read(
                    io.StringIO(rec["atoms_left_xyz"]), format="xyz", index=0
                )
        except Exception:
            atoms_left = None

        # repopulate the structure similar to original all_lj_data_dict entries
        reconstructed[key] = {
            "variable": rec.get("variable"),
            "variable_name": rec.get("variable_name"),
            "temperature": float(rec.get("temperature"))
            if rec.get("temperature") is not None
            else None,
            "q2gi": dict(rec.get("q2gi")) if rec.get("q2gi") is not None else None,
            "mean_disp_mean": float(rec.get("mean_disp_mean"))
            if rec.get("mean_disp_mean") is not None
            else None,
            "mean_disp_std": float(rec.get("mean_disp_std"))
            if rec.get("mean_disp_std") is not None
            else None,
            "cell_length": float(rec.get("cell_length"))
            if rec.get("cell_length") is not None
            else None,
            "df": df,
            "atoms": [atoms_mid, atoms_left],
            # also expose convenience tuple for mean_displacement like original code used
            "mean_displacement": [
                float(rec.get("mean_disp_mean"))
                if rec.get("mean_disp_mean") is not None
                else None,
                float(rec.get("mean_disp_std"))
                if rec.get("mean_disp_std") is not None
                else None,
            ],
        }

    return reconstructed


def test_json_load(json_path):
    try:
        _ = load_i_lj_data_from_json(json_path)
        return True
    except Exception as e:
        print(f"Error loading JSON: {e}")
        return False


def calculate_q2gi(i_lj_data_dict, verbose: int = 0):
    left_range = [
        i_lj_data_dict["mean_displacement"][0] - i_lj_data_dict["mean_displacement"][1],
        i_lj_data_dict["mean_displacement"][0] + i_lj_data_dict["mean_displacement"][1],
    ]
    mid_range = [
        (i_lj_data_dict["cell_length"] / 4) - i_lj_data_dict["mean_displacement"][1],
        (i_lj_data_dict["cell_length"] / 4) + i_lj_data_dict["mean_displacement"][1],
    ]

    left_df = i_lj_data_dict["df"][
        (i_lj_data_dict["df"].index >= left_range[0])
        & (i_lj_data_dict["df"].index <= left_range[1])
    ]
    mid_df = i_lj_data_dict["df"][
        (i_lj_data_dict["df"].index >= mid_range[0])
        & (i_lj_data_dict["df"].index <= mid_range[1])
    ]
    out_df = i_lj_data_dict["df"][
        (i_lj_data_dict["df"].index < left_range[0])
        | (i_lj_data_dict["df"].index > left_range[1])
        & (i_lj_data_dict["df"].index < mid_range[0])
        | (i_lj_data_dict["df"].index > mid_range[1])
    ]

    
    if verbose > 1:
        plt.hist(i_lj_data_dict["df"].index, bins=500)
        plt.axvline(left_range[0], color='r', linestyle='dashed', linewidth=1)
        plt.axvline(left_range[1], color='r', linestyle='dashed', linewidth=1)
        plt.axvline(mid_range[0], color='g', linestyle='dashed', linewidth=1)
        plt.axvline(mid_range[1], color='g', linestyle='dashed', linewidth=1)
        plt.show()
        print('lengths of regions:', len(left_df), len(mid_df), len(out_df))
    
    if len(left_df) == 0 or len(mid_df) == 0 or len(out_df) == 0:
        print('lengths of regions:', len(left_df), len(mid_df), len(out_df))
        print('left range:', left_range)
        print('mid range:', mid_range)
        raise ValueError("Insufficient data points in one of the regions to calculate Q values.")
        
    
    q_in = {
        x: 1 - (left_df[x].mean() + mid_df[x].mean()) / 2
        for x in i_lj_data_dict["df"].columns
    }
    q_out = {x: out_df[x].mean() for x in i_lj_data_dict["df"].columns}
    q2gi = {x: (q_in[x] + q_out[x]) - 1 for x in i_lj_data_dict["df"].columns}
    

    return {"Q_in": q_in, "Q_out": q_out, "Q_2GI": q2gi}


def plot_benchmark_results(
    working_dir: Path,
    variable_list: list,
    variable_name: str,
    dpi: int = 300,
    plots: list = ["interpolation", "bars", "temp", "zoom"],
):
    if 'all' in plots:
        plots = ["interpolation", "bars", "temp", "zoom"]

    def plot_interpolation_paths(
        fig_file_name: str = "saddlepoint_benchmark_results.png",
        variable_list: list = [],
        zoom: bool = False,
        dpi: int = 300,
    ):
        if len(variable_list) < 4:
            fig_cols = len(variable_list)
            fig_rows = 1
        else:
            fig_cols = 4
            fig_rows = (len(variable_list) // 4) + 1
        if fig_rows * fig_cols > 24:
            dpi = int(np.floor(dpi / ((fig_rows * fig_cols) / 24)))
            print(f"Too many subplots requested: scaling down dpi to {dpi}")
        # ensure figsize = (width, height) in inches: scale per subplot as needed
        per_ax_w, per_ax_h = 8, 8
        fig, axes = plt.subplots(
            fig_rows,
            fig_cols,
            figsize=(fig_cols * per_ax_w, fig_rows * per_ax_h),
            dpi=dpi,
        )
        # plt.subplots returns a single Axes object when fig_rows*fig_cols == 1;
        # ensure axes is always a 1-D array before flattening.
        axes = np.atleast_1d(axes).flatten()

        for idx, variable in enumerate(variable_list):
            lj_data_dict = load_i_lj_data_from_json(
                Path(working_dir, f"{variable}_lj_data.json")
            )[variable]
            # write atoms to tmp png
            mid_atoms = lj_data_dict["atoms"][0]
            left_atoms = lj_data_dict["atoms"][1]

            # convert moving atom to different color for visualization
            mid_atoms[-1].symbol = "O"
            left_atoms[-1].symbol = "O"

            cell_length = lj_data_dict["cell_length"]

            mid_atoms.cell = [0, 0, 0]
            left_atoms.cell = [0, 0, 0]

            right_atoms = left_atoms.copy()
            right_atoms.positions[:, 0] *= -1  # mirror across x=0 plane
            mid_atoms.write(Path(working_dir, "tmp_mid.png"))
            left_atoms.write(Path(working_dir, "tmp_left.png"))
            right_atoms.write(Path(working_dir, "tmp_right.png"))

            ax = axes[idx]
            lj_data_dict["df"].plot(ax=ax, legend=False)

            ax.set_title(
                f"LJ cluster size: {int((len(mid_atoms) + 1) / 2)}\nσ: {lj_data_dict['mean_displacement'][1]:.5f} Å, ({lj_data_dict['temperature']:.1f} K)"
            )

            ax.set_xlabel("X Coordinate of Moving Atom")
            ax.set_ylabel(f"{r'$μ_C$'}")
            mean_disp = lj_data_dict["mean_displacement"][0]
            std_dev_disp = lj_data_dict["mean_displacement"][1]

            img_mid = mpimg.imread(Path(working_dir, "tmp_mid.png"))
            img_left = mpimg.imread(Path(working_dir, "tmp_left.png"))
            img_right = mpimg.imread(Path(working_dir, "tmp_right.png"))
            # img_right = img_left[]

            # Place the image in a corner of the plot (inset)

            ax_mid_inset = ax.inset_axes([0.4, -0.05, 0.2, 0.2])
            ax_mid_inset.imshow(img_mid)
            ax_mid_inset.axis("off")
            ax_left_inset = ax.inset_axes([0, -0.05, 0.2, 0.2])
            ax_left_inset.imshow(img_left)
            ax_left_inset.axis("off")
            ax_right_inset = ax.inset_axes([0.8, -0.05, 0.2, 0.2])
            ax_right_inset.imshow(img_right)
            ax_right_inset.axis("off")
            if zoom:
                pad = 0.1 * (2 * std_dev_disp)
                ax.set_xlim(
                    mean_disp - std_dev_disp - pad,
                    mean_disp + std_dev_disp + pad,
                )
                ax.set_ylim(bottom=-0.05, top=1.05)
            else:
                ax.set_xlim(
                    min(lj_data_dict["df"].index)
                    - (0.1 * max(lj_data_dict["df"].index)),
                    max(lj_data_dict["df"].index)
                    + (0.1 * max(lj_data_dict["df"].index)),
                )
                ax.set_ylim(bottom=-0.2, top=1.05)  # set y-axis to start at 0

            left_rect = patches.Rectangle(
                (mean_disp - std_dev_disp, 0),
                2 * std_dev_disp,
                1.05,
                linewidth=0,
                facecolor="red",
                alpha=0.2,
            )
            ax.add_patch(left_rect)

            right_rect = patches.Rectangle(
                ((cell_length / 2) - mean_disp - std_dev_disp, 0),
                2 * std_dev_disp,
                1.05,
                linewidth=0,
                facecolor="red",
                alpha=0.2,
            )
            ax.add_patch(right_rect)

            mid_rect = patches.Rectangle(
                (cell_length / 4 - std_dev_disp, 0),
                2 * std_dev_disp,
                1.05,
                linewidth=0,
                facecolor="red",
                alpha=0.2,
            )
            ax.add_patch(mid_rect)

        # remove any unused subplots (if any)
        for ax in axes[len(variable_list) :]:
            fig.delaxes(ax)

        # build a single legend for the whole figure
        handles, labels = axes[0].get_legend_handles_labels()
        handles += [mid_rect]
        labels += ["σ About Mean Displacement"]

        # Ensure enough top margin so the legend is not cut off (especially for single subplot)
        n_subplots = fig_rows * fig_cols
        # For a single subplot we need more vertical space for the top legend
        if n_subplots == 1:
            top_margin = 0.92
            legend_bbox = (0.5, 0.98)
        else:
            top_margin = 0.95
            legend_bbox = (0.5, 0.99)

        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=legend_bbox,
            ncol=len(labels),
        )
        plt.tight_layout(rect=[0, 0, 1, top_margin])  # leave room for the top legend
        # save with bbox_inches='tight' to ensure legend isn't clipped
        plt.savefig(
            Path(working_dir, fig_file_name), bbox_inches="tight", pad_inches=0.1
        )

    def plot_q2gi_bars(
        fig_file_name="saddlepoint_q2gi_bars.png",
        working_dir: Path = Path("."),
        variable_list: list = [],
        variable_name: str = "",
        dpi: int = 300,
        read_csv: bool = True,
    ):
        all_q2gi_data_dict = {}
        if read_csv and Path(working_dir, "saddlepoint_q2gi_results.csv").exists():
            all_q2gi_results_df = pd.read_csv(
                Path(working_dir, "saddlepoint_q2gi_results.csv"), index_col=0
            )
        else:
            for variable in variable_list:
                q2gi_data = load_i_lj_data_from_json(
                    Path(working_dir, f"{variable}_lj_data.json")
                )[variable]["q2gi"]
                all_q2gi_data_dict[variable] = q2gi_data

            all_q2gi_results_df = pd.DataFrame(all_q2gi_data_dict).T

            all_q2gi_results_df.to_csv(Path(working_dir, "saddlepoint_q2gi_results.csv"))
        
        print(str(all_q2gi_results_df.loc[variable_list[0]]["Q_2GI"]))
        clustering_algorithms = [alg for alg in ast.literal_eval(str(all_q2gi_results_df.loc[variable_list[0]]["Q_2GI"])).keys()]
        q_2gi_dict = {}
        for clustering_alg in clustering_algorithms:
            print(f"Clustering Algorithm: {clustering_alg}")
            alg_q_2gi = np.array(
                [
                    (
                        ast.literal_eval(str(all_q2gi_results_df.loc[float(v)]["Q_2GI"]))[
                            clustering_alg
                        ]
                    )
                    for v in variable_list
                ]
            )
            alg_q_in = np.array(
                [
                    (
                        ast.literal_eval(str(all_q2gi_results_df.loc[v]["Q_in"]))[
                            clustering_alg
                        ]
                    )
                    for v in variable_list
                ]
            )
            alg_q_out = np.array(
                [
                    (
                        ast.literal_eval(str(all_q2gi_results_df.loc[v]["Q_out"]))[
                            clustering_alg
                        ]
                    )
                    for v in variable_list
                ]
            )
            q_2gi_dict[clustering_alg] = np.array([alg_q_2gi, alg_q_in, alg_q_out])

        width = 0.8/len(clustering_algorithms)  # width of the bars
        x = np.arange(len(variable_list))
        # DMB stacked bars (Q_in on bottom, Q_out stacked above)
        plt.figure(figsize=(12, 4), dpi=dpi)
        for idx, clustering_alg in enumerate(clustering_algorithms):
            q_2gi_alg=q_2gi_dict[clustering_alg]
            positions= x - (width / 2) + (idx * width)
            # pick a base color from the tab10 colormap and make a lighter variant for the "out" bars
            base_color = plt.cm.tab10(idx % 10)
            base_rgb = base_color[:3]
            light_rgb = tuple((c + 1.0) / 2.0 for c in base_rgb)

            plt.bar(
                positions,
                q_2gi_alg[1] / (q_2gi_alg[1] + q_2gi_alg[2]) * q_2gi_alg[0],
                width=width,
                color=base_rgb,
                label=f"{clustering_alg} {r'$Q_{in}$'}",
                align="center",
            )
            plt.bar(
                positions,
                q_2gi_alg[2] / (q_2gi_alg[1] + q_2gi_alg[2]) * q_2gi_alg[0],
                width=width,
                bottom=(
                    q_2gi_alg[1] / (q_2gi_alg[1] + q_2gi_alg[2]) * q_2gi_alg[0]
                ),
                color=light_rgb,
                label=f"{clustering_alg} {r'$Q_{out}$'}",
                align="center",
            )

        if len(variable_list) > 1:
            plt.xticks(range(len(variable_list)), variable_list)
        else:
            plt.xticks([])  # hide x-ticks when there's only one variable

        # rotate and reduce font size for x-tick labels
        if len(variable_list) > 1:
            plt.xticks(
                range(len(variable_list)), variable_list, rotation=45, fontsize=5
            )
        else:
            plt.xticks([], fontsize=8)
        plt.xlabel(variable_name)
        plt.ylabel(r"$Q_{2GI}$")
        # plt.title(r"$Q_{2GI}$" + " Scores")
        plt.legend()

        plt.tight_layout()
        plt.savefig(
            Path(working_dir, fig_file_name), bbox_inches="tight", pad_inches=0.1
        )

    def plot_q2gi_vs_temperature(
        fig_file_name="saddlepoint_q2gi_vs_temperature.png",
        working_dir: Path = Path("."),
        variable_list: list = [],
        dpi: int = 300,
    ):
        data_dict = {}
        for variable in variable_list:
            lj_data = load_i_lj_data_from_json(
                Path(working_dir, f"{variable}_lj_data.json")
            )[variable]
            data_dict[variable] = {
                "q2gi": lj_data["q2gi"],
                "temperature": lj_data["temperature"],
            }

        plt.figure(figsize=(8, 6), dpi=dpi)

        plt.plot(
            [data_dict[i]["temperature"] for i in variable_list],
            [
                data_dict[i]["q2gi"]["Q_2GI"]["ClassicClusteringEuclideanAlgorithmC"]
                for i in variable_list
            ],
            color="blue",
            label="DMB",
            marker="o",
            markersize=5,
            linewidth=2,
        )
        plt.plot(
            [data_dict[i]["temperature"] for i in variable_list],
            [
                data_dict[i]["q2gi"]["Q_2GI"]["HashingClusteringGaussAlgorithm_N200"]
                for i in variable_list
            ],
            color="orange",
            label="EH",
            marker="o",
            markersize=5,
            linewidth=2,
        )

        plt.xscale("log")
        plt.xlabel("Temperature (K)")
        plt.ylabel(r"$Q_{2GI}$")
        plt.legend(["DMB", "EH"])
        plt.tight_layout()
        plt.savefig(
            Path(working_dir, fig_file_name),
            bbox_inches="tight",
            pad_inches=0.1,
        )

    if "interpolation" in plots:
        plot_interpolation_paths(
            fig_file_name="saddlepoint_benchmark_results.png",
            variable_list=variable_list,
            zoom=False,
            dpi=dpi,
        )
    if "zoom" in plots:
        plot_interpolation_paths(
            fig_file_name="saddlepoint_benchmark_results_zoomed.png",
            variable_list=variable_list,
            zoom=True,
            dpi=dpi,
        )
    if "bars" in plots:
        plot_q2gi_bars(
            fig_file_name="saddlepoint_q2gi_bars.png",
            working_dir=working_dir,
            variable_list=variable_list,
            variable_name=variable_name,
            dpi=dpi,
        )
    if "temp" in plots:
        plot_q2gi_vs_temperature(
            fig_file_name="saddlepoint_q2gi_vs_temperature.png",
            working_dir=working_dir,
            variable_list=variable_list,
            dpi=dpi,
        )


if __name__ == "__main__":
    size_list = [90]
    # size_list=np.array(list(range(2, 150)))
    # std_dev_list = np.round(np.array(list(range(1, 101))) * 0.001, 3)
    std_dev_list=[0.01]
    if len(size_list) > len(std_dev_list):
        size_name = "scan"
        std_dev_name = f"{std_dev_list[0]}"
        variable_name = "LJ Cluster Size"
        variable_list = size_list
    else:
        size_name = f"{size_list[0]}"
        std_dev_name = "scan"
        variable_name = "Rattle Std Dev (Å)"
        variable_list = std_dev_list

    working_dir = Path(f"saddlepoint_nb_results/size_{size_name}_stddev_{std_dev_name}_dummy")
    # working_dir = Path("saddlepoint_nb_results/json_save_test")
    print(f"Working directory: {working_dir}")
    i_lj_data_dict = two_gi_test(
        size_list=size_list,
        std_dev_list=std_dev_list,
        working_dir=Path(working_dir),
        regenerate_data=False,
        read_json=False,
        verbose=1,
        dummy_run=False,
    )

    plot_benchmark_results(
        working_dir,
        variable_list=variable_list,
        variable_name=variable_name,
        dpi=300,
        plots=["all"]
    )
