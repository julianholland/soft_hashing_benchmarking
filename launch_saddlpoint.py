from matplotlib import lines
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
# from ase.visualize import view  


def two_gi_test(size_list: list, std_dev_list: list,  working_dir: Path, regenerate_data: bool = False, read_json: bool = True, verbose: int = 0, dummy_run: bool = False):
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

    

    all_lj_data_dict = {}
    completed_variable_list = []
    if read_json and Path(working_dir, "all_lj_data.json").exists():
        try:
            all_lj_data_dict=load_all_lj_data_from_json(Path(working_dir, "all_lj_data.json"))
        except json.decoder.JSONDecodeError:
            if Path(working_dir, "all_lj_data_backup.json").exists():
                all_lj_data_dict = load_all_lj_data_from_json(Path(working_dir, "all_lj_data_backup.json"))
        else:
            pass
        completed_variable_list = list(all_lj_data_dict.keys())
    
    export_dict = {}
    for i in tqdm(variable_list):
        variable_name = f"{variable_base_name}_{'_'.join(str(i).split('.'))}"
        if i not in completed_variable_list:
            all_lj_data_dict[i] = {}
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

            all_lj_data_dict[i]["df"] = df
            all_lj_data_dict[i]["atoms"] = [
                read(Path(working_dir, f"saddlepoint_full_{variable_name}_tuning_data.xyz"), index="1"),
                read(Path(working_dir, f"saddlepoint_full_{variable_name}_tuning_data.xyz"), index="0"),
            ]
            tuning_data = read(
                Path(working_dir, f"lj_deformed_{variable_name}_tuning_data.xyz"), index=":"
            )
            moving_atom_tuning_x_pos = [atoms[0].position[0] for atoms in tuning_data]
            
            all_lj_data_dict[i]["mean_displacement"] = [
                np.mean(moving_atom_tuning_x_pos),
                np.std(moving_atom_tuning_x_pos),
            ]
            all_lj_data_dict[i]['temperature'] = calculate_temperature_from_rattled_structures(tuning_data)
            if verbose > 0:
                print(
                    f"Mean displacement of moving atom for {variable_name}: {all_lj_data_dict[i]['mean_displacement'][0]} +/- {all_lj_data_dict[i]['mean_displacement'][1]}"
                )
            all_lj_data_dict[i]["cell_length"] = read(
                Path(working_dir, f"saddlepoint_full_{variable_name}_tuning_data.xyz"), index=0
            ).cell[0, 0]

        export_dict=save_to_json(export_dict, all_lj_data_dict, i, variable_name, working_dir)

    return all_lj_data_dict

def calculate_temperature_from_rattled_structures(rattled_structures):
    calc=LennardJones()
    ev_per_atom_list=[]
    for atoms in rattled_structures:
        atoms.calc=calc
        atoms.get_potential_energy()
        ev_per_atom = atoms.get_total_energy() / len(atoms)
        ev_per_atom_list.append(ev_per_atom)

    std_dev_ev_per_atom = np.std(np.array(ev_per_atom_list))
    temperature = (2/3) * (std_dev_ev_per_atom / (8.617333e-5))
    return temperature

def save_to_json(export_dict, all_lj_data_dict, i, variable_name, working_dir: Path = Path(".")):
    json_path = Path(working_dir, "all_lj_data.json")
    if json_path.exists():
        # move file to backup before overwriting
        backup_path = Path(working_dir, "all_lj_data_backup.json")
        os.rename(json_path, backup_path)

    # Prepare JSON-serializable payload for this variable, embedding the DataFrame
    # convert df index into a column named 'x' and produce list-of-records
    df = all_lj_data_dict[i]["df"]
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
        all_lj_data_dict[i]["atoms"][0].write(buf_mid, format="xyz")
        all_lj_data_dict[i]["atoms"][1].write(buf_left, format="xyz")
        atoms_mid_xyz = buf_mid.getvalue()
        atoms_left_xyz = buf_left.getvalue()
    except Exception:
        # best-effort; leave as None if it fails
        pass

    export_dict[str(i)] = {
        "variable": i,
        "variable_name": variable_name,
        "temperature": float(all_lj_data_dict[i]["temperature"]),
        "mean_disp_mean": float(all_lj_data_dict[i]["mean_displacement"][0]),
        "mean_disp_std": float(all_lj_data_dict[i]["mean_displacement"][1]),
        "cell_length": float(all_lj_data_dict[i]["cell_length"]),
        "df": df_records_py,
        "atoms_mid_xyz": atoms_mid_xyz,
        "atoms_left_xyz": atoms_left_xyz,
    }

    # save single JSON that contains per-variable metadata and the full DataFrame data
    
    with open(json_path, "w") as jf:
        json.dump(pyify(export_dict), jf, indent=2)

    # also keep an in-place summary CSV for quick reference (optional)
    summary_rows = []
    for k, v in export_dict.items():
        summary_rows.append(
            {
                "variable": v["variable"],
                "variable_name": v["variable_name"],
                "mean_disp_mean": v["mean_disp_mean"],
                "mean_disp_std": v["mean_disp_std"],
                "cell_length": v["cell_length"],
                "temperature": v["temperature"],
            }
        )
    summary_df = pd.DataFrame(summary_rows).set_index("variable")
    summary_df.to_csv(Path(working_dir, "all_lj_data_summary.csv"))
    
    return export_dict

def load_all_lj_data_from_json(json_input):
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
                atoms_mid = read(io.StringIO(rec["atoms_mid_xyz"]), format="xyz", index=0)
        except Exception:
            atoms_mid = None
        try:
            if rec.get("atoms_left_xyz", None):
                atoms_left = read(io.StringIO(rec["atoms_left_xyz"]), format="xyz", index=0)
        except Exception:
            atoms_left = None

        # repopulate the structure similar to original all_lj_data_dict entries
        reconstructed[key] = {
        "variable": rec.get("variable"),
        "variable_name": rec.get("variable_name"),
        "temperature": float(rec.get("temperature")) if rec.get("temperature") is not None else None,
        "mean_disp_mean": float(rec.get("mean_disp_mean")) if rec.get("mean_disp_mean") is not None else None,
        "mean_disp_std": float(rec.get("mean_disp_std")) if rec.get("mean_disp_std") is not None else None,
        "cell_length": float(rec.get("cell_length")) if rec.get("cell_length") is not None else None,
        "df": df,
        "atoms": [atoms_mid, atoms_left],
        # also expose convenience tuple for mean_displacement like original code used
        "mean_displacement": [
            float(rec.get("mean_disp_mean")) if rec.get("mean_disp_mean") is not None else None,
            float(rec.get("mean_disp_std")) if rec.get("mean_disp_std") is not None else None,
        ],
        }

    return reconstructed

def calculate_q2gi(all_lj_data_dict, i):
    left_range = [
        all_lj_data_dict[i]["mean_displacement"][0]
        - all_lj_data_dict[i]["mean_displacement"][1],
        all_lj_data_dict[i]["mean_displacement"][0]
        + all_lj_data_dict[i]["mean_displacement"][1],
    ]

    mid_range = [
        (all_lj_data_dict[i]["cell_length"] / 4)
        - all_lj_data_dict[i]["mean_displacement"][1],
        (all_lj_data_dict[i]["cell_length"] / 4)
        + all_lj_data_dict[i]["mean_displacement"][1],
    ]

    left_df = all_lj_data_dict[i]["df"][
        (all_lj_data_dict[i]["df"].index >= left_range[0])
        & (all_lj_data_dict[i]["df"].index <= left_range[1])
    ]
    mid_df = all_lj_data_dict[i]["df"][
        (all_lj_data_dict[i]["df"].index >= mid_range[0])
        & (all_lj_data_dict[i]["df"].index <= mid_range[1])
    ]
    out_df = all_lj_data_dict[i]["df"][
        (all_lj_data_dict[i]["df"].index < left_range[0])
        | (all_lj_data_dict[i]["df"].index > left_range[1])
        & (all_lj_data_dict[i]["df"].index < mid_range[0])
        | (all_lj_data_dict[i]["df"].index > mid_range[1])
    ]
    # in_df=left_df + mid_df
    q_in = {
        x: 1 - (left_df[x].mean() + mid_df[x].mean()) / 2
        for x in all_lj_data_dict[i]["df"].columns
    }
    q_out = {x: out_df[x].mean() for x in all_lj_data_dict[i]["df"].columns}
    q2gi = {x: (q_in[x] + q_out[x]) - 1 for x in all_lj_data_dict[i]["df"].columns}

    return {"Q_in": q_in, "Q_out": q_out, "Q_2GI": q2gi}

def plot_benchmark_results(all_lj_data_dict: dict, working_dir: Path, variable_list: list, variable_name: str, dpi: int = 300, zoom_plot: bool = False):

    if len(all_lj_data_dict) < 4:
        fig_cols = len(all_lj_data_dict)
        fig_rows = 1
    else:
        fig_cols = 4
        fig_rows = (len(all_lj_data_dict) // 4) + 1
    if fig_rows * fig_cols > 24:
        
        dpi= int(np.floor(dpi / ((fig_rows * fig_cols) / 24)))
        print(f'Too many subplots requested: scaling down dpi to {dpi}')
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
    all_q2gi_results = {}
    for idx, (variable, df) in enumerate(list(all_lj_data_dict.items())):
        lj_data_dict = all_lj_data_dict[variable]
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

        ax.set_title(f"LJ cluster size: {int((len(mid_atoms)+1)/2)}\nσ: {lj_data_dict['mean_displacement'][1]:.5f} Å, ({lj_data_dict['temperature']:.1f} K)")
        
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
        ax.set_xlim(
            min(lj_data_dict["df"].index) - (0.1 * max(lj_data_dict["df"].index)),
            max(lj_data_dict["df"].index) + (0.1 * max(lj_data_dict["df"].index)),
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
    

        all_q2gi_results[variable] = calculate_q2gi(all_lj_data_dict, variable)
    
    # remove any unused subplots (if any)
    for ax in axes[len(all_lj_data_dict) :]:
        fig.delaxes(ax)



    all_q2gi_results_df = {size: results for size, results in all_q2gi_results.items()}
    all_q2gi_results_df = pd.DataFrame(all_q2gi_results_df).T
    
    all_q2gi_results_df.to_csv(Path(working_dir, "saddlepoint_q2gi_results.csv"))

    # build a single legend for the whole figure
    handles, labels = axes[0].get_legend_handles_labels()
    handles += [mid_rect]
    labels += ['σ About Mean Displacement']

    # Ensure enough top margin so the legend is not cut off (especially for single subplot)
    n_subplots = fig_rows * fig_cols
    # For a single subplot we need more vertical space for the top legend
    if n_subplots == 1:
        top_margin = 0.92
        legend_bbox = (0.5, 0.98)
    else:
        top_margin = 0.95
        legend_bbox = (0.5, 0.99)
    

    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=legend_bbox, ncol=len(labels))
    plt.tight_layout(rect=[0, 0, 1, top_margin])  # leave room for the top legend
    # save with bbox_inches='tight' to ensure legend isn't clipped
    plt.savefig(Path(working_dir, "saddlepoint_benchmark_results.png"), bbox_inches="tight", pad_inches=0.1)

    # create a second figure zoomed into the left_rect region for each subplot
    if zoom_plot:
        fig_zoom, axes_zoom = plt.subplots(
            fig_rows,
            fig_cols,
            figsize=(fig_cols * per_ax_w, fig_rows * per_ax_h),
            dpi=dpi,
        )
        axes_zoom = np.atleast_1d(axes_zoom).flatten()

        for idx, (variable, lj_data_dict) in enumerate(list(all_lj_data_dict.items())):
            axz = axes_zoom[idx]

            # re-draw the same curve but zoomed in
            lj_data_dict["df"].plot(ax=axz, legend=False)

            mean_disp = lj_data_dict["mean_displacement"][0]
            std_dev_disp = lj_data_dict["mean_displacement"][1]

            # left_rect region exactly as used above
            left_x0 = mean_disp - std_dev_disp
            left_x1 = mean_disp + std_dev_disp
            width = left_x1 - left_x0
            pad = 0.1 * (width if width > 0 else 1e-3)

            axz.set_xlim(left_x0 - pad, left_x1 + pad)
            axz.set_ylim(bottom=-0.05, top=1.05)

      
            axz.set_title(f"LJ cluster size: {variable}\nStd Dev Disp: {std_dev_disp:.5f}")
      
            axz.set_xlabel("X Coordinate of Moving Atom")
            axz.set_ylabel(f"{r'$μ_C$'}")

            # draw the left_rect highlight exactly
            left_rect_zoom = patches.Rectangle(
                (left_x0, 0),
                width,
                1.05,
                linewidth=0,
                facecolor="red",
                alpha=0.2,
            )
            axz.add_patch(left_rect_zoom)

            # regenerate and show small inset images for this variable (use unique filenames)
            mid_atoms = lj_data_dict["atoms"][0].copy()
            left_atoms = lj_data_dict["atoms"][1].copy()
            mid_atoms[-1].symbol = "O"
            left_atoms[-1].symbol = "O"
            mid_atoms.cell = [0, 0, 0]
            left_atoms.cell = [0, 0, 0]
            right_atoms = left_atoms.copy()
            right_atoms.positions[:, 0] *= -1


            tmp_left = Path(working_dir, "tmp_left.png")


            left_atoms.write(tmp_left)

            try:
                img_left = mpimg.imread(tmp_left)

                ax_left_inset = axz.inset_axes([0.4, -0.05, 0.2, 0.2])
                ax_left_inset.imshow(img_left)
                ax_left_inset.axis("off")

            except Exception:
                # if image read fails, continue without insets
                pass

        # remove any unused subplots
        for ax in axes_zoom[len(all_lj_data_dict) :]:
            fig_zoom.delaxes(ax)

        plt.tight_layout()
        plt.savefig(Path(working_dir, "saddlepoint_benchmark_results_zoom_left.png"), bbox_inches="tight", pad_inches=0.1)
        plt.close(fig_zoom)

        # close the main figure to free resources
        plt.close(fig)
        x = np.arange(len(variable_list))

    # contributions to Q_2GI are Q_in/2 and Q_out/2 so they sum to Q_2GI
    dmb_q_2gi = np.array(
        [(all_q2gi_results_df.loc[v]["Q_2GI"]["ClassicClusteringEuclideanAlgorithmC"] ) for v in variable_list]
    )
    dmb_q_in = np.array(
        [(all_q2gi_results_df.loc[v]["Q_in"]["ClassicClusteringEuclideanAlgorithmC"]) for v in variable_list]
    )
    dmb_q_out = np.array(
        [(all_q2gi_results_df.loc[v]["Q_out"]["ClassicClusteringEuclideanAlgorithmC"]) for v in variable_list]
    )

    eh_q_2gi = np.array(
        [(all_q2gi_results_df.loc[v]["Q_2GI"]["HashingClusteringGaussAlgorithm_N200"]) for v in variable_list]
    )
    eh_q_in = np.array(
        [(all_q2gi_results_df.loc[v]["Q_in"]["HashingClusteringGaussAlgorithm_N200"])for v in variable_list]
    )
    eh_q_out = np.array(
        [(all_q2gi_results_df.loc[v]["Q_out"]["HashingClusteringGaussAlgorithm_N200"]) for v in variable_list]
    )

    width = 0.4
    # DMB stacked bars (Q_in on bottom, Q_out stacked above)
    plt.figure(figsize=(12, 4), dpi=dpi)
    plt.bar(x - width / 2, dmb_q_in/(dmb_q_in + dmb_q_out) * dmb_q_2gi, width=width, label="DMB Q_in", color="#1f77b4", align="center")
    plt.bar(x - width / 2, dmb_q_out/(dmb_q_in + dmb_q_out) * dmb_q_2gi, width=width, bottom=dmb_q_in/(dmb_q_in + dmb_q_out) * dmb_q_2gi, label="DMB Q_out", color="#aec7e8", align="center")

    # EH stacked bars
    plt.bar(x + width / 2, eh_q_in/(eh_q_in + eh_q_out) * eh_q_2gi, width=width, label="EH Q_in", color="#ff7f0e", align="center")
    plt.bar(x + width / 2, eh_q_out/(eh_q_in + eh_q_out) * eh_q_2gi, width=width, bottom=eh_q_in/(eh_q_in + eh_q_out) * eh_q_2gi, label="EH Q_out", color="#ffbb78", align="center")
    if len(variable_list) > 1:
        plt.xticks(range(len(variable_list)), variable_list)
    else:
        plt.xticks([])  # hide x-ticks when there's only one variable
    
    plt.xticks(rotation=45)
    plt.xlabel(variable_name)
    plt.ylabel(r"$Q_{2GI}$")
    # plt.title(r"$Q_{2GI}$" + " Scores")
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(Path(working_dir, "saddlepoint_q2gi_results.png"), bbox_inches="tight", pad_inches=0.1)


    plt.clf()
    temps = [all_lj_data_dict[i]['temperature'] for i in variable_list]
    plt.plot(
        temps,
        [all_q2gi_results_df.loc[i]["Q_2GI"]["ClassicClusteringEuclideanAlgorithmC"] for i in variable_list],
        color="blue",
        label="DMB",
        marker="o",
        markersize=5,
        linewidth=2,
    )
    plt.plot(
        temps,
        [all_q2gi_results_df.loc[i]["Q_2GI"]["HashingClusteringGaussAlgorithm_N200"] for i in variable_list],
        color="orange",
        label="EH",
        marker="o",
        markersize=5,
        linewidth=2,
    )

    plt.xscale('log')
    plt.xlabel("Temperature (K)")
    plt.ylabel(r"$Q_{2GI}$")
    plt.legend(['DMB', 'EH'])
    plt.tight_layout()
    plt.savefig(Path(working_dir, "saddlepoint_q2gi_vs_temperature.png"), bbox_inches="tight", pad_inches=0.1)

if __name__ == "__main__":
    
    size_list=[5]
    size_list=np.array(list(range(2, 150)))  
    # std_dev_list=np.round(np.array(list(range(1, 100))) * 0.001, 3)
    std_dev_list=[0.01]
    if len(size_list) > len(std_dev_list):
        size_name='scan'
        std_dev_name=f"{std_dev_list[0]}"
        variable_name='LJ Cluster Size'
    else:
        size_name=f"{size_list[0]}"
        std_dev_name='scan'
        variable_name='Rattle Std Dev (Å)'

    working_dir = Path(f"saddlepoint_nb_results/size_{size_name}_stddev_{std_dev_name}")
    # working_dir = Path("saddlepoint_nb_results/json_save_test")
    print(f"Working directory: {working_dir}")
    all_lj_data_dict=two_gi_test(
        size_list=size_list,
        std_dev_list=std_dev_list,
        working_dir=Path(working_dir),
        regenerate_data=False,
        read_json=True,
        verbose=0,
        dummy_run=False
    )
    # refined_lj_data_dict = {0.005:all_lj_data_dict[0.005],0.02:all_lj_data_dict[0.02], 0.05:all_lj_data_dict[0.05]}
    refined_lj_data_dict = all_lj_data_dict
    # plot_benchmark_results(refined_lj_data_dict, working_dir, variable_list=list(refined_lj_data_dict.keys()), variable_name='σ of x position of moving atom in tuning data', dpi=300, zoom_plot=True)
    plot_benchmark_results(refined_lj_data_dict, working_dir, variable_list=list(refined_lj_data_dict.keys()), variable_name=variable_name, dpi=300, zoom_plot=True)