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
    size: int,
    std_dev: float,
    saddlepoint_object: SaddlePointBenchmark,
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



    completed_variable_list = []
    if read_json and len(list(Path.glob((Path(working_dir)), "lj_data.json"))) > 0:
        if test_json_load(Path(working_dir, "lj_data.json")):
           return load_lj_data_from_json(Path(working_dir, "lj_data.json"))


    lj_data_dict = {}
    df = saddlepoint_object.run_benchmark(
        lj_cluster_size=size,
        unique_condition="ar",
        fmax=None,
        md_temp=30000,
        regenerate_data=regenerate_data,
        verbose=verbose,
        rattle_std=std_dev,
        dummy_run=dummy_run,
    )

    lj_data_dict["df"] = df
    lj_data_dict["atoms"] = [
        read(
            Path(
                working_dir, "saddlepoint_full_tuning_data.xyz"
            ),
            index="1",
        ),
        read(
            Path(
                working_dir, "saddlepoint_full_tuning_data.xyz"
            ),
            index="0",
        ),
    ]
    tuning_data = read(
        Path(working_dir, "lj_deformed_tuning_data.xyz"),
        index=":",
    )
    moving_atom_tuning_x_pos = [atoms[0].position[0] for atoms in tuning_data]

    lj_data_dict["mean_displacement"] = [
        np.mean(moving_atom_tuning_x_pos),
        np.std(moving_atom_tuning_x_pos),
    ]
    lj_data_dict["temperature"] = (
        calculate_temperature_from_rattled_structures(tuning_data)
    )
        
    # if verbose > 0:
    #     print(
    #         f"Mean displacement of moving atom for {variable_name}: {lj_data_dict['mean_displacement'][0]} +/- {lj_data_dict['mean_displacement'][1]}"
    #     )
    lj_data_dict["cell_length"] = read(Path(working_dir, "saddlepoint_full_tuning_data.xyz"), index=0).cell[0, 0]
    lj_data_dict["q2gi"] = calculate_q2gi(lj_data_dict)
    # print(lj_data_dict["q2gi"])

    save_to_json(
        lj_data_dict, working_dir
    )

    return lj_data_dict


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
    lj_data_dict, working_dir: Path = Path(".")
):
    json_path = Path(working_dir, "lj_data.json")

    # Prepare JSON-serializable payload for this variable, embedding the DataFrame
    # convert df index into a column named 'x' and produce list-of-records
    df = lj_data_dict["df"]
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
        lj_data_dict["atoms"][0].write(buf_mid, format="xyz")
        lj_data_dict["atoms"][1].write(buf_left, format="xyz")
        atoms_mid_xyz = buf_mid.getvalue()
        atoms_left_xyz = buf_left.getvalue()
    except Exception:
        # best-effort; leave as None if it fails
        pass
    
    
    new_dict = {
        "temperature": float(lj_data_dict["temperature"]),
        "q2gi": lj_data_dict["q2gi"],
        "mean_disp_mean": float(lj_data_dict["mean_displacement"][0]),
        "mean_disp_std": float(lj_data_dict["mean_displacement"][1]),
        "cell_length": float(lj_data_dict["cell_length"]),
        "df": df_records_py,
        "atoms_mid_xyz": atoms_mid_xyz,
        "atoms_left_xyz": atoms_left_xyz,
    }

    # save single JSON that contains per-variable metadata and the full DataFrame data

    with open(json_path, "w") as jf:
        json.dump(pyify(new_dict), jf, indent=2)

def load_lj_data_from_json(json_input):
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

    # def _try_parse_key(k):
    #     # try to recover numeric keys (int/float) if appropriate
    #     try:
    #         if isinstance(k, str) and "." in k:
    #             return float(k)
    #         return int(k)
    #     except Exception:
    #         try:
    #             return float(k)
    #         except Exception:
    #             return k

    # reconstructed = {}
    # for sk, rec in j.items():
    #     key = _try_parse_key(sk)

    #     # reconstruct DataFrame from list-of-records
    #     df = None
    try:
        records = j.get("df", None)
        if records is not None:
            df = pd.DataFrame(records)
            # restore index column named 'x' if present
            if "x" in df.columns:
                df = df.set_index("x")
                # convert index to numeric
                df.index = pd.to_numeric(df.index, errors="coerce").astype(float)
            # convert other columns to numeric where possible
            for c in df.columns:
                df[c] = pd.to_numeric(df[c])
    except Exception:
        df = None

    # reconstruct ASE Atoms from embedded XYZ strings (best-effort)
    atoms_mid = None
    atoms_left = None
    try:
        if j.get("atoms_mid_xyz", None):
            atoms_mid = read(
                io.StringIO(j["atoms_mid_xyz"]), format="xyz", index=0
            )
    except Exception:
        atoms_mid = None
    try:
        if j.get("atoms_left_xyz", None):
            atoms_left = read(
                io.StringIO(j["atoms_left_xyz"]), format="xyz", index=0
            )
    except Exception:
        atoms_left = None

    # repopulate the structure similar to original all_lj_data_dict entries
    reconstructed = {
        "temperature": float(j.get("temperature"))
        if j.get("temperature") is not None
        else None,
        "q2gi": dict(j.get("q2gi")) if j.get("q2gi") is not None else None,
        "mean_disp_mean": float(j.get("mean_disp_mean"))
        if j.get("mean_disp_mean") is not None
        else None,
        "mean_disp_std": float(j.get("mean_disp_std"))
        if j.get("mean_disp_std") is not None
        else None,
        "cell_length": float(j.get("cell_length"))
        if j.get("cell_length") is not None
        else None,
        "df": df,
        "atoms": [atoms_mid, atoms_left],
        # also expose convenience tuple for mean_displacement like original code used
        "mean_displacement": [
            float(j.get("mean_disp_mean"))
            if j.get("mean_disp_mean") is not None
            else None,
            float(j.get("mean_disp_std"))
            if j.get("mean_disp_std") is not None
            else None,
        ],
    }

    return reconstructed


def test_json_load(json_path):
    try:
        _ = load_lj_data_from_json(json_path)
        return True
    except Exception as e:
        print(f"Error loading JSON: {e}")
        return False


def calculate_q2gi(lj_data_dict, verbose: int = 0):
    left_range = [
        lj_data_dict["mean_displacement"][0] - lj_data_dict["mean_displacement"][1],
        lj_data_dict["mean_displacement"][0] + lj_data_dict["mean_displacement"][1],
    ]
    mid_range = [
        (lj_data_dict["cell_length"] / 4) - lj_data_dict["mean_displacement"][1],
        (lj_data_dict["cell_length"] / 4) + lj_data_dict["mean_displacement"][1],
    ]

    left_df = lj_data_dict["df"][
        (lj_data_dict["df"].index >= left_range[0])
        & (lj_data_dict["df"].index <= left_range[1])
    ]
    mid_df = lj_data_dict["df"][
        (lj_data_dict["df"].index >= mid_range[0])
        & (lj_data_dict["df"].index <= mid_range[1])
    ]
    out_df = lj_data_dict["df"][
        (lj_data_dict["df"].index < left_range[0])
        | (lj_data_dict["df"].index > left_range[1])
        & (lj_data_dict["df"].index < mid_range[0])
        | (lj_data_dict["df"].index > mid_range[1])
    ]

    
    if verbose > 1:
        plt.hist(lj_data_dict["df"].index, bins=500)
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
        for x in lj_data_dict["df"].columns
    }
    q_out = {x: out_df[x].mean() for x in lj_data_dict["df"].columns}
    q2gi = {x: (q_in[x] + q_out[x]) - 1 for x in lj_data_dict["df"].columns}
    

    return {"Q_in": q_in, "Q_out": q_out, "Q_2GI": q2gi}

