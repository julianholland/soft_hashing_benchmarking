import enum
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm
import numpy as np
from pathlib import Path
import json
from matplotlib.colors import LogNorm


def q2gi_from_json(path: Path) -> tuple:
    """Retrieve Q values from a JSON file.

    Args:
        path (Path): Path to the JSON file.
        clustering_alg (str): Clustering algorithm name.
        scan_type (str): Type of scan.

    Returns:
        tuple: Q_2gi, Q_in, Q_out values.
    """

    if isinstance(path, (str, Path)):
        with open(path, "r") as f:
            j = json.load(f)

    q2gi_dict = {}
    for clustering_alg in j[list(j.keys())[0]]["q2gi"]["Q_2GI"].keys():
        q2gi_dict[clustering_alg] = {
            "Q_in": j[list(j.keys())[0]]["q2gi"]["Q_in"][clustering_alg],
            "Q_out": j[list(j.keys())[0]]["q2gi"]["Q_out"][clustering_alg],
            "Q_2GI": j[list(j.keys())[0]]["q2gi"]["Q_2GI"][clustering_alg],
        }
        q2gi_dict[clustering_alg]["temperature"] = j[list(j.keys())[0]]["temperature"]
        q2gi_dict[clustering_alg]["size"] = int(
            (len(j[list(j.keys())[0]]["atoms_mid_xyz"].split("\n")) - 2)
            / 2  # size of LJ cluster
        )

    return q2gi_dict


# test_path = Path("saddlepoint_nb_results/size_5_stddev_scan_dummy/0.001_lj_data.json")
# print(q2gi_from_json(test_path))
all_alg_dict = {}
i = 0
for path in tqdm(Path.glob(Path("saddlepoint_nb_results"), "**/*_lj_data.json"), total=len(list(Path.glob(Path("saddlepoint_nb_results"), "**/*_lj_data.json")))):
    q2gi_dict = q2gi_from_json(path)
    for alg in q2gi_dict.keys():
        all_alg_dict[i] = {
            "size": q2gi_dict[alg]["size"],
            "temperature": q2gi_dict[alg]["temperature"],
            "Q_2GI": q2gi_dict[alg]["Q_2GI"],
            "algorithm": alg,
        }
        i += 1

max_temp=30000


df = pd.DataFrame.from_dict(all_alg_dict, orient="index")


eh_df = df[df["algorithm"] == "HashingClusteringGaussAlgorithm_N200"]
eh_df = eh_df[eh_df["temperature"] < max_temp]

dmb_df = df[df["algorithm"] == "ClassicClusteringEuclideanAlgorithmC"]
dmb_df = dmb_df[dmb_df["temperature"] < max_temp]


plt.rcParams.update({
    "font.size": 18,
    "axes.titlesize": 20,
    "axes.labelsize": 18,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "legend.fontsize": 16,
})
fig, ax = plt.subplots(2, 1, figsize=(32, 10), gridspec_kw={"hspace": 0.35, "right": 0.88})

temps = eh_df["temperature"]
# ensure positive range for LogNorm
positive_temps = temps[temps > 0]

if positive_temps.empty:
    vmin = 1e-8
    vmax = temps.max() if temps.max() > 0 else 1.0
else:
    vmin = positive_temps.min()
    vmax = positive_temps.max()

norm = LogNorm(vmin=vmin, vmax=vmax)
ax[0].grid(True)

sc0 = ax[0].scatter(
    eh_df["size"],
    eh_df["Q_2GI"],
    c=eh_df["temperature"],
    cmap="viridis",
    norm=norm,
    s=60,
    edgecolor="k",
)
ax[0].set_xlabel("LJ Cluster Size")
ax[0].set_ylabel(r"$Q_{2GI}$")
ax[0].set_title("Ensemble Hashing (N=200) Duplicate Detection")
ax[0].set_ylim(-0.1, 1.1)
ax[0].set_xlim(-3, 155)
ax[0].set_xticks(np.arange(0, 151, 10))


ax[1].grid(True)
sc1 = ax[1].scatter(
    dmb_df["size"],
    dmb_df["Q_2GI"],
    c=dmb_df["temperature"],
    cmap="viridis",
    norm=norm,
    s=60,
    edgecolor="k",
)
ax[1].set_xlabel("LJ Cluster Size")
ax[1].set_ylabel(r"$Q_{2GI}$")
ax[1].set_title("Distance-Matrix-Based Duplicate Detection")
ax[1].set_ylim(-0.1, 1.1)
ax[1].set_xlim(-3, 155)
ax[1].set_xticks(np.arange(0, 151, 10))

# Shared colorbar for temperature (log scale)
cbar = fig.colorbar(sc1, ax=ax.ravel().tolist(), shrink=0.8)
cbar.set_label("Lennard-Jones Temperature (K)\n of Tuning Data (log scale)")

plt.savefig("pareto_plot_size_q2gi.png", dpi=300, bbox_inches="tight")
# df per alg will look like:
# size, std_dev, Q_2GI, algorithm
