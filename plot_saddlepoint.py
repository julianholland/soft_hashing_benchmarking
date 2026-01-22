import ast
from pathlib import Path

from ase.io import read
from ase.utils import rotate
from single_saddlepoint import load_lj_data_from_json
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize, LogNorm
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.image as mpimg
import numpy as np
import pandas as pd

def get_all_json_of_size(path_list: list[Path]):
    
    data_dict={}
    for path in path_list:
        job=str(path.parts[-2])
        data_dict[job]=load_lj_data_from_json(path)
    return data_dict

def plot_temp_weighted_interpolation_paths(working_dir:Path,
                                           size: int,
                                           fig_file_name: str = 'temp_interpolation_path.png',
                                           zoom: bool = False,
                                           dpi: int = 300):
    
    data_dict=get_all_json_of_size(path_list=list(Path.glob(working_dir, f'*_size_{size}/lj_data.json')))
    
    # fig, axs = plt.subplots(2, 1, figsize=(8, 12), dpi=dpi)
    fig = plt.figure(figsize=(16, 12), dpi=dpi)
    plt.rcParams['legend.fontsize'] = 18
    plt.rcParams['axes.labelsize'] = 22
    plt.rcParams['xtick.labelsize'] = 22
    plt.rcParams['ytick.labelsize'] = 22
    gs = gridspec.GridSpec(2, 2, width_ratios=[20, 1], wspace=0.05, hspace=0.3)

    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[1, 0], sharex=ax0)
    cax0 = fig.add_subplot(gs[0, 1])
    cax1 = fig.add_subplot(gs[1, 1])


    norm = LogNorm(1e-1, max(lj_data['temperature'] for lj_data in data_dict.values()))
    sm = plt.cm.ScalarMappable(cmap='Blues', norm=norm)
    osm = plt.cm.ScalarMappable(cmap='Oranges', norm=norm)
    sm.set_array([])  # Only needed for older versions of matplotlib

    count=0
    for std_dev in sorted(data_dict.keys(), reverse=True):
        lj_data = data_dict[std_dev]
        df = lj_data['df']
        temperature = lj_data['temperature']

        # ClassicClusteringEuclideanAlgorithmC subplot
        ax0.plot(df.index, df['ClassicClusteringEuclideanAlgorithmC'], 
                    c=osm.to_rgba(temperature), linewidth=2)
        ax0.set_ylabel('Uniqueness of the\nVariable x Isomer\nusing DMB')

        # HashingClusteringGaussAlgorithm_N200 subplot
        ax1.plot(df.index, df['HashingClusteringGaussAlgorithm_N200'], 
                    c=sm.to_rgba(temperature), linewidth=2)
        ax1.set_xlabel('X Coordinate of the Variable Atom in Variable x Isomer')
        ax1.set_ylabel('Uniqueness of the\nVariable x Isomer\nusing EH')


        # left_rect = patches.Rectangle(
        #         (lj_data['mean_disp_mean'] - lj_data['mean_disp_std'], 0),
        #         2 * lj_data['mean_disp_std'],
        #         1.05,
        #         linewidth=0,
        #         facecolor="red",
        #         alpha=0.9,
        #     )
        # ax0.add_patch(left_rect)
        # # ax1.add_patch(left_rect)

        # mid_rect = patches.Rectangle(
        #     (lj_data['cell_length'] / 4 - lj_data['mean_disp_std'], 0),
        #     2 * lj_data['mean_disp_std'],
        #     1.05,
        #     linewidth=0.1,
        #     edgecolor="black",
        #     facecolor="white",
        #     alpha=1,
        # )
        # ax0.add_patch(mid_rect)
        # ax1.add_patch(mid_rect)
        midpoint=lj_data['cell_length'] / 4
        startpoint=lj_data['mean_disp_mean']
        if zoom:
            countinterval=3
        else:
            countinterval=8
        if count % countinterval == 0:
            ax0.axvline(startpoint + lj_data['mean_disp_std'], color=osm.to_rgba(temperature), linewidth=1, linestyle='--')
            ax0.axvline(startpoint - lj_data['mean_disp_std'], color=osm.to_rgba(temperature), linewidth=1, linestyle='--')
            ax1.axvline(startpoint + lj_data['mean_disp_std'], color=sm.to_rgba(temperature), linewidth=1, linestyle='--')
            ax1.axvline(startpoint - lj_data['mean_disp_std'], color=sm.to_rgba(temperature), linewidth=1, linestyle='--')
            ax0.axvline(midpoint + lj_data['mean_disp_std'], color=osm.to_rgba(temperature), linewidth=1, linestyle='--')
            ax0.axvline(midpoint - lj_data['mean_disp_std'], color=osm.to_rgba(temperature), linewidth=1, linestyle='--')
            ax1.axvline(midpoint + lj_data['mean_disp_std'], color=sm.to_rgba(temperature), linewidth=1, linestyle='--')
            ax1.axvline(midpoint - lj_data['mean_disp_std'], color=sm.to_rgba(temperature), linewidth=1, linestyle='--')

        
        count+=1
        ax0.set_xlabel('')
        ax0.set_yticks([0, 1])
        ax1.set_yticks([0, 1])
    ax0.tick_params(labelbottom=False) 

    buffer = 0.07 * (df.index.max() - df.index.min())
    if zoom:
        ax0.set_xlim(midpoint - buffer, midpoint + buffer)
        ax1.set_xlim(midpoint - buffer, midpoint + buffer)
    else:
        ax0.set_xlim(startpoint - buffer, midpoint + buffer)
        ax1.set_xlim(startpoint - buffer, midpoint + buffer)
    ax0.axvline(midpoint*3, color='black', linewidth=1, linestyle='--', label=r'$\sigma$ boundaries')
    ax1.axvline(midpoint*3, color='black', linewidth=1, linestyle='--', label=r'$\sigma$ boundaries')
    if zoom:
        ax1.legend(loc="upper center", bbox_to_anchor=(0.8, 1.2))
    else:
        ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2))
    # ax0.legend(loc='center right')
    cbar0 = fig.colorbar(osm, cax=cax0, label='LJ Temperature (K)')
    cbar1 = fig.colorbar(sm, cax=cax1, label='LJ Temperature (K)')


    mid_atoms = lj_data["atoms"][0]
    left_atoms = lj_data["atoms"][1]

    # convert moving atom to different color for visualization
    mid_atoms[-1].symbol = "O"
    left_atoms[-1].symbol = "O"

    cell_length = lj_data["cell_length"]

    mid_atoms.cell = [0, 0, 0]
    left_atoms.cell = [0, 0, 0]

    mid_atoms.write(Path(working_dir, "tmp_mid.png"))
    left_atoms.write(Path(working_dir, "tmp_left.png"))
    # right_atoms.write(Path(working_dir, "tmp_right.png"))


    img_mid = mpimg.imread(Path(working_dir, "tmp_mid.png"))
    img_left = mpimg.imread(Path(working_dir, "tmp_left.png"))
    # img_right = mpimg.imread(Path(working_dir, "tmp_right.png"))
    # img_right = img_left[]

    # Place the image in a corner of the plot (inset)

    if zoom:
        ax_right_inset = ax1.inset_axes([0.4, 1.1, 0.2, 0.2])
        ax_right_inset.imshow(img_mid)
        ax_right_inset.axis("off")
        ax_right_inset.text(0.5, -0.35, 'Equidistant x Isomer', ha='center', transform=ax_right_inset.transAxes, fontsize=12)

    else:
        ax_left_inset = ax1.inset_axes([-0.01, 1.1, 0.2, 0.2])
        ax_left_inset.imshow(img_left)
        ax_left_inset.axis("off")
        ax_left_inset.text(0.5, -0.35, 'Low x Isomer', ha='center', transform=ax_left_inset.transAxes, fontsize=12)

        ax_right_inset = ax1.inset_axes([0.79, 1.1, 0.2, 0.2])
        ax_right_inset.imshow(img_mid)
        ax_right_inset.axis("off")
        ax_right_inset.text(0.5, -0.35, 'Equidistant x Isomer', ha='center', transform=ax_right_inset.transAxes, fontsize=12)


    # plt.tight_layout()
    plt.savefig(Path(working_dir, fig_file_name), bbox_inches='tight', pad_inches=0.1)
    # cbar = plt.colorbar(sm, ax=axs, location='right',label='Temperature')  # Add color scale
    # plt.tight_layout()
    # plt.savefig(Path(working_dir, fig_file_name), bbox_inches='tight', pad_inches=0.1)



def plot_q2gi_bars(
        fig_file_name="saddlepoint_q2gi_bars.png",
        working_dir: Path = Path("."),
        size:int = 8,
        dpi: int = 300,
    ):
        data_dict=get_all_json_of_size(path_list=list(Path.glob(working_dir, f'*_size_{size}/lj_data.json')))
        print('length of data_dict:', len(data_dict))
        all_q2gi_data_dict = {}
        for variable, data in data_dict.items():
            all_q2gi_data_dict[variable] = data['q2gi']

        all_q2gi_results_df = pd.DataFrame(all_q2gi_data_dict).T
        
        clustering_algorithms = [alg for alg in ast.literal_eval(str(all_q2gi_results_df.loc[list(all_q2gi_results_df.index)[0]]["Q_2GI"])).keys()]
        q_2gi_dict = {}
        print('clustering algorithms:', clustering_algorithms)
        print([v for v in all_q2gi_results_df.index])
        for clustering_alg in clustering_algorithms:
            print(f"Clustering Algorithm: {clustering_alg}")
            alg_q_2gi = np.array(
            [
                (
                ast.literal_eval(str(all_q2gi_results_df.loc[v]["Q_2GI"]))[
                    clustering_alg
                ]
                )
                for v in all_q2gi_results_df.index
            ]
            )
            alg_q_in = np.array(
            [
                (
                ast.literal_eval(str(all_q2gi_results_df.loc[v]["Q_in"]))[
                    clustering_alg
                ]
                )
                for v in all_q2gi_results_df.index
            ]
            )
            alg_q_out = np.array(
            [
                (
                ast.literal_eval(str(all_q2gi_results_df.loc[v]["Q_out"]))[
                    clustering_alg
                ]
                )
                for v in all_q2gi_results_df.index
            ]
            )
            q_2gi_dict[clustering_alg] = np.array([alg_q_2gi, alg_q_in, alg_q_out])
            print(q_2gi_dict)
        width = 0.8/len(clustering_algorithms)  # width of the bars
        x = np.arange(len(all_q2gi_results_df))
        # DMB stacked bars (Q_in on bottom, Q_out stacked above)
        fig, ax = plt.subplots(figsize=(12, 4), dpi=dpi)
        clustering_alg_titles = {
            'ClassicClusteringEuclideanAlgorithmC': 'Distance-Matrix-Based',
            'HashingClusteringGaussAlgorithm_N200': 'Ensemble Hashing',
        }
        for idx, clustering_alg in enumerate(clustering_algorithms):
            q_2gi_alg=q_2gi_dict[clustering_alg]
            positions= x - (width / 2) + (idx * width)
            # pick a base color from the tab10 colormap and make a lighter variant for the "out" bars
            base_color = plt.cm.tab10(idx % 10)
            base_rgb = base_color[:3]
            light_rgb = tuple((c + 1.0) / 2.0 for c in base_rgb)

            ax.bar(
            positions,
            q_2gi_alg[1] / (q_2gi_alg[1] + q_2gi_alg[2]) * q_2gi_alg[0],
            width=width,
            color=base_rgb,
            label=f"{clustering_alg_titles[clustering_alg]} {r'$Q_{in}$'}",
            align="center",
            )
            ax.bar(
            positions,
            q_2gi_alg[2] / (q_2gi_alg[1] + q_2gi_alg[2]) * q_2gi_alg[0],
            width=width,
            bottom=(
                q_2gi_alg[1] / (q_2gi_alg[1] + q_2gi_alg[2]) * q_2gi_alg[0]
            ),
            color=light_rgb,
            label=f"{clustering_alg_titles[clustering_alg]} {r'$Q_{out}$'}",
            align="center",
            )

        if len(all_q2gi_results_df) > 1:
            ax.set_xticks(range(len(all_q2gi_results_df)))
            ax.set_xticklabels(all_q2gi_results_df.index, rotation=45, fontsize=8)
            # Add secondary x-axis for temperature
            ax2 = ax.secondary_xaxis('top')
            temperatures = [data_dict[std_dev]['temperature'] for std_dev in all_q2gi_results_df.index]
            ax2.set_xticks(range(len(all_q2gi_results_df)))
            ax2.set_xticklabels([f'{t:.2f}' for t in temperatures], rotation=45, fontsize=8)
            ax2.set_xlabel('LJ Temperature (K)', fontsize=16)
        else:
            ax.set_xticks([])

        ax.set_xlabel("Standard Deviation of the Rattle Perturbation", fontsize=16)
        
        ax.set_ylabel(r"$Q_{2GI}$", fontsize=16)
        ax.tick_params(axis='y', labelsize=8)
        # ax.set_title(r"$Q_{2GI}$" + " Scores")
        ax.legend(loc="upper center", fontsize=8, bbox_to_anchor=(0.5, -0.25), ncol=len(clustering_algorithms))

        # plt.tight_layout()
        plt.savefig(
            Path(working_dir, fig_file_name), bbox_inches="tight", pad_inches=0.1
        )

def plot_q2gi_lines(
        fig_file_name="saddlepoint_q2gi_lines.png",
        std_devs: list = [0.01],
        size_range: list = [],
        working_dir: Path = Path("."),
        dpi: int = 300,
    ):
    
    for std_dev in std_devs:
        path_list=list(Path.glob(working_dir, f'std_{std_dev}_*/lj_data.json'))
        data_dict=get_all_json_of_size(path_list)
        size_list=[int(key.split('_')[-1]) for key in data_dict.keys()]
        # Sort by size_list

        eh_q2gi_list=[data_dict[std_dev]['q2gi']['Q_2GI']['HashingClusteringGaussAlgorithm_N200'] for std_dev in (data_dict.keys())]
        dmb_q2gi_list=[data_dict[std_dev]['q2gi']['Q_2GI']['ClassicClusteringEuclideanAlgorithmC'] for std_dev in (data_dict.keys())]

        sorted_pairs = sorted(zip(size_list, eh_q2gi_list, dmb_q2gi_list))
        sorted_size_list, sorted_eh_q2gi_list, sorted_dmb_q2gi_list = zip(*sorted_pairs)    
        eh_mean=np.mean(np.array(sorted_eh_q2gi_list))
        dmb_mean=np.mean(np.array(sorted_dmb_q2gi_list))
        print('eh mean:', eh_mean, ', dmb mean:', dmb_mean)
        if eh_mean > dmb_mean:
            print(f'EH better than DMB by {100*((eh_mean/dmb_mean)-1)}%')
        else:
            print(f'DMB better than EH by {100*((dmb_mean/eh_mean)-1)}%')

        plt.plot(sorted_size_list, sorted_eh_q2gi_list, label=rf'$\sigma={std_dev}$')
        plt.plot(sorted_size_list, sorted_dmb_q2gi_list, linestyle='--', color=plt.gca().lines[-1].get_color())
    
    plt.axhline(2, color='black',label="ensemble hashing")
    plt.axhline(2, color='black', linestyle='--', label="distance-matrix-based")
    plt.legend()
    plt.xticks(rotation=45)
    if size_range:
        plt.xlim(size_range[0], size_range[1])
    plt.xlabel("Lennard-Jones Cluster Size")
    plt.ylabel(r"$Q_{2GI}$")
    plt.ylim(-0.05, 1.05)

    plt.savefig(
            Path(working_dir, fig_file_name), bbox_inches="tight", pad_inches=0.1, dpi=dpi
        )
        
def plot_adv(fig_file_name="saddlepoint_adv_plot.png",
             working_dir: Path = Path("."),
             job_list: list = ["std_0.01_size_5"],
             dpi: int = 300):
    
    for job_idx, job in enumerate(job_list):
        atoms_list=read(Path(working_dir, f'{job}/saddlepoint_full_tuning_data.xyz'), ':')
        global_descriptors=[atoms.info['global_descriptor'] for atoms in atoms_list]
        color = plt.cm.tab10(job_idx % 10)
        plt.axhline(2, color=color, label=job)
        for global_descriptor in global_descriptors:
            plt.plot(range(len(global_descriptor)), global_descriptor, linewidth=0.1, color=color)
    plt.legend()
    
    plt.ylim(0.25, 0.75)
    plt.xlabel("Index")
    plt.ylabel("Global Descriptor Value")
    plt.savefig(Path(working_dir, fig_file_name), bbox_inches="tight", pad_inches=0.1, dpi=dpi)

def plot_demo_timings(fig_file_name="demo_timings.png",
             working_dir: Path = Path("."),
             dpi: int = 300):
    
    database_sizes=list(range(int(1), int(10E8), int(10E6)))
    dmb_timings=[x/10E4 for x in database_sizes]
    plt.axhline(2, label="Ensemble Hashing", color='orange')
    plt.plot(database_sizes, dmb_timings, label="Distance-Matrix-Based")
    plt.xlabel("Database Size")
    plt.ylabel("Time to add one structure to the database")
    plt.yscale("log")
    plt.xscale("log")
    plt.legend()
    plt.savefig(Path(working_dir, fig_file_name), bbox_inches="tight", pad_inches=0.1, dpi=dpi)