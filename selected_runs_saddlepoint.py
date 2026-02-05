from pathlib import Path

import numpy as np
from single_saddlepoint import two_gi_test
from plot_saddlepoint import plot_temp_weighted_interpolation_paths, plot_q2gi_bars, plot_q2gi_lines, plot_adv
from saddlepoint import SaddlePointBenchmark
from readysetgo.structure_clustering.global_descriptors.atomic_distances_descriptor import AtomicDistancesDescriptor
from set_up_clustering_algs import set_up_clustering_algorithms
from ase.calculators.lj import LennardJones


n = 200
alg_list = [
    f"hash_gauss_{n}",
    "classic_e_c",
]
cluster_object_dict = set_up_clustering_algorithms(AR=0.5, algorithms=alg_list, )
base_dir = Path("saddlepoint_nb_results")
std_dev_list = np.round(np.array([0.001, 0.002, 0.005, 0.01, 0.02, 0.04]), decimals=5)
run=True

if run:
    global_descriptor = AtomicDistancesDescriptor()
    global_descriptor.set_attribute('dimensions', 128)
    for i in range(40, 65):
        runs_type_dict={
            'std_dev_scan_size':std_dev_list, 
            'size_scan_std_dev': [i]}


        job_types={}
        for std in runs_type_dict['std_dev_scan_size']:
            for size in runs_type_dict['size_scan_std_dev']:
                job_types[f'std_{std}_size_{size}']=[std, size]

        print(job_types)
                

        for job, params in job_types.items():
            print(f"{job}:{params}")
            # std_dev_list = np.round(np.array(list(range(1, 101))) * 0.001, 3)

            working_dir = Path(base_dir, Path(job))
            print(f"Working directory: {working_dir}")

            sp_benchmark_obj = SaddlePointBenchmark(
                input_data_dir=Path("saddlepoint_data"),
                cluster_object_dict=cluster_object_dict,
                global_descriptor=global_descriptor,
                calculator=LennardJones(),
                results_dir=Path(working_dir),
                use_default_values=False,
                struc_cap=0,
                number_of_rattled_strucs=500,
            )
            lj_data_dict = two_gi_test(
                std_dev=params[0],
                size=params[1],
                saddlepoint_object=sp_benchmark_obj,
                working_dir=Path(working_dir),
                regenerate_data=False,
                read_json=True,
                verbose=1,
                dummy_run=False,
            )
            print(lj_data_dict)



        plot_q2gi_bars(
                fig_file_name=f"saddlepoint_q2gi_bars_size_{params[1]}.png",
                working_dir=base_dir,
                size=params[1],
                dpi=300,
            )

        plot_temp_weighted_interpolation_paths(working_dir=base_dir,
                                            fig_file_name=f'temp_interpolation_path_size_{params[1]}.png',
                                            size=params[1],
                                            dpi=300)

        plot_temp_weighted_interpolation_paths(working_dir=base_dir,
                                            fig_file_name=f'temp_interpolation_path_size_{params[1]}_zoom.png',
                                            size=params[1],
                                            dpi=300,
                                            zoom=True)
        # plot_benchmark_results(
        #     working_dir,
        #     variable_list=params[1],
        #     variable_name='LJ Cluster Size',
        #     dpi=300,
        #     plots=["all"]
        # )

plot_q2gi_lines(
        fig_file_name="saddlepoint_q2gi_lines.png",
        working_dir=base_dir,
        std_devs=list(std_dev_list),
        # std_devs=[0.002, 0.02, 0.04],
        # size_range=[2, 11],
        dpi=300,
    )

# plot_adv(working_dir=Path("saddlepoint_nb_results"),
#          job_list=["std_0.001_size_2", "std_0.01_size_2"])