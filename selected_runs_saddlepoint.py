from pathlib import Path

from tqdm import std
import numpy as np
from launch_saddlpoint import plot_benchmark_results, two_gi_test

runs_type_dict={
    'std_dev_scan_size':[3, 4, 6, 150],
    'size_scan_std_dev': [0.0005]}


for k, v in runs_type_dict.items():
    print(f"{k}: {v}")
    if k == 'std_dev_scan_size':
        std_dev_list = np.round(np.array(list(range(1, 101))) * 0.001, 3)
        variable_name = "LJ Cluster Size"

        for item in v:    
            working_dir = Path(f"saddlepoint_nb_results/{k}_{item}")
            size_list = [item]   
            print('size_list:', size_list)
            print(f"Working directory: {working_dir}")
            i_lj_data_dict = two_gi_test(
                size_list=size_list,
                std_dev_list=std_dev_list,
                working_dir=Path(working_dir),
                regenerate_data=False,
                read_json=True,
                verbose=0,
                dummy_run=False,
            )
        
            plot_benchmark_results(
                working_dir,
                variable_list=std_dev_list,
                variable_name=variable_name,
                dpi=300,
                plots=["all"]
            )

    elif k == 'size_scan_std_dev':
        size_list = np.array(range(2, 150))
        variable_name = "Rattle Std Dev (Å)"

        for item in v:    
            working_dir = Path(f"saddlepoint_nb_results/{k}_{item}")
            std_dev_list = [item]   
            print(f"Working directory: {working_dir}")
            i_lj_data_dict = two_gi_test(
                size_list=size_list,
                std_dev_list=std_dev_list,
                working_dir=Path(working_dir),
                regenerate_data=False,
                read_json=True,
                verbose=0,
                dummy_run=False,
            )

            plot_benchmark_results(
                working_dir,
                variable_list=size_list,
                variable_name=variable_name,
                dpi=300,
                plots=["all"]
            )
