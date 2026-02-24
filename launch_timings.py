from timings import TimingsBenchmark
from set_up_clustering_algs import set_up_clustering_algorithms
from readysetgo.structure_clustering.global_descriptors.atomic_distances_descriptor import AtomicDistancesDescriptor
from ase.calculators.lj import LennardJones
from pathlib import Path
import pandas as pd

working_dir = "timings"

n = 200
alg_list = [
    f"hash_gauss_{n}",
    "classic_e_c",
]
cluster_object_dict = set_up_clustering_algorithms(AR=0.5, algorithms=alg_list)

benchmark_object=TimingsBenchmark(cluster_object_dict=cluster_object_dict,
        global_descriptor=AtomicDistancesDescriptor(),
        number_of_rattled_strucs=1,
        use_default_values=False,
        input_data_dir=Path(working_dir,"data"),
        results_dir=Path(working_dir),
        calculator=LennardJones(),
        struc_cap=0,)

# s_list=benchmark_object.create_random_structure_dataset(number_of_structures=10,
#         number_of_atoms=5,
#         density=1.6,
#         seed=803,
#         assign_global_descriptor=True)
sample_size = 5

generate= False
time_dfs = []
memory_dfs = []
if generate:
    for i in range(sample_size):
        timings_dict_of_dicts, memory_dict_of_dicts = benchmark_object.run_benchmark(step_size=500, number_of_structures=5000, seed=803+i)
        time_dfs.append(pd.DataFrame(timings_dict_of_dicts))
        memory_dfs.append(pd.DataFrame(memory_dict_of_dicts))

    time_df = pd.concat(time_dfs).groupby(level=0).agg(['mean', 'std'])
    memory_df = pd.concat(memory_dfs).groupby(level=0).agg(['mean', 'std'])

    time_df.columns = ['_'.join(col).strip() for col in time_df.columns.values]
    memory_df.columns = ['_'.join(col).strip() for col in memory_df.columns.values]

    time_mean = time_df[[col for col in time_df.columns if col.endswith('_mean')]]
    time_std = time_df[[col for col in time_df.columns if col.endswith('_std')]]
    memory_mean = memory_df[[col for col in memory_df.columns if col.endswith('_mean')]]
    memory_std = memory_df[[col for col in memory_df.columns if col.endswith('_std')]]

    for col in time_mean.columns:
        time_mean = time_mean.rename(columns={col: col.replace('_mean','')})
    for col in time_std.columns:
        time_std = time_std.rename(columns={col: col.replace('_std','')})
    for col in memory_mean.columns:
        memory_mean = memory_mean.rename(columns={col: col.replace('_mean','')})   
    for col in memory_std.columns:
        memory_std = memory_std.rename(columns={col: col.replace('_std','')})

    time_mean.to_csv(Path(working_dir,"timings_mean.csv"))
    time_std.to_csv(Path(working_dir,"timings_std.csv"))
    memory_mean.to_csv(Path(working_dir,"memory_mean.csv"))
    memory_std.to_csv(Path(working_dir,"memory_std.csv"))
# # print(timings_dict_of_dicts.keys())
time_dict_of_dicts = pd.read_csv(Path(working_dir,"timings_mean.csv"), index_col=0).to_dict(orient='dict')
time_std_dict_of_dicts = pd.read_csv(Path(working_dir,"timings_std.csv"), index_col=0).to_dict(orient='dict')
memory_dict_of_dicts = pd.read_csv(Path(working_dir,"memory_mean.csv"), index_col=0).to_dict(orient='dict')
memory_std_dict_of_dicts = pd.read_csv(Path(working_dir,"memory_std.csv"), index_col=0).to_dict(orient='dict')

benchmark_object.double_test(time_dict_of_dicts)
benchmark_object.double_test(memory_dict_of_dicts)

benchmark_object.plot_for_slides(time_dict_of_dicts, time_std_dict_of_dicts)

# benchmark_object.plot_results(time_dict_of_dicts, memory_dict_of_dicts, time_std_dict_of_dicts, memory_std_dict_of_dicts)

# print(s_list)
# print([s.info['global_descriptor'] for s in s_list])