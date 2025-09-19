from ctypes.wintypes import SMALL_RECT
from pathlib import Path
from unittest import result
from pandas import read_csv
from readysetgo.structure_clustering.global_descriptors.atomic_distances_descriptor import (
    AtomicDistancesDescriptor,
)
from seaborn import reset_defaults
from water_rattle import WaterRattleBenchmark
from lj38 import LJ38Benchmark
from saddlepoint import SaddlePointBenchmark
from set_up_clustering_algs import set_up_clustering_algorithms
from ase.calculators.emt import EMT
from ase.calculators.lj import LennardJones
from ase.io import read

alg_list = [
    # 'classic_c',
    # 'classic_e_c',
    # 'hash_1',
    # "hash_10",
    # 'hash_25',
    # 'hash_100',
    # 'hash_250',
    # 'hash_1000',
    # 'hash_997',
    # 'hash_rand_10',
    # 'hash_rand_25',
    # 'hash_rand_100',
    # 'hash_rand_250',
    # 'hash_rand_1000',
    # 'hash_gauss_10',
    # 'hash_gauss_25',
    # 'hash_gauss_100',
    # 'hash_gauss_250',
    # 'hash_gauss_1000', 
    'hash_gauss_2500', 
]
cluster_object_dict = set_up_clustering_algorithms(AR=0.5, algorithms=alg_list)
print(cluster_object_dict.keys())
benchmarks_to_run = [
    "lj38",
    #  "saddlepoint",
    #  "water_rattle"
]

if "water_rattle" in benchmarks_to_run:
    water_rattle_object = WaterRattleBenchmark(
        cluster_object_dict=cluster_object_dict,
        global_descriptor=AtomicDistancesDescriptor(),
        number_of_rattled_strucs=4,
        use_default_values=False,
        input_data_dir=Path("water_rattle_data"),
        results_dir=Path("water_rattle_results"),
        default_ct_dict={},
        calculator=EMT(),
    )

    water_rattle_df = water_rattle_object.run_benchmark(
        cluster_tuning_file_path=Path(
            "water_rattle_tuning_structures/H2O_rattle_99_4MD.extxyz"
        ),
        input_rattle_file=Path("water_rattle_data/H2O_rattle_99.extxyz"),
        read_csv=False,
    )
    water_rattle_object.plot_results(water_rattle_df)

if "lj38" in benchmarks_to_run:
    lj38_object = LJ38Benchmark(
        cluster_object_dict=cluster_object_dict,
        global_descriptor=AtomicDistancesDescriptor(),
        number_of_rattled_strucs=19,
        use_default_values=False,
        input_data_dir=Path("lj38_data"),
        results_dir=Path("lj38_results"),
        default_ct_dict={},
        calculator=LennardJones(),
        struc_cap=100,
    )

    lj38_df = lj38_object.run_benchmark(
        rattled_lj38_file_path=Path(
            lj38_object.results_dir, "md300_20_all_lj38.xyz"
        ),
        input_data_file_path=Path(lj38_object.input_data_dir, "all_lj38.xyz"),
        range_min_max=True,
        steps=100,
        vote=True,
    )
    # lj38_object.quick_tol_check(
    #     read(Path(lj38_object.results_dir, "md300_20_3s_all_lj38.xyz"), ":"),
    #     tolerance_dict={"HashingClusteringAlgorithm_N10_ar": 0.801,
    #                     "HashingClusteringGaussAlgorithm_N1000": 0.5},
    # )

    print(lj38_df)
    lj38_object.plot_results(lj38_df)

    

if "saddlepoint" in benchmarks_to_run:
    saddlepoint_object = SaddlePointBenchmark(
        cluster_object_dict=cluster_object_dict,
        global_descriptor=AtomicDistancesDescriptor(),
        number_of_rattled_strucs=1999,
        use_default_values=False,
        input_data_dir=Path("saddlepoint_data"),
        results_dir=Path("saddlepoint_results"),
        default_ct_dict={},
        calculator=LennardJones(),
    )

    saddlepoint_df = saddlepoint_object.run_benchmark(
        input_rattle_file=Path("saddlepoint_data/saddlepoint_rattled.xyz"),
    )
    print(saddlepoint_df)
    saddlepoint_object.plot_results(saddlepoint_df)
