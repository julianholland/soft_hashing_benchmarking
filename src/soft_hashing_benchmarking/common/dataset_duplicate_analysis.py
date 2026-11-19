"""Tolerance probe over a vector dataset. Copied from multi_hash_paper_data
(benchmarks/dataset_duplicate_analysis.py); changes: package imports, unused tkinter import dropped, and the
MultiHashing memory log uses deduplicate_lib 1.0's ``sorted_hashes`` (``hash_dict`` was removed in 1.0); logger named ``database_analysis`` (was ``timings_and_memory_benchmark``).
"""

from pathlib import Path
import polars as pl
import numpy as np
from deduplicate_lib.core.duplicate_detection_algorithm import DuplicateDetectionAlgorithm
from deduplicate_lib.plugins.duplicate_detection_algorithms.multi_hashing import MultiHashing
from tqdm import tqdm
from pympler import asizeof
from time import time
from soft_hashing_benchmarking.common.logging_utils import setup_logger, time_logger, write_used_memory_of_object_to_logger



class DatabaseAnalyser:
    def __init__(
        self,
        vector_array: np.ndarray,
        dda_object: DuplicateDetectionAlgorithm,
        output_dir: Path,
        subset_size: int = 100,
    ):
        
        self.vector_array = vector_array
        self.dda_object = dda_object
        self.output_dir = output_dir
        self.subset_size = subset_size
        self.logger = setup_logger(self.output_dir / "run.log", "database_analysis")

        methods_to_time = [
            "tolerance_probe",
            "choose_vector_array_subset",
            "get_file_path",
        ]
        for method_name in methods_to_time:
            method = getattr(self, method_name)
            setattr(self, method_name, time_logger(logger=self.logger)(method))


    def choose_vector_array_subset(self, seed=803) -> np.ndarray:
        rng = np.random.default_rng(seed)

        if self.subset_size < 0:
            number_of_structures = len(self.vector_array)
        else:
            number_of_structures = self.subset_size
        return rng.choice(len(self.vector_array), size=number_of_structures, replace=False)
    
    def get_file_path(self):
        file_path = Path(self.output_dir,f"tolerance_probe_results_{str(self.dda_object).split('(')[0]}.csv")
        if isinstance(self.dda_object, MultiHashing):
            file_path = Path(self.output_dir,file_path.stem + f"_perturbations_{self.dda_object.perturbations}.csv")
        return file_path


    def tolerance_probe(self, step_size, steps):
        base_tol=1E-8
        
        struc_per_tol={}
        eliminations_per_tol={}
        eliminations=0
        # write_used_memory_of_object_to_logger(self.logger, self.vector_array, 'total_vector_array')
        vector_indices=self.choose_vector_array_subset(seed=803)
        dataset_length=len(vector_indices)
        self.dda_object.max_vector_array_size = dataset_length
        self.dda_object.set_dataset_array(self.vector_array[vector_indices])
        # write_used_memory_of_object_to_logger(self.logger, self.dda_object.dataset_array, 'dataset_array')

        file_path = self.get_file_path()

        for var_tol in tqdm(np.linspace(base_tol, step_size, steps)):
            self.dda_object.tolerance = var_tol

            self.dda_object.pre_dda_processing()
            if isinstance(self.dda_object, MultiHashing):
                write_used_memory_of_object_to_logger(self.logger, self.dda_object.sorted_hashes, 'sorted_hashes')
                


            
            unique_structures= self.dda_object.get_dataset_unique_structures()

            total_eliminations = dataset_length - unique_structures
            new_eliminations = total_eliminations - eliminations
            eliminations += new_eliminations
            eliminations_per_tol[var_tol] = new_eliminations

            struc_per_tol[var_tol] = unique_structures
            
            df=pl.DataFrame({
                "Tolerance": list(struc_per_tol.keys()),
                "Unique Structures": list(struc_per_tol.values()),
                "New Eliminations": list(eliminations_per_tol.values()),
            })
            
            df.write_csv(file_path)
