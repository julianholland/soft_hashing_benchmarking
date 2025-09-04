from benchmark_core import Benchmark
from tune_clustering_tolerance import generate_tuning_data, tune_ct
from pathlib import Path
from ase.io import read

class LJ38Benchmark(Benchmark):

    def run_benchmark(self,
                      cluster_tuning_file_path: Path = Path('.'),
                      input_rattle_file: Path = Path("lj38/all_lj38.xyz"),
                    # read_csv: bool = True,
                    # csv_name: str = "water_rattle_benchmark_results.csv",
                    ):
        self.read_input_data()
        output_dirname = str(Path(cluster_tuning_file_path.parent, "lj38_tuning_structures"))

        if not Path.exists(cluster_tuning_file_path):
            print("Generating tuning data...")
            water_rattle_tune = generate_tuning_data(
                global_descriptor_object=self.global_descriptor,
                calculator=self.calculator,
                input_filename=input_rattle_file,
                output_dirname=output_dirname,
                save_opt=True,
                number_of_md=self.number_of_md,
            )

        else:
            water_rattle_tune = read(cluster_tuning_file_path, ":")

        # tune clustering tolerances
        cluster_tol_dict = self.get_all_cts(
            water_rattle_tune,
        )
        print("Final clustering tolerances:", cluster_tol_dict)