"""Saddlepoint (two-group interpolation, 2GI) benchmark: can a descriptor + DDA combination tell when an atom
moving between two mirrored LJ clusters is "the same structure" (inside the start / midpoint bands) or not?

Port of multi_hash_paper_data's workflows/converge_perturbed_dataset_size.py on deduplicate_lib >= 1.0. Same
decisions: for every LJ size and rattle magnitude, Q2GI is computed for an increasing number of perturbed (rattled)
structures; MH (MultiHashing, 200 perturbations) and SH (1 perturbation) are averaged over several hashing seeds,
DM (DistanceMatrix) is run once. Rows already in a CSV are skipped, so interrupted runs resume.

Addition here: the benchmark loops over descriptors (ADV, MBTR, GlobalSOAP), each into its own output folder.

Outputs per descriptor in ``output/<descriptor>/``: ``perturbation_magnitude_<m>_size_<n>.csv`` and ``size_data.csv``
(read by plot_saddlepoint.py), and ``run.log`` (every log message).

Terminal: nested progress bars stay on screen for the whole run (descriptors > sizes > rattle magnitudes >
rows = numbers of perturbed structures > benchmark runs of the current row) with the last few log messages below.
"""

import logging

from pathlib import Path

import numpy as np
import polars as pl
from deduplicate_lib.plugins.duplicate_detection_algorithms.distance_matrix import DistanceMatrix
from deduplicate_lib.plugins.duplicate_detection_algorithms.multi_hashing import MultiHashing
from readysetgo.structure_clustering.global_descriptors.global_soap_descriptor import GlobalSOAPDescriptor
from readysetgo.structure_clustering.global_descriptors.mbtr_descriptor import MBTRDescriptor
from tqdm import tqdm

from soft_hashing_benchmarking.benchmarks.two_group_interpolation import TwoGroupInterpolation
from soft_hashing_benchmarking.common.adv_descriptor import ADVDescriptor
from soft_hashing_benchmarking.common.descriptors import set_descriptor_dimensions
from soft_hashing_benchmarking.common.logging_utils import TqdmLogTail

OUTPUT_DIR = Path(__file__).resolve().parent / "output"

SIZES = list(range(2, 11))
PERTURBATION_MAGNITUDES = [5e-1, 1e-1, 5e-2, 1e-2, 5e-3, 1e-3]
SEEDS = [i + 803 for i in range(5)]
PERTURBED_STRUCTURE_COUNTS = [i * 250 for i in range(1, 10)]  # 250 .. 2250
MH_PERTURBATIONS = 200
MBTR_SOAP_DIMENSIONS = 256  # ADV uses its natural size (gd_dimensions=None), as in the paper
RUN_DESCRIPTORS = ["MBTR", "GlobalSOAP"]  # what ``python run_saddlepoint.py`` runs (ADV is already done)
INTERPOLATION_STEPS = 10000
BINARY_SEARCH_STEPS = 30
LOG_TAIL_LINES = 3

COLUMNS = [
    "number_of_perturbed_structures",
    "std_dev of position along x-axis",
    "sh_q_in", "sh_q_out", "sh_q2gi", "sh_q2gi_std_dev",
    "mh_q_in", "mh_q_out", "mh_q2gi", "mh_q2gi_std_dev",
    "dm_q_in", "dm_q_out", "dm_q2gi",
    "temperature",
]


def default_global_descriptors(names: list[str] | None = None) -> list:
    """ADV (paper's ADVDescriptor, natural size) plus readysetgo MBTR and GlobalSOAP (``MBTR_SOAP_DIMENSIONS``).
    ``names`` keeps only those descriptors (by ``str(gd)``), in this order."""
    mbtr, soap = MBTRDescriptor(), GlobalSOAPDescriptor()
    for gd in (mbtr, soap):
        set_descriptor_dimensions(gd, MBTR_SOAP_DIMENSIONS)
    descriptors = [ADVDescriptor(structure=None), mbtr, soap]
    return descriptors if names is None else [gd for gd in descriptors if str(gd) in names]


class Progress:
    """Persistent nested tqdm bars (descriptors / sizes / magnitudes / rows / runs), created once and reset as the
    loops advance so they never disappear, with the last ``LOG_TAIL_LINES`` log messages below them."""

    LEVELS = ("descriptors", "sizes", "magnitudes", "rows", "runs")

    def __init__(self, n_descriptors: int, enabled: bool = True):
        self.enabled = enabled
        options = dict(leave=True, dynamic_ncols=True, disable=not enabled)
        self.bars = {
            level: tqdm(total=n_descriptors if level == "descriptors" else 0, desc=level, position=i, **options)
            for i, level in enumerate(self.LEVELS)
        }
        self.descriptors, self.sizes, self.magnitudes, self.rows, self.runs = self.bars.values()
        self.tail = TqdmLogTail(n_lines=LOG_TAIL_LINES, position=len(self.LEVELS)) if enabled else None

    def __enter__(self) -> "Progress":
        if self.tail is not None:
            self.tail.__enter__()
            # the benchmark's own log, plus deduplicate_lib warnings (they would otherwise print over the bars)
            self.tail.attach(logging.getLogger("two_group_interpolation"), logging.getLogger("deduplicate_lib"))
        return self

    def __exit__(self, *exc) -> None:
        if self.tail is not None:
            self.tail.__exit__(*exc)
        for bar in self.bars.values():  # outermost first, so the final screen reads top-down
            bar.close()


def results_csv(descriptor_dir: Path, perturbation_magnitude: float, size: int) -> Path:
    return Path(descriptor_dir, f"perturbation_magnitude_{perturbation_magnitude}_size_{size}.csv")


def run_row(
    benchmark: TwoGroupInterpolation, n_perturbed_structures: int, seeds: list[int], mh_perturbations: int,
    runs_bar: tqdm | None = None,
) -> dict:
    """One CSV row: SH/MH averaged over ``seeds`` (hashing seeds), DM once."""
    benchmark.number_of_perturbations = n_perturbed_structures
    if runs_bar is not None:
        runs_bar.reset(total=2 * len(seeds) + 1)
    results = {"sh": [], "mh": []}
    for seed in seeds:
        for prefix, perturbations in (("mh", mh_perturbations), ("sh", 1)):
            if runs_bar is not None:
                runs_bar.set_description_str(f"runs ({prefix.upper()} seed {seed})")
            benchmark.dda_object = MultiHashing(perturbations=perturbations, seed=seed)
            results[prefix].append(benchmark.run_benchmark()[:3])  # (q_in, q_out, q2gi)
            if runs_bar is not None:
                runs_bar.update(1)

    if runs_bar is not None:
        runs_bar.set_description_str("runs (DM)")
    benchmark.dda_object = DistanceMatrix()
    dm_q_in, dm_q_out, dm_q2gi, temperature = benchmark.run_benchmark()
    if runs_bar is not None:
        runs_bar.update(1)

    row = {
        "number_of_perturbed_structures": benchmark.number_of_perturbations,
        "std_dev of position along x-axis": benchmark.computed_std_dev,
    }
    for prefix in ("sh", "mh"):
        q_in, q_out, q2gi = np.array(results[prefix]).T
        row.update({
            f"{prefix}_q_in": np.mean(q_in), f"{prefix}_q_out": np.mean(q_out),
            f"{prefix}_q2gi": np.mean(q2gi), f"{prefix}_q2gi_std_dev": np.std(q2gi),
        })
    row.update({"dm_q_in": dm_q_in, "dm_q_out": dm_q_out, "dm_q2gi": dm_q2gi, "temperature": temperature})
    return row


def run_descriptor(
    global_descriptor,
    descriptor_dir: Path,
    sizes: list[int],
    perturbation_magnitudes: list[float],
    seeds: list[int],
    perturbed_structure_counts: list[int],
    mh_perturbations: int,
    interpolation_steps: int,
    binary_search_steps: int,
    progress: Progress,
) -> None:
    descriptor_dir.mkdir(parents=True, exist_ok=True)
    benchmark = TwoGroupInterpolation(
        global_descriptor=global_descriptor,
        dda_object=MultiHashing(perturbations=mh_perturbations),
        number_of_perturbations=perturbed_structure_counts[0],
        perturbation_magnitude=perturbation_magnitudes[0],
        structure_size=sizes[0],
        plot_results=False,
        pdr_threshold_method="tight",
        output_dir=descriptor_dir,
        interpolation_steps=interpolation_steps,
        binary_search_steps=binary_search_steps,
        log_to_console=not progress.enabled,  # with the progress display, messages go to the log tail
    )

    size_dict = {}
    progress.descriptors.set_description_str(f"descriptors ({global_descriptor})")
    progress.sizes.reset(total=len(sizes))
    for size in sizes:
        pert_dict = {}
        progress.sizes.set_description_str(f"sizes (LJ{size})")
        progress.magnitudes.reset(total=len(perturbation_magnitudes))
        for perturbation_magnitude in perturbation_magnitudes:
            output_path = results_csv(descriptor_dir, perturbation_magnitude, size)
            benchmark.perturbation_magnitude = perturbation_magnitude
            benchmark.structure_size = size
            df = pl.read_csv(output_path) if output_path.exists() else pl.DataFrame(schema=COLUMNS)

            progress.magnitudes.set_description_str(f"magnitudes (sigma {perturbation_magnitude})")
            progress.rows.reset(total=len(perturbed_structure_counts))
            for n_perturbed in perturbed_structure_counts:
                progress.rows.set_description_str(f"rows ({n_perturbed} perturbed structures)")
                if n_perturbed not in df["number_of_perturbed_structures"].to_list():  # else already computed
                    row = run_row(benchmark, n_perturbed, seeds, mh_perturbations, runs_bar=progress.runs)
                    df = pl.concat([df, pl.DataFrame(row)], how="vertical_relaxed")
                    df.write_csv(output_path)  # save after every row so interrupted runs resume
                progress.rows.update(1)
            progress.magnitudes.update(1)

            pert_dict[perturbation_magnitude] = df.sort("number_of_perturbed_structures").select(
                "sh_q2gi", "mh_q2gi", "dm_q2gi"
            )[-1].to_dict(as_series=False)
        size_dict[size] = pert_dict
        progress.sizes.update(1)

    size_df = pl.DataFrame({"size": sizes})
    for perturbation_magnitude in perturbation_magnitudes:
        for dda in ["sh_q2gi", "mh_q2gi", "dm_q2gi"]:
            size_df = size_df.with_columns(
                pl.Series(f"{dda} {perturbation_magnitude}", [size_dict[s][perturbation_magnitude][dda][0] for s in sizes])
            )
    size_df.write_csv(Path(descriptor_dir, "size_data.csv"))
    progress.descriptors.update(1)


def main(
    output_dir: Path = OUTPUT_DIR,
    global_descriptors: list | None = None,
    sizes: list[int] = SIZES,
    perturbation_magnitudes: list[float] = PERTURBATION_MAGNITUDES,
    seeds: list[int] = SEEDS,
    perturbed_structure_counts: list[int] = PERTURBED_STRUCTURE_COUNTS,
    mh_perturbations: int = MH_PERTURBATIONS,
    interpolation_steps: int = INTERPOLATION_STEPS,
    binary_search_steps: int = BINARY_SEARCH_STEPS,
    show_progress: bool = True,
) -> None:
    """Run every descriptor. ``global_descriptors=None`` means ADV + MBTR + GlobalSOAP.

    ``show_progress=False``: no bars; log messages print normally instead of in the log tail.
    """
    if global_descriptors is None:
        global_descriptors = default_global_descriptors()
    with Progress(len(global_descriptors), enabled=show_progress) as progress:
        for global_descriptor in global_descriptors:
            run_descriptor(
                global_descriptor,
                Path(output_dir, str(global_descriptor)),
                sizes, perturbation_magnitudes, seeds, perturbed_structure_counts,
                mh_perturbations, interpolation_steps, binary_search_steps, progress,
            )


if __name__ == "__main__":
    main(global_descriptors=default_global_descriptors(RUN_DESCRIPTORS))
