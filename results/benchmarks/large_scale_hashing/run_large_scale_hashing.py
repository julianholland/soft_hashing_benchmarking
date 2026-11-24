"""Large-scale hashing benchmark: N200 MultiHashing with its tables in RAM (MH) vs in an on-disk index (MH-hybrid),
each in its own process under the same hard memory budget (MEMORY_MAX_GB, page cache included, no swap).

Both build BASE_VECTORS (16 M vectors = 25.6 GB of tables, ~2 h each), then grow by STEP_VECTORS per step up to MAX_VECTORS
(30 M = 48 GB). MH is killed by the kernel once it no longer fits (expected near 20 M vectors); the hybrid's index
lives on disk and in whatever page cache the budget leaves. About 16 h in total. Needs deduplicate_lib >= 1.1
(incremental index saves, fenced segments, array pending hashes, appended counts).
The method and its trade-offs are in ``soft_hashing_benchmarking.benchmarks.large_scale_hashing``.

Run it from your own shell, not from a tool that may stop long jobs when the node runs low on memory:
``nohup env -u VIRTUAL_ENV uv run python run_large_scale_hashing.py > output/console.log 2>&1 &``

Outputs in ``output/`` (read by plot_large_scale_hashing.py; variants ``MultiHashing_200`` = MH and
``MultiHashing_200_index`` = MH-hybrid): ``build_``, ``steps_``, ``saves_``, ``status_<variant>.csv`` and
``run.log``. The hybrid's index lives in ``output/hash_index/`` (uncompressed) during the run and is deleted
afterwards.
"""

from pathlib import Path

from deduplicate_lib.core import resources

from soft_hashing_benchmarking.benchmarks.large_scale_hashing import (
    GB,
    disable_compression,
    pending_threshold,
    run_large_scale_benchmark,
)

OUTPUT_DIR = Path(__file__).resolve().parent / "output"

PERTURBATIONS = 200
DIM = 128
TOLERANCE = 0.01
MEMORY_MAX_GB = 32  # hard memory budget of each variant's process (systemd scope MemoryMax, page cache included)
BASE_VECTORS = 16_000_000  # built in one go (25.6 GB of N200 tables)
STEP_VECTORS = 250_000  # vectors added per measured step (56 points from 16 M to 30 M, ~16 for MH)
MAX_VECTORS = 30_000_000  # 48 GB of tables, 1.5 x what MH can hold in the budget
# vectors per add_vectors() call: one per step (inside deduplicate_lib a batch is split into chunks of ~244 k vectors,
# set by BUILD_BUDGET_GB, so larger calls would not read the hybrid's index through fewer times)
ADD_CHUNK = 250_000
STREAMING_SAMPLES = 500  # single additions timed at the start of each step (their median is reported)
# both variants save / merge their pending hashes on deduplicate_lib's schedule for this memory_limit (every 125 M
# pending hashes = 1 GB of sorted arrays, ~625 k vectors); in-memory MH's own memory_limit only has to keep its tables
SAVE_SCHEDULE_MEMORY_LIMIT = "8GB"
IN_MEMORY_MEMORY_LIMIT = "200GB"  # >= 4 x the largest table, so deduplicate_lib keeps in-memory tables
# deduplicate_lib build batches / read chunks sized from this, for both variants; the build peaks about this much
# above the table size
BUILD_BUDGET_GB = 1
# stop a variant whose step takes longer than this; the 1/16-scale pilot implies ~12 min per hybrid step
STEP_SECONDS_LIMIT = 3 * 3600
INDEX_FSYNC = False  # as in the timings run: index files written, not forced to disk on each save


def main(
    output_dir: Path = OUTPUT_DIR,
    base_vectors: int = BASE_VECTORS,
    step_vectors: int = STEP_VECTORS,
    max_vectors: int = MAX_VECTORS,
    memory_max_gb: float | None = MEMORY_MAX_GB,
    variants: tuple[str, ...] = ("MultiHashing_200", "MultiHashing_200_index"),
    streaming_samples: int = STREAMING_SAMPLES,
    add_chunk: int = ADD_CHUNK,
    build_budget_gb: float = BUILD_BUDGET_GB,
    save_schedule_memory_limit: str = SAVE_SCHEDULE_MEMORY_LIMIT,
    in_memory_memory_limit: str = IN_MEMORY_MEMORY_LIMIT,
    step_seconds_limit: float | None = STEP_SECONDS_LIMIT,
    isolate: bool = True,
    show_progress: bool = True,
) -> dict[str, str]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    index_root = output_dir / "hash_index"
    disable_compression(index_root)
    save_limit = resources.parse_memory_limit(save_schedule_memory_limit)
    common = dict(
        output_dir=output_dir,
        base_vectors=base_vectors,
        step_vectors=step_vectors,
        max_vectors=max_vectors,
        flush_threshold=pending_threshold(save_limit),
        build_budget_bytes=int(build_budget_gb * GB),
        streaming_samples=streaming_samples,
        add_chunk=add_chunk,
        dim=DIM,
        tolerance=TOLERANCE,
        perturbations=PERTURBATIONS,
        index_root=index_root,
        index_fsync=INDEX_FSYNC,
        step_seconds_limit=step_seconds_limit,
        show_progress=show_progress,
    )
    settings = {
        "MultiHashing_200": dict(use_index=False, memory_limit=in_memory_memory_limit),
        "MultiHashing_200_index": dict(use_index=True, memory_limit=save_limit),
    }
    statuses = run_large_scale_benchmark(
        [dict(variant=variant, **settings[variant], **common) for variant in variants],
        memory_max_bytes=int(memory_max_gb * GB) if memory_max_gb is not None else None,
        isolate=isolate,
    )
    for variant, status in statuses.items():
        print(f"{variant}: {status}")
    return statuses


if __name__ == "__main__":
    main()
