"""Large-scale hashing benchmark: N200 MultiHashing with its hash tables in RAM (MH) vs the hybrid storage (tables in
an on-disk index, ``index_dir``, MH-hybrid), both under the same hard memory budget.

The questions:

1. how many vectors MH can hold within the budget (it is killed by the kernel when it no longer fits);
2. whether MH-hybrid keeps going past that, and at what cost per vector;
3. whether MH-hybrid's time to add a vector stays constant as the index grows. This needs deduplicate_lib >= 1.1,
   which saves appended hashes as small delta segments instead of rewriting the whole index on every save.

Each variant builds a base dataset in one go, then grows in fixed steps (``step_vectors``) with ``add_vectors`` in
chunks of ``add_chunk``. Per step it records:

* **amortised time to add**: the step's bulk wall time / vectors added, merges and index saves included. Steps span
  several save cycles, so this is the long-run cost per vector;
* **streaming latency**: the median of ``streaming_samples`` single additions (``duplicate_check()`` +
  ``add_input_vector_to_dda()``), the operation the timings benchmark measures;
* **memory**: memory the process owns (anon) and page cache (file, i.e. the hybrid's memory-mapped index), from the
  cgroup when run under one, plus the peak.

Every save or merge is a row in ``saves_<variant>.csv`` (vectors, seconds, bytes written, segments per perturbation,
whether a base table was rewritten).

Design decisions:

* **A real memory budget.** Each variant runs in its own process inside a systemd scope with ``MemoryMax`` (and no
  swap): the kernel's limit, page cache included, the same for both variants. A variant that outgrows it is
  OOM-killed; the parent records where from ``progress_<variant>.txt``, which the child rewrites after every chunk.
  ``isolate=False`` runs in-process without a cgroup (tests).
* **Vectors are never stored.** :class:`SyntheticVectorStore` regenerates row ``i`` from ``(seed, i)`` whenever
  deduplicate_lib reads it. Uniform random float64 vectors: essentially all unique, like the timings benchmark's
  random structures.
* **In-memory MH is forced to keep big tables.** deduplicate_lib drops tables over ``memory_limit / 4``, so MH gets a
  large ``memory_limit``. deduplicate_lib also sizes build batches and read chunks from ``memory_limit``, which would
  then hash all perturbations at once. :func:`build_budget` makes those two sizes use a small budget instead. **This
  patches deduplicate_lib internals** (``resources.perturbation_batch`` and ``resources.chunk_rows``), restored on
  exit.
* **Same save/merge schedule for both.** The hybrid saves when more than ``max(10_000, memory_limit / 400)`` new
  hashes are pending (library default for its ``memory_limit``). In-memory MH, left to the library, would merge a table
  only when its pending set passes ``table_size / 8``, which at tens of millions of vectors is ~100 bytes x
  hundreds of millions of Python ints and exhausts the budget by itself. So the benchmark ``flush()``es in-memory MH at
  the hybrid's threshold.
* **Uncompressed index.** The study's filesystem compresses (btrfs, zlib). :func:`disable_compression` sets the
  no-compress attribute (``chattr +m``) on the index directory, so reads that miss the page cache aren't also
  decompressing.
"""

import contextlib
import csv
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from deduplicate_lib.core import resources
from deduplicate_lib.core.vector_store import CallableStore
from deduplicate_lib.plugins.duplicate_detection_algorithms.multi_hashing import MultiHashing
from tqdm import tqdm

from soft_hashing_benchmarking.benchmarks.timings import index_fsync_setting
from soft_hashing_benchmarking.common.logging_utils import TqdmLogTail, setup_logger

LOGGER_NAME = "large_scale_hashing"
logger = logging.getLogger(LOGGER_NAME)

GB = 1e9  # decimal gigabytes throughout (table sizes, memory)
BLOCK_ROWS = 65_536  # rows generated per random block of the synthetic store
OUT_OF_MEMORY_STATUS = "killed: out of memory"
CGROUP_ENV = "LARGE_SCALE_HASHING_CGROUP"  # set for children run in a memory-limited scope

BUILD_COLUMNS = ["Variant", "Vectors", "Table GB", "Build Seconds", "Anon GB", "File GB", "Peak GB", "Index Disk GB"]
STEP_COLUMNS = [
    "Variant", "Vectors", "Table GB", "Amortised ms per Vector", "Streaming ms Median", "Anon GB", "File GB",
    "Peak GB", "Saves", "Index Disk GB",
]
SAVE_COLUMNS = ["Variant", "Vectors", "Seconds", "GB Written", "Mean Segments", "Base Rewritten"]
STATUS_COLUMNS = ["Variant", "Status", "Vectors", "Table GB"]


# --- data -------------------------------------------------------------------------------------------------------


class SyntheticVectorStore(CallableStore):
    """A dataset of ``n_vectors`` uniform random rows that is never stored: row ``i`` is regenerated from
    ``(seed, i // BLOCK_ROWS)`` on every read. ``append()`` only grows the length; the appended vectors must be
    :meth:`generate` output for those rows (they are not kept, so later reads regenerate them)."""

    def __init__(self, n_vectors: int, dim: int, seed: int = 803) -> None:
        self.seed = int(seed)
        super().__init__(n_vectors, dim, self.generate)

    def generate(self, start: int, stop: int) -> np.ndarray:
        """Rows ``start`` to ``stop``, for any range (including rows beyond the current length)."""
        out = np.empty((stop - start, self.dim), dtype=np.float64)
        for block in range(start // BLOCK_ROWS, (stop - 1) // BLOCK_ROWS + 1 if stop > start else 0):
            rows = np.random.default_rng([self.seed, block]).random((BLOCK_ROWS, self.dim))
            lo, hi = max(start, block * BLOCK_ROWS), min(stop, (block + 1) * BLOCK_ROWS)
            out[lo - start : hi - start] = rows[lo - block * BLOCK_ROWS : hi - block * BLOCK_ROWS]
        return out

    def append(self, vectors: np.ndarray) -> None:
        vectors = np.atleast_2d(vectors)
        if vectors.shape[1] != self.dim:
            raise ValueError(f"Appended vectors have dimension {vectors.shape[1]}, expected {self.dim}.")
        self._shape = (self._shape[0] + len(vectors), self.dim)


def table_gb(n_vectors: int, perturbations: int) -> float:
    """Size of MultiHashing's hash tables (one uint64 per vector per perturbation), in GB."""
    return 8 * perturbations * n_vectors / GB


def vectors_for_table_gb(gigabytes: float, perturbations: int) -> int:
    return int(gigabytes * GB // (8 * perturbations))


# --- memory, storage --------------------------------------------------------------------------------------------


@contextlib.contextmanager
def build_budget(budget_bytes: int):
    """Size deduplicate_lib's build batches and read chunks from ``budget_bytes`` instead of each DDA's
    ``memory_limit`` (patches ``resources.perturbation_batch`` and ``resources.chunk_rows``; restored on exit)."""
    original_batch, original_chunk = resources.perturbation_batch, resources.chunk_rows
    resources.perturbation_batch = lambda n_vectors, perturbations, memory_limit: original_batch(
        n_vectors, perturbations, budget_bytes
    )
    resources.chunk_rows = lambda dim, memory_limit: original_chunk(dim, budget_bytes)
    try:
        yield
    finally:
        resources.perturbation_batch, resources.chunk_rows = original_batch, original_chunk


def _byte_fields(path: str | Path) -> dict[str, int]:
    """``name value`` lines (cgroup ``memory.stat``, bytes) or ``Name: value kB`` lines (``/proc/self/status``), in
    bytes."""
    values = {}
    with open(path) as f:
        for line in f:
            parts = line.replace(":", " ").split()
            if len(parts) >= 2 and parts[1].isdigit():
                values[parts[0]] = int(parts[1]) * (1024 if parts[-1] == "kB" else 1)
    return values


def own_cgroup_dir() -> Path:
    """This process's cgroup (v2) directory."""
    relative = Path("/proc/self/cgroup").read_text().strip().split("::", 1)[1]
    return Path("/sys/fs/cgroup") / relative.lstrip("/")


def memory_usage() -> dict[str, float]:
    """``Anon GB`` (memory the process owns), ``File GB`` (page cache, e.g. memory-mapped index files) and
    ``Peak GB``: from this process's cgroup when it runs in a memory-limited scope, else from ``/proc/self/status``."""
    if os.environ.get(CGROUP_ENV):
        cgroup = own_cgroup_dir()
        stat = _byte_fields(cgroup / "memory.stat")
        peak_file = cgroup / "memory.peak"
        peak = int(peak_file.read_text()) if peak_file.exists() else 0
        anon, file = stat.get("anon", 0), stat.get("file", 0)
    else:
        status = _byte_fields("/proc/self/status")
        anon, file, peak = status.get("RssAnon", 0), status.get("RssFile", 0), status.get("VmHWM", 0)
    return {"Anon GB": round(anon / GB, 3), "File GB": round(file / GB, 3), "Peak GB": round(peak / GB, 3)}


def directory_bytes(path: Path | None) -> int:
    if path is None or not Path(path).exists():
        return 0
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())


def pending_threshold(memory_limit_bytes: int) -> int:
    """Pending hashes at which deduplicate_lib saves an index (``MultiHashing._pending_limit``, called directly so
    the schedule follows the library)."""
    return MultiHashing._pending_limit(SimpleNamespace(memory_limit=memory_limit_bytes))


def disable_compression(path: Path) -> bool:
    """Set the no-compress attribute on directory ``path`` (``chattr +m``; files created in it inherit it). Returns
    whether it worked; elsewhere (no ``chattr``, a filesystem without the attribute) it only logs a warning."""
    Path(path).mkdir(parents=True, exist_ok=True)
    try:
        result = subprocess.run(["chattr", "+m", str(path)], capture_output=True, text=True)
    except FileNotFoundError:
        logger.warning("chattr not found: the index in %s may be compressed", path)
        return False
    if result.returncode != 0:
        logger.warning("Could not disable compression on %s: %s", path, result.stderr.strip())
    return result.returncode == 0


# --- one variant -------------------------------------------------------------------------------------------------


class _CsvRows:
    """Append rows to a CSV as they come (so a killed run keeps what it measured)."""

    def __init__(self, path: Path, columns: list[str]) -> None:
        self.path, self.columns = Path(path), columns
        with open(self.path, "w", newline="") as f:
            csv.writer(f).writerow(columns)

    def write(self, row: dict) -> None:
        with open(self.path, "a", newline="") as f:
            csv.writer(f).writerow([row[c] for c in self.columns])


def write_status(output_dir: Path, variant: str, status: str, n_vectors: int, perturbations: int) -> None:
    path = Path(output_dir) / f"status_{variant}.csv"
    _CsvRows(path, STATUS_COLUMNS).write(
        {"Variant": variant, "Status": status, "Vectors": n_vectors, "Table GB": round(table_gb(n_vectors, perturbations), 3)}
    )


def write_progress(output_dir: Path, variant: str, n_vectors: int) -> None:
    """Vectors in the tables so far (replaced atomically), for the parent to report where a killed run stopped."""
    path = Path(output_dir) / f"progress_{variant}.txt"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(str(n_vectors))
    os.replace(tmp, path)


def read_progress(output_dir: Path, variant: str) -> int:
    path = Path(output_dir) / f"progress_{variant}.txt"
    return int(path.read_text()) if path.exists() else 0


def step_targets(base_vectors: int, step_vectors: int, max_vectors: int) -> list[int]:
    """Vector counts after each growth step: base + step, base + 2 step, ..., up to ``max_vectors``."""
    return list(range(base_vectors + step_vectors, max_vectors + 1, step_vectors))


def run_variant(
    variant: str,
    output_dir: Path,
    use_index: bool,
    base_vectors: int,
    step_vectors: int,
    max_vectors: int,
    memory_limit: int | str,
    flush_threshold: int,
    build_budget_bytes: int,
    streaming_samples: int = 500,
    add_chunk: int = 50_000,
    dim: int = 128,
    tolerance: float = 0.01,
    perturbations: int = 200,
    hash_seed: int = 803,
    data_seed: int = 803,
    index_root: Path | None = None,
    index_fsync: bool = False,
    step_seconds_limit: float | None = None,
    show_progress: bool = True,
) -> str:
    """Build ``variant`` on ``base_vectors`` synthetic vectors, then grow it by ``step_vectors`` per step up to
    ``max_vectors``.

    Writes ``build_``, ``steps_``, ``saves_`` and ``status_<variant>.csv`` (row by row) and
    ``progress_<variant>.txt``; returns the status (``"completed"`` or ``"stopped: step time limit ..."``).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log = setup_logger(output_dir / "run.log", LOGGER_NAME, stream=not show_progress)
    build_csv = _CsvRows(output_dir / f"build_{variant}.csv", BUILD_COLUMNS)
    step_csv = _CsvRows(output_dir / f"steps_{variant}.csv", STEP_COLUMNS)
    save_csv = _CsvRows(output_dir / f"saves_{variant}.csv", SAVE_COLUMNS)
    write_progress(output_dir, variant, 0)

    store = SyntheticVectorStore(base_vectors, dim, seed=data_seed)
    index_dir = None
    if use_index:
        if index_root is not None:
            Path(index_root).mkdir(parents=True, exist_ok=True)
        index_dir = Path(tempfile.mkdtemp(prefix=f"{variant}_", dir=index_root))
    dda = MultiHashing(
        tolerance=tolerance, perturbations=perturbations, seed=hash_seed, sigma_accepatnce_threshold=1,
        dataset=store, memory_limit=memory_limit, index_dir=index_dir,
    )
    saves = 0
    bytes_written = 0

    def record_save(save) -> None:
        """Run ``save`` (an index save or an in-memory flush) and write its row."""
        nonlocal saves
        before = bytes_written
        base_files = list(dda.index.metadata["hash_files"]) if use_index else None
        start = time.perf_counter()
        save()
        seconds = time.perf_counter() - start
        saves += 1
        save_csv.write({
            "Variant": variant, "Vectors": dda._rows_in_tables, "Seconds": round(seconds, 3),
            "GB Written": round((bytes_written - before) / GB, 4),
            "Mean Segments": round(float(np.mean([1 + len(d) for d in dda._delta_hashes])), 2),
            "Base Rewritten": bool(use_index and base_files != dda.index.metadata["hash_files"]),
        })

    def flush_if_due() -> None:
        if not use_index and dda._pending_total > flush_threshold:  # in-memory: merge on the hybrid's schedule
            record_save(dda.flush)

    def snapshot() -> dict:
        return {
            "Variant": variant, "Vectors": dda.vector_count,
            "Table GB": round(table_gb(dda.vector_count, perturbations), 3), **memory_usage(),
            "Index Disk GB": round(directory_bytes(index_dir) / GB, 3),
        }

    status = "completed"
    targets = step_targets(base_vectors, step_vectors, max_vectors)
    tail = TqdmLogTail(n_lines=3, position=2) if show_progress else None
    bars = [tqdm(total=len(targets), desc=f"{variant} steps", position=0, leave=True, disable=not show_progress),
            tqdm(total=0, desc="growth", position=1, leave=True, disable=not show_progress, unit="vec")]
    try:
        if tail is not None:
            tail.__enter__()
            tail.attach(log, logging.getLogger("deduplicate_lib"))
        with build_budget(build_budget_bytes), index_fsync_setting(index_fsync):
            log.info("%s: building %d vectors (%.1f GB of tables), memory_limit=%s, build budget %.1f GB",
                     variant, base_vectors, table_gb(base_vectors, perturbations), memory_limit, build_budget_bytes / GB)
            start = time.perf_counter()
            dda.pre_dda_processing()  # builds the hash tables (in RAM, or in the index) from the store
            build_seconds = time.perf_counter() - start
            write_progress(output_dir, variant, dda.vector_count)
            build_csv.write({**snapshot(), "Build Seconds": round(build_seconds, 1)})
            log.info("%s: built in %.0f s", variant, build_seconds)
            if use_index:  # record the library's own index saves, and the bytes they write
                original_save, original_write = dda._save_index, dda.index._save

                def counting_write(name, array):
                    nonlocal bytes_written
                    bytes_written += np.asarray(array).nbytes
                    original_write(name, array)

                dda.index._save = counting_write
                dda._save_index = lambda: record_save(original_save)

            for target in targets:
                step_start = time.perf_counter()
                # streaming latency at the current size
                n = dda.vector_count
                latencies = []
                for vector in store.generate(n, n + min(streaming_samples, target - n)):
                    sample_start = time.perf_counter()
                    dda.input_vector = vector
                    dda.duplicate_check()
                    dda.add_input_vector_to_dda()
                    latencies.append(time.perf_counter() - sample_start)
                    flush_if_due()
                write_progress(output_dir, variant, dda.vector_count)

                # bulk growth to the target: the amortised cost per vector, saves included
                bulk_seconds, bulk_vectors = 0.0, 0
                bars[1].reset(total=max(target - dda.vector_count, 0))
                while dda.vector_count < target:
                    if step_seconds_limit is not None and time.perf_counter() - step_start > step_seconds_limit:
                        status = f"stopped: step time limit ({step_seconds_limit:.0f} s)"
                        break
                    n = dda.vector_count
                    vectors = store.generate(n, min(n + add_chunk, target))
                    start = time.perf_counter()
                    dda.add_vectors(vectors)
                    flush_if_due()
                    bulk_seconds += time.perf_counter() - start
                    bulk_vectors += len(vectors)
                    write_progress(output_dir, variant, dda.vector_count)
                    bars[1].update(len(vectors))
                row = {
                    **snapshot(), "Saves": saves,
                    "Amortised ms per Vector": round(bulk_seconds / bulk_vectors * 1e3, 4) if bulk_vectors else "",
                    "Streaming ms Median": round(float(np.median(latencies)) * 1e3, 4) if latencies else "",
                }
                step_csv.write(row)
                log.info("%s: %d vectors (%.1f GB tables): amortised %s ms/vector, streaming median %s ms, "
                         "anon %.1f GB, page cache %.1f GB, %d saves", variant, row["Vectors"], row["Table GB"],
                         row["Amortised ms per Vector"], row["Streaming ms Median"], row["Anon GB"], row["File GB"],
                         saves)
                bars[0].update(1)
                if status != "completed":
                    break
    finally:
        if tail is not None:
            tail.__exit__(None, None, None)
        for bar in bars:
            bar.close()
        n_final = dda.vector_count
        dda.sorted_hashes = None  # drop tables / release memory maps before deleting the index
        dda._delta_hashes = []
        if index_dir is not None:
            shutil.rmtree(index_dir, ignore_errors=True)
    log.info("%s: %s at %d vectors (%.1f GB of tables)", variant, status, n_final, table_gb(n_final, perturbations))
    write_status(output_dir, variant, status, n_final, perturbations)
    return status


# --- several variants, each in its own memory-limited process -------------------------------------------------------


def scope_command(command: list[str], memory_max_bytes: int | None) -> list[str]:
    """``command`` run in a transient systemd user scope limited to ``memory_max_bytes`` of memory (page cache
    included) and no swap; unchanged without a limit."""
    if memory_max_bytes is None:
        return command
    return [
        "systemd-run", "--user", "--scope", "--quiet", "-p", f"MemoryMax={int(memory_max_bytes)}",
        "-p", "MemorySwapMax=0", "--setenv", f"{CGROUP_ENV}=1", *command,
    ]


def status_of_finished_child(kwargs: dict, returncode: int) -> str:
    """The status a child process left, or (killed) one recorded from its progress file: SIGKILL (-9 / 137) is the
    cgroup's OOM killer."""
    variant, output_dir = kwargs["variant"], Path(kwargs["output_dir"])
    status_csv = output_dir / f"status_{variant}.csv"
    if returncode == 0 and status_csv.exists():
        return status_csv.read_text().splitlines()[-1].split(",")[1]
    status = OUT_OF_MEMORY_STATUS if returncode in (-9, 137) else f"killed (exit code {returncode})"
    write_status(output_dir, variant, status, read_progress(output_dir, variant), kwargs.get("perturbations", 200))
    if kwargs.get("index_root") is not None:  # a killed hybrid leaves its index behind
        for leftover in Path(kwargs["index_root"]).glob(f"{variant}_*"):
            shutil.rmtree(leftover, ignore_errors=True)
    return status


def run_large_scale_benchmark(
    variants: list[dict], memory_max_bytes: int | None = None, isolate: bool = True
) -> dict[str, str]:
    """Run each variant (``run_variant`` keyword arguments) in turn. With ``isolate``, each in its own process,
    inside a ``memory_max_bytes`` systemd scope if given. Returns ``{variant: status}``; a variant the kernel killed
    for memory is ``"killed: out of memory"``, its status row holding the vectors it had reached."""
    statuses = {}
    for kwargs in variants:
        variant = kwargs["variant"]
        if not isolate:
            statuses[variant] = run_variant(**kwargs)
            continue
        args_path = Path(kwargs["output_dir"]) / f"args_{variant}.json"
        args_path.parent.mkdir(parents=True, exist_ok=True)
        args_path.write_text(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in kwargs.items()}))
        command = scope_command([sys.executable, "-m", __name__, str(args_path)], memory_max_bytes)
        returncode = subprocess.run(command).returncode
        statuses[variant] = status_of_finished_child(kwargs, returncode)
        args_path.unlink(missing_ok=True)
    return statuses


if __name__ == "__main__":  # a child of run_large_scale_benchmark: one variant from its JSON arguments
    arguments = json.loads(Path(sys.argv[1]).read_text())
    for key in ("output_dir", "index_root"):
        if arguments.get(key) is not None:
            arguments[key] = Path(arguments[key])
    run_variant(**arguments)
