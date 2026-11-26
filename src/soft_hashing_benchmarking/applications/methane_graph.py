"""Methane hash graph: move through CH4 structure space by hopping between structures that share MultiHashing hashes.

**Hashes and buckets.** For perturbation ``p`` (one of ``N`` scalars drawn from ``|N(0, 1)|``), a structure's ADV vector
``v`` is scaled and rounded to a grid cell, ``round(p v / tol)``, and the cell is hashed. A *bucket* is the set of
structures with the same hash under one perturbation (one occupied cell), so every structure is in ``N`` buckets.
Two structures share hash ``p`` when they are in the same bucket of perturbation ``p``; near neighbours share many of
the ``N``, far ones few or none. A few perturbations are tiny and put almost everyone in one bucket: buckets of more
than ``max_bucket`` structures say nothing about similarity, cost ``m²/2`` pairs, and are skipped.

**The graph.** Every pair sharing at least ``min_shared`` hashes is an edge, weighted by how many it shares. In a
well-sampled space (the 7.7M random methane structures), a chain of strongly connected structures from A to B is an
interpolation path, and each node's DFT energy gives the energy profile (and barrier) along it.

Steps (driven by ``results/applications/methane_graph/run_methane_graph.py``):

0. :func:`write_hash_npy`: the ``(N, n)`` bucket-label file from a descriptor ``.npy``, with adaptive splitting (:func:`split_labels`): a bucket holding more than ``max_bucket`` structures
   is re-hashed at half the tolerance, repeatedly, so dense regions get finer cells and no bucket is too big to
   count; :func:`check_hashes` checks a file's recorded settings.
1. :func:`shared_hash_graph`: blocked counting, never holding all pairs in memory. A pre-pass counts the pairs each
   block of nodes will produce (:func:`pair_plan`, also a disk estimate); pass 1 sorts each perturbation's hashes and
   writes the key ``i n + j`` (``i < j``) of every pair in every bucket to the on-disk shard of ``i``'s block; pass 2
   counts each shard's keys (``np.unique``) and keeps pairs seen at least ``min_shared`` times. Both passes resume.
2. :func:`lowest_energy_start`: the start is the lowest-energy structure that can reach the end point (the dataset's
   lowest-energy structure unless that one is not connected to it).
3. The end point: a given frame, or :func:`random_far_node`, a random node at or beyond a quantile of hop distance
   from the start.
4. Three paths over the hash-graph edges: :func:`most_connected_path` (Dijkstra, edge cost ``log((N + 1) /
   shared)``), :func:`smoothest_path` (edge cost the squared ADV distance, :func:`edge_distances`, so many short
   hops) and :func:`lowest_barrier_path` (the lowest possible highest energy, :func:`minimax_barrier`, then the most
   connected path among nodes at or below it).
5. :func:`align_path`: each frame rotated (proper rotations) and its H atoms relabelled to match the previous frame.

Node ids are frame indices (rows of the descriptor and hash files).
"""

import json
import logging
import shutil
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from ase.io import read, write
from deduplicate_lib.plugins.duplicate_detection_algorithms.multi_hashing import fast_quantise_and_hash
from numba import njit
from scipy import sparse
from scipy.sparse import csgraph
from tqdm import tqdm

from soft_hashing_benchmarking.applications.methane import (
    methane_atoms,
    scan_frames,
)
from soft_hashing_benchmarking.common.dda_setup import make_dda

LOGGER_NAME = "methane_graph"
logger = logging.getLogger(LOGGER_NAME)

PATH_NAMES = ("most_connected", "smoothest", "lowest_barrier")
PATH_TITLES = {"most_connected": "Most connected", "smoothest": "Smoothest", "lowest_barrier": "Lowest barrier"}
FINE_BLOCKS = 4096  # node blocks the pair counts are planned over (shards are runs of them)


# --- dataset frames -------------------------------------------------------------------------------------------------

def read_frame_positions(extxyz_path: Path, offsets: np.ndarray, indices) -> np.ndarray:
    """``(len(indices), 5, 3)`` positions of the given CH4 frames (atom order C, H, H, H, H), read by seeking to
    each frame's offset (from ``applications.methane.scan_frames``)."""
    positions = np.empty((len(indices), 5, 3))
    with open(extxyz_path, "rb") as f:
        for row, index in enumerate(indices):
            f.seek(int(offsets[index]))
            n_atoms = int(f.readline())
            f.readline()
            lines = [f.readline().split() for _ in range(n_atoms)]
            symbols = [line[0].decode() for line in lines]
            if symbols != ["C", "H", "H", "H", "H"]:
                raise ValueError(f"Frame {index} of {extxyz_path} is {symbols}, expected C H H H H.")
            positions[row] = [[float(x) for x in line[1:4]] for line in lines]
    return positions


def write_subset(extxyz_path: Path, descriptor_npy: Path, offsets: np.ndarray, indices: np.ndarray,
                 out_extxyz: Path, out_npy: Path) -> tuple[Path, Path]:
    """The frames ``indices`` (sorted) of ``extxyz_path`` copied byte for byte into ``out_extxyz``, and their
    descriptor rows into ``out_npy``, so a subset runs through the same pipeline as the full dataset. Frame ``k`` of
    the subset is frame ``indices[k]`` of the dataset."""
    ends = np.append(offsets[1:], Path(extxyz_path).stat().st_size)
    partial = Path(out_extxyz).with_suffix(".partial")
    with open(extxyz_path, "rb") as source, open(partial, "wb") as target:
        for index in indices:
            source.seek(int(offsets[index]))
            target.write(source.read(int(ends[index] - offsets[index])))
    partial.replace(out_extxyz)
    vectors = np.load(descriptor_npy, mmap_mode="r")
    np.save(out_npy, np.asarray(vectors[np.asarray(indices)]))
    return Path(out_extxyz), Path(out_npy)


# --- hashes ---------------------------------------------------------------------------------------------------------

def perturbation_array(perturbations: int, seed: int = 803) -> np.ndarray:
    """MultiHashing's perturbations for ``perturbations`` hashes and ``seed`` (the same ones every study uses)."""
    dda = make_dda(f"hash_{perturbations}", seed=seed)
    dda.set_perturbation_array()
    return np.asarray(dda.perturbation_array, dtype=np.float64)


def hash_matrix(vectors: np.ndarray, perturbations: np.ndarray, tolerance: float) -> np.ndarray:
    """``(len(perturbations), len(vectors))`` uint64 MultiHashing hashes (deduplicate_lib's hash function)."""
    return fast_quantise_and_hash(np.ascontiguousarray(vectors, dtype=np.float64), perturbations, float(tolerance))


def hash_file_name(perturbations: int, tolerance: float, seed: int, max_bucket: int | None = None) -> str:
    cap = "" if max_bucket is None else f"_cap{max_bucket}"
    return f"hashes_N{perturbations}_tol{tolerance:g}{cap}_s{seed}.npy"


LABEL_MIX = np.uint64(0x9E3779B97F4A7C15)
MAX_SPLITS = 16  # a bucket is halved at most this many times (tolerance / 2**16)


def split_labels(vectors: np.ndarray, perturbation: float, tolerance: float, max_bucket: int | None,
                 max_splits: int = MAX_SPLITS) -> np.ndarray:
    """``(len(vectors),)`` uint64 bucket labels of one perturbation: the hash at ``tolerance``; then, while any bucket
    holds more than ``max_bucket`` structures, its members are re-hashed at half the previous tolerance and their
    label combined with the finer cell, so a big bucket splits into its sub-cells and nothing else changes. Two
    structures share the label when they share the cell at every level their bucket was split to. ``max_bucket``
    None = plain hashes."""
    values = np.array([perturbation], dtype=np.float64)
    labels = hash_matrix(vectors, values, tolerance)[0]
    if max_bucket is None:
        return labels
    for level in range(1, max_splits + 1):
        _, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
        big = np.flatnonzero(counts[inverse] > max_bucket)
        if len(big) == 0:
            break
        finer = hash_matrix(vectors[big], values, tolerance / 2**level)[0]
        labels[big] = (labels[big] * LABEL_MIX) ^ finer
    return labels


def write_hash_npy(descriptor_npy: Path, out: Path, tolerance: float, perturbations: int = 200, seed: int = 803,
                   max_bucket: int | None = 200, extra_vectors: np.ndarray | None = None,
                   progress: bool = True) -> Path:
    """Bucket labels (:func:`split_labels`) of every row of ``descriptor_npy`` as a ``(perturbations, n)`` uint64
    ``.npy`` at ``out`` (rows in descriptor order), one perturbation at a time. ``extra_vectors`` (structures outside the dataset) are
    labelled in the same pass, so they follow the same splits, and saved as ``<stem>_extra.npy``
    (``(perturbations, k)``); the settings go to ``<stem>.json``. Written to ``<stem>.partial.npy`` and renamed when
    complete, so an existing ``out`` is always whole."""
    out = Path(out)
    dataset = np.asarray(np.load(descriptor_npy, mmap_mode="r"), dtype=np.float64)
    n = len(dataset)
    extra = np.zeros((0, dataset.shape[1])) if extra_vectors is None else np.atleast_2d(extra_vectors)
    vectors = np.vstack([dataset, extra]) if len(extra) else dataset
    values = perturbation_array(perturbations, seed)
    partial = out.with_name(out.stem + ".partial.npy")
    labels = np.lib.format.open_memmap(partial, mode="w+", dtype=np.uint64, shape=(perturbations, n))
    extra_labels = np.empty((perturbations, len(extra)), dtype=np.uint64)
    for p in tqdm(range(perturbations), desc="hashing", disable=not progress):
        row = split_labels(vectors, values[p], tolerance, max_bucket)
        labels[p] = row[:n]
        extra_labels[p] = row[n:]
    labels.flush()
    del labels
    np.save(out.with_name(out.stem + "_extra.npy"), extra_labels)
    (out.with_suffix(".json")).write_text(json.dumps(
        {"tolerance": tolerance, "perturbations": perturbations, "seed": seed, "max_bucket": max_bucket, "n": n,
         "descriptor_npy": str(descriptor_npy), "extra": len(extra)}))
    partial.replace(out)
    return out


def check_hashes(hashes_npy: Path, n: int, tolerance: float, perturbations: int, seed: int,
                 max_bucket: int | None) -> np.ndarray:
    """Raise if the hash file's shape or recorded settings (``<stem>.json``) differ from these; returns its extra
    labels (``<stem>_extra.npy``)."""
    hashes_npy = Path(hashes_npy)
    shape = np.load(hashes_npy, mmap_mode="r").shape
    if shape != (perturbations, n):
        raise ValueError(f"{hashes_npy} has shape {shape}, expected ({perturbations}, {n}).")
    meta_path = hashes_npy.with_suffix(".json")
    if not meta_path.exists():
        raise ValueError(f"{hashes_npy} has no {meta_path.name}; write it with write_hash_npy.")
    meta = json.loads(meta_path.read_text())
    expected = {"tolerance": tolerance, "perturbations": perturbations, "seed": seed, "max_bucket": max_bucket}
    wrong = {k: (meta.get(k), v) for k, v in expected.items() if meta.get(k) != v}
    if wrong:
        raise ValueError(f"{hashes_npy} was written with other settings (file, expected): {wrong}.")
    return np.load(hashes_npy.with_name(hashes_npy.stem + "_extra.npy"))


# --- blocked counting of shared hashes ------------------------------------------------------------------------------

def _sorted_row(row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(row, kind="stable")
    return order, np.asarray(row)[order]


@njit(cache=True)
def _run_starts(sorted_hashes):  # pragma: no cover (numba)
    starts = [0]
    for k in range(1, sorted_hashes.shape[0]):
        if sorted_hashes[k] != sorted_hashes[k - 1]:
            starts.append(k)
    starts.append(sorted_hashes.shape[0])
    return np.array(starts, dtype=np.int64)


@njit(cache=True)
def _fine_pair_counts(order, starts, max_bucket, fine_size, n_fine):  # pragma: no cover (numba)
    """Pairs each fine block of nodes is the smaller index of, over the buckets of one perturbation."""
    counts = np.zeros(n_fine, dtype=np.int64)
    for r in range(starts.shape[0] - 1):
        m = starts[r + 1] - starts[r]
        if m < 2 or m > max_bucket:
            continue
        members = np.sort(order[starts[r]:starts[r + 1]])
        for a in range(m - 1):
            counts[members[a] // fine_size] += m - 1 - a
    return counts


@njit(cache=True)
def _pair_keys(order, starts, max_bucket, n, fine_size, fine_to_shard, n_shards):  # pragma: no cover (numba)
    """Keys ``i n + j`` (``i < j``) of every pair in the buckets of one perturbation, grouped by the shard of ``i``;
    returns the keys and the number in each shard."""
    shard_counts = np.zeros(n_shards, dtype=np.int64)
    for r in range(starts.shape[0] - 1):
        m = starts[r + 1] - starts[r]
        if m < 2 or m > max_bucket:
            continue
        members = np.sort(order[starts[r]:starts[r + 1]])
        for a in range(m - 1):
            shard_counts[fine_to_shard[members[a] // fine_size]] += m - 1 - a
    offsets = np.zeros(n_shards + 1, dtype=np.int64)
    for s in range(n_shards):
        offsets[s + 1] = offsets[s] + shard_counts[s]
    keys = np.empty(offsets[n_shards], dtype=np.uint64)
    fill = offsets[:n_shards].copy()
    for r in range(starts.shape[0] - 1):
        m = starts[r + 1] - starts[r]
        if m < 2 or m > max_bucket:
            continue
        members = np.sort(order[starts[r]:starts[r + 1]])
        for a in range(m - 1):
            i = members[a]
            s = fine_to_shard[i // fine_size]
            for b in range(a + 1, m):
                keys[fill[s]] = np.uint64(i) * np.uint64(n) + np.uint64(members[b])
                fill[s] += 1
    return keys, shard_counts


def pair_plan(hashes: np.ndarray, max_bucket: int, progress: bool = True) -> np.ndarray:
    """``(FINE_BLOCKS,)`` number of (pair, shared hash) incidences whose smaller node is in each fine block of
    ``ceil(n / FINE_BLOCKS)`` nodes, over all perturbations (buckets larger than ``max_bucket`` skipped)."""
    n = hashes.shape[1]
    fine_size = -(-n // FINE_BLOCKS)
    counts = np.zeros(FINE_BLOCKS, dtype=np.int64)
    for p in tqdm(range(hashes.shape[0]), desc="planning pairs", disable=not progress):
        order, sorted_hashes = _sorted_row(hashes[p])
        counts += _fine_pair_counts(order, _run_starts(sorted_hashes), max_bucket, fine_size, FINE_BLOCKS)
    return counts


def shard_map(fine_counts: np.ndarray, max_shard_pairs: int) -> np.ndarray:
    """Shard of each fine block: consecutive fine blocks grouped greedily up to ``max_shard_pairs`` pairs."""
    fine_to_shard = np.empty(len(fine_counts), dtype=np.int64)
    shard, total = 0, 0
    for k, count in enumerate(fine_counts):
        if total and total + count > max_shard_pairs:
            shard, total = shard + 1, 0
        fine_to_shard[k] = shard
        total += count
    return fine_to_shard


def _write_json(path: Path, data: dict) -> None:
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(data))
    partial.replace(path)


def shared_hash_graph(
    hashes: np.ndarray,
    shard_dir: Path,
    min_shared: int = 10,
    max_bucket: int = 1000,
    max_shard_pairs: int = 250_000_000,
    max_pair_disk_gb: float = 200.0,
    progress: bool = True,
) -> sparse.csr_matrix:
    """Symmetric ``(n, n)`` CSR (uint8) of how many hashes each pair of structures shares, for pairs sharing at least
    ``min_shared``, from ``(N, n)`` ``hashes`` (any array-like, e.g. a memmap), by blocked counting on disk in
    ``shard_dir`` (resumable; removed when done). Raises if the pairs would take more than ``max_pair_disk_gb``."""
    shard_dir = Path(shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)
    n_perturbations, n = hashes.shape
    fine_size = -(-n // FINE_BLOCKS)

    plan_path = shard_dir / "plan.npz"
    if plan_path.exists():
        with np.load(plan_path) as plan:
            fine_counts = plan["fine_counts"]
    else:
        fine_counts = pair_plan(hashes, max_bucket, progress)
        np.savez(plan_path, fine_counts=fine_counts)
    total = int(fine_counts.sum())
    disk_gb = total * 8 / 1e9
    logger.info("%s pair incidences (%.1f GB of keys on disk), at most %d structures per bucket", f"{total:,}",
                disk_gb, max_bucket)
    if disk_gb > max_pair_disk_gb:
        raise RuntimeError(f"Counting needs {disk_gb:.0f} GB of pair keys (> {max_pair_disk_gb:g} GB): use a finer "
                           "tolerance or a smaller max_bucket.")
    fine_to_shard = shard_map(fine_counts, max_shard_pairs)
    n_shards = int(fine_to_shard.max()) + 1
    shard_paths = [shard_dir / f"shard_{s:05d}.bin" for s in range(n_shards)]
    edge_paths = [shard_dir / f"edges_{s:05d}.npz" for s in range(n_shards)]

    # pass 1: pair keys to shards; progress.json records the shard sizes after each finished perturbation
    progress_path = shard_dir / "progress.json"
    state = json.loads(progress_path.read_text()) if progress_path.exists() else {"done": 0, "sizes": [0] * n_shards}
    if state["done"] < n_perturbations and not all(p.exists() for p in edge_paths):
        for path, size in zip(shard_paths, state["sizes"]):  # drop keys of a perturbation interrupted mid-write
            with open(path, "ab") as f:
                f.truncate(size)
        for p in tqdm(range(state["done"], n_perturbations), desc="pairs to shards", disable=not progress,
                      initial=state["done"], total=n_perturbations):
            order, sorted_hashes = _sorted_row(hashes[p])
            keys, counts = _pair_keys(order, _run_starts(sorted_hashes), max_bucket, n, fine_size, fine_to_shard,
                                      n_shards)
            offsets = np.concatenate([[0], np.cumsum(counts)])
            for s in np.flatnonzero(counts):
                with open(shard_paths[s], "ab") as f:
                    keys[offsets[s]:offsets[s + 1]].tofile(f)
            state = {"done": p + 1, "sizes": [path.stat().st_size if path.exists() else 0 for path in shard_paths]}
            _write_json(progress_path, state)

    # pass 2: count each shard's keys, keep pairs seen at least min_shared times
    for shard_path, edge_path in tqdm(list(zip(shard_paths, edge_paths)), desc="counting shards",
                                      disable=not progress):
        if edge_path.exists():
            continue
        keys = np.fromfile(shard_path, dtype=np.uint64) if shard_path.exists() else np.zeros(0, np.uint64)
        unique, counts = np.unique(keys, return_counts=True)
        del keys
        keep = counts >= min_shared
        unique, counts = unique[keep], counts[keep]
        partial = edge_path.with_name(edge_path.stem + ".partial.npz")
        np.savez(partial, i=(unique // np.uint64(n)).astype(np.int64), j=(unique % np.uint64(n)).astype(np.int64),
                 count=counts.astype(np.uint8))
        partial.replace(edge_path)
        shard_path.unlink(missing_ok=True)

    rows, cols, counts = [], [], []
    for edge_path in edge_paths:
        with np.load(edge_path) as edges:
            rows.append(edges["i"])
            cols.append(edges["j"])
            counts.append(edges["count"])
    i, j, count = np.concatenate(rows), np.concatenate(cols), np.concatenate(counts)
    shared = sparse.coo_matrix((np.concatenate([count, count]), (np.concatenate([i, j]), np.concatenate([j, i]))),
                               shape=(n, n)).tocsr()
    shutil.rmtree(shard_dir)
    return shared


# --- start point ---------------------------------------------------------------------------------------------------

def largest_component(shared: sparse.csr_matrix) -> np.ndarray:
    """Boolean mask of the largest connected component."""
    _, labels = csgraph.connected_components(shared, directed=False)
    return labels == np.bincount(labels).argmax()


def lowest_energy_start(graph: sparse.csr_matrix, energies: np.ndarray, end: int | None = None) -> int:
    """The lowest-energy structure that can reach ``end`` (in its connected component), or, without ``end``, the
    lowest-energy structure of the largest component. Logs how it compares with the lowest energy overall (that
    structure may sit in a sparse region with no neighbours)."""
    _, labels = csgraph.connected_components(graph, directed=False)
    component = labels == (labels[end] if end is not None else np.bincount(labels).argmax())
    start = int(np.flatnonzero(component)[np.argmin(energies[component])])
    lowest = int(np.argmin(energies))
    if start == lowest:
        logger.info("Start: node %d, the lowest-energy structure (%.4f eV)", start, energies[start])
    else:
        logger.info("Start: node %d (%.4f eV), the lowest-energy structure connected to the end point; the lowest "
                    "overall, node %d (%.4f eV), is not connected to it", start, energies[start], lowest,
                    energies[lowest])
    return start


# --- paths ----------------------------------------------------------------------------------------------------------

def edge_costs(shared: sparse.csr_matrix, n_perturbations: int) -> sparse.csr_matrix:
    """Edge cost ``log((N + 1) / shared)``: positive (a csgraph edge), small for strongly connected pairs."""
    costs = shared.astype(np.float64).tocsr(copy=True)
    costs.data = np.log((n_perturbations + 1) / costs.data)
    return costs


def random_far_node(shared: sparse.csr_matrix, start: int, quantile: float = 0.75, seed: int = 803) -> int:
    """A random node (``seed``) among those reachable from ``start`` whose hop distance is at least the ``quantile``
    of all reachable hop distances."""
    hops = csgraph.shortest_path(shared, directed=False, unweighted=True, indices=start)
    reachable = np.isfinite(hops)
    reachable[start] = False
    if not reachable.any():
        raise ValueError(f"Node {start} has no neighbours.")
    threshold = np.quantile(hops[reachable], quantile)
    candidates = np.flatnonzero(reachable & (hops >= threshold))
    end = int(np.random.default_rng(seed).choice(candidates))
    logger.info("End point: node %d, %d hops from the start (%.0f%% quantile = %g hops, %d candidates, max %d)", end,
                hops[end], 100 * quantile, threshold, len(candidates), hops[reachable].max())
    return end


def _trace(predecessors: np.ndarray, start: int, end: int) -> list[int]:
    path = [end]
    while path[-1] != start:
        previous = predecessors[path[-1]]
        if previous < 0:
            raise ValueError(f"Node {end} is not reachable from {start}.")
        path.append(int(previous))
    return path[::-1]


def most_connected_path(costs: sparse.csr_matrix, start: int, end: int) -> list[int]:
    """Cheapest path (sum of :func:`edge_costs`) from ``start`` to ``end``."""
    _, predecessors = csgraph.dijkstra(costs, directed=False, indices=start, return_predecessors=True)
    return _trace(predecessors, start, end)


def edge_distances(graph: sparse.csr_matrix, descriptor_npy: Path, extra_vectors: np.ndarray | None = None,
                   chunk: int = 5_000_000) -> sparse.csr_matrix:
    """The graph's edges weighted by the squared ADV distance between their two structures (``+1e-12``, so
    duplicates stay edges). Nodes ``0..n-1`` are the rows of ``descriptor_npy``; any further nodes are ``extra_vectors``."""
    vectors = np.asarray(np.load(descriptor_npy, mmap_mode="r"), dtype=np.float32)
    if extra_vectors is not None:
        vectors = np.vstack([vectors, np.atleast_2d(extra_vectors).astype(np.float32)])
    coo = graph.tocoo()
    squared = np.empty(coo.nnz)
    for start in range(0, coo.nnz, chunk):
        rows, cols = coo.row[start:start + chunk], coo.col[start:start + chunk]
        difference = vectors[rows] - vectors[cols]
        squared[start:start + chunk] = np.einsum("ij,ij->i", difference, difference, dtype=np.float64)
    return sparse.csr_matrix((squared + 1e-12, (coo.row, coo.col)), shape=graph.shape)


def smoothest_path(distances: sparse.csr_matrix, start: int, end: int) -> list[int]:
    """Path from ``start`` to ``end`` over the hash-graph edges with the least summed squared ADV hop length
    (:func:`edge_distances`): splitting a hop in two halves its cost, so the path takes many short steps."""
    return most_connected_path(distances, start, end)


@njit(cache=True)
def _minimax(indptr, indices, energies, order, start, end):  # pragma: no cover (numba)
    parent = np.arange(energies.shape[0])
    added = np.zeros(energies.shape[0], dtype=np.bool_)
    added[start] = True
    for node in order:
        if node == start:
            continue
        added[node] = True
        for k in range(indptr[node], indptr[node + 1]):
            neighbour = indices[k]
            if added[neighbour]:
                a = node
                while parent[a] != a:
                    parent[a] = parent[parent[a]]
                    a = parent[a]
                b = neighbour
                while parent[b] != b:
                    parent[b] = parent[parent[b]]
                    b = parent[b]
                parent[a] = b
        if added[end]:
            a = start
            while parent[a] != a:
                a = parent[a]
            b = end
            while parent[b] != b:
                b = parent[b]
            if a == b:
                return node
    return -1


def minimax_barrier(shared: sparse.csr_matrix, energies: np.ndarray, start: int, end: int) -> float:
    """The lowest possible highest node energy along any path from ``start`` to ``end`` (``start``'s own energy does
    not count): nodes are added in increasing energy (union-find) until the two are connected."""
    order = np.argsort(energies, kind="stable")
    node = _minimax(shared.indptr.astype(np.int64), shared.indices.astype(np.int64),
                    np.asarray(energies, dtype=np.float64), order, start, end)
    if node < 0:
        raise ValueError(f"Node {end} is not reachable from {start}.")
    return float(energies[node])


def lowest_barrier_path(
    shared: sparse.csr_matrix, costs: sparse.csr_matrix, energies: np.ndarray, start: int, end: int
) -> tuple[list[int], float]:
    """``(path, barrier)``: the most connected path among nodes with energy at or below the minimax barrier (the
    lowest possible highest energy between ``start`` and ``end``)."""
    barrier = minimax_barrier(shared, energies, start, end)
    allowed = energies <= barrier
    allowed[start] = True
    keep = sparse.diags(allowed.astype(np.float64))
    return most_connected_path((keep @ costs @ keep).tocsr(), start, end), barrier


def path_table(paths: dict[str, list[int]], shared: sparse.csr_matrix, frame_indices: np.ndarray,
               energies: np.ndarray, distances: sparse.csr_matrix | None = None) -> pd.DataFrame:
    """``Path, Step, Node, Frame Index, Energy, Shared With Previous, ADV Distance From Previous`` (empty shared count /
    distance at step 0; the distance is from ``distances``, squared ADV distances, if given)."""
    rows = []
    for name, path in paths.items():
        for step, node in enumerate(path):
            previous = path[step - 1] if step else None
            rows.append({"Path": name, "Step": step, "Node": node, "Frame Index": int(frame_indices[node]),
                         "Energy": float(energies[node]),
                         "Shared With Previous": int(shared[previous, node]) if step else pd.NA,
                         "ADV Distance From Previous": (float(np.sqrt(max(distances[previous, node] - 1e-12, 0)))
                                                        if step and distances is not None else np.nan)})
    table = pd.DataFrame(rows)
    table["Shared With Previous"] = table["Shared With Previous"].astype("Int64")
    return table


# --- alignment ------------------------------------------------------------------------------------------------------

H_PERMUTATIONS = [np.array((0, *p)) for p in permutations(range(1, 5))]


def kabsch_rotation(mobile: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Proper rotation ``R`` (det +1) minimising ``|mobile @ R.T - target|`` (both centred on the origin)."""
    u, _, vt = np.linalg.svd(mobile.T @ target)
    d = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
    return vt.T @ np.diag([1.0, 1.0, d]) @ u.T


def best_match(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float]:
    """``mobile`` (CH4, C first) rotated and its H atoms relabelled to best match ``target``; returns the matched
    positions and their RMSD."""
    best, best_rmsd = mobile, np.inf
    for order in H_PERMUTATIONS:
        candidate = mobile[order]
        rotated = candidate @ kabsch_rotation(candidate, target).T
        rmsd = float(np.sqrt(((rotated - target) ** 2).sum(axis=1).mean()))
        if rmsd < best_rmsd:
            best, best_rmsd = rotated, rmsd
    return best, best_rmsd


def align_path(positions: np.ndarray) -> np.ndarray:
    """``(k, 5, 3)`` CH4 frames, C moved to the origin, each matched (:func:`best_match`) to the previous aligned
    frame; the first frame is kept as it is."""
    centred = positions - positions[:, :1]
    aligned = np.empty_like(centred)
    aligned[0] = centred[0]
    for i in range(1, len(centred)):
        aligned[i], _ = best_match(centred[i], aligned[i - 1])
    return aligned


# --- saved outputs --------------------------------------------------------------------------------------------------

def graph_label(perturbations: int, tolerance: float, min_shared: int, max_bucket: int) -> str:
    return f"N{perturbations}_tol{tolerance:g}_min{min_shared}_cap{max_bucket}"


def graph_files(output_dir: Path, label: str) -> dict[str, Path]:
    """Where a run with ``label`` keeps its outputs."""
    output_dir = Path(output_dir)
    files = {
        "edges": output_dir / f"edges_{label}.npz",
        "shards": output_dir / f"shards_{label}",
        "paths": output_dir / f"paths_{label}.csv",
        "paths_3d": output_dir / f"paths_3d_{label}.npy",
        "landscape_png": output_dir / f"paths_3d_{label}.png",
        "energy_png": output_dir / f"path_energy_{label}.png",
    }
    for name in PATH_NAMES:
        files[f"{name}_extxyz"] = output_dir / f"path_{name}_{label}.extxyz"
        files[f"{name}_gif"] = output_dir / f"path_{name}_{label}.gif"
    return files


def write_path_extxyz(path: Path, aligned: np.ndarray, rows: pd.DataFrame) -> Path:
    """Aligned frames of one path, with ``step``, ``node``, ``frame_index``, ``energy`` and ``shared_with_previous``
    (-1 at step 0) in ``atoms.info``."""
    frames = []
    for positions, (_, row) in zip(aligned, rows.iterrows()):
        atoms = methane_atoms(positions)
        shared = row["Shared With Previous"]
        atoms.info.update(step=int(row["Step"]), node=int(row["Node"]), frame_index=int(row["Frame Index"]),
                          energy=float(row["Energy"]), shared_with_previous=-1 if pd.isna(shared) else int(shared))
        frames.append(atoms)
    write(path, frames, format="extxyz")
    return Path(path)


def read_path_positions(path: Path) -> np.ndarray:
    """``(k, 5, 3)`` positions of a path extxyz written by :func:`write_path_extxyz`."""
    return np.array([atoms.positions for atoms in read(path, index=":")])


# --- the whole run --------------------------------------------------------------------------------------------------

def run_graph(
    extxyz_path: Path,
    descriptor_npy: Path,
    hashes_npy: Path,
    output_dir: Path,
    tolerance: float,
    perturbations: int = 200,
    seed: int = 803,
    min_shared: int = 10,
    max_bucket: int = 1000,
    max_shard_pairs: int = 250_000_000,
    max_pair_disk_gb: float = 200.0,
    far_quantile: float = 0.75,
    end_frame: int | None = None,
    frames_cache: Path | None = None,
    progress: bool = True,
) -> tuple[str, dict[str, Path]]:
    """Hash graph of every structure in ``hashes_npy``; the three paths from the lowest-energy structure
    (:func:`lowest_energy_start`) to ``end_frame`` (or a random far node), aligned and saved (:func:`graph_files`).
    Returns ``(label, files)``."""
    output_dir = Path(output_dir)
    frames = scan_frames(extxyz_path, frames_cache, progress)
    hashes = np.load(hashes_npy, mmap_mode="r")
    check_hashes(hashes_npy, hashes.shape[1], tolerance, perturbations, seed, max_bucket)
    n = hashes.shape[1]
    if len(frames["offsets"]) != n:
        raise ValueError(f"{hashes_npy} has {n} structures but {extxyz_path} has {len(frames['offsets'])} frames.")
    label = graph_label(perturbations, tolerance, min_shared, max_bucket)
    files = graph_files(output_dir, label)

    if files["edges"].exists():
        logger.info("Using cached graph %s", files["edges"])
        graph = sparse.load_npz(files["edges"]).tocsr()
        if graph.shape != (n, n):  # the label does not include the dataset size
            raise ValueError(f"{files['edges']} is a graph of {graph.shape[0]:,} structures, not {n:,}: it belongs "
                             "to another dataset or subset. Use another output directory (--output-dir).")
    else:
        graph = shared_hash_graph(hashes, files["shards"], min_shared, max_bucket, max_shard_pairs,
                                  max_pair_disk_gb, progress)
        sparse.save_npz(files["edges"], graph)
    degree = np.diff(graph.indptr)
    logger.info("Graph: %d structures, %d edges, median degree %g, %d isolated", n, graph.nnz // 2,
                np.median(degree), (degree == 0).sum())

    energies = frames["energies"]
    frame_indices = np.arange(n)
    if end_frame is not None:
        end = int(end_frame)
        start = lowest_energy_start(graph, energies, end)
    else:
        start = lowest_energy_start(graph, energies)
        end = random_far_node(graph, start, far_quantile, seed)

    costs = edge_costs(graph, perturbations)
    barrier_path, barrier = lowest_barrier_path(graph, costs, energies, start, end)
    distances = edge_distances(graph, descriptor_npy)
    paths = {"most_connected": most_connected_path(costs, start, end),
             "smoothest": smoothest_path(distances, start, end), "lowest_barrier": barrier_path}
    logger.info("Paths from frame %d to frame %d: %s hops; lowest possible barrier %.3f eV above the start", start,
                end, " / ".join(f"{name} {len(path) - 1}" for name, path in paths.items()), barrier - energies[start])
    table = path_table(paths, graph, frame_indices, energies, distances)
    table.to_csv(files["paths"], index=False)
    for name, path in paths.items():
        write_path_extxyz(files[f"{name}_extxyz"], align_path(read_frame_positions(extxyz_path, frames["offsets"],
                                                                                   path)),
                          table[table["Path"] == name].reset_index(drop=True))
    return label, files
