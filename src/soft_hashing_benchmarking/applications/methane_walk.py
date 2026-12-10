"""Boltzmann exploration of the methane hash graph (``applications.methane_graph``).

1. :func:`core_graph`: the graph's k-core (:func:`k_core`: structures with fewer than ``k`` neighbours removed,
   repeatedly, until every survivor has at least ``k``), then the connected part holding the end point.
2. :func:`move_probabilities`: from structure ``i`` a move to neighbour ``j`` has probability
   ``P(i -> j) ∝ exp(-[max(0, E_j - E_i) + alpha d_ij] / kT)`` (Metropolis-style: downhill costs only the
   dissimilarity), with the dissimilarity ``d_ij = 1 - shared_ij / N`` (fewer shared hashes, harder jump).
3. The exploration from the end point to the lowest-energy structure of the core (absorbing):
   - :func:`expected_visits`: exactly how often a walker visits each structure on average before arriving (what
     infinitely many walkers would show), by iterating the walkers' distribution; with :func:`edge_flux`, the
     expected traffic on every edge;
   - :func:`most_probable_path`: the single most likely route (Dijkstra on ``-log P``);
   - :func:`boltzmann_walks`: a few sampled walkers (loop-erased on the fly), for the spread of energy profiles.
4. For comparison, the Dijkstra lowest-barrier path between the same structures
   (``applications.methane_graph.lowest_barrier_path``).

:func:`run_walk` does all of it from a finished ``run_methane_graph.py`` output folder and saves the results
(:func:`walk_files`).
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from numba.typed import List
from scipy import sparse
from scipy.sparse import csgraph
from tqdm import tqdm

from soft_hashing_benchmarking.applications.methane import scan_frames
from soft_hashing_benchmarking.applications.methane_graph import (
    _trace,
    align_path,
    edge_costs,
    lowest_barrier_path,
    read_frame_positions,
    write_path_extxyz,
)

LOGGER_NAME = "methane_walk"
logger = logging.getLogger(LOGGER_NAME)

WALK_PATH_NAMES = ("dijkstra_lowest_barrier", "boltzmann_most_probable")
PROFILE_POINTS = 101  # sampled walks' energy profiles are interpolated onto this many points of the path fraction


# --- the core graph -------------------------------------------------------------------------------------------------

@njit(cache=True)
def _peel(indptr, indices, k):  # pragma: no cover (numba)
    n = indptr.shape[0] - 1
    degree = np.empty(n, dtype=np.int64)
    alive = np.ones(n, dtype=np.bool_)
    queue = np.empty(n, dtype=np.int64)
    head, tail = 0, 0
    for i in range(n):
        degree[i] = indptr[i + 1] - indptr[i]
        if degree[i] < k:
            alive[i] = False
            queue[tail] = i
            tail += 1
    while head < tail:
        i = queue[head]
        head += 1
        for e in range(indptr[i], indptr[i + 1]):
            j = indices[e]
            if alive[j]:
                degree[j] -= 1
                if degree[j] < k:
                    alive[j] = False
                    queue[tail] = j
                    tail += 1
    return alive


def k_core(graph: sparse.csr_matrix, k: int) -> np.ndarray:
    """Boolean mask of the ``k``-core: structures with fewer than ``k`` neighbours removed, repeatedly, until every
    survivor has at least ``k`` among the survivors."""
    return _peel(graph.indptr.astype(np.int64), graph.indices.astype(np.int64), int(k))


def core_graph(graph: sparse.csr_matrix, k: int, end: int) -> tuple[sparse.csr_matrix, np.ndarray]:
    """``(core, nodes)``: the ``k``-core's connected component holding ``end``, and the graph node of each of its
    rows."""
    alive = k_core(graph, k)
    if not alive[end]:
        raise ValueError(f"The end point (node {end}) has fewer than {k} neighbours once the {k}-core is taken; "
                         "lower the minimum degree or choose another end point.")
    nodes = np.flatnonzero(alive)
    core = graph[nodes][:, nodes].tocsr()
    _, labels = csgraph.connected_components(core, directed=False)
    keep = labels == labels[np.searchsorted(nodes, end)]
    return core[keep][:, keep].tocsr(), nodes[keep]


# --- moves ----------------------------------------------------------------------------------------------------------

def move_probabilities(core: sparse.csr_matrix, energies: np.ndarray, kT: float, alpha: float,
                       n_perturbations: int) -> sparse.csr_matrix:
    """Row-stochastic CSR of move probabilities ``P(i -> j) ∝ exp(-[max(0, E_j - E_i) + alpha (1 - s_ij / N)] /
    kT)`` over each structure's neighbours (``energies`` per core row, ``s_ij`` the shared hashes stored in
    ``core``). Every row needs at least one neighbour."""
    core = core.tocsr()
    core.sort_indices()
    rows = np.repeat(np.arange(core.shape[0]), np.diff(core.indptr))
    uphill = np.maximum(energies[core.indices] - energies[rows], 0.0)
    log_weight = -(uphill + alpha * (1.0 - core.data.astype(np.float64) / n_perturbations)) / kT
    starts = core.indptr[:-1]
    if np.any(np.diff(core.indptr) == 0):
        raise ValueError("Every structure needs at least one neighbour (take the k-core first).")
    weight = np.exp(log_weight - np.maximum.reduceat(log_weight, starts)[rows])
    weight /= np.add.reduceat(weight, starts)[rows]
    return sparse.csr_matrix((weight, core.indices.copy(), core.indptr.copy()), shape=core.shape)


def cumulative_rows(probabilities: sparse.csr_matrix) -> np.ndarray:
    """Per-row cumulative move probabilities (each row ending at exactly 1), in CSR order."""
    cumulative = np.cumsum(probabilities.data)
    starts = probabilities.indptr[:-1]
    offset = np.concatenate([[0.0], cumulative])[starts]
    cumulative -= np.repeat(offset, np.diff(probabilities.indptr))
    ends = probabilities.indptr[1:] - 1
    cumulative[ends] = 1.0  # exact, so a draw just below 1 never falls off the end of the row
    return cumulative


# --- exact exploration ----------------------------------------------------------------------------------------------

def expected_visits(probabilities: sparse.csr_matrix, start: int, target: int, tol: float = 1e-8,
                    max_iter: int = 20_000, progress: bool = True) -> tuple[np.ndarray, float]:
    """``(visits, absorbed)``: the expected number of visits to each structure by a walker from ``start`` before it
    reaches ``target`` (absorbing; ``visits[target]`` is the probability of arriving), by iterating the walkers'
    distribution until the mass still walking is below ``tol`` or for ``max_iter`` steps (then: the expected visits
    within that many steps), and the fraction that has arrived."""
    transposed = probabilities.T.tocsr()
    walking = np.zeros(probabilities.shape[0])
    walking[start] = 1.0
    visits = np.zeros_like(walking)
    arrived = 0.0
    bar = tqdm(total=max_iter, desc="expected visits", disable=not progress)
    for _ in range(max_iter):
        visits += walking
        walking = transposed @ walking
        arrived += walking[target]
        walking[target] = 0.0
        bar.update()
        if walking.sum() < tol:
            break
    bar.close()
    visits[target] = arrived
    return visits, float(arrived)


def edge_flux(probabilities: sparse.csr_matrix, visits: np.ndarray, target: int, top: int | None = None
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(rows, cols, flux)``: the expected number of walker moves along each edge, ``visits_i P(i -> j)`` (none
    out of the absorbing ``target``), both directions of an edge added up; the ``top`` largest if given."""
    coo = probabilities.tocoo()
    flux = visits[coo.row] * coo.data
    flux[coo.row == target] = 0.0
    lo, hi = np.minimum(coo.row, coo.col), np.maximum(coo.row, coo.col)
    pairs = sparse.coo_matrix((flux, (lo, hi)), shape=probabilities.shape).tocsr().tocoo()  # sums both directions
    keep = pairs.data > 0
    rows, cols, values = pairs.row[keep], pairs.col[keep], pairs.data[keep]
    if top is not None and len(values) > top:
        strongest = np.argpartition(-values, top)[:top]
        rows, cols, values = rows[strongest], cols[strongest], values[strongest]
    return rows, cols, values


def most_probable_path(probabilities: sparse.csr_matrix, start: int, target: int) -> list[int]:
    """The single most likely route from ``start`` to ``target`` (the largest product of move probabilities):
    directed Dijkstra on ``-log P``."""
    costs = probabilities.copy()
    costs.data = -np.log(costs.data) + 1e-12  # > 0, so csgraph keeps every edge
    _, predecessors = csgraph.dijkstra(costs, directed=True, indices=start, return_predecessors=True)
    return _trace(predecessors, start, target)


# --- sampled walkers ------------------------------------------------------------------------------------------------

@njit(cache=True)
def _walks(indptr, indices, cumulative, start, target, n_walkers, max_steps, seed):  # pragma: no cover (numba)
    np.random.seed(seed)
    n = indptr.shape[0] - 1
    position = -np.ones(n, dtype=np.int64)  # where each structure sits on the current loop-erased path
    path = np.empty(n, dtype=np.int64)
    visits = np.zeros(n, dtype=np.int64)
    arrived = np.zeros(n_walkers, dtype=np.bool_)
    steps = np.zeros(n_walkers, dtype=np.int64)
    paths = List()
    for w in range(n_walkers):
        path[0] = start
        position[start] = 0
        length = 1
        visits[start] += 1
        current = start
        for step in range(max_steps):
            lo, hi = indptr[current], indptr[current + 1]
            k = lo + np.searchsorted(cumulative[lo:hi], np.random.random(), side="right")
            if k >= hi:
                k = hi - 1
            nxt = indices[k]
            visits[nxt] += 1
            if position[nxt] >= 0:  # a loop: erase it
                for q in range(position[nxt] + 1, length):
                    position[path[q]] = -1
                length = position[nxt] + 1
            else:
                position[nxt] = length
                path[length] = nxt
                length += 1
            current = nxt
            if nxt == target:
                arrived[w] = True
                steps[w] = step + 1
                break
        if not arrived[w]:
            steps[w] = max_steps
        paths.append(path[:length].copy() if arrived[w] else np.empty(0, dtype=np.int64))
        for q in range(length):
            position[path[q]] = -1
    return arrived, steps, paths, visits


def boltzmann_walks(probabilities: sparse.csr_matrix, start: int, target: int, n_walkers: int = 200,
                    max_steps: int = 1_000_000, seed: int = 803) -> dict:
    """``n_walkers`` sampled walkers from ``start`` to ``target`` (each for at most ``max_steps`` moves), each walk
    loop-erased as it goes. Returns ``arrived``, ``steps``, ``paths`` (loop-erased, arrived walkers only, else
    empty) and ``visits`` (raw visit counts over all walkers)."""
    arrived, steps, paths, visits = _walks(probabilities.indptr.astype(np.int64),
                                           probabilities.indices.astype(np.int64), cumulative_rows(probabilities),
                                           int(start), int(target), int(n_walkers), int(max_steps), int(seed))
    return {"arrived": arrived, "steps": steps, "paths": [np.asarray(p) for p in paths], "visits": visits}


def barrier(path: np.ndarray, energies: np.ndarray) -> float:
    """Highest energy along a path."""
    return float(energies[np.asarray(path)].max())


def uphill(path_energies: np.ndarray) -> tuple[int, float]:
    """``(steps, total)``: how many steps along a path go uphill, and their summed energy rise (eV)."""
    rises = np.diff(np.asarray(path_energies, dtype=np.float64))
    rises = rises[rises > 0]
    return int(len(rises)), float(rises.sum())


def best_walk(paths: list[np.ndarray], energies: np.ndarray) -> np.ndarray | None:
    """The non-empty path with the lowest barrier (ties: the shorter); None if there is none."""
    candidates = [p for p in paths if len(p)]
    if not candidates:
        return None
    return min(candidates, key=lambda p: (barrier(p, energies), len(p)))


def profile(path: np.ndarray, energies: np.ndarray, points: int = PROFILE_POINTS) -> np.ndarray:
    """A path's energies interpolated onto ``points`` evenly spaced path fractions (0 = start, 1 = end)."""
    along = np.linspace(0.0, 1.0, len(path)) if len(path) > 1 else np.zeros(1)
    return np.interp(np.linspace(0.0, 1.0, points), along, energies[np.asarray(path)])


# --- the whole run --------------------------------------------------------------------------------------------------

def walk_label(graph_label: str, min_degree: int, kT: float, alpha: float) -> str:
    return f"{graph_label}_k{min_degree}_kT{kT:g}_a{alpha:g}"


def walk_files(output_dir: Path, wlabel: str) -> dict[str, Path]:
    output_dir = Path(output_dir)
    files = {
        "paths": output_dir / f"walk_paths_{wlabel}.csv",
        "walks": output_dir / f"walks_{wlabel}.csv",
        "visits": output_dir / f"walk_visits_{wlabel}.npy",
        "core": output_dir / f"walk_core_{wlabel}.npy",
        "flux": output_dir / f"walk_flux_{wlabel}.npz",
        "profiles": output_dir / f"walk_profiles_{wlabel}.npy",
        "samples": output_dir / f"walk_samples_{wlabel}.npz",
        "png": output_dir / f"boltzmann_walk_{wlabel}.png",
        "structures_png": output_dir / f"boltzmann_path_structures_{wlabel}.png",
    }
    for name in WALK_PATH_NAMES:
        files[f"{name}_extxyz"] = output_dir / f"path_{name}_{wlabel}.extxyz"
    return files


def walk_path_table(paths: dict[str, list[int]], core: sparse.csr_matrix, probabilities: sparse.csr_matrix,
                    nodes: np.ndarray, energies: np.ndarray) -> pd.DataFrame:
    """``Path, Step, Node, Frame Index, Energy, Shared With Previous, Move Probability`` (Node = core row, Frame
    Index = the graph's node id; empty shared / probability at step 0)."""
    rows = []
    for name, path in paths.items():
        for step, node in enumerate(path):
            previous = path[step - 1] if step else None
            rows.append({"Path": name, "Step": step, "Node": int(node), "Frame Index": int(nodes[node]),
                         "Energy": float(energies[node]),
                         "Shared With Previous": int(core[previous, node]) if step else pd.NA,
                         "Move Probability": float(probabilities[previous, node]) if step else np.nan})
    table = pd.DataFrame(rows)
    table["Shared With Previous"] = table["Shared With Previous"].astype("Int64")
    return table


def run_walk(
    extxyz_path: Path,
    edges_npz: Path,
    output_dir: Path,
    graph_label: str,
    end_frame: int,
    min_degree: int = 5,
    kT: float = 0.025,
    alpha: float = 0.1,
    n_perturbations: int = 200,
    n_walkers: int = 200,
    max_steps: int = 1_000_000,
    seed: int = 803,
    visit_tol: float = 1e-8,
    visit_max_iter: int = 20_000,
    max_flux_edges: int = 20_000,
    frames_cache: Path | None = None,
    progress: bool = True,
) -> tuple[str, dict[str, Path]]:
    """The Boltzmann exploration of a finished graph (``edges_npz``) from ``end_frame`` to the lowest-energy structure
    of its ``min_degree``-core, plus the Dijkstra lowest-barrier path; everything saved (:func:`walk_files`).
    Returns ``(wlabel, files)``."""
    frames = scan_frames(extxyz_path, frames_cache, progress)
    graph = sparse.load_npz(edges_npz).tocsr()
    if graph.shape[0] != len(frames["energies"]):
        raise ValueError(f"{edges_npz} has {graph.shape[0]:,} structures but {extxyz_path} has "
                         f"{len(frames['energies']):,}.")
    core, nodes = core_graph(graph, min_degree, end_frame)
    energies = frames["energies"][nodes]
    start = int(np.searchsorted(nodes, end_frame))
    target = int(np.argmin(energies))
    logger.info("%d-core holding the end point: %d of %d structures, %d edges; target: frame %d (%.4f eV, the "
                "core's lowest; dataset lowest %.4f eV)", min_degree, len(nodes), graph.shape[0], core.nnz // 2,
                nodes[target], energies[target], frames["energies"].min())

    probabilities = move_probabilities(core, energies, kT, alpha, n_perturbations)
    wlabel = walk_label(graph_label, min_degree, kT, alpha)
    files = walk_files(output_dir, wlabel)
    if files["visits"].exists() and files["core"].exists() and np.array_equal(np.load(files["core"]), nodes):
        visits = np.load(files["visits"])  # the expensive part: reused while the core and settings are the same
        logger.info("Using cached expected visits %s", files["visits"].name)
    else:
        visits, arrived = expected_visits(probabilities, start, target, visit_tol, visit_max_iter, progress)
        logger.info("Expected visits: %.6f of the walkers' probability arrived, %.4g expected moves", arrived,
                    visits.sum() - visits[target])
    probable = most_probable_path(probabilities, start, target)
    barrier_path, _ = lowest_barrier_path(core, edge_costs(core, n_perturbations), energies, start, target)
    walks = boltzmann_walks(probabilities, start, target, n_walkers, max_steps, seed)
    best = best_walk(walks["paths"], energies)
    logger.info("Sampled walkers: %d of %d arrived; best sampled barrier %s eV above the target",
                walks["arrived"].sum(), n_walkers,
                "-" if best is None else f"{barrier(best, energies) - energies[target]:.3f}")
    paths = {"dijkstra_lowest_barrier": barrier_path, "boltzmann_most_probable": probable}
    for name, path in paths.items():
        steps, total = uphill(energies[np.asarray(path)])
        logger.info("%s: %d hops, %d uphill (+%.3f eV in total), barrier %.3f eV above the target", name,
                    len(path) - 1, steps, total, barrier(path, energies) - energies[target])

    table = walk_path_table(paths, core, probabilities, nodes, energies)
    table.to_csv(files["paths"], index=False)
    pd.DataFrame({"Walker": np.arange(n_walkers), "Arrived": walks["arrived"], "Steps": walks["steps"],
                  "Loop Erased Length": [len(p) for p in walks["paths"]],
                  "Barrier": [barrier(p, energies) if len(p) else np.nan for p in walks["paths"]],
                  "Uphill Steps": [uphill(energies[p])[0] if len(p) else pd.NA for p in walks["paths"]],
                  "Uphill Total": [uphill(energies[p])[1] if len(p) else np.nan for p in walks["paths"]]}
                 ).to_csv(files["walks"], index=False)
    np.save(files["visits"], visits)
    np.save(files["core"], nodes)
    rows, cols, flux = edge_flux(probabilities, visits, target, max_flux_edges)
    np.savez(files["flux"], rows=rows, cols=cols, flux=flux)
    arrived_paths = [p for p in walks["paths"] if len(p)]
    lengths = np.array([len(p) for p in arrived_paths], dtype=np.int64)
    np.savez(files["samples"], rows=np.concatenate(arrived_paths) if arrived_paths else np.zeros(0, np.int64),
             offsets=np.concatenate([[0], np.cumsum(lengths)]))  # loop-erased arrived walks, as core rows
    np.save(files["profiles"], np.array([profile(p, energies) for p in arrived_paths]).reshape(-1, PROFILE_POINTS))
    for name, path in paths.items():
        positions = read_frame_positions(extxyz_path, frames["offsets"], nodes[np.asarray(path)])
        write_path_extxyz(files[f"{name}_extxyz"], align_path(positions),
                          table[table["Path"] == name].reset_index(drop=True))
    return wlabel, files
