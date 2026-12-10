"""Draw the structures along a Boltzmann walk path (``boltzmann_path_structures_<wlabel>.png``) for every walk in the
graph's output folder (one per ``walk_paths_<wlabel>.csv``). Reads only the saved path CSV and extxyz, so it takes
seconds. See ``run_boltzmann_walk.py`` and ``plotting.methane_walk.plot_path_structures``.

Run from this directory: ``env -u VIRTUAL_ENV uv run python plot_path_structures.py``.
"""

import argparse
from pathlib import Path

from run_methane_graph import OUTPUT_DIR

from soft_hashing_benchmarking.plotting.methane_walk import STRIP_COLUMNS, plot_path_structures

PATH = "boltzmann_most_probable"


def main(output_dir: Path = OUTPUT_DIR, path: str = PATH, columns: int = STRIP_COLUMNS) -> list[Path]:
    labels = sorted(p.stem.removeprefix("walk_paths_") for p in Path(output_dir).glob("walk_paths_*.csv"))
    if not labels:
        raise FileNotFoundError(f"No walk_paths_*.csv in {output_dir}; run run_boltzmann_walk.py first.")
    return [plot_path_structures(output_dir, label, path, columns) for label in labels]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--columns", type=int, default=STRIP_COLUMNS)
    args = parser.parse_args()
    for png in main(args.output_dir, columns=args.columns):
        print(png)
