"""Helpers for end-to-end tests of the results/ run_*.py and plot_*.py scripts."""

import importlib.util
import sys
from pathlib import Path

import matplotlib
import pytest

from soft_hashing_benchmarking.common.paths import RESULTS_DIR

matplotlib.use("Agg")  # never open windows during tests


def load_script(relative_path: str):
    """Import ``results/<relative_path>`` as a fresh module.

    Its folder is put on ``sys.path`` (so ``plot_x.py`` can ``from run_x import ...``), and any cached
    sibling ``run_*`` module is dropped so each study resolves its own run script.
    """
    path = RESULTS_DIR / relative_path
    folder = str(path.parent)
    for name in [m for m in sys.modules if m.startswith("run_")]:
        del sys.modules[name]
    sys.path.insert(0, folder)
    try:
        module_name = f"results_script_{path.parent.name}_{path.stem}"
        spec = importlib.util.spec_from_file_location(module_name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(folder)


def pngs(directory: Path) -> list[str]:
    return sorted(p.name for p in Path(directory).rglob("*.png"))


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    import matplotlib.pyplot as plt

    plt.close("all")
