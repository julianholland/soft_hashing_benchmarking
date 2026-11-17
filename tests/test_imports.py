import importlib
import pkgutil

import pytest

import soft_hashing_benchmarking

MODULES = sorted(
    m.name
    for m in pkgutil.walk_packages(soft_hashing_benchmarking.__path__, prefix="soft_hashing_benchmarking.")
)


def test_package_has_expected_subpackages():
    for sub in ("common", "benchmarks", "applications", "plotting"):
        assert f"soft_hashing_benchmarking.{sub}" in MODULES


@pytest.mark.parametrize("module_name", MODULES)
def test_module_imports(module_name):
    importlib.import_module(module_name)


def test_repo_paths(repo_root, data_dir):
    assert (repo_root / "pyproject.toml").is_file()
    assert data_dir == repo_root / "data"
