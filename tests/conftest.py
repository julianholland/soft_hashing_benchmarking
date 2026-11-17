import pytest

from soft_hashing_benchmarking.common.paths import DATA_DIR, REPO_ROOT


@pytest.fixture
def repo_root():
    return REPO_ROOT


@pytest.fixture
def data_dir():
    return DATA_DIR


def require_data(*relative_parts: str):
    """Skip the test if the given path under data/ is missing (large datasets are not in git)."""
    path = DATA_DIR.joinpath(*relative_parts)
    return pytest.mark.skipif(not path.exists(), reason=f"missing input data: {path}")
