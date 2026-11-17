import pytest

from soft_hashing_benchmarking.applications.methane import run_methane_application
from soft_hashing_benchmarking.benchmarks.structure_reclustering import run_structure_reclustering_benchmark


@pytest.mark.parametrize("stub", [run_methane_application, run_structure_reclustering_benchmark])
def test_placeholders_not_implemented(stub):
    with pytest.raises(NotImplementedError):
        stub()
