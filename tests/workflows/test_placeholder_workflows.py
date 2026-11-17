import pytest

from .conftest import load_script

pytestmark = pytest.mark.workflow

SCRIPTS = [
    ("benchmarks/structure_reclustering/run_structure_reclustering.py", "run_structure_reclustering_benchmark"),
    ("benchmarks/structure_reclustering/plot_structure_reclustering.py", "plot_structure_reclustering_results"),
    ("applications/methane/run_methane.py", "run_methane_application"),
    ("applications/methane/plot_methane.py", "plot_methane_results"),
]


@pytest.mark.parametrize("script, entry_point", SCRIPTS)
def test_placeholder_scripts_not_implemented(script, entry_point):
    module = load_script(script)
    with pytest.raises(NotImplementedError):
        getattr(module, entry_point)()
