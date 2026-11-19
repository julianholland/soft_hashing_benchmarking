import logging

from soft_hashing_benchmarking.common.logging_utils import TqdmLogTail, setup_logger


def test_setup_logger_switches_file_between_runs(tmp_path):
    """Each output dir's run.log gets its own messages (the paper version kept writing to the first file)."""
    first = setup_logger(tmp_path / "a.log", "test_switch", stream=False)
    first.info("to a")
    second = setup_logger(tmp_path / "b.log", "test_switch", stream=False)
    second.info("to b")
    assert "to a" in (tmp_path / "a.log").read_text() and "to b" not in (tmp_path / "a.log").read_text()
    assert "to b" in (tmp_path / "b.log").read_text()
    assert setup_logger(tmp_path / "b.log", "test_switch", stream=False) is second  # same file: reused


def test_log_tail_keeps_last_n_messages(tmp_path):
    logger = setup_logger(tmp_path / "run.log", "test_tail", stream=True)
    with TqdmLogTail(n_lines=3, capture_warnings=False) as tail:
        tail.attach(logger)
        assert not any(type(h) is logging.StreamHandler for h in logger.handlers)  # console goes to the tail
        for i in range(5):
            logger.info("message %d", i)
        assert [m.split("| ")[-1] for m in tail.messages] == ["message 2", "message 3", "message 4"]
    assert tail.handler not in logger.handlers
    assert "message 0" in (tmp_path / "run.log").read_text()  # the file still gets everything


def test_two_group_interpolation_logger_name(tmp_path):
    from deduplicate_lib.plugins.duplicate_detection_algorithms.distance_matrix import DistanceMatrix

    from soft_hashing_benchmarking.benchmarks.two_group_interpolation import TwoGroupInterpolation
    from soft_hashing_benchmarking.common.adv_descriptor import ADVDescriptor

    benchmark = TwoGroupInterpolation(ADVDescriptor(structure=None), DistanceMatrix(), output_dir=tmp_path)
    assert benchmark.logger.name == "two_group_interpolation"
