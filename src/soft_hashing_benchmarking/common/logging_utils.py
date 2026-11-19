"""Logging helpers, copied from multi_hash_paper_data (utils/logging.py). Changes:
- the memory log catches pympler errors (asizeof of a DDA can crash on numba internals once its kernels are
  compiled) instead of aborting the run;
- ``setup_logger`` swaps the file handler when called again with a different log file (the original kept the
  first file forever, so later runs logged into the wrong ``run.log``) and the console stream is optional;
- ``TqdmLogTail``: shows the last few log messages in fixed lines under tqdm bars instead of scrolling.
"""

import shutil
from collections import deque
from time import time
import logging
from logging.handlers import RotatingFileHandler
from functools import wraps
from pathlib import Path
from pympler import asizeof

def setup_logger(log_file: Path, logger_name: str, stream: bool = True) -> logging.Logger:
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)

    # reuse the logger if it already writes to this file (re-runs in interactive sessions); otherwise start afresh
    file_handlers = [h for h in logger.handlers if isinstance(h, RotatingFileHandler)]
    if file_handlers and Path(file_handlers[0].baseFilename) == Path(log_file).resolve():
        return logger
    for handler in [h for h in logger.handlers if not isinstance(h, TqdmLogTailHandler)]:
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

    file_handler = RotatingFileHandler(log_file, maxBytes=2_000_000, backupCount=3)
    file_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    if stream and not any(isinstance(h, TqdmLogTailHandler) for h in logger.handlers):
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)
    return logger


class TqdmLogTailHandler(logging.Handler):
    """Sends records to a :class:`TqdmLogTail`."""

    def __init__(self, tail: "TqdmLogTail"):
        super().__init__()
        self.tail = tail
        self.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s", "%H:%M:%S"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.tail.write(self.format(record))
        except Exception:
            self.handleError(record)


class TqdmLogTail:
    """The last ``n_lines`` log messages, drawn as fixed tqdm status lines at ``position``.. (below the progress
    bars at lower positions), so bars stay put instead of being pushed around by log output.

    Use as a context manager; ``attach(*loggers)`` routes those loggers' console output here (their file
    handlers keep writing everything). ``capture_warnings=True`` also routes Python warnings here.
    """

    def __init__(self, n_lines: int = 3, position: int = 0, capture_warnings: bool = True):
        from tqdm import tqdm

        self.messages: deque[str] = deque(maxlen=n_lines)
        self.lines = [
            tqdm(total=0, position=position + i, bar_format="{desc}", leave=False, dynamic_ncols=True)
            for i in range(n_lines)
        ]
        self.handler = TqdmLogTailHandler(self)
        self.capture_warnings = capture_warnings
        self._attached: list[logging.Logger] = []

    def write(self, message: str) -> None:
        width = max(shutil.get_terminal_size((120, 20)).columns - 1, 20)
        self.messages.append(message.replace("\n", " ")[:width])
        padded = list(self.messages) + [""] * (len(self.lines) - len(self.messages))
        for line, text in zip(self.lines, padded):
            line.set_description_str(text, refresh=True)

    def attach(self, *loggers: logging.Logger) -> "TqdmLogTail":
        for logger in loggers:
            for handler in [h for h in logger.handlers if type(h) is logging.StreamHandler]:
                logger.removeHandler(handler)
            if self.handler not in logger.handlers:
                logger.addHandler(self.handler)
            self._attached.append(logger)
        return self

    def __enter__(self) -> "TqdmLogTail":
        if self.capture_warnings:
            logging.captureWarnings(True)
            self.attach(logging.getLogger("py.warnings"))
        return self

    def __exit__(self, *exc) -> None:
        for logger in self._attached:
            logger.removeHandler(self.handler)
        if self.capture_warnings:
            logging.captureWarnings(False)
        for line in self.lines:
            line.close()

def write_used_memory_of_object_to_logger(logger, obj, object_name=None):
    try:
        memory_usage = asizeof.asizeof(obj) // (1024 * 1024) # Convert to MB
    except Exception as error:  # pympler can trip over numba internals once kernels are compiled
        logger.warning("Could not measure memory of %s: %r", object_name or obj, error)
        return
    if object_name:
        logger.info("Memory usage of %s: %d MB", object_name, memory_usage)
    else:
        logger.info("Memory usage of %s: %d MB", obj, memory_usage)

def time_logger(_func=None, *, logger: logging.Logger | None = None):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            start_time = time()
            result = func(*args, **kwargs)
            elapsed = time() - start_time
            if logger:
                logger.info("Execution time for %s: %.2f seconds", func.__name__, elapsed)
            return result
        return wrapper

    if _func is None:
        return decorator
    return decorator(_func)