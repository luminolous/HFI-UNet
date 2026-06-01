"""Logging utilities for consistent log formatting across the project."""

import logging
import sys
from typing import Optional

__all__ = ["get_logger"]

_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_logger(name: str, level: str = "INFO") -> logging.Logger:
    """Create or retrieve a named logger with consistent formatting.

    If a logger with the given name already has handlers, returns it
    unchanged to avoid duplicate output on repeated calls.

    Args:
        name: Logger name, typically the module or class name.
        level: Log level string: "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL".

    Returns:
        Configured Logger instance.
    """
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(numeric_level)
    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)
    handler.setFormatter(formatter)
    logger.addHandler(handler)

    logger.propagate = False
    return logger
