from __future__ import annotations
from typing import (
    override,
    TYPE_CHECKING,
)
if TYPE_CHECKING:
    from logging import LogRecord

import logging
import sys

LEVEL_COLORS = {
    "DEBUG": "\033[36m",
    "INFO": "\033[32m",
    "WARNING": "\033[33m",
    "ERROR": "\033[31m",
    "CRITICAL": "\033[91m",
}
RESET_COLOR = "\033[0m"

class LevelPrefixFormatter(logging.Formatter):
    @override
    def format(
        self,
        record: "LogRecord",
    ):
        level_name = record.levelname
        # Align to CRITICAL before inserting ANSI escape sequences.
        separator = " " * (8 - len(level_name))
        color = LEVEL_COLORS.get(level_name)
        if sys.stderr.isatty() and color is not None:
            level_name = f"{color}{level_name}{RESET_COLOR}"

        message = super().format(record)
        return f"{level_name}:{separator} {message}"

logger = logging.getLogger("financial-fingerprint")
logger.setLevel(logging.INFO)
logger.propagate = False

if not logger.handlers:
    log_handler = logging.StreamHandler()
    log_handler.setFormatter(LevelPrefixFormatter())
    logger.addHandler(log_handler)
