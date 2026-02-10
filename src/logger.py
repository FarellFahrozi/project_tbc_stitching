"""
Structured logging for the Microscopy Image Stitching Pipeline.

Sets up dual-output logging: rich console + file-based persistent log.
"""

import logging
import sys
from pathlib import Path


def setup_logger(
    name: str = "stitcher",
    level: str = "INFO",
    log_file: Path = Path("logs/stitcher.log"),
) -> logging.Logger:
    """Create and configure a logger with console and file handlers."""

    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.handlers.clear()

    fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)-8s | %(name)-18s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # --- Console handler ---
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    logger.addHandler(console)

    # --- File handler ---
    log_file.parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(str(log_file), mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


def get_logger(name: str) -> logging.Logger:
    """Get a child logger that inherits from the root stitcher logger."""
    return logging.getLogger(f"stitcher.{name}")
