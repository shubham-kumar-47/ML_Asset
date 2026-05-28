"""Utility functions for ML Asset Accelerator."""
import logging
import sys
from pathlib import Path


def setup_logging(level: str = "INFO", log_file: str | None = None) -> logging.Logger:
    """Configure logging for the ML Asset pipeline."""
    logger = logging.getLogger("ml_asset")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def ensure_path(path: str | Path) -> Path:
    """Convert string to Path and create parent directories."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
