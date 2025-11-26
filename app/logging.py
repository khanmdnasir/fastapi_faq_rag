"""Logging configuration."""
import logging
import sys
from typing import Optional


def setup_logging(level: Optional[int] = None) -> None:
    """Configure application logging."""
    if level is None:
        level = logging.INFO
    
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
        ],
    )

