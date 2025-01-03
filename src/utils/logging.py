"""Logging utilities: TensorBoard writer and Python logger."""
from __future__ import annotations

import logging
import os
from typing import Optional


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("[%(asctime)s %(name)s] %(levelname)s: %(message)s",
                                               datefmt="%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def create_writer(log_dir: str):
    """Create a TensorBoard SummaryWriter; return None if unavailable."""
    os.makedirs(log_dir, exist_ok=True)
    try:
        from torch.utils.tensorboard import SummaryWriter
        return SummaryWriter(log_dir=log_dir)
    except ImportError:
        get_logger(__name__).warning("TensorBoard not available; logging disabled.")
        return None
