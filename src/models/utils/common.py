"""Shared utility functions for models."""
import numpy as np


def modulate(features, shift, scale):
    """Apply adaptive layer norm modulation: features * (1 + scale) + shift."""
    return features * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def sinusoidal_2d(embed_dim: int, grid_size: int) -> np.ndarray:
    """2D sinusoidal positional embeddings → (grid_size^2, embed_dim)."""
    assert embed_dim % 2 == 0
    half = embed_dim // 2

    def _1d(pos: np.ndarray, dim: int) -> np.ndarray:
        omega = np.arange(dim // 2, dtype=np.float64) / (dim // 2)
        omega = 1.0 / (10000 ** omega)
        out = np.outer(pos.ravel(), omega)
        return np.concatenate([np.sin(out), np.cos(out)], axis=1)

    y = np.arange(grid_size, dtype=np.float32)
    x = np.arange(grid_size, dtype=np.float32)
    yy, xx = np.meshgrid(y, x, indexing="ij")
    return np.concatenate([_1d(xx, half), _1d(yy, half)], axis=1).astype(np.float32)
