"""Model factory and exports."""
from __future__ import annotations

import torch.nn as nn

from .dit  import DiT,        DiTConfig
from .unet import UNetModel,  UNetConfig


def build_model(config) -> nn.Module:
    """Instantiate a model from its config object."""
    if isinstance(config, DiTConfig):
        return DiT(config)
    if isinstance(config, UNetConfig):
        return UNetModel(config)
    raise TypeError(f"Unknown model config type: {type(config).__name__}")


__all__ = ["DiT", "UNetModel", "DiTConfig", "UNetConfig", "build_model"]
