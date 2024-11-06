"""Fourier-based sinusoidal time embedding."""
import math
import torch
import torch.nn as nn


class FourierTimeEmbedding(nn.Module):
    """
    Fourier time embedding: scalar t → high-dimensional vector.

    Architecture:
        1. Sinusoidal Fourier features  (frequency_dim)
        2. Two-layer MLP with SiLU      (embed_dim)
    """

    def __init__(self, embed_dim: int, frequency_dim: int = 256, max_freq: float = 10000.0):
        super().__init__()
        self.frequency_dim = frequency_dim
        self.max_freq = max_freq

        self.proj = nn.Sequential(
            nn.Linear(frequency_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def _encode(self, t: torch.Tensor) -> torch.Tensor:
        """Map (B,) timesteps → (B, frequency_dim) Fourier features."""
        half = self.frequency_dim // 2
        freqs = torch.exp(
            -math.log(self.max_freq)
            * torch.arange(half, dtype=torch.float32, device=t.device)
            / half
        )
        angles = t[:, None].float() * freqs[None, :]          # (B, half)
        feats = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)  # (B, frequency_dim)
        if self.frequency_dim % 2 == 1:
            feats = torch.cat([feats, feats[:, :1]], dim=-1)
        return feats.to(t.dtype)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """Args: t – (B,) float tensor in [0, 1]. Returns: (B, embed_dim)."""
        return self.proj(self._encode(t))
