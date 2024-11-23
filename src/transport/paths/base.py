"""Abstract base class for interpolation paths."""
from __future__ import annotations
import torch
from abc import ABC, abstractmethod
from typing import Tuple


def expand_t(t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Reshape (B,) → (B, 1, 1, ...) for broadcasting with (B, C, H, W)."""
    dims = [1] * (x.dim() - 1)
    return t.view(t.size(0), *dims)


class BasePath(ABC):
    """Common interface for all interpolation paths.

    Convention:
        x₀ – source distribution (noise / Gaussian)
        x₁ – target distribution (data)
        x_t = alpha_t * x₁ + sigma_t * x₀   (general Gaussian interpolant)

    Each path defines how alpha_t and sigma_t evolve over t ∈ [0, 1].
    """

    @abstractmethod
    def compute_alpha_t(self, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (alpha_t, d_alpha_t / dt)."""

    @abstractmethod
    def compute_sigma_t(self, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (sigma_t, d_sigma_t / dt)."""

    def compute_xt(self, t: torch.Tensor, x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        """Interpolated sample x_t = alpha_t * x1 + sigma_t * x0."""
        t_ = expand_t(t, x1)
        alpha_t, _ = self.compute_alpha_t(t_)
        sigma_t, _ = self.compute_sigma_t(t_)
        return alpha_t * x1 + sigma_t * x0

    def compute_ut(self, t: torch.Tensor, x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        """Target vector field u_t = d_alpha_t * x1 + d_sigma_t * x0."""
        t_ = expand_t(t, x1)
        _, d_alpha_t = self.compute_alpha_t(t_)
        _, d_sigma_t = self.compute_sigma_t(t_)
        return d_alpha_t * x1 + d_sigma_t * x0

    def plan(
        self,
        t: torch.Tensor,
        x0: torch.Tensor,
        x1: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (t, x_t, u_t) — the full training tuple."""
        xt = self.compute_xt(t, x0, x1)
        ut = self.compute_ut(t, x0, x1)
        return t, xt, ut

    def compute_sigma_t_scalar(self, t: torch.Tensor) -> torch.Tensor:
        """Convenience: sigma_t without derivative, for loss weighting."""
        sigma_t, _ = self.compute_sigma_t(t)
        return sigma_t
