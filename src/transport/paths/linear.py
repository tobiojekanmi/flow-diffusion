"""Linear interpolation path: x_t = (1−t)x₀ + t x₁

Rectified Flow / straight-line optimal transport interpolant.

    alpha_t = t        (coefficient of x₁, the data)
    sigma_t = 1 - t    (coefficient of x₀, the noise)

Drift for the probability-flow ODE:
    u_t(x) = (x₁ - x₀)   (velocity field)

Score-based SDE drift (derived from Fokker-Planck):
    f(x, t) = -x / t            (drift term)
    g(t)²   = (1 - t) / t       (diffusion variance)
"""
import torch
from typing import Tuple
from .base import BasePath, expand_t


class LinearPath(BasePath):
    """Rectified Flow / Linear interpolant path."""

    def compute_alpha_t(self, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """alpha_t = t,  d_alpha_t/dt = 1."""
        return t, torch.ones_like(t)

    def compute_sigma_t(self, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """sigma_t = 1 - t,  d_sigma_t/dt = -1."""
        return 1.0 - t, -torch.ones_like(t)

    def compute_d_alpha_alpha_ratio_t(self, t: torch.Tensor) -> torch.Tensor:
        """d_alpha_t / alpha_t = 1 / t  (numerically stable)."""
        return 1.0 / (t + 1e-8)

    def compute_drift(self, x: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Drift and diffusion coefficient for the reverse-time SDE.

        Derivation (matching SiT ICPlan):
            alpha_ratio  = d_alpha / alpha = 1/t
            drift        = -alpha_ratio * x = -x / t
            diffusion    = alpha_ratio * sigma_t^2 - sigma_t * d_sigma_t
                         = (1-t)^2/t  +  (1-t)
                         = (1-t)/t
        """
        t_ = expand_t(t, x)
        alpha_ratio = self.compute_d_alpha_alpha_ratio_t(t_)
        sigma_t, d_sigma_t = self.compute_sigma_t(t_)
        drift     = -alpha_ratio * x
        diffusion =  alpha_ratio * sigma_t ** 2 - sigma_t * d_sigma_t
        return drift, diffusion

    def get_score_from_velocity(
        self, velocity: torch.Tensor, x: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """Convert velocity prediction -> score grad log p_t(x)."""
        t_ = expand_t(t, x)
        alpha_t, d_alpha_t = self.compute_alpha_t(t_)
        sigma_t, d_sigma_t = self.compute_sigma_t(t_)
        reverse_alpha_ratio = alpha_t / (d_alpha_t + 1e-8)
        var = sigma_t ** 2 - reverse_alpha_ratio * d_sigma_t * sigma_t
        return (reverse_alpha_ratio * velocity - x) / (var + 1e-8)
