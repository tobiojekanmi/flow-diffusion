"""Variance Preserving (VP) path — DDPM-style linear beta schedule.

    alpha_t = exp(log_mean_coeff(t))
    sigma_t = sqrt(1 - alpha_t^2)

where log_mean_coeff integrates the linear beta schedule beta(s) from the
noise end (s = 1-t) to 0:

    beta(s) = beta_min + s * (beta_max - beta_min)
    log alpha_t = -0.5 * integral_0^{1-t} beta(s) ds
               = -0.25 * (1-t)^2 * (beta_max - beta_min) - 0.5 * (1-t) * beta_min

Convention: t=0 is pure noise, t=1 is pure data.
"""
import torch
from typing import Tuple
from .base import BasePath, expand_t


class VPPath(BasePath):
    """VP / DDPM path with a linear beta schedule."""

    def __init__(self, beta_min: float = 0.1, beta_max: float = 20.0):
        self.beta_min = beta_min
        self.beta_max = beta_max

    # ------------------------------------------------------------------
    # Internal log-alpha helpers
    # ------------------------------------------------------------------

    def _log_alpha(self, t: torch.Tensor) -> torch.Tensor:
        s = 1.0 - t
        return -0.25 * s ** 2 * (self.beta_max - self.beta_min) - 0.5 * s * self.beta_min

    def _d_log_alpha(self, t: torch.Tensor) -> torch.Tensor:
        return 0.5 * (1.0 - t) * (self.beta_max - self.beta_min) + 0.5 * self.beta_min

    # ------------------------------------------------------------------
    # BasePath interface
    # ------------------------------------------------------------------

    def compute_alpha_t(self, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (alpha_t, d_alpha_t/dt)."""
        alpha_t = torch.exp(self._log_alpha(t))
        return alpha_t, alpha_t * self._d_log_alpha(t)

    def compute_sigma_t(self, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (sigma_t, d_sigma_t/dt) where sigma_t = sqrt(1 - alpha_t^2)."""
        alpha_t = torch.exp(self._log_alpha(t))
        sigma_t = torch.sqrt(1.0 - alpha_t ** 2 + 1e-8)
        d_sigma_t = -(alpha_t ** 2 * self._d_log_alpha(t)) / sigma_t
        return sigma_t, d_sigma_t

    # ------------------------------------------------------------------
    # SDE drift / diffusion
    # ------------------------------------------------------------------

    def compute_d_alpha_alpha_ratio_t(self, t: torch.Tensor) -> torch.Tensor:
        """Numerically stable d_alpha_t / alpha_t = d_log_alpha/dt."""
        return self._d_log_alpha(t)

    def compute_drift(self, x: torch.Tensor, t: torch.Tensor):
        """Forward SDE drift and half-diffusion-variance.

        Forward VP SDE:  dx = -0.5*beta(t)*x dt + sqrt(beta(t)) dW
        Returns (f, 0.5*g^2) where f = -0.5*beta*x, g^2 = beta.

        The ODE drift (noise→data) is then: -f + 0.5*g^2 * score.
        """
        t_ = expand_t(t, x)
        beta_t = self.beta_min + (1.0 - t_) * (self.beta_max - self.beta_min)
        return -0.5 * beta_t * x, beta_t / 2.0

    def get_score_from_velocity(
        self, velocity: torch.Tensor, x: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """Convert velocity prediction to score nabla log p_t(x)."""
        t_ = expand_t(t, x)
        alpha_t, d_alpha_t = self.compute_alpha_t(t_)
        sigma_t, d_sigma_t = self.compute_sigma_t(t_)
        rev_alpha = alpha_t / (d_alpha_t + 1e-8)
        var = sigma_t ** 2 - rev_alpha * d_sigma_t * sigma_t
        return (rev_alpha * velocity - x) / (var + 1e-8)
