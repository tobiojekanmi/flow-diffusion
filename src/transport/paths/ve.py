"""Variance Exploding (VE) path — exponential sigma schedule (SMLD/NCSN).

    alpha_t = 1           (signal coefficient stays 1)
    sigma_t = sigma_min * (sigma_max / sigma_min)^t

Forward SDE:  dx = sigma(t) * sqrt(2 * log(sigma_max/sigma_min)) * dW
"""
import torch
from typing import Tuple
from .base import BasePath, expand_t


class VEPath(BasePath):
    """VE path with an exponentially growing noise schedule."""

    def __init__(self, sigma_min: float = 0.01, sigma_max: float = 50.0):
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self._log_ratio = float(torch.tensor(sigma_max / sigma_min).log())

    def compute_alpha_t(self, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """alpha_t = 1, d_alpha_t/dt = 0."""
        return torch.ones_like(t), torch.zeros_like(t)

    def compute_sigma_t(self, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """sigma_t = sigma_min * (sigma_max/sigma_min)^t, d/dt = sigma_t * log_ratio."""
        sigma_t = self.sigma_min * (self.sigma_max / self.sigma_min) ** t
        d_sigma_t = sigma_t * self._log_ratio
        return sigma_t, d_sigma_t

    def compute_drift(self, x: torch.Tensor, t: torch.Tensor):
        """VE SDE drift (zero) and diffusion coefficient g(t).

        Forward SDE: dx = g(t) * dW  where g(t) = sigma_t * sqrt(2*log_ratio).
        Returns (zeros, g(t)).

        The ODE drift (noise→data) is: g(t) * score  (since f=0).
        """
        sigma_t, _ = self.compute_sigma_t(expand_t(t, x))
        g = sigma_t * (2.0 * self._log_ratio) ** 0.5
        return torch.zeros_like(x), g

    def get_score_from_velocity(
        self, velocity: torch.Tensor, x: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """Convert velocity prediction to score nabla log p_t(x).

        For VE: alpha=1, d_alpha=0, so u_t = d_sigma_t * x0  =>  x0 = u_t / d_sigma_t
        score = -x0 / sigma_t = -u_t / (sigma_t * d_sigma_t)
        """
        t_ = expand_t(t, x)
        sigma_t, d_sigma_t = self.compute_sigma_t(t_)
        return -velocity / (sigma_t * d_sigma_t + 1e-8)
