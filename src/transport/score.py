"""
Score Matching Transport
========================
Score-based generative models (NCSN/SMLD) where the model directly estimates
the score function s_θ(x_t, t) ≈ nabla log p_t(x_t).

    Score target:  s_θ(x_t, t) = -x0 / sigma_t
    Loss:          E[‖s_θ(x_t,t) + x0/sigma_t‖²]

Sampling is via the reverse-time SDE. The probability-flow ODE is also available.
Supported paths: ve (SMLD — exponential sigma schedule)

References:
    Song & Ermon, "Generative Modeling by Estimating Gradients" (NCSN, 2019)
    Song et al., "Score-Based Generative Modeling through SDEs" (2021)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn

from .paths import BasePath, VEPath, expand_t


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class ScoreConfig:
    """Configuration for score matching transport.

    The model always predicts the score nabla log p_t(x).
    Supported paths: ve
    """

    transport_type: str = "score"
    path_type:      str = "ve"    # ve only

    # Numerical stability (larger default to avoid 1/sigma singularity near t=0)
    train_eps:  float = 1e-3
    sample_eps: float = 1e-3

    # VE path hyperparameters
    ve_sigma_min: float = 0.01
    ve_sigma_max: float = 50.0


# ---------------------------------------------------------------------------
# ScoreTransport
# ---------------------------------------------------------------------------

class ScoreTransport:
    """Score-matching transport with direct score prediction.

    Training:  Denoising score matching loss.
    Sampling:
        SDE — reverse-time Langevin / stochastic Heun.
        ODE — probability-flow ODE.
    """

    def __init__(self, config: ScoreConfig):
        self.config = config
        if config.path_type != "ve":
            raise ValueError(
                f"ScoreTransport only supports path_type='ve', "
                f"got {config.path_type!r}"
            )
        self.path: BasePath = VEPath(config.ve_sigma_min, config.ve_sigma_max)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def _sample_batch(
        self, x1: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Draw (t, x0, x_t) uniformly in [train_eps, 1-train_eps]."""
        eps = self.config.train_eps
        t   = torch.rand(x1.shape[0], device=x1.device) * (1 - 2 * eps) + eps
        x0  = torch.randn_like(x1)
        _, xt, _ = self.path.plan(t, x0, x1)
        return t, x0, xt

    def loss(
        self,
        model: nn.Module,
        x1: torch.Tensor,
        y: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Denoising score matching loss.

        The model predicts the score: s_theta(x_t, t) ~= -x0 / sigma_t.
        """
        t, x0, xt = self._sample_batch(x1)
        pred    = model(xt, t, y) if y is not None else model(xt, t)
        sigma_t = self.path.compute_sigma_t_scalar(expand_t(t, xt))
        target  = -x0 / (sigma_t + 1e-8)
        return {
            "loss": (pred - target).pow(2).mean(),
            "pred": pred.detach(),
        }

    # ------------------------------------------------------------------
    # Score and drift for SDE/ODE sampling
    # ------------------------------------------------------------------

    def get_score(self) -> Callable:
        """Return score_fn(x, t, model, y=None) — direct model output passthrough."""
        def score_fn(x, t, model, y=None):
            return model(x, t, y) if y is not None else model(x, t)
        return score_fn

    def get_drift(self) -> Callable:
        """Return ODE probability-flow drift from the estimated score.

        ODE drift (noise→data) = -f(x,t) + 0.5*g(t)^2 * score
        For VE: f=0, so drift = 0.5*g(t)^2 * score = g(t) * score
        (since diffusion_fn returns g(t) and g^2 = 2*g*diffusion_fn... wait)

        Actually: VEPath.compute_drift returns (0, g(t)) where g(t) = sigma_t*sqrt(2*log_ratio).
        ODE drift = -0 + g(t) * score. The SDESolver uses diffusion_fn as g_ito where
        noise ~ sqrt(2*g*dt), so G_ito^2 = 2*g. ODE = 0.5*G_ito^2*score = g*score. Correct.
        """
        path = self.path

        def drift_fn(x, t, model, y=None):
            score            = model(x, t, y) if y is not None else model(x, t)
            t_               = expand_t(t, x)
            _, g             = path.compute_drift(x, t_)
            return g * score

        return drift_fn

    def compute_diffusion(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        form: str = "SBDM",
        norm: float = 1.0,
    ) -> torch.Tensor:
        """Diffusion coefficient for the reverse SDE.

        SBDM  -- norm * g(t)  (standard for VE; g = sigma_t * sqrt(2*log_ratio))
        sigma -- norm * sigma_t
        """
        t_ = expand_t(t, x)
        if form == "SBDM":
            _, g = self.path.compute_drift(x, t_)
            return norm * g
        if form == "sigma":
            sigma_t, _ = self.path.compute_sigma_t(t_)
            return norm * sigma_t
        raise NotImplementedError(f"Diffusion form {form!r} not supported. Use 'SBDM' or 'sigma'.")

    def check_interval(
        self,
        *,
        eval: bool = False,
        **_,
    ) -> Tuple[float, float]:
        """Valid [t0, t1] integration interval for the VE path."""
        eps = self.config.sample_eps if eval else self.config.train_eps
        return eps, 1.0
