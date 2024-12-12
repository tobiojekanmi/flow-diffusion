"""
Diffusion Transport
===================
Score-based diffusion trained via denoising noise prediction (epsilon-matching).
The model predicts the injected Gaussian noise; score and velocity are derived
from the noise prediction at sampling time.

    Noise target:  epsilon = x0 (injected Gaussian noise)
    Score:         s(x_t,t) = -x0 / sigma_t     (derived from epsilon)

Supported paths: vp (DDPM beta schedule)
Sampling: ODE (probability-flow) and SDE (reverse-time).

References:
    Ho et al., "Denoising Diffusion Probabilistic Models" (DDPM, 2020)
    Song et al., "Score-Based Generative Modeling through SDEs" (2021)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn

from .paths import BasePath, VPPath, expand_t


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class DiffusionConfig:
    """Configuration for diffusion transport.

    The model always predicts noise (epsilon) — standard DDPM objective.
    Supported paths: vp
    """

    transport_type: str = "diffusion"
    path_type:      str = "vp"       # vp only
    loss_weight:    str = "none"     # none | likelihood

    # Numerical stability boundaries
    train_eps:  float = 1e-5
    sample_eps: float = 1e-3

    # VP path hyperparameters
    vp_beta_min: float = 0.1
    vp_beta_max: float = 20.0


# ---------------------------------------------------------------------------
# DiffusionTransport
# ---------------------------------------------------------------------------

class DiffusionTransport:
    """SDE-capable diffusion transport with noise-prediction training.

    Training:  Denoising noise-prediction loss (MSE on epsilon = x0).
    Sampling:
        ODE — probability-flow via Euler / Heun / RK4.
        SDE — reverse-time SDE via Euler-Maruyama / stochastic Heun.
    """

    def __init__(self, config: DiffusionConfig):
        self.config = config
        if config.path_type != "vp":
            raise ValueError(
                f"DiffusionTransport only supports path_type='vp', "
                f"got {config.path_type!r}"
            )
        self.path: BasePath = VPPath(config.vp_beta_min, config.vp_beta_max)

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
        """Denoising diffusion loss (epsilon / noise prediction).

        The model predicts the injected noise epsilon = x0.
        """
        t, x0, xt = self._sample_batch(x1)
        pred     = model(xt, t, y) if y is not None else model(xt, t)
        raw_loss = (pred - x0).pow(2)

        weight_type = self.config.loss_weight
        if weight_type == "none":
            weight = 1.0
        elif weight_type == "likelihood":
            sigma_t      = self.path.compute_sigma_t_scalar(expand_t(t, xt))
            _, d_alpha_t = self.path.compute_alpha_t(expand_t(t, xt))
            weight = d_alpha_t / (sigma_t ** 2 + 1e-8)
        else:
            raise ValueError(f"Unknown loss_weight: {weight_type!r}")

        return {"loss": (weight * raw_loss).mean(), "pred": pred.detach()}

    # ------------------------------------------------------------------
    # Drift and score for ODE/SDE sampling
    # ------------------------------------------------------------------

    def get_drift(self) -> Callable:
        """Return drift_fn(x, t, model, y) for ODE probability-flow.

        Converts noise prediction to the ODE drift (noise→data):
            ODE drift = -f(x,t) + 0.5*g(t)^2 * score
        """
        path = self.path

        def drift_fn(x, t, model, y=None):
            eps_pred           = model(x, t, y) if y is not None else model(x, t)
            t_                 = expand_t(t, x)
            sigma_t, _         = path.compute_sigma_t(t_)
            score              = -eps_pred / (sigma_t + 1e-8)
            drift_f, half_g2   = path.compute_drift(x, t_)
            return -drift_f + half_g2 * score

        return drift_fn

    def get_score(self) -> Callable:
        """Return score_fn(x, t, model, y) -> nabla log p_t(x).

        Converts noise prediction epsilon_θ to the score: -epsilon / sigma_t.
        """
        path = self.path

        def score_fn(x, t, model, y=None):
            eps_pred = model(x, t, y) if y is not None else model(x, t)
            sigma_t  = path.compute_sigma_t_scalar(expand_t(t, x))
            return -eps_pred / (sigma_t + 1e-8)

        return score_fn

    def compute_diffusion(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        form: str = "SBDM",
        norm: float = 1.0,
    ) -> torch.Tensor:
        """Diffusion coefficient g(t) for the reverse-time SDE.

        SBDM  -- norm * 0.5*g^2 = norm * half_g2  (default)
        sigma -- norm * sigma_t
        """
        t_ = expand_t(t, x)
        if form == "SBDM":
            _, half_g2 = self.path.compute_drift(x, t_)
            return norm * half_g2
        if form == "sigma":
            sigma_t, _ = self.path.compute_sigma_t(t_)
            return norm * sigma_t
        raise NotImplementedError(f"Diffusion form {form!r} not supported. Use 'SBDM' or 'sigma'.")

    def check_interval(
        self,
        *,
        sde: bool = False,
        eval: bool = False,
        last_step_size: float = 0.0,
        **_,
    ) -> Tuple[float, float]:
        """Valid [t0, t1] integration interval for the VP path."""
        eps = self.config.sample_eps if eval else self.config.train_eps
        t1  = 1 - eps if (not sde or last_step_size == 0) else 1 - last_step_size
        return 0.0, t1
