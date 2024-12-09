"""
Flow Matching Transport
=======================
Conditional Flow Matching (CFM): an ODE-based generative framework where the
model learns a velocity field  v_θ(x_t, t)  that maps noise → data.

    x_t  = α_t·x₁ + σ_t·x₀          (noisy interpolant)
    u_t  = α̇_t·x₁ + σ̇_t·x₀          (conditional velocity target)
    Loss = E[‖v_θ(x_t,t) − u_t‖²]   (CFM objective)

Supported paths: linear (Rectified Flow) | vp (DDPM-style VP schedule)

References:
    Lipman et al., "Flow Matching for Generative Modeling" (2022)
    Liu et al., "Rectified Flow" (2022)
    Tong et al., "Improving and Generalizing Flow-Matching" (OT-CFM, 2023)
    Esser et al., "Scaling Rectified Flow Transformers" (SD3, 2024)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn

from .paths import BasePath, LinearPath, VPPath, expand_t


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class FlowConfig:
    """Configuration for flow matching transport.

    The model always predicts velocity — this is the standard CFM objective.
    Supported paths: linear | vp
    """

    transport_type: str = "flow"
    path_type:      str = "linear"   # linear | vp
    loss_weight:    str = "none"     # none | velocity | likelihood

    # Numerical stability boundaries
    train_eps:  float = 1e-5
    sample_eps: float = 1e-3

    # VP path hyperparameters (only used when path_type="vp")
    vp_beta_min: float = 0.1
    vp_beta_max: float = 20.0

    # Time sampling — logit-normal (SD3-style) is the recommended default
    time_sampling:      str   = "logit_normal"  # uniform | logit_normal | cosine
    logit_normal_mean:  float = 0.0
    logit_normal_std:   float = 1.0

    # Mini-batch OT coupling (reduces CFM variance; requires scipy)
    ot_coupling: bool = True


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_PATH_REGISTRY = {
    "linear": lambda cfg: LinearPath(),
    "vp":     lambda cfg: VPPath(cfg.vp_beta_min, cfg.vp_beta_max),
}


def _sample_t(
    n: int,
    device: torch.device,
    eps: float,
    method: str,
    mean: float = 0.0,
    std: float = 1.0,
) -> torch.Tensor:
    """Sample training timesteps t in [eps, 1-eps].

    uniform       -- U[eps, 1-eps].
    logit_normal  -- Sigmoid-normal (SD3): concentrates mass in the mid-range.
    cosine        -- Anti-U-shaped density via 1-cos(pi*u)/2 mapping.
    """
    if method == "uniform":
        return torch.rand(n, device=device) * (1 - 2 * eps) + eps
    if method == "logit_normal":
        u = torch.randn(n, device=device) * std + mean
        return torch.sigmoid(u).clamp(eps, 1 - eps)
    if method == "cosine":
        u = torch.rand(n, device=device)
        return ((1 - torch.cos(u * math.pi)) / 2).clamp(eps, 1 - eps)
    raise ValueError(
        f"Unknown time_sampling: {method!r}. Choose: uniform | logit_normal | cosine"
    )


def _ot_coupling(x0: torch.Tensor, x1: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Mini-batch OT coupling via Hungarian algorithm.

    Permutes noise x0 to minimise total squared L2 distance to data x1.
    Falls back to identity pairing if scipy is unavailable.
    """
    try:
        from scipy.optimize import linear_sum_assignment
        with torch.no_grad():
            M = torch.cdist(
                x0.flatten(1).float(),
                x1.flatten(1).float(),
                p=2,
            ).cpu().numpy()
            _, col = linear_sum_assignment(M)
            perm = torch.from_numpy(col).to(x0.device)
        return x0[perm], x1
    except ImportError:
        return x0, x1


# ---------------------------------------------------------------------------
# FlowTransport
# ---------------------------------------------------------------------------

class FlowTransport:
    """ODE-based flow matching transport.

    Training:  CFM velocity-regression loss.
    Sampling:  Drift function for Euler / Heun / RK4 ODE solvers.
    """

    def __init__(self, config: FlowConfig):
        self.config = config
        path_fn = _PATH_REGISTRY.get(config.path_type)
        if path_fn is None:
            raise ValueError(
                f"Unknown path_type {config.path_type!r} for flow. "
                f"Supported: {list(_PATH_REGISTRY)}"
            )
        self.path: BasePath = path_fn(config)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def _sample_batch(
        self, x1: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Draw (t, x0, x_t, u_t) for one training step."""
        cfg = self.config
        t   = _sample_t(
            x1.shape[0], x1.device, cfg.train_eps,
            method=cfg.time_sampling,
            mean=cfg.logit_normal_mean,
            std=cfg.logit_normal_std,
        )
        x0 = torch.randn_like(x1)
        if cfg.ot_coupling:
            x0, _ = _ot_coupling(x0, x1)
        _, xt, ut = self.path.plan(t, x0, x1)
        return t, x0, xt, ut

    def loss(
        self,
        model: nn.Module,
        x1: torch.Tensor,
        y: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """CFM velocity-regression loss.

        The model always predicts the conditional velocity field u_t.
        """
        t, _x0, xt, ut = self._sample_batch(x1)
        pred = model(xt, t, y) if y is not None else model(xt, t)

        raw_loss    = (pred - ut).pow(2)
        weight_type = self.config.loss_weight

        if weight_type == "none":
            weight = 1.0
        elif weight_type == "velocity":
            sigma_t      = self.path.compute_sigma_t_scalar(expand_t(t, xt))
            _, d_alpha_t = self.path.compute_alpha_t(expand_t(t, xt))
            weight = (d_alpha_t / (sigma_t + 1e-8)) ** 2
        elif weight_type == "likelihood":
            sigma_t      = self.path.compute_sigma_t_scalar(expand_t(t, xt))
            _, d_alpha_t = self.path.compute_alpha_t(expand_t(t, xt))
            weight = d_alpha_t / (sigma_t ** 2 + 1e-8)
        else:
            raise ValueError(f"Unknown loss_weight: {weight_type!r}")

        return {"loss": (weight * raw_loss).mean(), "pred": pred.detach()}

    # ------------------------------------------------------------------
    # Drift for ODE sampling
    # ------------------------------------------------------------------

    def get_drift(self) -> Callable:
        """Return drift_fn(x, t, model, y=None) for ODE integration.

        Flow matching uses velocity prediction directly as the drift.
        """
        def drift_fn(x, t, model, y=None):
            return model(x, t, y) if y is not None else model(x, t)
        return drift_fn

    def check_interval(self, *, eval: bool = False, **_) -> Tuple[float, float]:
        """Valid [t0, t1] ODE integration interval."""
        eps = self.config.sample_eps if eval else self.config.train_eps
        if isinstance(self.path, VPPath):
            return 0.0, 1 - eps
        # LinearPath
        return eps, 1 - eps
