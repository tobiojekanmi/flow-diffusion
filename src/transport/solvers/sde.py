"""
SDE solvers for stochastic sampling in diffusion / score matching models.

The reverse-time SDE for generation (running from t=t_end to t=t_start):

    dx = [f_ode(x,t) + 0.5*G_ito(t)^2 * score(x,t)] dt + G_ito(t) dW

where:
    f_ode  = ODE probability-flow drift (from transport.get_drift())
    score  = nabla log p_t(x)            (from transport.get_score())
    G_ito  = Itô diffusion coefficient

Because diffusion_fn(x,t) returns g such that the noise term is
    noise ~ N(0, 2*g*|dt| * I)   =>   G_ito^2 = 2*g

the SDE drift decomposes as:
    sde_drift = f_ode + 0.5 * G_ito^2 * score = f_ode + g * score

Callable conventions:
    drift_fn    : (x, t, y) → ODE velocity
    score_fn    : (x, t, y) → nabla log p_t(x)
    diffusion_fn: (x, t)    → g(t)  (scalar coefficient for noise variance)

Methods:
    euler_maruyama  -- first-order stochastic Euler step
    heun            -- second-order predictor-corrector (stochastic Heun)

Last-step strategies (to avoid numerical issues near t=0):
    None     -- identity (no correction)
    Mean     -- deterministic SDE drift step
    Tweedie  -- Tweedie's denoising formula
    Euler    -- deterministic ODE drift step
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Union

import torch


@dataclass
class SDESolverConfig:
    method:          str            = "euler_maruyama"  # euler_maruyama | heun
    num_steps:       int            = 250
    t_start:         float          = 1e-3
    t_end:           float          = 1.0
    diffusion_form:  str            = "SBDM"
    diffusion_norm:  float          = 1.0
    last_step:       Optional[str]  = "Mean"            # None | Mean | Tweedie | Euler
    last_step_size:  float          = 0.04


class SDESolver:
    """Reverse-time SDE sampler.

    Args:
        config:        Solver configuration.
        drift_fn:      ODE probability-flow drift: (x, t, y) -> velocity.
        diffusion_fn:  Diffusion coefficient: (x, t) -> g(t) tensor.
        score_fn:      Score function: (x, t, y) -> nabla log p_t(x).
    """

    def __init__(
        self,
        config: SDESolverConfig,
        drift_fn: Callable,
        diffusion_fn: Callable,
        score_fn: Callable,
    ):
        self.cfg          = config
        self.drift_fn     = drift_fn
        self.diffusion_fn = diffusion_fn
        self.score_fn     = score_fn

    # ------------------------------------------------------------------
    # SDE drift = ODE drift + g * score
    # (Anderson reverse-time formula with G_ito^2 = 2*g, so 0.5*G_ito^2 = g)
    # ------------------------------------------------------------------

    def _sde_drift(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        y: Optional[torch.Tensor],
    ) -> torch.Tensor:
        g   = self.diffusion_fn(x, t)
        ode = self.drift_fn(x, t, y)
        s   = self.score_fn(x, t, y)
        return ode + g * s

    # ------------------------------------------------------------------
    # Step methods
    # ------------------------------------------------------------------

    def _euler_maruyama_step(
        self,
        x: torch.Tensor,
        t_val: float,
        dt: float,           # negative for reverse-time integration
        y: Optional[torch.Tensor],
    ):
        t_b   = torch.full((x.shape[0],), t_val, device=x.device, dtype=x.dtype)
        g     = self.diffusion_fn(x, t_b)
        drift = self._sde_drift(x, t_b, y)
        noise = torch.randn_like(x) * (2.0 * g.abs() * abs(dt)) ** 0.5
        x_next = x + drift * dt + noise
        return x_next, x + drift * dt   # (stochastic, deterministic mean)

    def _heun_step(
        self,
        x: torch.Tensor,
        t_val: float,
        dt: float,
        y: Optional[torch.Tensor],
    ):
        t_b   = torch.full((x.shape[0],), t_val, device=x.device, dtype=x.dtype)
        g     = self.diffusion_fn(x, t_b)
        # Inject noise first (Stratonovich convention)
        noise  = torch.randn_like(x) * (2.0 * g.abs() * abs(dt)) ** 0.5
        x_hat  = x + noise
        # Predictor
        k1    = self._sde_drift(x_hat, t_b, y)
        x_p   = x_hat + k1 * dt
        # Corrector
        t_nxt = torch.full((x.shape[0],), t_val + dt, device=x.device, dtype=x.dtype)
        k2    = self._sde_drift(x_p, t_nxt, y)
        x_next = x_hat + 0.5 * (k1 + k2) * dt
        return x_next, x_hat   # (stochastic, intermediate)

    # ------------------------------------------------------------------
    # Last-step strategies
    # ------------------------------------------------------------------

    def _last_step_mean(
        self,
        x: torch.Tensor,
        t_val: float,
        last_step_size: float,
        y: Optional[torch.Tensor],
    ) -> torch.Tensor:
        t_b = torch.full((x.shape[0],), t_val, device=x.device, dtype=x.dtype)
        return x + self._sde_drift(x, t_b, y) * last_step_size

    def _last_step_tweedie(
        self,
        x: torch.Tensor,
        t_val: float,
        path,
        y: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Denoising via Tweedie: E[x0|xt] = xt/alpha_t + sigma_t^2/alpha_t * score."""
        from ..paths.base import expand_t
        t_b = torch.full((x.shape[0],), t_val, device=x.device, dtype=x.dtype)
        t_  = expand_t(t_b, x)
        alpha_t, _ = path.compute_alpha_t(t_)
        sigma_t, _ = path.compute_sigma_t(t_)
        s = self.score_fn(x, t_b, y)
        return x / (alpha_t + 1e-8) + (sigma_t ** 2) / (alpha_t + 1e-8) * s

    def _last_step_euler(
        self,
        x: torch.Tensor,
        t_val: float,
        last_step_size: float,
        y: Optional[torch.Tensor],
    ) -> torch.Tensor:
        t_b = torch.full((x.shape[0],), t_val, device=x.device, dtype=x.dtype)
        return x + self.drift_fn(x, t_b, y) * last_step_size

    # ------------------------------------------------------------------
    # Main solve
    # ------------------------------------------------------------------

    @torch.no_grad()
    def solve(
        self,
        x_init: torch.Tensor,
        y: Optional[torch.Tensor] = None,
        return_trajectory: bool = False,
        path=None,   # required only for Tweedie last-step
    ) -> Union[torch.Tensor, List[torch.Tensor]]:
        """Generate samples by integrating the reverse SDE from x_init.

        Args:
            x_init:            Initial noise (B, C, H, W) ~ N(0, I).
            y:                 Optional class labels (B,).
            return_trajectory: If True, return all intermediate states.
            path:              Path instance, needed for Tweedie last-step.

        Returns:
            Final denoised sample, or list of all states when return_trajectory=True.
        """
        cfg    = self.cfg
        device = x_init.device

        # Reverse time schedule: t_end -> t_start
        ts = torch.linspace(cfg.t_end, cfg.t_start, cfg.num_steps + 1, device=device)

        x    = x_init.clone()
        traj = [x.cpu().clone()] if return_trajectory else []

        step_fn = (
            self._euler_maruyama_step
            if cfg.method == "euler_maruyama"
            else self._heun_step
        )

        for i in range(len(ts) - 2):
            t_cur = ts[i].item()
            t_nxt = ts[i + 1].item()
            dt    = t_nxt - t_cur   # negative (reverse time)
            x, _  = step_fn(x, t_cur, dt, y)
            if return_trajectory:
                traj.append(x.cpu().clone())

        # Last step (special handling near t=0)
        t_last = ts[-2].item()
        lss    = cfg.last_step
        lsz    = cfg.last_step_size

        if lss is None:
            pass
        elif lss == "Mean":
            x = self._last_step_mean(x, t_last, lsz, y)
        elif lss == "Tweedie":
            x = (
                self._last_step_tweedie(x, t_last, path, y)
                if path is not None
                else self._last_step_mean(x, t_last, lsz, y)
            )
        elif lss == "Euler":
            x = self._last_step_euler(x, t_last, lsz, y)
        else:
            raise NotImplementedError(f"last_step={lss!r} not implemented")

        if return_trajectory:
            traj.append(x.cpu().clone())

        return traj if return_trajectory else x
