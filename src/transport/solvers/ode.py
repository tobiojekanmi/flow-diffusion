"""
ODE solvers for flow matching / diffusion generation.

Implements dx/dt = v(x, t) from t_start to t_end.

Solvers:
  - Euler        (1st-order)
  - Heun         (2nd-order, predictor-corrector)
  - RK4          (4th-order)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Union

import torch
import torch.nn as nn


@dataclass
class ODESolverConfig:
    solver_type: str = "euler"   # euler | heun | rk4
    num_steps: int = 100
    t_start: float = 0.0
    t_end: float = 1.0


class ODESolver:
    """Deterministic ODE integrator for flow matching / diffusion."""

    def __init__(self, config: ODESolverConfig):
        self.cfg = config

    # ------------------------------------------------------------------
    # Velocity evaluation
    # ------------------------------------------------------------------

    @staticmethod
    def _vel(
        drift_fn: Callable,
        x: torch.Tensor,
        t_val: float,
        y: Optional[torch.Tensor],
    ) -> torch.Tensor:
        t = torch.full((x.shape[0],), t_val, device=x.device, dtype=x.dtype)
        return drift_fn(x, t, y)

    # ------------------------------------------------------------------
    # Step methods
    # ------------------------------------------------------------------

    def _euler(self, drift_fn, x, t, dt, y):
        return x + self._vel(drift_fn, x, t, y) * dt

    def _heun(self, drift_fn, x, t, dt, y):
        v1 = self._vel(drift_fn, x, t, y)
        x2 = x + v1 * dt
        v2 = self._vel(drift_fn, x2, t + dt, y)
        return x + 0.5 * (v1 + v2) * dt

    def _rk4(self, drift_fn, x, t, dt, y):
        k1 = self._vel(drift_fn, x,               t,        y)
        k2 = self._vel(drift_fn, x + k1 * dt / 2, t + dt/2, y)
        k3 = self._vel(drift_fn, x + k2 * dt / 2, t + dt/2, y)
        k4 = self._vel(drift_fn, x + k3 * dt,     t + dt,   y)
        return x + (k1 + 2*k2 + 2*k3 + k4) * dt / 6

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    @torch.no_grad()
    def solve(
        self,
        x0: torch.Tensor,
        drift_fn: Callable,
        y: Optional[torch.Tensor] = None,
        num_steps: Optional[int] = None,
        t_start: Optional[float] = None,
        t_end: Optional[float] = None,
        return_trajectory: bool = False,
    ) -> Union[torch.Tensor, List[torch.Tensor]]:
        """
        Integrate the ODE from x0.

        Args:
            x0:               Initial state  (B, C, H, W)
            drift_fn:         Callable(x, t, y) → velocity
            y:                Optional class labels (B,)
            return_trajectory: If True, return all intermediate states.
        """
        num_steps = num_steps or self.cfg.num_steps
        t_s = t_start if t_start is not None else self.cfg.t_start
        t_e = t_end   if t_end   is not None else self.cfg.t_end
        dt  = (t_e - t_s) / num_steps

        step_fn = {"euler": self._euler, "heun": self._heun, "rk4": self._rk4}[self.cfg.solver_type]

        x    = x0.clone()
        traj = [x.cpu().clone()] if return_trajectory else []

        for i in range(num_steps):
            t_val = t_s + i * dt
            x = step_fn(drift_fn, x, t_val, dt, y)
            if return_trajectory:
                traj.append(x.cpu().clone())

        return traj if return_trajectory else x
