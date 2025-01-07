"""
Generator: wraps a trained model with ODE/SDE solvers to produce samples.

Handles:
  - ODE sampling (Euler / Heun / RK4)
  - SDE sampling (Euler-Maruyama / Stochastic Heun)
  - Classifier-Free Guidance (CFG)
  - SD-VAE decoding for latent-space models
  - Individual image saving and grid overview
  - GIF animation of the generation trajectory
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import List, Optional, Union

import torch
import torch.nn as nn

from ..transport.solvers.ode import ODESolver, ODESolverConfig
from ..transport.solvers.sde import SDESolver, SDESolverConfig


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class GenerationConfig:
    """Configuration for sample generation."""

    # ODE settings
    solver_type: str = "euler"    # euler | heun | rk4
    num_steps:   int = 100

    # SDE settings
    use_sde:          bool  = False
    sde_method:       str   = "euler_maruyama"  # euler_maruyama | heun
    diffusion_form:   str   = "SBDM"
    diffusion_norm:   float = 1.0
    last_step:        Optional[str] = "Mean"    # None | Mean | Tweedie | Euler
    last_step_size:   float = 0.04

    # Classifier-free guidance
    guidance_scale: float = 1.0

    # Output
    denormalize: bool = True   # [-1, 1] → [0, 1]
    fps:         int  = 10     # for GIF animation
    dpi:         int  = 150    # fallback matplotlib DPI


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

class Generator:
    """High-level sampling interface for any transport type."""

    def __init__(self, model: nn.Module, config: GenerationConfig, transport):
        self.model     = model
        self.config    = config
        self.transport = transport
        self.device    = self._resolve_device()
        # Spatial dims filled in from model config at runtime

    @staticmethod
    def _resolve_device() -> torch.device:
        return torch.device(
            "cuda" if torch.cuda.is_available() else
            "mps"  if torch.backends.mps.is_available() else "cpu"
        )

    def _get_spatial_dims(self) -> tuple[int, int]:
        """Return (channels, spatial_size) accounting for latent-space models."""
        mc = getattr(self.model, "config", None)
        C  = getattr(mc, "in_channels", 3)
        H  = getattr(mc, "image_size",  32)
        if getattr(mc, "encode_data", False):
            C, H = 4, H // 8
        return C, H

    # ------------------------------------------------------------------
    # Core sampling
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate_samples(
        self,
        num_samples: int,
        class_labels: Optional[torch.Tensor] = None,
        num_steps: Optional[int] = None,
        return_trajectory: bool = False,
        seed: Optional[int] = None,
    ) -> Union[torch.Tensor, List[torch.Tensor]]:
        """Generate samples and return them in [0, 1] (float tensor).

        Returns (B, C, H, W) or a list thereof when return_trajectory=True.
        """
        cfg = self.config
        if seed is not None:
            torch.manual_seed(seed)

        C, H = self._get_spatial_dims()
        x0   = torch.randn(num_samples, C, H, H, device=self.device)
        y    = class_labels.to(self.device) if class_labels is not None else None
        steps = num_steps or cfg.num_steps

        mc      = getattr(self.model, "config", None)
        use_cfg = (
            cfg.guidance_scale > 1.0
            and y is not None
            and getattr(mc, "use_cfg", False)
        )

        self.model.eval()
        samples = (
            self._sample_sde(x0, y, steps, return_trajectory)
            if cfg.use_sde
            else self._sample_ode(x0, y, steps, return_trajectory, use_cfg)
        )

        # Decode latents → pixels
        if getattr(mc, "encode_data", False):
            if isinstance(samples, list):
                samples = [self.model.decode_batch(s.to(self.device)).cpu() for s in samples]
            else:
                samples = self.model.decode_batch(samples)

        # Denormalize [-1, 1] → [0, 1]
        if cfg.denormalize:
            if isinstance(samples, list):
                samples = [(s * 0.5 + 0.5).clamp(0, 1) for s in samples]
            else:
                samples = (samples * 0.5 + 0.5).clamp(0, 1)

        return samples

    def _sample_ode(
        self,
        x0: torch.Tensor,
        y: Optional[torch.Tensor],
        steps: int,
        return_trajectory: bool,
        use_cfg: bool,
    ) -> Union[torch.Tensor, List[torch.Tensor]]:
        cfg   = self.config
        model = self.model

        if use_cfg:
            def drift_fn(x, t, y_):
                return model.forward_with_cfg(x, t, y_, cfg.guidance_scale)
        else:
            transport_drift = self.transport.get_drift()
            def drift_fn(x, t, y_):
                return transport_drift(x, t, model, y_)

        t0, t1 = self.transport.check_interval(sde=False, eval=True)
        solver  = ODESolver(ODESolverConfig(
            solver_type=cfg.solver_type,
            num_steps=steps,
            t_start=t0,
            t_end=t1,
        ))
        return solver.solve(x0, drift_fn, y=y, return_trajectory=return_trajectory)

    def _sample_sde(
        self,
        x0: torch.Tensor,
        y: Optional[torch.Tensor],
        steps: int,
        return_trajectory: bool,
    ) -> Union[torch.Tensor, List[torch.Tensor]]:
        cfg       = self.config
        transport = self.transport
        model     = self.model

        sde_cfg = SDESolverConfig(
            method=cfg.sde_method,
            num_steps=steps,
            diffusion_form=cfg.diffusion_form,
            diffusion_norm=cfg.diffusion_norm,
            last_step=cfg.last_step,
            last_step_size=cfg.last_step_size,
        )
        t0, t1 = transport.check_interval(
            sde=True, eval=True,
            diffusion_form=cfg.diffusion_form,
            last_step_size=cfg.last_step_size,
        )
        sde_cfg.t_start, sde_cfg.t_end = t0, t1

        raw_drift = transport.get_drift()
        raw_score = transport.get_score()

        def drift_fn(x, t, y_):
            return raw_drift(x, t, model, y_)

        def score_fn(x, t, y_):
            return raw_score(x, t, model, y_)

        def diff_fn(x, t):
            return transport.compute_diffusion(
                x, t, form=cfg.diffusion_form, norm=cfg.diffusion_norm
            )

        sde = SDESolver(sde_cfg, drift_fn=drift_fn, diffusion_fn=diff_fn, score_fn=score_fn)
        return sde.solve(x0, y=y, return_trajectory=return_trajectory, path=transport.path)

    # ------------------------------------------------------------------
    # Save utilities
    # ------------------------------------------------------------------

    def generate_and_save(
        self,
        num_samples: int = 64,
        save_dir: str = "generated",
        save_grid: bool = True,
        class_labels: Optional[torch.Tensor] = None,
        animate: bool = False,
        num_steps: Optional[int] = None,
        seed: Optional[int] = None,
        nrow: Optional[int] = None,
    ) -> torch.Tensor:
        """Generate samples and save as individual images + optional grid.

        Args:
            num_samples:   Number of images to generate.
            save_dir:      Directory to save individual images (and grid/gif).
            save_grid:     If True, also save a grid overview as grid.png.
            class_labels:  Optional class conditioning labels.
            animate:       If True, also save a generation trajectory GIF.
            num_steps:     Override number of solver steps.
            seed:          Optional random seed.

        Returns:
            Generated images tensor (B, C, H, W) in [0, 1].
        """
        os.makedirs(save_dir, exist_ok=True)

        with torch.no_grad():
            samples = self.generate_samples(
                num_samples=num_samples,
                class_labels=class_labels,
                num_steps=num_steps,
                return_trajectory=animate,
                seed=seed,
            )

        if animate and isinstance(samples, list):
            final = samples[-1]
            self._save_gif(samples, os.path.join(save_dir, "trajectory.gif"))
        else:
            final = samples

        # Save individual images
        self._save_individual(final, save_dir)

        # Save grid overview
        if save_grid:
            self._save_grid(final, os.path.join(save_dir, "grid.png"), nrow=nrow)

        return final

    # Backward-compatible alias used by Trainer during training
    def generate_and_save_grid(
        self,
        num_samples: int = 64,
        save_path: str = "samples.png",
        class_labels: Optional[torch.Tensor] = None,
        animate: bool = False,
        num_steps: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        """Generate samples and save as a grid PNG (used by Trainer)."""
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)

        with torch.no_grad():
            samples = self.generate_samples(
                num_samples=num_samples,
                class_labels=class_labels,
                num_steps=num_steps,
                return_trajectory=animate,
                seed=seed,
            )

        if animate and isinstance(samples, list):
            self._save_grid(samples[-1], save_path)
            self._save_gif(samples, save_path.replace(".png", ".gif"))
            return samples[-1]

        self._save_grid(samples, save_path)
        return samples

    # ------------------------------------------------------------------
    # Image persistence helpers
    # ------------------------------------------------------------------

    def _save_individual(self, images: torch.Tensor, save_dir: str):
        """Save each image as an individual PNG file."""
        try:
            from torchvision.utils import save_image
            for i, img in enumerate(images):
                save_image(img, os.path.join(save_dir, f"{i:05d}.png"), normalize=False)
        except ImportError:
            from PIL import Image as PILImage
            import numpy as np
            for i, img in enumerate(images):
                arr = (img.permute(1, 2, 0).cpu().numpy().clip(0, 1) * 255).astype("uint8")
                if arr.shape[2] == 1:
                    arr = arr[:, :, 0]
                PILImage.fromarray(arr).save(os.path.join(save_dir, f"{i:05d}.png"))

    def _save_grid(self, images: torch.Tensor, path: str, nrow: Optional[int] = None):
        """Save a grid overview PNG."""
        n    = images.shape[0]
        nrow = nrow or math.isqrt(n)
        try:
            import torchvision.utils as vutils
            vutils.save_image(images, path, nrow=nrow, normalize=False, padding=2)
        except ImportError:
            import matplotlib.pyplot as plt
            ncol = math.ceil(n / nrow)
            fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 2, nrow * 2))
            axes = axes.flatten() if n > 1 else [axes]
            for ax, img in zip(axes, images):
                ax.imshow(img.permute(1, 2, 0).cpu().numpy().clip(0, 1))
                ax.axis("off")
            plt.tight_layout()
            plt.savefig(path, dpi=self.config.dpi, bbox_inches="tight")
            plt.close(fig)

    def _save_gif(self, trajectory: List[torch.Tensor], path: str):
        """Save a GIF of the generation trajectory (first image only)."""
        try:
            import imageio
            frames = []
            for t_img in trajectory[::max(1, len(trajectory) // 30)]:
                img = t_img[0].permute(1, 2, 0).cpu().numpy().clip(0, 1)
                frames.append((img * 255).astype("uint8"))
            imageio.mimsave(path, frames, fps=self.config.fps)
        except ImportError:
            pass
