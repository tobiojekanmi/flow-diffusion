"""
Evaluator: computes FID and Inception Score for generated images.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class EvalConfig:
    """Configuration for quantitative model evaluation.

    Runtime choices (solver type, device) are handled by the caller.
    """

    batch_size:       int  = 50
    num_samples:      int  = 10_000
    num_steps:        int  = 100      # ODE solver steps used during eval
    compute_fid:      bool = True
    compute_is:       bool = True
    fid_feature_dim:  int  = 2048


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

class Evaluator:
    """Compute FID and Inception Score against a real dataset."""

    def __init__(self, generator, config: EvalConfig):
        self.generator = generator
        self.config    = config
        self.device    = self._resolve_device()

        try:
            from torchmetrics.image.fid import FrechetInceptionDistance  # noqa: F401
            from torchmetrics.image.inception import InceptionScore       # noqa: F401
            self._has_tm = True
        except ImportError:
            print("[Evaluator] torchmetrics not installed — metrics unavailable.")
            self._has_tm = False
            return

        self.fid = None
        self.isc = None

        if config.compute_fid:
            from torchmetrics.image.fid import FrechetInceptionDistance
            self.fid = FrechetInceptionDistance(
                feature=config.fid_feature_dim, normalize=True
            ).to(self.device)

        if config.compute_is:
            from torchmetrics.image.inception import InceptionScore
            self.isc = InceptionScore(normalize=True).to(self.device)

    @staticmethod
    def _resolve_device() -> torch.device:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _to_uint8(self, imgs: torch.Tensor) -> torch.Tensor:
        imgs = imgs.clamp(0, 1)
        if imgs.shape[1] == 1:
            imgs = imgs.expand(-1, 3, -1, -1)
        return (imgs * 255).to(torch.uint8)

    def update_real(self, dataloader: DataLoader):
        if not self._has_tm or self.fid is None:
            return
        self.fid.reset()
        for batch in tqdm(dataloader, desc="FID: real images", leave=False):
            imgs = batch[0] if isinstance(batch, (list, tuple)) else batch
            self.fid.update(self._to_uint8(imgs.to(self.device)), real=True)

    def compute_metrics(
        self,
        num_samples: Optional[int] = None,
        real_dataloader: Optional[DataLoader] = None,
    ) -> Dict[str, float]:
        if not self._has_tm:
            return {}

        num_samples = num_samples or self.config.num_samples
        if real_dataloader and self.fid:
            self.update_real(real_dataloader)
        if self.isc:
            self.isc.reset()

        generated = 0
        model     = self.generator.model
        is_cond   = getattr(getattr(model, "config", None), "use_conditioning", False)

        while generated < num_samples:
            bs = min(self.config.batch_size, num_samples - generated)
            y  = None
            if is_cond:
                nc = model.config.num_classes
                y  = torch.randint(0, nc, (bs,), dtype=torch.long)

            samples = self.generator.generate_samples(
                num_samples=bs,
                class_labels=y,
                num_steps=self.config.num_steps,
            )
            samples = self._to_uint8(samples.to(self.device))

            if self.fid:
                self.fid.update(samples, real=False)
            if self.isc:
                self.isc.update(samples)
            generated += bs

        metrics: Dict[str, float] = {}
        if self.fid:
            try:
                metrics["fid"] = self.fid.compute().item()
            except Exception as e:
                print(f"  [FID] failed: {e}")
        if self.isc:
            try:
                m, s = self.isc.compute()
                metrics["is_mean"] = m.item()
                metrics["is_std"]  = s.item()
            except Exception as e:
                print(f"  [IS] failed: {e}")
        return metrics
