"""
Trainer for flow matching / diffusion / score matching models.

Features:
  - Mixed precision (AMP) with bfloat16 / float16
  - torch.compile support
  - Distributed Data Parallel (DDP) — enabled automatically when
    LOCAL_RANK env-var is set by torchrun; not a config option
  - Cosine / step / plateau LR schedulers with linear warmup
  - Gradient clipping
  - Exponential Moving Average (EMA) of model weights
  - Periodic checkpointing with keep-last-N
  - Periodic sample generation during training
  - TensorBoard logging
"""

from __future__ import annotations

import copy
import glob
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class TrainerConfig:
    """Configuration for the training loop."""

    device: str = "auto"

    # Mixed precision
    use_amp:       bool = True
    amp_dtype:     str  = "bfloat16"  # bfloat16 | float16
    compile_model: bool = False

    # Optimisation
    num_epochs:    int   = 100
    learning_rate: float = 1e-4
    weight_decay:  float = 1e-4
    grad_clip:     float = 1.0

    # LR scheduler
    use_scheduler:       bool  = True
    scheduler_type:      str   = "cosine"  # cosine | step | plateau
    warmup_epochs:       int   = 5
    lr_min:              float = 1e-6
    scheduler_step_size: int   = 20        # only for scheduler_type="step"
    scheduler_gamma:     float = 0.5       # only for scheduler_type="step"

    # Exponential Moving Average
    # decay=0.999 suits short runs (50–200 epochs); use 0.9999 for 500+ epochs.
    use_ema:          bool  = True
    ema_decay:        float = 0.999
    ema_update_every: int   = 1            # update EMA every N gradient steps

    # Logging
    log_every_n_steps: int = 50

    # Checkpointing
    checkpoint_every: int = 10
    keep_last_n:      int = 3

    # In-training sample visualisation (set sample_every=0 to disable)
    sample_every:  int = 10   # generate samples every N epochs (0 = off)
    sample_count:  int = 16   # number of images to generate
    sample_steps:  int = 50   # ODE solver steps for in-training samples

    # In-training FID/IS evaluation (set evaluate_every=0 to disable)
    evaluate_every: int = 0


# ---------------------------------------------------------------------------
# EMA helper
# ---------------------------------------------------------------------------

class EMA:
    """Exponential Moving Average of model parameters.

    The shadow model is kept on the same device as the source model.
    It is always in eval() mode and has requires_grad=False.

    Note: EMA should be instantiated AFTER the model has been moved to its
    target device so the shadow starts on the correct device.
    """

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay  = decay
        self.shadow = copy.deepcopy(model)
        self.shadow.eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        """Update shadow: shadow = decay * shadow + (1 - decay) * model."""
        sd_src = model.state_dict()
        sd_ema = self.shadow.state_dict()
        for key in sd_ema:
            src = sd_src[key].to(sd_ema[key].device)
            if sd_ema[key].dtype.is_floating_point:
                sd_ema[key].mul_(self.decay).add_(src, alpha=1.0 - self.decay)
            else:
                # Integer / bool buffers (e.g. num_batches_tracked) — copy directly
                sd_ema[key].copy_(src)
        self.shadow.load_state_dict(sd_ema)

    def to(self, device):
        self.shadow.to(device)
        return self

    def state_dict(self) -> dict:
        return self.shadow.state_dict()

    def load_state_dict(self, state_dict: dict):
        self.shadow.load_state_dict(state_dict)


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class Trainer:
    """Manages the full training loop."""

    def __init__(
        self,
        exp_dir: str,
        config: TrainerConfig,
        model: nn.Module,
        transport,
        dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        generator=None,
        evaluator=None,
        writer=None,
    ):
        self.config         = config
        self.transport      = transport
        self.dataloader     = dataloader
        self.val_dataloader = val_dataloader
        self.generator      = generator
        self.evaluator      = evaluator
        self.writer         = writer

        # Output directories — derived from exp_dir, not stored in config
        self.checkpoints_dir = str(Path(exp_dir) / "checkpoints")
        self.samples_dir     = str(Path(exp_dir) / "samples")

        # DDP — activated by torchrun via LOCAL_RANK env-var
        local_rank   = int(os.environ.get("LOCAL_RANK", -1))
        self.use_ddp = local_rank >= 0
        self.rank    = local_rank if self.use_ddp else 0
        world_env    = os.environ.get("WORLD_SIZE", "1")
        self.world_size = int(world_env) if self.use_ddp else 1
        self.is_primary = (self.rank == 0)

        self.device = self._resolve_device(config.device)

        # Move model to device BEFORE creating EMA so the shadow starts on
        # the correct device — this fixes the device-mismatch generation bug.
        self.raw_model = model.to(self.device)
        if self.use_ddp and self.world_size > 1:
            self.model = self._wrap_ddp(self.raw_model)
        else:
            self.model = self.raw_model

        if config.compile_model:
            self.model = torch.compile(self.model)

        self._setup_amp()
        self._setup_optimizer()
        self._setup_scheduler()

        # EMA initialised AFTER model.to(device)
        self.ema = EMA(self.raw_model, config.ema_decay) if config.use_ema else None

        if self.is_primary:
            os.makedirs(self.checkpoints_dir, exist_ok=True)
            if config.sample_every > 0:
                os.makedirs(self.samples_dir, exist_ok=True)

        self.global_step   = 0
        self.current_epoch = 0

        mc = getattr(self.raw_model, "config", None)
        self._has_cond    = bool(mc and getattr(mc, "use_conditioning", False))
        self._encode_data = bool(mc and getattr(mc, "encode_data", False))

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_device(s: str) -> torch.device:
        if s == "auto":
            return torch.device(
                "cuda" if torch.cuda.is_available() else
                "mps"  if torch.backends.mps.is_available() else "cpu"
            )
        return torch.device(s)

    def _wrap_ddp(self, m: nn.Module) -> nn.Module:
        from torch.nn.parallel import DistributedDataParallel as DDP
        return DDP(
            m,
            device_ids=[self.rank] if self.device.type == "cuda" else None,
            find_unused_parameters=False,
        )

    def _setup_amp(self):
        cfg = self.config
        if cfg.use_amp and self.device.type == "cuda":
            self.amp_dtype = torch.bfloat16 if cfg.amp_dtype == "bfloat16" else torch.float16
            self.scaler    = GradScaler(device=self.device.type) if self.amp_dtype == torch.float16 else None
            self.use_amp   = True
        else:
            if cfg.use_amp and self.device.type != "cuda":
                print(f"[Trainer] AMP requested but device={self.device.type}; disabled.")
            self.amp_dtype = torch.float32
            self.scaler    = None
            self.use_amp   = False

    def _setup_optimizer(self):
        cfg = self.config
        self.optimizer = torch.optim.AdamW(
            self.raw_model.parameters(),
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )

    def _setup_scheduler(self):
        cfg = self.config
        if not cfg.use_scheduler:
            self.scheduler        = None
            self.warmup_scheduler = None
            return

        warmup_steps = cfg.warmup_epochs * len(self.dataloader)

        if cfg.scheduler_type == "cosine":
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=cfg.num_epochs - cfg.warmup_epochs,
                eta_min=cfg.lr_min,
            )
        elif cfg.scheduler_type == "step":
            self.scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=cfg.scheduler_step_size,
                gamma=cfg.scheduler_gamma,
            )
        elif cfg.scheduler_type == "plateau":
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode="min", factor=0.5, patience=5)
        else:
            self.scheduler = None

        if cfg.warmup_epochs > 0:
            self.warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
                self.optimizer, start_factor=0.01, end_factor=1.0,
                total_iters=warmup_steps,
            )
        else:
            self.warmup_scheduler = None

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------

    def train(self, resume_from: Optional[str] = None) -> None:
        if resume_from:
            self.load_checkpoint(resume_from)

        if self.is_primary:
            ddp_str = f"DDP(world={self.world_size})" if self.use_ddp else "single-GPU"
            print(f"\n{'='*60}")
            print(f"Training  | epochs={self.config.num_epochs} | device={self.device}")
            print(f"AMP={self.use_amp}({self.amp_dtype}) | EMA={self.config.use_ema}(decay={self.config.ema_decay})")
            print(f"Sampler={ddp_str}")
            print(f"{'='*60}\n")

        for epoch in range(self.current_epoch, self.config.num_epochs):
            if self.use_ddp and hasattr(self.dataloader.sampler, "set_epoch"):
                self.dataloader.sampler.set_epoch(epoch)

            avg_loss = self._train_epoch(epoch)
            self.current_epoch = epoch + 1

            if self.scheduler and not isinstance(
                self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau
            ):
                self.scheduler.step()
            elif isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(avg_loss)

            if self.is_primary:
                lr = self.optimizer.param_groups[0]["lr"]
                print(f"Epoch {epoch+1:04d}/{self.config.num_epochs} "
                      f"| loss={avg_loss:.6f} | lr={lr:.2e}")
                if self.writer:
                    self.writer.add_scalar("train/epoch_loss", avg_loss, epoch + 1)

                sample_every = self.config.sample_every
                if sample_every > 0 and (epoch + 1) % sample_every == 0:
                    self._generate_samples(epoch + 1)

                eval_every = self.config.evaluate_every
                if eval_every > 0 and (epoch + 1) % eval_every == 0:
                    self._run_evaluation(epoch + 1)

                if (epoch + 1) % self.config.checkpoint_every == 0:
                    self.save_checkpoint(epoch + 1)

        if self.is_primary:
            self.save_checkpoint(self.config.num_epochs, final=True)
            print("\nTraining complete.")

    def _train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss, n = 0.0, 0

        for batch in self.dataloader:
            if isinstance(batch, (list, tuple)):
                x1 = batch[0].to(self.device, non_blocking=True)
                y  = (batch[1].to(self.device, non_blocking=True)
                      if len(batch) > 1 and self._has_cond else None)
            else:
                x1, y = batch.to(self.device), None

            if self._encode_data:
                x1 = self.raw_model.encode_batch(x1)

            self.optimizer.zero_grad(set_to_none=True)

            if self.use_amp:
                with autocast(device_type=self.device.type, dtype=self.amp_dtype):
                    loss = self.transport.loss(self.model, x1, y)["loss"]
                if self.scaler:
                    self.scaler.scale(loss).backward()
                    if self.config.grad_clip > 0:
                        self.scaler.unscale_(self.optimizer)
                        nn.utils.clip_grad_norm_(self.raw_model.parameters(), self.config.grad_clip)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    loss.backward()
                    if self.config.grad_clip > 0:
                        nn.utils.clip_grad_norm_(self.raw_model.parameters(), self.config.grad_clip)
                    self.optimizer.step()
            else:
                loss = self.transport.loss(self.model, x1, y)["loss"]
                loss.backward()
                if self.config.grad_clip > 0:
                    nn.utils.clip_grad_norm_(self.raw_model.parameters(), self.config.grad_clip)
                self.optimizer.step()

            warmup_steps = self.config.warmup_epochs * len(self.dataloader)
            if self.warmup_scheduler and self.global_step < warmup_steps:
                self.warmup_scheduler.step()

            if self.ema and self.global_step % self.config.ema_update_every == 0:
                self.ema.update(self.raw_model)

            total_loss    += loss.item()
            n             += 1
            self.global_step += 1

            if (self.is_primary and self.writer
                    and self.global_step % self.config.log_every_n_steps == 0):
                self.writer.add_scalar("train/loss", loss.item(), self.global_step)
                self.writer.add_scalar(
                    "train/lr", self.optimizer.param_groups[0]["lr"], self.global_step
                )

        return total_loss / max(n, 1)

    # ------------------------------------------------------------------
    # In-training sampling and evaluation
    # ------------------------------------------------------------------

    def _generate_samples(self, epoch: int):
        if self.generator is None:
            return

        # Use EMA shadow for cleaner in-training samples.
        # The shadow is on the same device as raw_model because EMA is
        # initialised after model.to(device).
        sample_model = self.ema.shadow if self.ema else self.raw_model
        sample_model.eval()

        y = None
        if self._has_cond:
            nc = self.raw_model.config.num_classes
            y  = torch.arange(self.config.sample_count, dtype=torch.long) % nc

        save_path = os.path.join(self.samples_dir, f"samples_{epoch:04d}.png")

        # Temporarily swap generator's model reference, always restore in finally
        orig_model = self.generator.model
        self.generator.model = sample_model
        try:
            with torch.no_grad():
                self.generator.generate_and_save_grid(
                    num_samples=self.config.sample_count,
                    class_labels=y,
                    save_path=save_path,
                    num_steps=self.config.sample_steps,
                )
        finally:
            self.generator.model = orig_model
            sample_model.eval()       # keep shadow in eval at all times
            self.raw_model.train()    # restore training model to train mode

        print(f"  Samples → {save_path}")

    def _run_evaluation(self, epoch: int):
        if self.evaluator is None:
            return
        self.raw_model.eval()
        try:
            metrics = self.evaluator.compute_metrics(real_dataloader=self.dataloader)
            if self.writer:
                for k, v in metrics.items():
                    self.writer.add_scalar(f"eval/{k}", v, epoch)
            print(f"  Eval @ epoch {epoch}: {metrics}")
        except Exception as e:
            print(f"  Warning: evaluation failed: {e}")
        self.raw_model.train()

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def save_checkpoint(self, epoch: int, final: bool = False):
        state = {
            "model":     self.raw_model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "step":      self.global_step,
            "epoch":     self.current_epoch,
            "config":    asdict(self.config),
        }
        if self.scaler:
            state["scaler"] = self.scaler.state_dict()
        if self.scheduler:
            state["scheduler"] = self.scheduler.state_dict()
        if self.warmup_scheduler:
            state["warmup_scheduler"] = self.warmup_scheduler.state_dict()
        if self.ema:
            state["ema"] = self.ema.state_dict()

        name = "final.pt" if final else f"checkpoint_epoch_{epoch:04d}.pt"
        path = Path(self.checkpoints_dir) / name
        torch.save(state, path)
        torch.save(state, Path(self.checkpoints_dir) / "latest.pt")
        print(f"  Checkpoint → {path}")

        if self.config.keep_last_n > 0:
            ckpts = sorted(
                glob.glob(str(Path(self.checkpoints_dir) / "checkpoint_epoch_*.pt"))
            )
            for old in ckpts[: -self.config.keep_last_n]:
                os.remove(old)

    def load_checkpoint(self, path: str):
        print(f"Loading checkpoint: {path}")
        state = torch.load(path, map_location=self.device, weights_only=False)
        self.raw_model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.global_step   = state.get("step",  0)
        self.current_epoch = state.get("epoch", 0)
        if self.scaler and "scaler" in state:
            self.scaler.load_state_dict(state["scaler"])
        if self.scheduler and "scheduler" in state:
            self.scheduler.load_state_dict(state["scheduler"])
        if self.warmup_scheduler and "warmup_scheduler" in state:
            self.warmup_scheduler.load_state_dict(state["warmup_scheduler"])
        if self.ema and "ema" in state:
            self.ema.load_state_dict(state["ema"])
        print(f"  Resumed from epoch {self.current_epoch}, step {self.global_step}")
