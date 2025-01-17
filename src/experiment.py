"""
Experiment: top-level orchestrator.

Ties all components together from a single ExperimentConfig and exposes
train / evaluate / generate entry-points used by the CLI scripts.

Config sections
---------------
  DatasetConfig    → datasets.py
  DiTConfig        → models/dit.py
  UNetConfig       → models/unet.py
  FlowConfig       → transport/flow.py
  DiffusionConfig  → transport/diffusion.py
  ScoreConfig      → transport/score.py
  TrainerConfig    → trainer.py
  EvalConfig       → evaluator.py
"""

from __future__ import annotations

import dataclasses
import random
from copy import deepcopy
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn

from .datasets   import DataManager,       DatasetConfig
from .models     import build_model,       DiTConfig, UNetConfig
from .transport  import (
    build_transport,
    FlowConfig, DiffusionConfig, ScoreConfig,
)
from .trainer    import Trainer,           TrainerConfig
from .evaluator  import Evaluator,         EvalConfig
from .utils      import Generator, create_writer, get_logger
from .utils.generator import GenerationConfig

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# ExperimentConfig
# ---------------------------------------------------------------------------

def _default_flow()    -> FlowConfig:    return FlowConfig()
def _default_trainer() -> TrainerConfig: return TrainerConfig()
def _default_eval()    -> EvalConfig:    return EvalConfig()
def _default_dataset() -> DatasetConfig: return DatasetConfig()
def _default_dit()     -> DiTConfig:     return DiTConfig()


@dataclass
class ExperimentConfig:
    """Master configuration for a complete experiment."""

    experiment_name: str = "experiment"
    output_dir:      str = "experiments"
    seed:            int = 42

    dataset:   DatasetConfig = field(default_factory=_default_dataset)
    model:     Any           = field(default_factory=_default_dit)   # DiTConfig | UNetConfig
    transport: Any           = field(default_factory=_default_flow)  # FlowConfig | DiffusionConfig | ScoreConfig
    trainer:   TrainerConfig = field(default_factory=_default_trainer)
    eval:      EvalConfig    = field(default_factory=_default_eval)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ExperimentConfig":
        d = deepcopy(d)

        dataset_raw   = d.pop("dataset",    {})
        model_raw     = d.pop("model",      {})
        transport_raw = d.pop("transport",  {})
        trainer_raw   = d.pop("trainer",    {})
        eval_raw      = d.pop("eval",       {})
        d.pop("generation", None)   # silently discard any legacy 'generation' section

        model_type = model_raw.get("model_type", "dit")
        model_cls  = DiTConfig if model_type == "dit" else UNetConfig

        transport_type = transport_raw.get("transport_type", "flow")
        transport_map  = {
            "flow":      FlowConfig,
            "diffusion": DiffusionConfig,
            "score":     ScoreConfig,
        }
        transport_cls = transport_map.get(transport_type, FlowConfig)

        valid_keys = {f.name for f in dataclasses.fields(cls)}
        cfg = cls(**{k: v for k, v in d.items() if k in valid_keys})
        cfg.dataset   = _dc_from_dict(DatasetConfig,   dataset_raw)
        cfg.model     = _dc_from_dict(model_cls,       model_raw)
        cfg.transport = _dc_from_dict(transport_cls,   transport_raw)
        cfg.trainer   = _dc_from_dict(TrainerConfig,   trainer_raw)
        cfg.eval      = _dc_from_dict(EvalConfig,      eval_raw)
        return cfg

    @classmethod
    def from_yaml(cls, path: str) -> "ExperimentConfig":
        import yaml
        with open(path) as f:
            raw = yaml.safe_load(f)
        return cls.from_dict(raw)

    def to_yaml(self, path: str) -> None:
        import yaml
        with open(path, "w") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)


def _dc_from_dict(klass, data: dict):
    if not dataclasses.is_dataclass(klass):
        return data
    valid = {f.name for f in dataclasses.fields(klass)}
    return klass(**{k: v for k, v in data.items() if k in valid})


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------

class Experiment:
    """Top-level experiment with lazy initialisation of all components."""

    def __init__(self, config: ExperimentConfig):
        self.config  = config
        self.exp_dir = Path(config.output_dir) / config.experiment_name
        self.exp_dir.mkdir(parents=True, exist_ok=True)
        config.to_yaml(str(self.exp_dir / "config.yaml"))
        self._set_seed(config.seed)

        self._data_manager = None
        self._train_loader = None
        self._val_loader   = None
        self._model        = None
        self._transport    = None
        self._generator    = None
        self._evaluator    = None
        self._trainer      = None
        self._writer       = None

    # ------------------------------------------------------------------
    # Lazy properties
    # ------------------------------------------------------------------

    @property
    def data_manager(self) -> DataManager:
        if self._data_manager is None:
            self._data_manager = DataManager(self.config.dataset)
        return self._data_manager

    @property
    def train_loader(self):
        if self._train_loader is None:
            self._train_loader = self.data_manager.get_dataloader("train")
        return self._train_loader

    @property
    def val_loader(self):
        if self._val_loader is None:
            try:
                self._val_loader = self.data_manager.get_dataloader("val")
            except Exception:
                self._val_loader = None
        return self._val_loader

    @property
    def model(self) -> nn.Module:
        if self._model is None:
            cfg = self.config.model
            if cfg.in_channels == 3 and self.data_manager.in_channels != 3:
                cfg.in_channels = self.data_manager.in_channels
            if (getattr(cfg, "num_classes", None) is None
                    and self.data_manager.num_classes is not None
                    and getattr(cfg, "use_conditioning", False)):
                cfg.num_classes = self.data_manager.num_classes
            self._model = build_model(cfg)
            n = sum(p.numel() for p in self._model.parameters() if p.requires_grad)
            logger.info(f"Model: {type(self._model).__name__} | params={n:,}")
        return self._model

    @property
    def transport(self):
        if self._transport is None:
            self._transport = build_transport(self.config.transport)
        return self._transport

    def make_generator(self, gen_config: Optional[GenerationConfig] = None) -> Generator:
        """Build a Generator — uses provided config or minimal defaults."""
        if gen_config is None:
            gen_config = GenerationConfig(num_steps=self.config.trainer.sample_steps)
        return Generator(self.model, gen_config, self.transport)

    @property
    def generator(self) -> Generator:
        """Cached generator with default config for in-training use."""
        if self._generator is None:
            self._generator = self.make_generator()
        return self._generator

    @property
    def evaluator(self) -> Optional[Evaluator]:
        if self._evaluator is None:
            self._evaluator = Evaluator(self.generator, self.config.eval)
        return self._evaluator

    @property
    def writer(self):
        if self._writer is None:
            log_dir      = str(self.exp_dir / "logs")
            self._writer = create_writer(log_dir)
        return self._writer

    @property
    def trainer(self) -> Trainer:
        if self._trainer is None:
            self._trainer = Trainer(
                exp_dir=str(self.exp_dir),
                config=self.config.trainer,
                model=self.model,
                transport=self.transport,
                dataloader=self.train_loader,
                val_dataloader=self.val_loader,
                generator=self.generator,
                evaluator=self.evaluator if self.config.trainer.evaluate_every > 0 else None,
                writer=self.writer,
            )
        return self._trainer

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def train(self, resume_from: Optional[str] = None) -> None:
        logger.info(f"Starting experiment: {self.config.experiment_name}")
        self.trainer.train(resume_from=resume_from)

    def generate(
        self,
        gen_config: GenerationConfig,
        num_samples: int = 64,
        class_labels: Optional[torch.Tensor] = None,
        save_dir: Optional[str] = None,
        save_grid: bool = True,
        animate: bool = False,
        seed: Optional[int] = None,
        nrow: Optional[int] = None,
    ) -> torch.Tensor:
        """Generate and save images using the provided GenerationConfig."""
        out_dir = save_dir or str(self.exp_dir / "generated")
        gen     = self.make_generator(gen_config)
        return gen.generate_and_save(
            num_samples=num_samples,
            save_dir=out_dir,
            save_grid=save_grid,
            class_labels=class_labels,
            animate=animate,
            seed=seed,
            nrow=nrow,
        )

    def evaluate(
        self,
        num_samples: int = 10_000,
        real_dataloader=None,
    ) -> Dict[str, float]:
        import yaml
        ev = self.evaluator
        rl = real_dataloader or self.train_loader
        metrics = ev.compute_metrics(num_samples=num_samples, real_dataloader=rl)
        out_path = self.exp_dir / "metrics.yaml"
        with open(out_path, "w") as f:
            yaml.dump(metrics, f)
        logger.info(f"Metrics saved → {out_path}")
        return metrics

    def load_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        key  = "model" if "model" in ckpt else "model_state_dict"
        self.model.load_state_dict(ckpt[key])
        logger.info(f"Loaded checkpoint: {path}")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _set_seed(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
