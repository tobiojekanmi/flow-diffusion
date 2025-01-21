#!/usr/bin/env python
"""
Training entry-point for flow matching / diffusion / score matching models.

Single-GPU:
    python train.py configs/cifar10/unet/linear_velocity.yaml
    python train.py configs/cifar10/unet/linear_velocity.yaml --resume experiments/exp/checkpoints/latest.pt

Multi-GPU (DDP via torchrun):
    torchrun --nproc_per_node=4 train.py configs/cifar10/unet/linear_velocity.yaml
"""

import argparse
import os
import sys

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(__file__))

from src.experiment import Experiment, ExperimentConfig
from src.utils import setup_ddp, cleanup_ddp, get_rank, get_world_size


def parse_args():
    p = argparse.ArgumentParser(description="Train a flow matching / diffusion model")
    p.add_argument("config",     help="Path to YAML config file")
    p.add_argument("--resume",   default=None, help="Checkpoint path to resume from")
    p.add_argument("--compile",  action="store_true", help="Enable torch.compile")
    return p.parse_args()


def main():
    args = parse_args()

    if not os.path.exists(args.config):
        print(f"Error: config not found: {args.config}")
        sys.exit(1)

    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    use_ddp    = local_rank >= 0

    if use_ddp:
        setup_ddp(local_rank, int(os.environ["WORLD_SIZE"]))
        rank       = get_rank()
        world_size = get_world_size()
    else:
        rank = world_size = 0

    config = ExperimentConfig.from_yaml(args.config)
    if args.compile:
        config.trainer.compile_model = True

    if rank == 0:
        t_type = config.transport.transport_type
        print("\n" + "=" * 65)
        print("TRAIN")
        print("=" * 65)
        print(f"  Config      : {args.config}")
        print(f"  Experiment  : {config.experiment_name}")
        print(f"  Dataset     : {config.dataset.dataset_type}  (bs={config.dataset.batch_size})")
        print(f"  Model       : {config.model.model_type}")
        print(f"  Transport   : {t_type} / path={config.transport.path_type}")
        print(f"  Epochs      : {config.trainer.num_epochs}  |  LR={config.trainer.learning_rate}")
        print(f"  AMP         : {config.trainer.use_amp} ({config.trainer.amp_dtype})")
        print(f"  EMA         : {config.trainer.use_ema}")
        print(f"  DDP         : {use_ddp}  (world_size={world_size if use_ddp else 1})")
        print(f"  Resume      : {args.resume or 'no'}")
        print("=" * 65 + "\n")

    try:
        experiment = Experiment(config)
        _ = experiment.trainer      # force init before DDP barrier
        if use_ddp:
            dist.barrier()
        experiment.train(resume_from=args.resume)
    except KeyboardInterrupt:
        print("\nTraining interrupted.")
    except Exception as e:
        import traceback
        print(f"\nError: {e}")
        traceback.print_exc()
        sys.exit(1)
    finally:
        if use_ddp:
            cleanup_ddp()


if __name__ == "__main__":
    main()
