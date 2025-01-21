#!/usr/bin/env python
"""
Evaluate a trained model with quantitative metrics (FID, IS).

Examples:
    python evaluate.py --exp_dir experiments/cifar10_run1
    python evaluate.py --exp_dir experiments/cifar10_run1 --num_samples 2000
    python evaluate.py --exp_dir experiments/cifar10_run1 --save_real_stats real_stats.pt
    python evaluate.py --exp_dir experiments/cifar10_run1 --load_real_stats real_stats.pt
"""

import argparse
import os
import sys
from pathlib import Path

import yaml

sys.path.insert(0, os.path.dirname(__file__))

from src.experiment import Experiment, ExperimentConfig


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate a trained generative model")
    p.add_argument("--exp_dir",          required=True,  help="Experiment output directory")
    p.add_argument("--checkpoint",       default="latest.pt", help="Checkpoint filename")
    p.add_argument("--num_samples",      type=int,   default=10_000)
    p.add_argument("--batch_size",       type=int,   default=50)
    p.add_argument("--num_steps",        type=int,   default=100, help="ODE/SDE solver steps")
    p.add_argument("--fid",              action="store_true", default=True)
    p.add_argument("--no_fid",           dest="fid",  action="store_false")
    p.add_argument("--is_score",         action="store_true", default=True)
    p.add_argument("--no_is",            dest="is_score", action="store_false")
    p.add_argument("--save_real_stats",  type=str,   default=None)
    p.add_argument("--load_real_stats",  type=str,   default=None)
    return p.parse_args()


def _find_checkpoint(ckpt_dir: Path, name: str) -> Path:
    path = ckpt_dir / name
    if path.exists():
        return path
    available = sorted(ckpt_dir.glob("*.pt")) if ckpt_dir.exists() else []
    if available:
        chosen = available[-1]
        print(f"Checkpoint '{name}' not found; using {chosen.name}")
        return chosen
    print(f"Error: no checkpoint found in {ckpt_dir}")
    sys.exit(1)


def main():
    args    = parse_args()
    exp_dir = Path(args.exp_dir)

    if not exp_dir.exists():
        print(f"Error: experiment directory not found: {exp_dir}")
        sys.exit(1)

    config_path = exp_dir / "config.yaml"
    if not config_path.exists():
        print(f"Error: config.yaml not found in {exp_dir}")
        sys.exit(1)

    config = ExperimentConfig.from_yaml(str(config_path))
    config.eval.batch_size       = args.batch_size
    config.eval.num_samples      = args.num_samples
    config.eval.compute_fid      = args.fid
    config.eval.compute_is       = args.is_score
    config.eval.num_steps        = args.num_steps

    ckpt_path  = _find_checkpoint(exp_dir / "checkpoints", args.checkpoint)
    experiment = Experiment(config)
    experiment.load_checkpoint(str(ckpt_path))

    print("\n" + "=" * 55)
    print("EVALUATE")
    print("=" * 55)
    print(f"  Experiment  : {config.experiment_name}")
    print(f"  Checkpoint  : {ckpt_path.name}")
    print(f"  Samples     : {args.num_samples}")
    print(f"  FID         : {args.fid}  |  IS: {args.is_score}")
    print("=" * 55 + "\n")

    evaluator = experiment.evaluator

    try:
        if args.save_real_stats:
            evaluator.save_real_stats(args.save_real_stats, experiment.train_loader)
            return

        real_loader = None
        if args.load_real_stats:
            evaluator.load_real_stats(args.load_real_stats)
        else:
            real_loader = experiment.train_loader

        metrics = evaluator.compute_metrics(
            num_samples=args.num_samples,
            real_dataloader=real_loader,
        )

        print("\n" + "=" * 55 + "\nRESULTS\n" + "=" * 55)
        for k, v in metrics.items():
            print(f"  {k.upper():20s} : {v:.4f}")

        out = exp_dir / "evaluation_metrics.yaml"
        with open(out, "w") as f:
            yaml.dump(metrics, f)
        print(f"\nMetrics saved → {out}\n")

    except Exception as e:
        import traceback
        print(f"\nError: {e}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
