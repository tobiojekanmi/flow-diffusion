#!/usr/bin/env python
"""
Generate images from a trained checkpoint.

Output modes:
  standalone  — one PNG per sample (00000.png, 00001.png, ...)
  grid        — single grid overview image (grid.png)
  both        — both (default)

Examples
--------
# 64 images, both standalone + grid, default solver:
    python generate.py --exp_dir experiments/cifar10_unet_flow_linear

# 200 samples, standalone only, high-quality RK4 solver:
    python generate.py --exp_dir experiments/cifar10_unet_flow_linear \\
        --num_samples 200 --mode standalone --solver rk4 --steps 200

# SDE sampler (diffusion / score models):
    python generate.py --exp_dir experiments/cifar10_unet_diffusion_vp \\
        --use_sde --sde_method heun --diffusion_form SBDM

# Classifier-free guidance:
    python generate.py --exp_dir experiments/cifar10_dit_flow_linear \\
        --guidance_scale 4.0 --num_samples 100

# Specific class labels (comma-separated or 'range:start:stop'):
    python generate.py --exp_dir experiments/cifar10_dit_flow_linear \\
        --class_labels 0,1,2,3,4,5,6,7,8,9 --num_samples 100

# Generate with animation:
    python generate.py --exp_dir experiments/cifar10_unet_flow_linear \\
        --animate --fps 15

# Custom grid layout:
    python generate.py --exp_dir experiments/cifar10_unet_flow_linear \\
        --num_samples 100 --nrow 10
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Optional

import torch

sys.path.insert(0, os.path.dirname(__file__))

from src.experiment import Experiment, ExperimentConfig
from src.utils.generator import GenerationConfig


def parse_args():
    p = argparse.ArgumentParser(
        description="Generate images from a trained model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # ── Experiment ──────────────────────────────────────────────────
    p.add_argument("--exp_dir",    required=True,  help="Experiment output directory")
    p.add_argument("--checkpoint", default="latest.pt",
                   help="Checkpoint filename inside <exp_dir>/checkpoints/")

    # ── Count / output ──────────────────────────────────────────────
    p.add_argument("--num_samples", type=int, default=64)
    p.add_argument("--out_dir",     type=str, default=None,
                   help="Output directory (default: <exp_dir>/generated)")
    p.add_argument("--mode",        type=str, default="both",
                   choices=["standalone", "grid", "both"])
    p.add_argument("--nrow",        type=int, default=None,
                   help="Grid columns (default: sqrt(num_samples))")
    p.add_argument("--seed",        type=int, default=None)

    # ── Conditioning ─────────────────────────────────────────────────
    p.add_argument("--class_labels",   type=str,   default=None,
                   help=(
                       "Class indices: comma-list '0,1,2' | "
                       "range 'range:0:10' | 'auto' (cycle 0..num_classes-1)"
                   ))
    p.add_argument("--guidance_scale", type=float, default=1.0,
                   help="Classifier-free guidance scale (1.0 = disabled)")

    # ── ODE sampler ──────────────────────────────────────────────────
    p.add_argument("--solver", type=str, default="euler",
                   choices=["euler", "heun", "rk4"])
    p.add_argument("--steps",  type=int, default=100)

    # ── SDE sampler (diffusion / score models) ───────────────────────
    p.add_argument("--use_sde",        action="store_true")
    p.add_argument("--sde_method",     type=str, default="euler_maruyama",
                   choices=["euler_maruyama", "heun"])
    p.add_argument("--diffusion_form", type=str, default="SBDM",
                   choices=["SBDM", "sigma"])
    p.add_argument("--diffusion_norm", type=float, default=1.0)
    p.add_argument("--last_step",      type=str, default="Mean",
                   choices=["none", "Mean", "Tweedie", "Euler"])
    p.add_argument("--last_step_size", type=float, default=0.04)

    # ── Animation ────────────────────────────────────────────────────
    p.add_argument("--animate", action="store_true",
                   help="Save trajectory GIF (shows first sample denoising)")
    p.add_argument("--fps",     type=int, default=15)

    return p.parse_args()


def _find_checkpoint(ckpt_dir: Path, name: str) -> Path:
    path = ckpt_dir / name
    if path.exists():
        return path
    available = sorted(ckpt_dir.glob("*.pt")) if ckpt_dir.exists() else []
    if available:
        chosen = available[-1]
        print(f"  Checkpoint '{name}' not found; using {chosen.name}")
        return chosen
    print(f"Error: no checkpoint found in {ckpt_dir}")
    sys.exit(1)


def _build_class_labels(
    args, num_samples: int, num_classes: Optional[int]
) -> Optional[torch.Tensor]:
    """Parse --class_labels into a label tensor of length num_samples."""
    if args.class_labels is None:
        return None

    spec = args.class_labels.strip()

    if spec == "auto":
        if num_classes is None:
            print("Warning: --class_labels auto but model is unconditional — ignoring.")
            return None
        raw = list(range(num_classes))
    elif spec.startswith("range:"):
        parts = spec.split(":")
        start, stop = int(parts[1]), int(parts[2])
        raw = list(range(start, stop))
    else:
        raw = [int(x.strip()) for x in spec.split(",")]

    raw = (raw * ((num_samples // len(raw)) + 1))[:num_samples]
    return torch.tensor(raw, dtype=torch.long)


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

    config    = ExperimentConfig.from_yaml(str(config_path))
    ckpt_path = _find_checkpoint(exp_dir / "checkpoints", args.checkpoint)

    last_step  = None if args.last_step.lower() == "none" else args.last_step
    gen_config = GenerationConfig(
        solver_type      = args.solver,
        num_steps        = args.steps,
        use_sde          = args.use_sde,
        sde_method       = args.sde_method,
        diffusion_form   = args.diffusion_form,
        diffusion_norm   = args.diffusion_norm,
        last_step        = last_step,
        last_step_size   = args.last_step_size,
        guidance_scale   = args.guidance_scale,
        fps              = args.fps,
    )

    # Flow matching is ODE-only — warn and fall back
    transport_type = config.transport.transport_type
    if args.use_sde and transport_type == "flow":
        print(
            "Warning: --use_sde is not supported for flow matching (ODE-only). "
            "Using ODE sampler instead."
        )
        gen_config.use_sde = False

    experiment = Experiment(config)
    experiment.load_checkpoint(str(ckpt_path))

    is_cond      = getattr(config.model, "use_conditioning", False)
    num_classes  = getattr(config.model, "num_classes", None) if is_cond else None
    class_labels = _build_class_labels(args, args.num_samples, num_classes)

    # Auto-cycle labels for conditional models when not specified
    if is_cond and class_labels is None:
        nc = num_classes or 1
        class_labels = torch.arange(args.num_samples, dtype=torch.long) % nc

    out_dir         = args.out_dir or str(exp_dir / "generated")
    sampler_str     = f"SDE/{gen_config.sde_method}" if gen_config.use_sde else f"ODE/{gen_config.solver_type}"
    save_grid       = args.mode in ("grid", "both")
    save_standalone = args.mode in ("standalone", "both")

    print("\n" + "=" * 60)
    print("GENERATE")
    print("=" * 60)
    print(f"  Experiment   : {config.experiment_name}")
    print(f"  Transport    : {transport_type} / {config.transport.path_type}")
    print(f"  Checkpoint   : {ckpt_path.name}")
    print(f"  Samples      : {args.num_samples}")
    print(f"  Conditional  : {class_labels is not None}")
    print(f"  Sampler      : {sampler_str} ({gen_config.num_steps} steps)")
    print(f"  CFG scale    : {gen_config.guidance_scale}")
    print(f"  Mode         : {args.mode}  |  animate: {args.animate}")
    print(f"  Output dir   : {out_dir}")
    print("=" * 60 + "\n")

    try:
        gen = experiment.make_generator(gen_config)
        os.makedirs(out_dir, exist_ok=True)

        samples = gen.generate_samples(
            num_samples=args.num_samples,
            class_labels=class_labels,
            return_trajectory=args.animate,
            seed=args.seed,
        )

        if args.animate and isinstance(samples, list):
            gen._save_gif(samples, os.path.join(out_dir, "trajectory.gif"))
            final = samples[-1]
        else:
            final = samples

        if save_standalone:
            gen._save_individual(final, out_dir)
            print(f"  {args.num_samples} images → {out_dir}/")

        if save_grid:
            grid_path = os.path.join(out_dir, "grid.png")
            gen._save_grid(final, grid_path, nrow=args.nrow)
            print(f"  Grid         → {grid_path}")

        if args.animate:
            print(f"  Animation    → {os.path.join(out_dir, 'trajectory.gif')}")

    except Exception as e:
        import traceback
        print(f"\nError: {e}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
