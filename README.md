# Flow Diffusion

Unified implementation of **flow matching**, **diffusion**, and **score matching** generative models with DiT and UNet architectures.

---

## Project Structure

```
├── train.py          # Training entry-point
├── evaluate.py       # FID / IS evaluation
├── generate.py       # Sample generation (individual images)
├── datasetup.py      # Dataset download & preparation
├── configs/          # Per-experiment YAML configs
│   └── {dataset}/{arch}/{path}_{pred}.yaml
├── scripts/
│   └── generate_configs.py   # Regenerate all 144 configs
└── src/
    ├── experiment.py          # Top-level orchestrator + ExperimentConfig
    ├── datasets.py            # DataManager + DatasetConfig
    ├── trainer.py             # Trainer + TrainerConfig (EMA, AMP, DDP)
    ├── evaluator.py           # Evaluator + EvalConfig (FID, IS)
    ├── models/
    │   ├── dit.py             # DiT + DiTConfig
    │   ├── unet.py            # UNetModel + UNetConfig
    │   └── utils/             # Embeddings, autoencoders, shared blocks
    ├── transport/
    │   ├── flow.py            # FlowTransport + FlowConfig  (ODE-only)
    │   ├── diffusion.py       # DiffusionTransport + DiffusionConfig (ODE+SDE)
    │   ├── score.py           # ScoreTransport + ScoreConfig (SDE)
    │   ├── paths/             # Linear, VP, VE, GVP interpolants
    │   └── solvers/           # ODE (Euler/Heun/RK4) + SDE (EM/Heun)
    └── utils/
        ├── generator.py       # Generator + GenerationConfig
        ├── datasetup.py       # Dataset download utilities
        ├── logging.py         # Logger + TensorBoard writer
        └── ddp.py             # DDP setup helpers
```

---

## Quick Start

### 1. Prepare a dataset

```bash
# Torchvision datasets auto-download during training.
# For preprocessed flat-PNG layout (faster I/O):
python datasetup.py --dataset cifar10 --data_dir ./data
python datasetup.py --dataset all     --data_dir ./data
```

### 2. Train

```bash
# Single GPU
python train.py configs/cifar10/unet/linear_velocity.yaml

# Resume from checkpoint
python train.py configs/cifar10/unet/linear_velocity.yaml \
    --resume experiments/cifar10_unet_linear_velocity/checkpoints/latest.pt

# Multi-GPU (DDP)
torchrun --nproc_per_node=4 train.py configs/cifar10/unet/linear_velocity.yaml
```

### 3. Generate images

```bash
# Generate 64 individual PNG images
python generate.py --exp_dir experiments/cifar10_unet_linear_velocity

# Generate with specific class labels and high-quality solver
python generate.py --exp_dir experiments/cifar10_unet_linear_velocity \
    --num_samples 100 --class_labels 0,1,2,3 --solver rk4 --num_steps 200

# SDE sampler
python generate.py --exp_dir experiments/cifar10_unet_linear_velocity \
    --use_sde --sde_method heun

# Classifier-free guidance
python generate.py --exp_dir experiments/cifar10_unet_linear_velocity \
    --guidance_scale 4.0 --num_samples 100

# Save trajectory animation
python generate.py --exp_dir experiments/cifar10_unet_linear_velocity --animate
```

Output layout:
```
<out_dir>/
    00000.png
    00001.png
    ...
    grid.png          # overview grid
    trajectory.gif    # (if --animate)
```

### 4. Evaluate

```bash
python evaluate.py --exp_dir experiments/cifar10_unet_linear_velocity
python evaluate.py --exp_dir experiments/cifar10_unet_linear_velocity \
    --num_samples 50000 --batch_size 100
```

---

## Flow Matching Generated Samples

<table align="center">
<tr>
<td align="center">
<img src="assets/afhq_samples.png" width="400"/>
<br>
<b>AFHQ Generated Samples</b>
</td>

<td align="center">
<img src="assets/celeba_samples.png" width="400"/>
<br>
<b>CELEBA-HQ Generated Samples</b>
</td>
</tr>

<tr>
<td align="center">
<img src="assets/afhq_trajectory.gif" width="400"/>
<br>
<b>AFHQ Flow Matching Trajectory</b>
</td>

<td align="center">
<img src="assets/celeba_trajectory.gif" width="400"/>
<br>
<b>CELEBA-HQ Flow Matching Trajectory</b>
</td>
</tr>
</table>

<p align="center"><i>Figure 1: Flow Matching Samples and Generation Trajectories</i></p>


## Transport Types

Each YAML config specifies `transport.transport_type`:

| Type | File | ODE | SDE | Best paths |
|------|------|-----|-----|------------|
| `flow` | `transport/flow.py` | ✅ | ❌ | linear, gvp, vp, ve |
| `diffusion` | `transport/diffusion.py` | ✅ | ✅ | vp, ve |
| `score` | `transport/score.py` | ✅ | ✅ | ve, vp |

Flow matching (`flow`) uses **OT coupling** and **logit-normal time sampling** (SD3-style) by default for faster convergence.

---

## Config Layout

Each config is a YAML file with sections corresponding to individual class configs:

```yaml
experiment_name: cifar10_unet_linear_velocity
output_dir: experiments
seed: 42

dataset:     { DatasetConfig fields }
model:       { DiTConfig or UNetConfig fields }
transport:   { FlowConfig / DiffusionConfig / ScoreConfig fields }
trainer:     { TrainerConfig fields }
eval:        { EvalConfig fields }
generation:  { GenerationConfig fields }
```

### Regenerate all 144 configs

```bash
python scripts/generate_configs.py --out_dir configs
```

---

## Requirements

```bash
pip install -r requirements.txt
```
