"""
Diffusion Transformer (DiT) with adaLN-zero conditioning.

Reference: Peebles & Xie, "Scalable Diffusion Models with Transformers" (2023)

image_size convention (same as UNet):
  - encode_data=False : image_size is the pixel resolution (e.g. 32 for CIFAR-10)
  - encode_data=True  : image_size is the ORIGINAL pixel resolution;
                        the model receives VAE latents of size image_size // 8.
                        (e.g. image_size=64, latent input = 8×8×4)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from dataclasses import dataclass
from typing import Optional


@dataclass
class DiTConfig:
    """Configuration for the Diffusion Transformer (DiT) model."""

    model_type: str = "dit"
    in_channels: int = 3
    image_size: int = 32
    patch_size: int = 2
    hidden_size: int = 384
    depth: int = 12
    num_heads: int = 6
    mlp_ratio: float = 4.0
    use_flash_attn: bool = True
    learn_sigma: bool = False
    use_conditioning: bool = False
    num_classes: Optional[int] = None
    use_cfg: bool = False
    class_dropout_prob: float = 0.1
    encode_data: bool = False


from .utils.autoencoders.sdvae import SDVAE
from .utils.embeddings.time import FourierTimeEmbedding
from .utils.embeddings.label import LabelEmbedding
from .utils.common import sinusoidal_2d, modulate


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------

class SelfAttention(nn.Module):
    """Multi-head self-attention using torch SDPA (Flash Attention when available)."""

    def __init__(self, dim: int, num_heads: int, use_flash_attn: bool = True):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim  = dim // num_heads
        self.use_flash = use_flash_attn
        self.qkv  = nn.Linear(dim, 3 * dim, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        if self.use_flash:
            out = F.scaled_dot_product_attention(q, k, v)
        else:
            scale = self.head_dim ** -0.5
            attn  = (q @ k.transpose(-2, -1)) * scale
            out   = attn.softmax(dim=-1) @ v
        return self.proj(out.transpose(1, 2).reshape(B, N, C))


# ---------------------------------------------------------------------------
# Feed-Forward
# ---------------------------------------------------------------------------

class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# DiT Block (adaLN-zero)
# ---------------------------------------------------------------------------

class DiTBlock(nn.Module):
    """Transformer block with adaLN-zero conditioning."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0,
                 use_flash_attn: bool = True):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn  = SelfAttention(dim, num_heads, use_flash_attn)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ff    = FeedForward(dim, int(dim * mlp_ratio))
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True))
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        a_s, a_sc, a_g, f_s, f_sc, f_g = self.adaLN(c).chunk(6, dim=-1)
        x = x + a_g.unsqueeze(1) * self.attn(modulate(self.norm1(x), a_s, a_sc))
        x = x + f_g.unsqueeze(1) * self.ff(modulate(self.norm2(x), f_s, f_sc))
        return x


# ---------------------------------------------------------------------------
# Final layer
# ---------------------------------------------------------------------------

class FinalLayer(nn.Module):
    def __init__(self, hidden_dim: int, patch_size: int, out_channels: int):
        super().__init__()
        self.norm  = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, 2 * hidden_dim, bias=True))
        self.proj  = nn.Linear(hidden_dim, patch_size * patch_size * out_channels, bias=True)
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN(c).chunk(2, dim=-1)
        return self.proj(modulate(self.norm(x), shift, scale))


# ---------------------------------------------------------------------------
# DiT
# ---------------------------------------------------------------------------

class DiT(nn.Module):
    """
    Diffusion Transformer (DiT) with adaLN-zero conditioning.

    Input:  x_t ∈ (B, C, H, W), t ∈ (B,), y ∈ (B,) [optional]
    Output: predicted velocity / noise / score ∈ (B, C, H, W)

    When encode_data=True the trainer pre-encodes batches to VAE latents
    before calling forward().  The model's patch grid is built for the
    latent resolution (image_size // 8), not the original pixel resolution.
    """

    def __init__(self, config: DiTConfig):
        super().__init__()
        self.config = config

        C      = config.in_channels
        P      = config.patch_size
        D      = config.hidden_size
        out_C  = C * 2 if config.learn_sigma else C

        # Resolve actual spatial input size:
        #   pixel model : image_size  (e.g. 32 for CIFAR-10)
        #   latent model: image_size // 8  (e.g. 64px → 8×8 VAE latents)
        H = config.image_size // 8 if config.encode_data else config.image_size

        assert H % P == 0, (
            f"Input spatial size {H} (image_size={config.image_size}, "
            f"encode_data={config.encode_data}) must be divisible by patch_size {P}"
        )
        self.num_patches  = (H // P) ** 2
        self.out_channels = out_C
        self._input_size  = H        # actual spatial size the model processes

        # VAE (lazy init)
        self._vae: Optional[SDVAE] = None

        # Patch embedding
        self.patch_embed = nn.Conv2d(C, D, kernel_size=P, stride=P, bias=True)

        # Fixed sinusoidal positional embedding over the patch grid
        pos = sinusoidal_2d(D, H // P)                       # (num_patches, D)
        self.register_buffer("pos_embed", torch.from_numpy(pos).unsqueeze(0))  # (1, N, D)

        # Time embedding
        self.t_embed = FourierTimeEmbedding(D)

        # Class / label embedding (with CFG null-token at index num_classes)
        if config.use_conditioning and config.num_classes:
            self.y_embed = LabelEmbedding(
                config.num_classes, D,
                dropout_prob=config.class_dropout_prob if config.use_cfg else 0.0,
            )
        else:
            self.y_embed = None

        # Transformer blocks
        self.blocks = nn.ModuleList([
            DiTBlock(D, config.num_heads, config.mlp_ratio, config.use_flash_attn)
            for _ in range(config.depth)
        ])

        # Output head
        self.final = FinalLayer(D, P, out_C)
        self._init_weights()

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight.reshape(m.weight.size(0), -1))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for layer in self.t_embed.proj:
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, std=0.02)
        if self.y_embed is not None:
            nn.init.normal_(self.y_embed.embedding.weight, std=0.02)

    # ------------------------------------------------------------------
    # VAE helpers (identical interface to UNet)
    # ------------------------------------------------------------------

    @property
    def vae(self) -> SDVAE:
        if self._vae is None:
            self._vae = SDVAE()
            self._vae.to(next(self.parameters()).device)
        return self._vae

    def encode_batch(self, x: torch.Tensor) -> torch.Tensor:
        """Encode pixel images to SD-VAE latents (no grad)."""
        with torch.no_grad():
            return self.vae.encode(x)

    def decode_batch(self, z: torch.Tensor) -> torch.Tensor:
        """Decode SD-VAE latents to pixel images."""
        with torch.no_grad():
            return self.vae.decode(z)

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        if self._vae is not None:
            self._vae.to(*args, **kwargs)
        return self

    # ------------------------------------------------------------------
    # Patch utilities
    # ------------------------------------------------------------------

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, H, W) → (B, N, D): patch embed + positional encoding."""
        return self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_embed

    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        """(B, N, P²·C) → (B, C, H, W)."""
        P  = self.config.patch_size
        C  = self.out_channels
        HW = int(self.num_patches ** 0.5)
        x  = x.reshape(x.shape[0], HW, HW, P, P, C)
        return torch.einsum("bhwpqc->bchpwq", x).reshape(x.shape[0], C, HW * P, HW * P)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        y: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) — latent when encode_data=True, pixels otherwise
            t: (B,) timesteps in [0, 1]
            y: (B,) integer class labels [optional]

        Returns:
            (B, C, H, W) model prediction
        """
        h = self.patchify(x)
        c = self.t_embed(t)
        if self.y_embed is not None and y is not None:
            c = c + self.y_embed(y, self.training)
        for block in self.blocks:
            h = block(h, c)
        h   = self.final(h, c)
        out = self.unpatchify(h)
        if self.config.learn_sigma:
            out, _ = out.chunk(2, dim=1)
        return out

    # ------------------------------------------------------------------
    # CFG inference
    # ------------------------------------------------------------------

    @torch.no_grad()
    def forward_with_cfg(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor,
        guidance_scale: float,
    ) -> torch.Tensor:
        """
        Classifier-Free Guidance (double-batch trick).

        Args:
            guidance_scale: 1.0 = no guidance; >1.0 amplifies class signal.
        """
        if guidance_scale == 1.0 or self.y_embed is None:
            return self.forward(x, t, y)

        null_y   = torch.full_like(y, self.config.num_classes)
        x_double = torch.cat([x, x], dim=0)
        t_double = torch.cat([t, t], dim=0)
        y_double = torch.cat([y, null_y], dim=0)

        h = self.patchify(x_double)
        c = self.t_embed(t_double)
        c = c + self.y_embed(y_double, training=False)
        for block in self.blocks:
            h = block(h, c)
        h   = self.final(h, c)
        out = self.unpatchify(h)
        if self.config.learn_sigma:
            out, _ = out.chunk(2, dim=1)

        cond, uncond = out.chunk(2, dim=0)
        return uncond + guidance_scale * (cond - uncond)

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def num_parameters(self, trainable_only: bool = True) -> int:
        params = (
            (p for p in self.parameters() if p.requires_grad)
            if trainable_only
            else self.parameters()
        )
        return sum(p.numel() for p in params)


# ---------------------------------------------------------------------------
# Named presets
# ---------------------------------------------------------------------------

DIT_PRESETS = {
    "DiT-XL/2": dict(depth=28, hidden_size=1152, patch_size=2,  num_heads=16),
    "DiT-L/4":  dict(depth=24, hidden_size=1024, patch_size=4,  num_heads=16),
    "DiT-B/4":  dict(depth=12, hidden_size=768,  patch_size=4,  num_heads=12),
    "DiT-S/4":  dict(depth=12, hidden_size=384,  patch_size=4,  num_heads=6),
    "DiT-S/2":  dict(depth=12, hidden_size=384,  patch_size=2,  num_heads=6),
    "DiT-T/4":  dict(depth=6,  hidden_size=192,  patch_size=4,  num_heads=3),
    "DiT-T/2":  dict(depth=6,  hidden_size=192,  patch_size=2,  num_heads=3),
}


def create_dit(preset: str, **overrides) -> DiT:
    """Create a DiT from a named preset with optional overrides."""
    if preset not in DIT_PRESETS:
        raise ValueError(f"Unknown preset {preset!r}. Available: {list(DIT_PRESETS)}")
    return DiT(DiTConfig(**{**DIT_PRESETS[preset], **overrides}))
