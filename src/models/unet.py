"""
UNet architecture for Flow Matching / Diffusion with:
  - Shared FourierTimeEmbedding (same class as DiT)
  - Shared LabelEmbedding (same class as DiT)
  - Residual blocks with group normalization
  - Self-attention at specified pixel/latent resolutions
  - Optional SD-VAE latent encoding

attention_resolutions convention: pixel sizes of the ACTUAL INPUT to the model.
  - pixel-space model (encode_data=False): image_size (e.g. 32) → [16, 8]
  - latent-space model (encode_data=True): image_size//8 (e.g. 64→8) → [8, 4]
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class UNetConfig:
    """Configuration for the UNet model."""

    model_type: str = "unet"
    image_size: int = 32
    in_channels: int = 3
    out_channels: int = 3
    model_channels: int = 128
    num_res_blocks: int = 2
    attention_resolutions: Tuple[int, ...] = (16, 8)
    dropout: float = 0.0
    channel_mult: Tuple[int, ...] = (1, 2, 4, 8)
    conv_resample: bool = True
    num_heads: int = 4
    num_head_channels: int = -1
    use_scale_shift_norm: bool = False
    norm_groups: int = 32
    use_flash_attn: bool = True
    use_conditioning: bool = False
    num_classes: Optional[int] = None
    use_cfg: bool = False
    class_dropout_prob: float = 0.1
    learn_sigma: bool = False
    encode_data: bool = False


from .utils.embeddings.time import FourierTimeEmbedding
from .utils.embeddings.label import LabelEmbedding


def zero_module(m: nn.Module) -> nn.Module:
    """Zero-initialise all parameters of a module."""
    for p in m.parameters():
        p.data.zero_()
    return m


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class TimestepBlock(nn.Module):
    """Any module whose forward accepts (x, emb)."""
    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class TimestepEmbedSequential(nn.Sequential, TimestepBlock):
    """Sequential that passes the time embedding through to TimestepBlock layers."""
    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        for layer in self:
            x = layer(x, emb) if isinstance(layer, TimestepBlock) else layer(x)
        return x


class Upsample(nn.Module):
    def __init__(self, channels: int, use_conv: bool, out_channels: Optional[int] = None):
        super().__init__()
        self.channels     = channels
        self.out_channels = out_channels or channels
        self.conv = (
            nn.Conv2d(self.channels, self.out_channels, 3, padding=1) if use_conv else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.conv(x) if self.conv else x


class Downsample(nn.Module):
    def __init__(self, channels: int, use_conv: bool, out_channels: Optional[int] = None):
        super().__init__()
        self.channels     = channels
        self.out_channels = out_channels or channels
        self.op = (
            nn.Conv2d(self.channels, self.out_channels, 3, stride=2, padding=1)
            if use_conv
            else nn.AvgPool2d(2, stride=2)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x)


class ResBlock(TimestepBlock):
    def __init__(
        self,
        channels: int,
        emb_channels: int,
        dropout: float,
        out_channels: Optional[int] = None,
        use_scale_shift_norm: bool = False,
        norm_groups: int = 32,
    ):
        super().__init__()
        self.out_channels         = out_channels or channels
        self.use_scale_shift_norm = use_scale_shift_norm

        self.norm1 = nn.GroupNorm(norm_groups, channels)
        self.conv1 = nn.Conv2d(channels, self.out_channels, 3, padding=1)
        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            nn.Linear(
                emb_channels,
                2 * self.out_channels if use_scale_shift_norm else self.out_channels,
            ),
        )
        self.norm2 = nn.GroupNorm(norm_groups, self.out_channels)
        self.drop  = nn.Dropout(p=dropout)
        self.conv2 = zero_module(nn.Conv2d(self.out_channels, self.out_channels, 3, padding=1))
        self.skip  = (
            nn.Identity()
            if self.out_channels == channels
            else nn.Conv2d(channels, self.out_channels, 1)
        )

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(x))
        h = self.conv1(h)
        e = self.emb_layers(emb)
        while e.dim() < h.dim():
            e = e.unsqueeze(-1)
        if self.use_scale_shift_norm:
            scale, shift = e.chunk(2, dim=1)
            h = self.norm2(h) * (1 + scale) + shift
            h = self.conv2(self.drop(F.silu(h)))
        else:
            h = h + e
            h = self.conv2(self.drop(F.silu(self.norm2(h))))
        return self.skip(x) + h


class AttentionBlock(nn.Module):
    def __init__(self, channels: int, num_heads: int = 1, norm_groups: int = 32):
        super().__init__()
        self.num_heads = num_heads
        self.norm      = nn.GroupNorm(norm_groups, channels)
        self.qkv       = nn.Conv1d(channels, channels * 3, 1)
        self.proj_out  = zero_module(nn.Conv1d(channels, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, *spatial = x.shape
        x_flat = x.reshape(b, c, -1)
        qkv    = self.qkv(self.norm(x_flat))
        q, k, v = qkv.chunk(3, dim=1)
        q = q.reshape(b, self.num_heads, c // self.num_heads, -1).permute(0, 1, 3, 2)
        k = k.reshape(b, self.num_heads, c // self.num_heads, -1).permute(0, 1, 3, 2)
        v = v.reshape(b, self.num_heads, c // self.num_heads, -1).permute(0, 1, 3, 2)
        h = F.scaled_dot_product_attention(q, k, v)
        h = h.permute(0, 1, 3, 2).reshape(b, c, -1)
        h = self.proj_out(h)
        return (x_flat + h).reshape(b, c, *spatial)


# ---------------------------------------------------------------------------
# UNetModel
# ---------------------------------------------------------------------------

class UNetModel(nn.Module):
    """UNet for Flow Matching / Diffusion.

    Shares embedding modules with DiT:
      - FourierTimeEmbedding for time conditioning
      - LabelEmbedding for class conditioning + CFG dropout

    attention_resolutions contains actual spatial pixel sizes of the model's
    input (latent size when encode_data=True, image size otherwise).
    For example, for a 64px image with encode_data=True, the latent is 8×8;
    use attention_resolutions=[8, 4] to apply attention at those feature maps.
    """

    def __init__(self, config: UNetConfig):
        super().__init__()
        self.config = config

        time_embed_dim = config.model_channels * 4

        # ---- Time embedding (shared module with DiT) ----
        self.time_embed = FourierTimeEmbedding(
            embed_dim=time_embed_dim,
            frequency_dim=config.model_channels,
        )

        # ---- Class/label embedding (shared module with DiT) ----
        if config.use_conditioning and config.num_classes:
            self.label_emb = LabelEmbedding(
                config.num_classes,
                time_embed_dim,
                dropout_prob=config.class_dropout_prob if config.use_cfg else 0.0,
            )
        else:
            self.label_emb = None

        # ---- SD-VAE (lazy init) ----
        self._vae = None

        # ---- Resolve actual input spatial resolution ----
        # When encode_data=True the model receives H//8 × H//8 VAE latents.
        # attention_resolutions is specified in terms of this actual input size.
        input_res = (
            config.image_size // 8 if config.encode_data else config.image_size
        )

        # ---- Encoder ----
        ch  = int(config.channel_mult[0] * config.model_channels)
        cur = input_res                         # tracks current spatial resolution
        self.input_blocks = nn.ModuleList([
            TimestepEmbedSequential(nn.Conv2d(config.in_channels, ch, 3, padding=1))
        ])
        input_block_chans = [ch]

        for level, mult in enumerate(config.channel_mult):
            for _ in range(config.num_res_blocks):
                out_ch = int(mult * config.model_channels)
                layers = [ResBlock(
                    ch, time_embed_dim, config.dropout,
                    out_channels=out_ch,
                    use_scale_shift_norm=config.use_scale_shift_norm,
                    norm_groups=config.norm_groups,
                )]
                ch = out_ch
                if cur in config.attention_resolutions:
                    layers.append(AttentionBlock(ch, num_heads=config.num_heads,
                                                  norm_groups=config.norm_groups))
                self.input_blocks.append(TimestepEmbedSequential(*layers))
                input_block_chans.append(ch)
            if level != len(config.channel_mult) - 1:
                self.input_blocks.append(TimestepEmbedSequential(
                    Downsample(ch, config.conv_resample)
                ))
                input_block_chans.append(ch)
                cur //= 2

        # ---- Bottleneck ----
        self.middle_block = TimestepEmbedSequential(
            ResBlock(ch, time_embed_dim, config.dropout,
                     use_scale_shift_norm=config.use_scale_shift_norm,
                     norm_groups=config.norm_groups),
            AttentionBlock(ch, num_heads=config.num_heads, norm_groups=config.norm_groups),
            ResBlock(ch, time_embed_dim, config.dropout,
                     use_scale_shift_norm=config.use_scale_shift_norm,
                     norm_groups=config.norm_groups),
        )

        # ---- Decoder ----
        self.output_blocks = nn.ModuleList()
        for level, mult in reversed(list(enumerate(config.channel_mult))):
            for i in range(config.num_res_blocks + 1):
                ich    = input_block_chans.pop()
                out_ch = int(config.model_channels * mult)
                layers = [ResBlock(
                    ch + ich, time_embed_dim, config.dropout,
                    out_channels=out_ch,
                    use_scale_shift_norm=config.use_scale_shift_norm,
                    norm_groups=config.norm_groups,
                )]
                ch = out_ch
                if cur in config.attention_resolutions:
                    layers.append(AttentionBlock(ch, num_heads=config.num_heads,
                                                  norm_groups=config.norm_groups))
                if level and i == config.num_res_blocks:
                    layers.append(Upsample(ch, config.conv_resample))
                    cur *= 2
                self.output_blocks.append(TimestepEmbedSequential(*layers))

        self.out = nn.Sequential(
            nn.GroupNorm(config.norm_groups, ch),
            nn.SiLU(),
            zero_module(nn.Conv2d(ch, config.out_channels, 3, padding=1)),
        )

    # ------------------------------------------------------------------
    # VAE helpers (identical interface to DiT)
    # ------------------------------------------------------------------

    @property
    def vae(self):
        if self._vae is None:
            from .utils.autoencoders.sdvae import SDVAE
            self._vae = SDVAE()
            self._vae.to(next(self.parameters()).device)
        return self._vae

    def encode_batch(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.vae.encode(x)

    def decode_batch(self, z: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.vae.decode(z)

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        if self._vae is not None:
            self._vae.to(*args, **kwargs)
        return self

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _embed(
        self,
        timesteps: torch.Tensor,
        y: Optional[torch.Tensor],
        training: bool,
    ) -> torch.Tensor:
        """Compute combined time + (optional) class embedding."""
        if timesteps.dim() == 0:
            timesteps = timesteps.unsqueeze(0).expand(
                y.shape[0] if y is not None else 1
            )
        elif timesteps.dim() > 1:
            timesteps = timesteps.squeeze(-1)
        emb = self.time_embed(timesteps)
        if self.label_emb is not None and y is not None:
            emb = emb + self.label_emb(y, training)
        return emb

    def _unet_forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        """Run the U-Net body (encoder → bottleneck → decoder)."""
        h, hs = x, []
        for module in self.input_blocks:
            h = module(h, emb)
            hs.append(h)
        h = self.middle_block(h, emb)
        for module in self.output_blocks:
            h = module(torch.cat([h, hs.pop()], dim=1), emb)
        return self.out(h)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        y: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x:          (B, C, H, W) noisy input (latent when encode_data=True)
            timesteps:  (B,) timestep values in [0, 1]
            y:          (B,) integer class labels [optional]
        """
        emb = self._embed(timesteps, y, self.training)
        return self._unet_forward(x, emb)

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
        Classifier-Free Guidance forward pass (double-batch trick).

        Args:
            guidance_scale: 1.0 = no guidance; >1.0 amplifies class signal.
        """
        if guidance_scale == 1.0 or self.label_emb is None:
            return self.forward(x, t, y)

        null_y   = torch.full_like(y, self.config.num_classes)
        x_double = torch.cat([x, x], dim=0)
        t_double = torch.cat([t, t], dim=0)
        y_double = torch.cat([y, null_y], dim=0)

        emb = self._embed(t_double, y_double, training=False)
        out = self._unet_forward(x_double, emb)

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
