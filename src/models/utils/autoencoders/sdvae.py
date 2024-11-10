"""
Stable Diffusion VAE wrapper for latent-space DiT models.

Requires `diffusers` only when encode_data=True is used.
"""
import torch


class SDVAE:
    """Thin wrapper around the Stability AI VAE (sd-vae-ft-mse).

    The `diffusers` package is imported lazily so the rest of the codebase
    works without it when operating in pixel space (encode_data=False).
    """

    def __init__(self):
        try:
            from diffusers.models import AutoencoderKL
        except ImportError as e:
            raise ImportError(
                "The 'diffusers' package is required for latent-space (encode_data=True) models. "
                "Install it with:  pip install diffusers"
            ) from e

        self._vae = (
            AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse")
            .eval()
            .requires_grad_(False)
        )
        self.scaling_factor = self._vae.config.scaling_factor

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode RGB images [B, 3, H, W] → scaled latents [B, 4, H//8, W//8]."""
        if x.shape[1] != 3:
            raise ValueError(f"Expected 3-channel RGB input, got {x.shape[1]} channels")
        d = self._vae.encode(x)["latent_dist"]
        latents = d.mean + torch.randn_like(d.mean) * d.std
        return latents * self.scaling_factor

    def decode(self, x: torch.Tensor) -> torch.Tensor:
        """Decode latents [B, 4, H//8, W//8] → RGB images [B, 3, H, W]."""
        latents = x / self.scaling_factor
        return self._vae.decode(latents, return_dict=False)[0].clamp(-1.0, 1.0)

    def to(self, *args, **kwargs):
        self._vae.to(*args, **kwargs)
        return self