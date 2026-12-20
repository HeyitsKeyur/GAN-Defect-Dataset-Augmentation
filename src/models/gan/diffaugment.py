"""Differentiable Augmentation (DiffAugment) for small-data WGAN-GP critic regularization.

Implements Translation (+-10%), Brightness (+-0.15), Contrast (+-0.15), and
Saturation (+-0.15). Cutout and Hue shift are intentionally excluded to preserve
small spike morphology and metallic tin-lead solder appearance.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class DiffAugmentPolicy:
    enabled: bool = True
    translate_ratio: float = 0.10
    brightness: float = 0.15
    contrast: float = 0.15
    saturation: float = 0.15
    use_cutout: bool = False
    use_hue: bool = False

    def __post_init__(self) -> None:
        if self.use_cutout or self.use_hue:
            raise ValueError("Cutout and Hue shift are prohibited in E2 DiffAugmentPolicy")


def rand_translation(x: torch.Tensor, ratio: float = 0.10) -> torch.Tensor:
    """Differentiable per-image translation using affine_grid + grid_sample (zero-padded)."""
    if ratio <= 0.0:
        return x
    b, _c, _h, _w = x.shape
    tx = (torch.rand(b, device=x.device, dtype=x.dtype) * 2.0 - 1.0) * (2.0 * ratio)
    ty = (torch.rand(b, device=x.device, dtype=x.dtype) * 2.0 - 1.0) * (2.0 * ratio)

    theta = torch.zeros((b, 2, 3), device=x.device, dtype=x.dtype)
    theta[:, 0, 0] = 1.0
    theta[:, 1, 1] = 1.0
    theta[:, 0, 2] = tx
    theta[:, 1, 2] = ty

    grid = F.affine_grid(theta, x.size(), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def rand_brightness(x: torch.Tensor, delta: float = 0.15) -> torch.Tensor:
    """Differentiable per-image additive brightness jitter in [-delta, +delta]."""
    if delta <= 0.0:
        return x
    b = x.size(0)
    shift = (torch.rand(b, 1, 1, 1, device=x.device, dtype=x.dtype) * 2.0 - 1.0) * delta
    return x + shift


def rand_saturation(x: torch.Tensor, delta: float = 0.15) -> torch.Tensor:
    """Differentiable per-image saturation scaling in [1 - delta, 1 + delta]."""
    if delta <= 0.0:
        return x
    b = x.size(0)
    gray = x.mean(dim=1, keepdim=True)
    scale = 1.0 + (torch.rand(b, 1, 1, 1, device=x.device, dtype=x.dtype) * 2.0 - 1.0) * delta
    return (x - gray) * scale + gray


def rand_contrast(x: torch.Tensor, delta: float = 0.15) -> torch.Tensor:
    """Differentiable per-image contrast scaling in [1 - delta, 1 + delta]."""
    if delta <= 0.0:
        return x
    b = x.size(0)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    scale = 1.0 + (torch.rand(b, 1, 1, 1, device=x.device, dtype=x.dtype) * 2.0 - 1.0) * delta
    return (x - mean) * scale + mean


def diffaugment_batch(x: torch.Tensor, policy: DiffAugmentPolicy) -> torch.Tensor:
    """Apply configured DiffAugment transforms and clamp to [-1.0, 1.0]."""
    if not policy.enabled:
        return x
    out = rand_translation(x, ratio=policy.translate_ratio)
    out = rand_brightness(out, delta=policy.brightness)
    out = rand_saturation(out, delta=policy.saturation)
    out = rand_contrast(out, delta=policy.contrast)
    return torch.clamp(out, -1.0, 1.0)


def apply_consistent_diffaugment(
    real_imgs: torch.Tensor,
    fake_imgs: torch.Tensor,
    policy: DiffAugmentPolicy,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the identical DiffAugment policy to real and fake critic inputs."""
    return diffaugment_batch(real_imgs, policy), diffaugment_batch(fake_imgs, policy)
