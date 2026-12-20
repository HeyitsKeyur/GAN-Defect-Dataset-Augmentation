"""Compact Residual Class-Conditional Generator and Projection Critic for E2 WGAN-GP.

Architecture summary (128x128 default):
- Generator: z (128-D) + class embedding (64-D) -> Linear(192, 512*4*4)
  -> 5 Residual Upsampling Blocks (4->8->16->32->64->128) using nearest-neighbor
  upsampling + 3x3 Conv2d + ConditionalBatchNorm2d + ReLU -> Conv2d(3x3) + Tanh -> [-1, 1].
- Critic: Conv2d(3->32, 3x3) + LeakyReLU(0.2) -> 5 Residual Downsampling Blocks
  (128->64->32->16->8->4) using GroupNorm(1, ch) (per-sample, NO BatchNorm) +
  LeakyReLU(0.2, inplace=False) + AvgPool2d(2) -> global sum pooling ->
  unconditional linear score + projection inner-product class score -> scalar (B, 1).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConditionalBatchNorm2d(nn.Module):
    """Class-conditional BatchNorm2d modulating normalized features via learned gamma/beta."""

    def __init__(self, num_features: int, embed_dim: int) -> None:
        super().__init__()
        self.bn = nn.BatchNorm2d(num_features, affine=False)
        self.gamma = nn.Linear(embed_dim, num_features)
        self.beta = nn.Linear(embed_dim, num_features)
        nn.init.ones_(self.gamma.bias)
        nn.init.zeros_(self.gamma.weight)
        nn.init.zeros_(self.beta.bias)
        nn.init.zeros_(self.beta.weight)

    def forward(self, x: torch.Tensor, class_emb: torch.Tensor) -> torch.Tensor:
        out = self.bn(x)
        g = self.gamma(class_emb).unsqueeze(-1).unsqueeze(-1)
        b = self.beta(class_emb).unsqueeze(-1).unsqueeze(-1)
        return out * g + b


class GenResBlock(nn.Module):
    """Residual generator block with nearest-neighbor upsampling and 3x3 convolutions."""

    def __init__(self, in_ch: int, out_ch: int, embed_dim: int, upsample_mode: str = "nearest") -> None:
        super().__init__()
        self.upsample_mode = upsample_mode
        self.cbn1 = ConditionalBatchNorm2d(in_ch, embed_dim)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.cbn2 = ConditionalBatchNorm2d(out_ch, embed_dim)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.skip_conv = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else None

    def forward(self, x: torch.Tensor, class_emb: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.cbn1(x, class_emb), inplace=False)
        h = F.interpolate(h, scale_factor=2, mode=self.upsample_mode)
        h = self.conv1(h)
        h = F.relu(self.cbn2(h, class_emb), inplace=False)
        h = self.conv2(h)

        skip = F.interpolate(x, scale_factor=2, mode=self.upsample_mode)
        if self.skip_conv is not None:
            skip = self.skip_conv(skip)
        return h + skip


class ConditionalGenerator(nn.Module):
    """Compact class-conditional residual generator outputting RGB images in [-1, 1]."""

    def __init__(
        self,
        latent_dim: int = 128,
        num_classes: int = 3,
        embed_dim: int = 64,
        base_channels: int = 32,
        max_channels: int = 512,
        image_size: int = 128,
        upsample_mode: str = "nearest",
    ) -> None:
        super().__init__()
        if image_size not in (64, 128, 256):
            raise ValueError(f"Unsupported image_size={image_size}; expected 64, 128, or 256")
        self.latent_dim = latent_dim
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.image_size = image_size

        self.class_embed = nn.Embedding(num_classes, embed_dim)
        self.init_channels = min(max_channels, base_channels * 16)
        self.fc = nn.Linear(latent_dim + embed_dim, self.init_channels * 4 * 4)

        # Channel progression from 4x4 up to image_size
        n_blocks = {64: 4, 128: 5, 256: 6}[image_size]
        ch_schedule = [self.init_channels]
        for i in range(1, n_blocks + 1):
            ch_schedule.append(max(base_channels, self.init_channels // (2**i)))

        self.blocks = nn.ModuleList(
            [
                GenResBlock(ch_schedule[i], ch_schedule[i + 1], embed_dim, upsample_mode=upsample_mode)
                for i in range(n_blocks)
            ]
        )
        out_ch = ch_schedule[-1]
        self.final_norm = nn.BatchNorm2d(out_ch)
        self.final_conv = nn.Conv2d(out_ch, 3, kernel_size=3, padding=1)

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        emb = self.class_embed(labels)
        h = self.fc(torch.cat([z, emb], dim=1))
        h = h.view(z.size(0), self.init_channels, 4, 4)
        for block in self.blocks:
            h = block(h, emb)
        h = F.relu(self.final_norm(h), inplace=False)
        return torch.tanh(self.final_conv(h))


class CriticResBlock(nn.Module):
    """Residual critic block using GroupNorm(1, ch) (NO BatchNorm) and AvgPool2d."""

    def __init__(self, in_ch: int, out_ch: int, downsample: bool = True) -> None:
        super().__init__()
        self.downsample = downsample
        self.norm1 = nn.GroupNorm(1, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(1, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.skip_conv = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.leaky_relu(self.norm1(x), negative_slope=0.2, inplace=False)
        h = self.conv1(h)
        h = F.leaky_relu(self.norm2(h), negative_slope=0.2, inplace=False)
        h = self.conv2(h)
        if self.downsample:
            h = F.avg_pool2d(h, kernel_size=2)

        skip = x
        if self.skip_conv is not None:
            skip = self.skip_conv(skip)
        if self.downsample:
            skip = F.avg_pool2d(skip, kernel_size=2)
        return h + skip


class ProjectionCritic(nn.Module):
    """Projection-conditioned WGAN-GP critic (zero BatchNorm layers)."""

    def __init__(
        self,
        num_classes: int = 3,
        base_channels: int = 32,
        max_channels: int = 512,
        image_size: int = 128,
    ) -> None:
        super().__init__()
        if image_size not in (64, 128, 256):
            raise ValueError(f"Unsupported image_size={image_size}; expected 64, 128, or 256")
        self.num_classes = num_classes
        self.image_size = image_size

        self.stem = nn.Conv2d(3, base_channels, kernel_size=3, padding=1)
        n_blocks = {64: 4, 128: 5, 256: 6}[image_size]
        ch_schedule = [base_channels]
        for i in range(1, n_blocks + 1):
            ch_schedule.append(min(max_channels, base_channels * (2**i)))

        self.blocks = nn.ModuleList(
            [
                CriticResBlock(ch_schedule[i], ch_schedule[i + 1], downsample=True)
                for i in range(n_blocks)
            ]
        )
        feat_dim = ch_schedule[-1]
        self.adv_head = nn.Linear(feat_dim, 1)
        self.class_embed = nn.Embedding(num_classes, feat_dim)

    def forward(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        h = F.leaky_relu(self.stem(x), negative_slope=0.2, inplace=False)
        for block in self.blocks:
            h = block(h)
        h = F.leaky_relu(h, negative_slope=0.2, inplace=False)
        # Global sum pooling preserves spatial defect magnitude
        pooled = h.sum(dim=(2, 3))
        adv_score = self.adv_head(pooled).squeeze(1)
        proj_score = (pooled * self.class_embed(labels)).sum(dim=1)
        return adv_score + proj_score
