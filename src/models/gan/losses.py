"""WGAN-GP critic loss, generator loss, and gradient penalty utilities."""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn


def compute_wasserstein_critic_loss(
    real_scores: torch.Tensor,
    fake_scores: torch.Tensor,
) -> torch.Tensor:
    """Compute Wasserstein-1 critic loss: E[D(fake)] - E[D(real)]."""
    return fake_scores.mean() - real_scores.mean()


def compute_wasserstein_generator_loss(fake_scores: torch.Tensor) -> torch.Tensor:
    """Compute Wasserstein-1 generator loss: -E[D(fake)]."""
    return -fake_scores.mean()


def compute_gradient_penalty(
    critic: nn.Module,
    real_samples: torch.Tensor,
    fake_samples: torch.Tensor,
    labels: torch.Tensor,
    diffaugment_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Compute two-sided WGAN-GP gradient penalty E[(||grad D(x_hat)||_2 - 1)^2]."""
    batch_size = real_samples.size(0)
    alpha = torch.rand(batch_size, 1, 1, 1, device=real_samples.device, dtype=real_samples.dtype)
    interpolates = (alpha * real_samples + (1.0 - alpha) * fake_samples).detach().requires_grad_(True)

    critic_in = diffaugment_fn(interpolates) if diffaugment_fn is not None else interpolates
    d_interpolates = critic(critic_in, labels)

    grad_outputs = torch.ones_like(d_interpolates)
    gradients = torch.autograd.grad(
        outputs=d_interpolates,
        inputs=interpolates,
        grad_outputs=grad_outputs,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]

    gradients = gradients.view(batch_size, -1)
    grad_norm = torch.sqrt(torch.sum(gradients**2, dim=1) + 1e-12)
    return ((grad_norm - 1.0) ** 2).mean()
