"""Resumable checkpoint save/load utilities with RNG, optimizer, and metadata state."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import random
from typing import Any

import torch
import torch.nn as nn

from src.utils.reproducibility import get_git_info


CHECKPOINT_FORMAT_VERSION = "e2_wgan_gp_v1"


def capture_rng_states() -> dict[str, Any]:
    """Capture Python, NumPy, PyTorch CPU, and CUDA RNG states."""
    states: dict[str, Any] = {
        "python": random.getstate(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    try:
        import numpy as np
        states["numpy"] = np.random.get_state()
    except ImportError:
        states["numpy"] = None
    return states


def restore_rng_states(states: dict[str, Any]) -> None:
    """Restore Python, NumPy, PyTorch CPU, and CUDA RNG states safely across devices."""
    if not states:
        return
    if states.get("python") is not None:
        random.setstate(states["python"])
    if states.get("torch_cpu") is not None:
        cpu_state = states["torch_cpu"].detach().to(device="cpu", dtype=torch.uint8).contiguous()
        torch.set_rng_state(cpu_state)
    if states.get("torch_cuda") is not None and torch.cuda.is_available():
        cuda_states = [
            s.detach().to(device="cpu", dtype=torch.uint8).contiguous()
            for s in states["torch_cuda"]
        ]
        torch.cuda.set_rng_state_all(cuda_states)
    if states.get("numpy") is not None:
        try:
            import numpy as np
            np.random.set_state(states["numpy"])
        except ImportError:
            pass


def save_gan_checkpoint(
    path: Path | str,
    step: int,
    epoch: int,
    generator: nn.Module,
    critic: nn.Module,
    opt_g: torch.optim.Optimizer,
    opt_d: torch.optim.Optimizer,
    config_dict: dict[str, Any],
    dataset_metadata: dict[str, Any],
    gen_ema: nn.Module | None = None,
    extra_metrics: dict[str, Any] | None = None,
    repo_dir: Path | None = None,
) -> Path:
    """Persist full resumable WGAN-GP checkpoint to disk/Drive."""
    ckpt_path = Path(path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "step": int(step),
        "epoch": int(epoch),
        "generator_state_dict": generator.state_dict(),
        "critic_state_dict": critic.state_dict(),
        "gen_ema_state_dict": gen_ema.state_dict() if gen_ema is not None else None,
        "opt_g_state_dict": opt_g.state_dict(),
        "opt_d_state_dict": opt_d.state_dict(),
        "rng_states": capture_rng_states(),
        "config": config_dict,
        "dataset_metadata": dataset_metadata,
        "git": get_git_info(repo_dir),
        "extra_metrics": extra_metrics or {},
    }
    torch.save(payload, ckpt_path)
    return ckpt_path


def load_gan_checkpoint(
    path: Path | str,
    generator: nn.Module,
    critic: nn.Module | None = None,
    opt_g: torch.optim.Optimizer | None = None,
    opt_d: torch.optim.Optimizer | None = None,
    gen_ema: nn.Module | None = None,
    map_location: str | torch.device = "cpu",
    restore_rng: bool = True,
) -> dict[str, Any]:
    """Load WGAN-GP checkpoint and restore model, optimizer, EMA, and RNG states."""
    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    version = payload.get("format_version")
    if version != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(f"Unsupported checkpoint version: {version!r}")

    generator.load_state_dict(payload["generator_state_dict"])
    if critic is not None and payload.get("critic_state_dict") is not None:
        critic.load_state_dict(payload["critic_state_dict"])
    if gen_ema is not None and payload.get("gen_ema_state_dict") is not None:
        gen_ema.load_state_dict(payload["gen_ema_state_dict"])
    if opt_g is not None and payload.get("opt_g_state_dict") is not None:
        opt_g.load_state_dict(payload["opt_g_state_dict"])
    if opt_d is not None and payload.get("opt_d_state_dict") is not None:
        opt_d.load_state_dict(payload["opt_d_state_dict"])
    if restore_rng and payload.get("rng_states") is not None:
        restore_rng_states(payload["rng_states"])
    return payload
