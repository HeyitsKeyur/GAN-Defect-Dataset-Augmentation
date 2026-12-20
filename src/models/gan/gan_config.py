"""Configuration dataclasses and YAML/JSON serialization for Phase E2 WGAN-GP."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

from src.models.baseline_config import parse_simple_yaml

try:
    import yaml  # type: ignore[import-untyped]
except ImportError:
    yaml = None


@dataclass
class E2DatasetConfig:
    patch_manifest_csv: str = "outputs/preprocessing/soldef/phase_d/metadata/patch_manifest.csv"
    patches_images_dir: str = "outputs/preprocessing/soldef/phase_d/patches/images"
    patches_labels_dir: str = "outputs/preprocessing/soldef/phase_d/patches/labels"
    source_split: str = "train"
    single_box_only: bool = True
    image_size: int = 128
    resize_resample: str = "bicubic"
    horizontal_flip_prob: float = 0.5
    internal_val_group_fraction: float = 0.15
    class_to_id: dict[str, int] = field(
        default_factory=lambda: {"exc_solder": 0, "spike": 1, "poor_solder": 2}
    )
    sampling_strategy: str = "sqrt_temperature"
    sampling_probabilities: dict[str, float] = field(
        default_factory=lambda: {
            "exc_solder": 0.423078,
            "spike": 0.362594,
            "poor_solder": 0.214329,
        }
    )


@dataclass
class E2ModelConfig:
    architecture: str = "projection_wgan_gp"
    image_size: int = 128
    num_classes: int = 3
    latent_dim: int = 128
    class_embed_dim: int = 64
    gen_base_channels: int = 32
    gen_max_channels: int = 512
    critic_base_channels: int = 32
    critic_max_channels: int = 512
    upsample_mode: str = "nearest"
    critic_norm: str = "groupnorm1"


@dataclass
class E2TrainingConfig:
    optimizer: str = "Adam"
    lr_g: float = 1e-4
    lr_d: float = 1e-4
    beta1: float = 0.0
    beta2: float = 0.9
    batch_size: int = 16
    fallback_batch_size: int = 8
    n_critic: int = 5
    lambda_gp: float = 10.0
    total_gen_steps: int = 4000
    pilot_gen_steps: int = 1500
    checkpoint_every_steps: int = 500
    ema_decay: float = 0.999
    use_amp: bool = False
    seed: int = 42
    deterministic: bool = True
    num_workers: int = 2


@dataclass
class E2DiffAugmentConfig:
    enabled: bool = True
    translate_ratio: float = 0.10
    brightness: float = 0.15
    contrast: float = 0.15
    saturation: float = 0.15
    use_cutout: bool = False
    use_hue: bool = False


@dataclass
class E2GanConfig:
    experiment_name: str = "e2_wgan_gp_128"
    dataset_name: str = "soldef"
    benchmark_name: str = "primary_side_view"
    dataset: E2DatasetConfig = field(default_factory=E2DatasetConfig)
    model: E2ModelConfig = field(default_factory=E2ModelConfig)
    training: E2TrainingConfig = field(default_factory=E2TrainingConfig)
    diffaugment: E2DiffAugmentConfig = field(default_factory=E2DiffAugmentConfig)

    def validate(self) -> None:
        if self.dataset.source_split != "train":
            raise ValueError(f"GAN dataset source_split must be 'train', got {self.dataset.source_split!r}")
        if self.dataset.image_size != self.model.image_size:
            raise ValueError("dataset.image_size and model.image_size must match")
        if self.model.image_size not in (64, 128, 256):
            raise ValueError(f"Unsupported image_size: {self.model.image_size}")
        prob_sum = sum(self.dataset.sampling_probabilities.values())
        if abs(prob_sum - 1.0) > 1e-4:
            raise ValueError(f"Sampling probabilities must sum to 1.0, got {prob_sum:.6f}")
        if self.diffaugment.use_cutout or self.diffaugment.use_hue:
            raise ValueError("Cutout and Hue shift must remain disabled in initial E2 DiffAugment")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_yaml(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if yaml is not None:
            p.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8")
        else:
            p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    def save_json(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> "E2GanConfig":
        text = Path(path).read_text(encoding="utf-8")
        if yaml is not None:
            raw = yaml.safe_load(text) or {}
        else:
            raw = parse_simple_yaml(text)
        cfg = cls(
            experiment_name=raw.get("experiment_name", "e2_wgan_gp_128"),
            dataset_name=raw.get("dataset_name", "soldef"),
            benchmark_name=raw.get("benchmark_name", "primary_side_view"),
            dataset=E2DatasetConfig(**raw.get("dataset", {})),
            model=E2ModelConfig(**raw.get("model", {})),
            training=E2TrainingConfig(**raw.get("training", {})),
            diffaugment=E2DiffAugmentConfig(**raw.get("diffaugment", {})),
        )
        cfg.validate()
        return cfg
