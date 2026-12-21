"""Train-only clean single-box patch dataset and class-aware sampling for E2 WGAN-GP.

Preprocessing pipeline:
1. Reads Stage D `patch_manifest.csv` and verifies `split == 'train'` (rejects Val/Test).
2. Inspects each patch's YOLO label file (`patches/labels/<crop_id>.txt`) and retains
   strictly single-box patches (`len(lines) == 1`) to exclude the 31 mixed-class crops.
3. Loads the source 256x256 RGB patch read-only (never overwriting source files),
   downsamples on-the-fly with Bicubic interpolation to `image_size` (default 128x128),
   optionally applies horizontal flip (`fliplr`), and normalizes pixel values to [-1.0, 1.0].
"""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass
import math
from pathlib import Path
import random
from typing import Any, Sequence

from PIL import Image


DEFAULT_CLASS_TO_ID: dict[str, int] = {
    "exc_solder": 0,
    "spike": 1,
    "poor_solder": 2,
}


@dataclass(frozen=True)
class CleanPatchRecord:
    crop_id: str
    image_path: Path
    label_path: Path
    source_stem: str
    group_id: str
    split: str
    target_class: str
    class_id: int
    crop_extent: int
    scale_factor: float
    patch_bbox_area_ratio: float


def load_clean_single_box_patch_records(
    patch_manifest_csv: Path | str,
    patches_images_dir: Path | str,
    patches_labels_dir: Path | str,
    class_to_id: dict[str, int] | None = None,
    single_box_only: bool = True,
) -> list[CleanPatchRecord]:
    """Load verified Train-only clean single-box patch records from Stage D outputs."""
    manifest_path = Path(patch_manifest_csv)
    images_dir = Path(patches_images_dir)
    labels_dir = Path(patches_labels_dir)
    mapping = class_to_id or DEFAULT_CLASS_TO_ID

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Patch manifest CSV not found: {manifest_path}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    records: list[CleanPatchRecord] = []
    for row in rows:
        split = row.get("split", "").strip().lower()
        if split != "train":
            raise ValueError(
                f"Anti-leakage violation: patch {row.get('crop_id')} has split={split!r}, expected 'train'"
            )

        crop_id = row["crop_id"]
        tcls = row["target_class"]
        if tcls not in mapping:
            continue

        lbl_path = labels_dir / f"{crop_id}.txt"
        if not lbl_path.is_file():
            raise FileNotFoundError(f"Missing patch label file: {lbl_path}")

        label_lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if single_box_only and len(label_lines) != 1:
            continue

        img_path = images_dir / f"{crop_id}.jpg"
        if not img_path.is_file():
            matches = list(images_dir.glob(f"{crop_id}.*"))
            if not matches:
                raise FileNotFoundError(f"Missing patch image for crop_id={crop_id} in {images_dir}")
            img_path = matches[0]

        records.append(
            CleanPatchRecord(
                crop_id=crop_id,
                image_path=img_path,
                label_path=lbl_path,
                source_stem=row["source_stem"],
                group_id=row["group_id"],
                split=split,
                target_class=tcls,
                class_id=mapping[tcls],
                crop_extent=int(row["crop_extent"]),
                scale_factor=float(row["scale_factor"]),
                patch_bbox_area_ratio=float(row["patch_bbox_area_ratio"]),
            )
        )

    return records


def compute_sqrt_sampling_probabilities(
    records: Sequence[CleanPatchRecord],
    class_to_id: dict[str, int] | None = None,
) -> dict[str, float]:
    """Compute p_c = sqrt(n_c) / sum_j sqrt(n_j) from clean patch counts."""
    mapping = class_to_id or DEFAULT_CLASS_TO_ID
    counts = Counter(r.target_class for r in records)
    sqrt_vals = {cname: math.sqrt(counts.get(cname, 0)) for cname in mapping}
    total = sum(sqrt_vals.values())
    if total <= 0.0:
        raise ValueError("Cannot compute sampling probabilities from empty class counts")
    return {cname: sqrt_vals[cname] / total for cname in mapping}


def compute_per_sample_weights(
    records: Sequence[CleanPatchRecord],
    class_probs: dict[str, float],
) -> list[float]:
    """Convert target class probabilities p_c into per-sample weights w_i = p_c / n_c."""
    counts = Counter(r.target_class for r in records)
    return [class_probs[r.target_class] / float(counts[r.target_class]) for r in records]


def split_gan_dev_by_group(
    records: Sequence[CleanPatchRecord],
    val_group_fraction: float = 0.15,
    seed: int = 42,
) -> tuple[list[CleanPatchRecord], list[CleanPatchRecord]]:
    """Create a reproducible group-aware internal GAN train/dev split within the 225 Train patches.

    Note: The two large atomic blocks (CS6_R0805, CS2_R0805) are kept in the GAN train subset
    while a deterministic fraction of the smaller independent groups forms an internal GAN dev check.
    """
    if not (0.0 <= val_group_fraction < 0.5):
        raise ValueError(f"val_group_fraction must be in [0.0, 0.5), got {val_group_fraction}")

    all_groups = sorted({r.group_id for r in records})
    if val_group_fraction == 0.0 or len(all_groups) <= 2:
        return list(records), []

    group_counts = Counter(r.group_id for r in records)
    # Exclude dominant atomic blocks from internal val holdout so GAN training keeps majority data
    eligible_groups = [g for g in all_groups if group_counts[g] <= 10]
    rng = random.Random(seed)
    rng.shuffle(eligible_groups)

    n_val_groups = max(1, int(round(len(all_groups) * val_group_fraction)))
    val_groups = set(eligible_groups[:n_val_groups])

    gan_train = [r for r in records if r.group_id not in val_groups]
    gan_val = [r for r in records if r.group_id in val_groups]
    return gan_train, gan_val


def preprocess_pil_patch(
    image_path: Path | str,
    target_size: int = 128,
    resize_resample: str = "bicubic",
    horizontal_flip: bool = False,
) -> Image.Image:
    """Read-only resize of a source 256x256 patch using Bicubic interpolation."""
    resample = Image.Resampling.BICUBIC if resize_resample == "bicubic" else Image.Resampling.BILINEAR
    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        if rgb.size != (target_size, target_size):
            rgb = rgb.resize((target_size, target_size), resample=resample)
        if horizontal_flip:
            rgb = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    return rgb


def pil_rgb_to_normalized_chw_list(pil_img: Image.Image) -> list[list[list[float]]]:
    """Pure-Python helper converting PIL RGB image to CHW float values in [-1.0, 1.0]."""
    w, h = pil_img.size
    raw = list(pil_img.getdata())
    channels: list[list[list[float]]] = [[[0.0] * w for _ in range(h)] for _ in range(3)]
    for idx, (r, g, b) in enumerate(raw):
        y, x = divmod(idx, w)
        channels[0][y][x] = (r / 127.5) - 1.0
        channels[1][y][x] = (g / 127.5) - 1.0
        channels[2][y][x] = (b / 127.5) - 1.0
    return channels


try:
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

    def seed_dataloader_worker(worker_id: int) -> None:
        """Seed Python and NumPy RNGs per DataLoader worker from PyTorch's worker seed."""
        worker_seed = torch.initial_seed() % (2**32)
        random.seed(worker_seed)
        np.random.seed(worker_seed)

    class SolDefCleanPatchDataset(Dataset):
        """PyTorch Dataset returning (tensor_chw_norm, class_id, metadata_dict)."""

        def __init__(
            self,
            records: Sequence[CleanPatchRecord],
            image_size: int = 128,
            resize_resample: str = "bicubic",
            horizontal_flip_prob: float = 0.5,
            seed: int = 42,
        ) -> None:
            self.records = list(records)
            self.image_size = image_size
            self.resize_resample = resize_resample
            self.horizontal_flip_prob = horizontal_flip_prob
            self.seed = seed
            self._main_gen = torch.Generator().manual_seed(seed)

        def __len__(self) -> int:
            return len(self.records)

        def __getitem__(self, index: int) -> tuple[torch.Tensor, int, dict[str, Any]]:
            rec = self.records[index]
            # Use per-worker torch RNG when num_workers > 0; dataset-local generator when num_workers == 0
            worker_info = torch.utils.data.get_worker_info()
            if self.horizontal_flip_prob > 0.0:
                if worker_info is None:
                    rand_val = float(torch.rand(1, generator=self._main_gen).item())
                else:
                    rand_val = float(torch.rand(1).item())
                do_flip = rand_val < self.horizontal_flip_prob
            else:
                do_flip = False
            pil_im = preprocess_pil_patch(
                rec.image_path,
                target_size=self.image_size,
                resize_resample=self.resize_resample,
                horizontal_flip=do_flip,
            )
            arr = np.asarray(pil_im, dtype=np.float32)  # H, W, C in [0, 255]
            arr = (arr / 127.5) - 1.0  # [-1.0, 1.0]
            tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
            meta = {
                "crop_id": rec.crop_id,
                "source_stem": rec.source_stem,
                "group_id": rec.group_id,
                "target_class": rec.target_class,
                "crop_extent": rec.crop_extent,
            }
            return tensor, rec.class_id, meta

    def build_sqrt_weighted_sampler(
        records: Sequence[CleanPatchRecord],
        class_probs: dict[str, float] | None = None,
        num_samples: int | None = None,
        seed: int = 42,
    ) -> WeightedRandomSampler:
        probs = class_probs or compute_sqrt_sampling_probabilities(records)
        weights = compute_per_sample_weights(records, probs)
        gen = torch.Generator()
        gen.manual_seed(seed)
        return WeightedRandomSampler(
            weights=torch.DoubleTensor(weights),
            num_samples=num_samples or len(records),
            replacement=True,
            generator=gen,
        )

    def build_gan_dataloader(
        dataset: SolDefCleanPatchDataset,
        batch_size: int = 16,
        sampler: WeightedRandomSampler | None = None,
        num_workers: int = 2,
        seed: int = 42,
    ) -> DataLoader:
        """Create a reproducible DataLoader with explicit generator and worker seeding."""
        gen = torch.Generator()
        gen.manual_seed(seed)
        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            shuffle=(sampler is None),
            num_workers=num_workers,
            worker_init_fn=seed_dataloader_worker if num_workers > 0 else None,
            generator=gen,
            drop_last=False,
        )

except ImportError:
    seed_dataloader_worker = None  # type: ignore[assignment]
    SolDefCleanPatchDataset = None  # type: ignore[assignment,misc]
    build_sqrt_weighted_sampler = None  # type: ignore[assignment]
    build_gan_dataloader = None  # type: ignore[assignment]
