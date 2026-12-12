#!/usr/bin/env python3
"""Colab runtime verification of the actual Ultralytics 8.4.220 augmentation pipeline for E1.

Inspects live v8_transforms and Albumentations hooks, applies the exact E1 YAML
parameters on the Train split ONLY (140 images, 256 boxes), audits transformed boxes,
and generates visual comparison panels. Strictly NON-TRAINING (no model weights loaded,
no training epochs, no validation/test split exposure).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.preprocessing.e1_augmentation_preview import (
    CLASS_NAMES,
    build_side_by_side_comparison,
    draw_annotated_panel,
    parse_yolo_label_file,
)
from src.models.baseline_config import BaselineExperimentConfig


def build_ultralytics_hyp_dict(cfg: BaselineExperimentConfig) -> dict[str, Any]:
    """Build exact Ultralytics augmentation hyperparameter overrides from E1 config."""
    return {
        "imgsz": cfg.schedule.image_size,
        "degrees": cfg.augmentation.degrees,
        "translate": cfg.augmentation.translate,
        "scale": cfg.augmentation.scale,
        "shear": cfg.augmentation.shear,
        "perspective": cfg.augmentation.perspective,
        "flipud": cfg.augmentation.flipud,
        "fliplr": cfg.augmentation.fliplr,
        "hsv_h": cfg.augmentation.hsv_h,
        "hsv_s": cfg.augmentation.hsv_s,
        "hsv_v": cfg.augmentation.hsv_v,
        "mosaic": cfg.augmentation.mosaic,
        "mixup": cfg.augmentation.mixup,
        "copy_paste": cfg.augmentation.copy_paste,
        "erasing": cfg.augmentation.erasing,
        "bgr": 0.0,
        "cutmix": 0.0,
        "auto_augment": "randaugment",
    }


def tensor_chw_to_pil_rgb(img_t: Any) -> Image.Image:
    """Convert an Ultralytics Format CHW uint8 RGB tensor into a PIL RGB Image.

    Note: Ultralytics Format._format_img() already converts BGR->RGB when bgr=0.0,
    so no channel reversal ([:, :, ::-1]) must be applied here.
    """
    arr_hwc_rgb = img_t.permute(1, 2, 0).cpu().numpy().astype("uint8")
    return Image.fromarray(arr_hwc_rgb, mode="RGB")


def _flatten_transforms(transform_obj: Any) -> list[Any]:
    """Recursively flatten Ultralytics Compose pipelines into ordered transform instances."""
    if transform_obj is None:
        return []
    nested = getattr(transform_obj, "transforms", None)
    if nested is not None and isinstance(nested, (list, tuple)):
        items: list[Any] = []
        for sub in nested:
            items.extend(_flatten_transforms(sub))
        return items
    return [transform_obj]


def inspect_ultralytics_pipeline(dataset: Any) -> dict[str, Any]:
    """Inspect live v8_transforms and Albumentations sub-transforms on a YOLODataset."""
    ordered = _flatten_transforms(getattr(dataset, "transforms", None))
    pipeline_summary: list[dict[str, Any]] = []
    albumentations_ops: list[dict[str, Any]] = []

    for idx, t in enumerate(ordered):
        t_name = type(t).__name__
        entry: dict[str, Any] = {"order": idx + 1, "name": t_name, "attrs": {}}
        for attr in (
            "degrees", "translate", "scale", "shear", "perspective",
            "hgain", "sgain", "vgain", "p", "direction", "imgsz", "border",
            "bgr", "bbox_format", "normalize",
        ):
            if hasattr(t, attr):
                val = getattr(t, attr)
                if isinstance(val, (int, float, str, bool, list, tuple)):
                    entry["attrs"][attr] = val

        if t_name == "Albumentations":
            albu_compose = getattr(t, "transform", None)
            entry["attrs"]["albumentations_active"] = albu_compose is not None
            if albu_compose is not None and hasattr(albu_compose, "transforms"):
                for op in albu_compose.transforms:
                    op_info: dict[str, Any] = {
                        "name": type(op).__name__,
                        "p": float(getattr(op, "p", 0.0)),
                    }
                    for op_attr in ("blur_limit", "clip_limit", "tile_grid_size", "method"):
                        if hasattr(op, op_attr):
                            val = getattr(op, op_attr)
                            op_info[op_attr] = list(val) if isinstance(val, tuple) else val
                    albumentations_ops.append(op_info)
                entry["attrs"]["ops"] = albumentations_ops

        pipeline_summary.append(entry)

    return {
        "transform_count": len(pipeline_summary),
        "pipeline_steps": pipeline_summary,
        "albumentations_detected": len(albumentations_ops) > 0,
        "albumentations_ops": albumentations_ops,
    }


def run_colab_verification(
    config_path: Path,
    data_dir: Path,
    train_manifest_csv: Path,
    output_dir: Path,
    expected_ultralytics_version: str = "8.4.220",
    num_epochs: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute live Ultralytics YOLODataset E1 transform audit and preview generation."""
    import numpy as np
    import torch
    import ultralytics
    from ultralytics.cfg import DEFAULT_CFG
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.utils import IterableSimpleNamespace

    try:
        import albumentations
        albu_version = albumentations.__version__
    except ImportError:
        albu_version = "not_installed"

    ultra_version = ultralytics.__version__
    version_matches = (ultra_version == expected_ultralytics_version)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    cfg = BaselineExperimentConfig.load(config_path)
    hyp_dict = vars(DEFAULT_CFG).copy()
    hyp_dict.update(build_ultralytics_hyp_dict(cfg))
    hyp = IterableSimpleNamespace(**hyp_dict)

    train_img_dir = (data_dir / "train" / "images").resolve()
    train_lbl_dir = (data_dir / "train" / "labels").resolve()

    dataset = YOLODataset(
        img_path=str(train_img_dir),
        data={"names": cfg.model.names},
        imgsz=cfg.schedule.image_size,
        augment=True,
        hyp=hyp,
        rect=False,
        cache=False,
        task="detect",
    )

    pipeline_info = inspect_ultralytics_pipeline(dataset)

    with open(train_manifest_csv, "r", encoding="utf-8") as f:
        manifest_stems = {r["stem"] for r in csv.DictReader(f)}

    samples_dir = output_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    # Representative stems covering all 3 classes, smallest spike, overlap, verified group
    rep_targets = {
        "WIN_20220330_13_29_21_Pro": "smallest_spike",
        "WIN_20220408_14_16_59_Pro": "small_spike_with_exc",
        "WIN_20220330_16_01_50_Pro": "poor_solder_sample_1",
        "WIN_20220330_16_15_27_Pro": "poor_solder_sample_2",
        "WIN_20220408_13_51_39_Pro_C11": "verified_group_CS6_C0805_C11",
        "WIN_20220330_16_12_31_Pro": "nearest_x_boundary",
    }

    stem_to_idx: dict[str, int] = {Path(im_f).stem: idx for idx, im_f in enumerate(dataset.im_files)}
    missing_stems = sorted(manifest_stems - set(stem_to_idx.keys()))

    total_image_passes = 0
    unique_empty_stems: set[str] = set()
    empty_label_passes = 0
    raw_box_total_per_epoch = 0
    post_box_total = 0
    dropped_boxes_total = 0
    invalid_coord_count = 0
    edge_touching_or_clipped = 0

    class_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "count": 0,
            "min_w_px": float("inf"),
            "min_h_px": float("inf"),
            "min_area_px": float("inf"),
            "sum_area_px": 0.0,
            "edge_touching": 0,
        }
    )

    saved_visuals: list[str] = []
    imgsz = cfg.schedule.image_size

    for ep in range(num_epochs):
        for idx in range(len(dataset)):
            stem = Path(dataset.im_files[idx]).stem
            orig_boxes = parse_yolo_label_file(train_lbl_dir / f"{stem}.txt", imgsz, imgsz)
            if ep == 0:
                raw_box_total_per_epoch += len(orig_boxes)

            sample = dataset[idx]
            total_image_passes += 1

            cls_tensor = sample["cls"].reshape(-1)
            bboxes_tensor = sample["bboxes"]  # Format returns normalized xywh
            n_orig = len(orig_boxes)
            n_post = int(bboxes_tensor.shape[0])

            if n_orig == 0:
                unique_empty_stems.add(stem)
                empty_label_passes += 1
            elif n_post < n_orig:
                dropped_boxes_total += (n_orig - n_post)

            aug_xyxy_for_draw: list[tuple[int, tuple[float, float, float, float]]] = []
            for b_idx in range(n_post):
                cid = int(cls_tensor[b_idx].item())
                cx, cy, w, h = [float(v) for v in bboxes_tensor[b_idx].tolist()]
                post_box_total += 1

                valid = (
                    cid in cfg.model.names
                    and all(math.isfinite(v) for v in (cx, cy, w, h))
                    and 0.0 <= cx <= 1.0
                    and 0.0 <= cy <= 1.0
                    and 0.0 < w <= 1.0
                    and 0.0 < h <= 1.0
                )
                if not valid:
                    invalid_coord_count += 1

                bw_px = w * imgsz
                bh_px = h * imgsz
                area_px = bw_px * bh_px
                x1 = max(0.0, cx * imgsz - bw_px / 2.0)
                y1 = max(0.0, cy * imgsz - bh_px / 2.0)
                x2 = min(float(imgsz), cx * imgsz + bw_px / 2.0)
                y2 = min(float(imgsz), cy * imgsz + bh_px / 2.0)

                touches_edge = (x1 <= 0.5) or (y1 <= 0.5) or (x2 >= imgsz - 0.5) or (y2 >= imgsz - 0.5)
                if touches_edge:
                    edge_touching_or_clipped += 1

                cname = CLASS_NAMES.get(cid, f"cls_{cid}")
                cs = class_stats[cname]
                cs["count"] += 1
                cs["min_w_px"] = min(cs["min_w_px"], bw_px)
                cs["min_h_px"] = min(cs["min_h_px"], bh_px)
                cs["min_area_px"] = min(cs["min_area_px"], area_px)
                cs["sum_area_px"] += area_px
                if touches_edge:
                    cs["edge_touching"] += 1

                aug_xyxy_for_draw.append((cid, (x1, y1, x2, y2)))

            # Save representative visual comparisons on Epoch 1 and Epoch 2
            if ep in (0, 1) and stem in rep_targets:
                tag = rep_targets[stem]
                with Image.open(train_img_dir / f"{stem}.jpg") as orig_im:
                    orig_panel = draw_annotated_panel(
                        orig_im.convert("RGB"),
                        [(b.class_id, b.to_xyxy()) for b in orig_boxes],
                        [f"ORIGINAL ({tag})", f"{stem} | boxes={n_orig}"],
                    )
                # Ultralytics Format (bgr=0.0) already returns CHW RGB uint8 tensors
                aug_im = tensor_chw_to_pil_rgb(sample["img"])
                min_a = min(((x2 - x1) * (y2 - y1) for _, (x1, y1, x2, y2) in aug_xyxy_for_draw), default=0.0)
                aug_panel = draw_annotated_panel(
                    aug_im,
                    aug_xyxy_for_draw,
                    [
                        f"COLAB ULTRALYTICS v{ultra_version} (ep={ep+1})",
                        f"boxes={n_post}/{n_orig} | minA={min_a:.1f}px^2 | albu={pipeline_info['albumentations_detected']}",
                    ],
                )
                out_png = samples_dir / f"colab_u{ultra_version}_{tag}_{stem}_ep{ep+1}.png"
                build_side_by_side_comparison(orig_panel, aug_panel).save(out_png)
                saved_visuals.append(str(out_png))

    per_class_out: dict[str, Any] = {}
    for cname, cs in class_stats.items():
        cnt = max(cs["count"], 1)
        per_class_out[cname] = {
            "total_boxes_observed": cs["count"],
            "edge_touching_or_clipped": cs["edge_touching"],
            "min_w_px": round(cs["min_w_px"], 2),
            "min_h_px": round(cs["min_h_px"], 2),
            "min_area_px": round(cs["min_area_px"], 2),
            "mean_area_px": round(cs["sum_area_px"] / cnt, 2),
        }

    expected_total_boxes = raw_box_total_per_epoch * num_epochs
    report = {
        "environment": {
            "ultralytics_version": ultra_version,
            "expected_ultralytics_version": expected_ultralytics_version,
            "version_matches_e0": version_matches,
            "albumentations_version": albu_version,
            "torch_version": torch.__version__,
            "python_version": sys.version.split()[0],
        },
        "config_path": str(config_path),
        "split_verified": "train_only",
        "num_epochs": num_epochs,
        "seed": seed,
        "pipeline_inspection": pipeline_info,
        "dataset_accounting": {
            "dataset_image_count": len(dataset),
            "missing_manifest_stems": missing_stems,
            "unique_empty_label_images": len(unique_empty_stems),
            "raw_boxes_per_epoch": raw_box_total_per_epoch,
        },
        "summary": {
            "total_image_passes": total_image_passes,
            "empty_label_passes": empty_label_passes,
            "expected_boxes_across_epochs": expected_total_boxes,
            "post_transform_boxes_observed": post_box_total,
            "dropped_boxes": dropped_boxes_total,
            "box_retention_rate": round(post_box_total / max(expected_total_boxes, 1), 6),
            "invalid_coords_or_classes": invalid_coord_count,
            "edge_touching_or_clipped": edge_touching_or_clipped,
        },
        "per_class_stats": per_class_out,
        "saved_visual_panels": saved_visuals,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "e1_colab_ultralytics_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    md_lines = [
        "# E1 Live Ultralytics Pipeline Verification Report (Colab)",
        "",
        f"- **Ultralytics Version:** `{ultra_version}` (Matches E0 `{expected_ultralytics_version}`: `{version_matches}`)",
        f"- **Albumentations Version:** `{albu_version}` (Auto-applied in `v8_transforms`: `{pipeline_info['albumentations_detected']}`)",
        f"- **Dataset Verified:** Train ONLY (`{len(dataset)}` images, `{len(unique_empty_stems)}` empty-label negatives, `{raw_box_total_per_epoch}` boxes/epoch)",
        f"- **Stress-Test Passes:** `{total_image_passes}` image passes (`{empty_label_passes}` empty passes), `{post_box_total}` / `{expected_total_boxes}` boxes retained (`{report['summary']['box_retention_rate']*100:.2f}%`), `{invalid_coord_count}` invalid coords",
        "",
        "## Live Ultralytics v8_transforms Pipeline Steps",
        "| Order | Transform | Attributes / Effective Probabilities |",
        "|---:|---|---|",
    ]
    for step in pipeline_info["pipeline_steps"]:
        step_attrs = {k: v for k, v in step.get("attrs", {}).items() if k != "ops"}
        md_lines.append(f"| {step['order']} | `{step['name']}` | `{step_attrs}` |")

    md_lines.extend([
        "",
        "## Live Albumentations Operations Detected",
        "| Transform | Probability (`p`) | Parameters |",
        "|---|---:|---|",
    ])
    for op in pipeline_info["albumentations_ops"]:
        extra = {k: v for k, v in op.items() if k not in ("name", "p")}
        md_lines.append(f"| `{op['name']}` | {op['p']} | `{extra}` |")

    md_lines.extend([
        "",
        "## Per-Class Transformed Box Stats (Live Ultralytics `v8_transforms`)",
        "| Class | Boxes Observed | Edge-Touching | Min W (px) | Min H (px) | Min Area (px^2) | Mean Area (px^2) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for cname in ("exc_solder", "spike", "poor_solder"):
        if cname in per_class_out:
            cs = per_class_out[cname]
            md_lines.append(
                f"| `{cname}` | {cs['total_boxes_observed']} | {cs['edge_touching_or_clipped']} | "
                f"{cs['min_w_px']:.2f} | {cs['min_h_px']:.2f} | {cs['min_area_px']:.2f} | {cs['mean_area_px']:.2f} |"
            )

    (output_dir / "e1_colab_ultralytics_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify live Ultralytics E1 augmentation pipeline (no training).")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "soldef_e1_conventional_aug_yolov8s.yaml",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "preprocessing" / "soldef" / "phase_d" / "detector",
    )
    parser.add_argument(
        "--train-manifest",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "splits" / "soldef" / "phase1" / "train.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "preprocessing" / "soldef" / "e1_colab_verify",
    )
    parser.add_argument("--expected-ultralytics-version", type=str, default="8.4.220")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = run_colab_verification(
        config_path=args.config,
        data_dir=args.data_dir,
        train_manifest_csv=args.train_manifest,
        output_dir=args.output_dir,
        expected_ultralytics_version=args.expected_ultralytics_version,
        num_epochs=args.epochs,
        seed=args.seed,
    )
    print("=== ENVIRONMENT VERSIONS ===")
    print(json.dumps(report["environment"], indent=2))
    print("\n=== LIVE ULTRALYTICS PIPELINE STEPS & EFFECTIVE PROBABILITIES ===")
    for step in report["pipeline_inspection"]["pipeline_steps"]:
        print(f"  [{step['order']:02d}] {step['name']}: {json.dumps(step['attrs'])}")
    print("\n=== SUMMARY ===")
    print(json.dumps(report["summary"], indent=2))
    print("\n=== PER-CLASS STATS ===")
    print(json.dumps(report["per_class_stats"], indent=2))
    print(f"\nSaved {len(report['saved_visual_panels'])} visual comparison panels to {args.output_dir / 'samples'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
