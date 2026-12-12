#!/usr/bin/env python3
"""Step C preview and bounding-box integrity audit for E1 conventional augmentation.

Strictly operates on the frozen Train partition (140 images, 256 defect boxes).
Never touches Validation or held-out Test partitions.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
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
    apply_e1_augmentation,
    build_side_by_side_comparison,
    draw_annotated_panel,
    parse_yolo_label_file,
    sample_ultralytics_params,
)
from src.models.baseline_config import BaselineExperimentConfig


def _to_repo_posix(path: Path) -> str:
    """Convert path to repo-relative POSIX string when inside PROJECT_ROOT for portability."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def select_representative_train_stems(
    train_manifest_csv: Path,
    train_labels_dir: Path,
) -> list[tuple[str, str]]:
    """Select diverse representative train stems across all classes, sizes, and groups."""
    with open(train_manifest_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    spike_candidates: list[tuple[float, str, str]] = []
    poor_candidates: list[tuple[int, str, str]] = []
    overlap_candidates: list[tuple[float, str, str]] = []
    verified_candidates: list[tuple[str, str]] = []
    boundary_candidates: list[tuple[float, str, str]] = []

    for r in rows:
        stem = r["stem"]
        gid = r["group_id"]
        lbl_path = train_labels_dir / f"{stem}.txt"
        boxes = parse_yolo_label_file(lbl_path)
        if not boxes:
            continue

        cids = [b.class_id for b in boxes]
        for b in boxes:
            x1, y1, x2, y2 = b.to_xyxy()
            edge_dist = min(x1, 640.0 - x2)
            boundary_candidates.append((edge_dist, stem, gid))

        if 1 in cids:
            min_spk_area = min(b.area_px for b in boxes if b.class_id == 1)
            spike_candidates.append((min_spk_area, stem, gid))
        if 0 in cids and 1 in cids:
            min_spk_area = min(b.area_px for b in boxes if b.class_id == 1)
            overlap_candidates.append((min_spk_area, stem, gid))
        if 2 in cids:
            poor_candidates.append((len(boxes), stem, gid))
        if "_C" in gid:
            verified_candidates.append((stem, gid))

    spike_candidates.sort()
    overlap_candidates.sort()
    boundary_candidates.sort()

    selected: list[tuple[str, str]] = []
    seen: set[str] = set()

    def _add(stem: str, tag: str) -> None:
        if stem not in seen:
            seen.add(stem)
            selected.append((stem, tag))

    if spike_candidates:
        _add(spike_candidates[0][1], "smallest_spike")
    if len(spike_candidates) > 1:
        _add(spike_candidates[1][1], "small_spike_with_exc")
    if overlap_candidates:
        _add(overlap_candidates[0][1], "exc_plus_spike")
    if poor_candidates:
        _add(poor_candidates[0][1], "poor_solder_sample_1")
    for _, st, _ in poor_candidates:
        if st not in seen:
            _add(st, "poor_solder_sample_2")
            break
    if verified_candidates:
        _add(verified_candidates[0][0], f"verified_group_{verified_candidates[0][1]}")
    if boundary_candidates:
        _add(boundary_candidates[0][1], "nearest_x_boundary")

    return selected


def run_e1_preview_and_audit(
    config_path: Path,
    data_dir: Path,
    train_manifest_csv: Path,
    output_dir: Path,
    num_stress_epochs: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate fliplr/E1 visual previews and audit bbox transformations across Train."""
    cfg = BaselineExperimentConfig.load(config_path)
    aug_cfg = cfg.augmentation

    train_img_dir = data_dir / "train" / "images"
    train_lbl_dir = data_dir / "train" / "labels"

    with open(train_manifest_csv, "r", encoding="utf-8") as f:
        manifest_rows = list(csv.DictReader(f))

    fliplr_dir = output_dir / "fliplr_check"
    e1_dir = output_dir / "e1_samples"
    fliplr_dir.mkdir(parents=True, exist_ok=True)
    e1_dir.mkdir(parents=True, exist_ok=True)

    rep_stems = select_representative_train_stems(train_manifest_csv, train_lbl_dir)
    rep_tag_map = dict(rep_stems)

    # 1. Visual previews for fliplr physical validity & full E1 transforms
    rng_vis = random.Random(seed)
    fliplr_files: list[str] = []
    e1_files: list[str] = []

    for stem, tag in rep_stems:
        img_path = train_img_dir / f"{stem}.jpg"
        lbl_path = train_lbl_dir / f"{stem}.txt"
        with Image.open(img_path) as im:
            im_rgb = im.convert("RGB")
            boxes = parse_yolo_label_file(lbl_path, im_rgb.width, im_rgb.height)
            orig_xyxy = [(b.class_id, b.to_xyxy()) for b in boxes]

            orig_panel = draw_annotated_panel(
                im_rgb,
                orig_xyxy,
                [f"ORIGINAL ({tag})", f"{stem} | boxes={len(boxes)}"],
            )

            # Pure horizontal flip preview
            flip_params = sample_ultralytics_params(
                aug_cfg, rng_vis, im_rgb.width, im_rgb.height,
                force_fliplr=True, force_zero_geom=True,
            )
            flip_res = apply_e1_augmentation(im_rgb, boxes, flip_params, stem=stem)
            flip_xyxy = [(a.class_id, a.transformed_xyxy) for a in flip_res.box_audits]
            flip_panel = draw_annotated_panel(
                flip_res.augmented_image,
                flip_xyxy,
                [f"FORCED MIRROR (fliplr=1.0)", "Check: gravity/solder/lighting validity"],
            )
            flip_out = fliplr_dir / f"fliplr_{tag}_{stem}.png"
            build_side_by_side_comparison(orig_panel, flip_panel).save(flip_out)
            fliplr_files.append(_to_repo_posix(flip_out))

            # Full E1 augmented preview (two distinct realizations per sample: non-flipped & flipped/random)
            for sample_idx in range(2):
                e1_params = sample_ultralytics_params(
                    aug_cfg, rng_vis, im_rgb.width, im_rgb.height,
                    force_fliplr=(sample_idx == 1),
                )
                e1_res = apply_e1_augmentation(im_rgb, boxes, e1_params, stem=stem)
                e1_xyxy = [(a.class_id, a.transformed_xyxy) for a in e1_res.box_audits]
                max_infl = max((a.area_inflation_vs_scaled for a in e1_res.box_audits), default=1.0)
                min_area = min((a.clipped_area_px for a in e1_res.box_audits), default=0.0)
                e1_panel = draw_annotated_panel(
                    e1_res.augmented_image,
                    e1_xyxy,
                    [
                        f"E1 AUG #{sample_idx+1}: rot={e1_params.angle_deg:+.1f}deg s={e1_params.scale:.2f} flip={e1_params.flipped_lr}",
                        f"tx={e1_params.tx_px:+.1f} ty={e1_params.ty_px:+.1f} S={e1_params.hsv_s_gain:.2f} V={e1_params.hsv_v_gain:.2f} | maxInfl={max_infl:.2f}x minA={min_area:.0f}px",
                    ],
                )
                e1_out = e1_dir / f"e1_{tag}_{stem}_v{sample_idx+1}.png"
                build_side_by_side_comparison(orig_panel, e1_panel).save(e1_out)
                e1_files.append(_to_repo_posix(e1_out))

    # 2. Exhaustive stress-test across ALL 140 Train images x num_stress_epochs
    rng_audit = random.Random(seed)
    total_aug_image_passes = 0
    empty_label_image_passes = 0
    unique_empty_stems: set[str] = set()
    unique_defect_stems: set[str] = set()
    unique_target_boxes = 0
    total_boxes_tested = 0
    invalid_norm_count = 0
    dropped_by_ultralytics = 0
    clipped_count = 0
    class_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "count": 0,
            "dropped_ultralytics": 0,
            "clipped": 0,
            "min_new_w_px": float("inf"),
            "min_new_h_px": float("inf"),
            "min_clipped_area_px": float("inf"),
            "max_area_inflation": 0.0,
            "sum_area_inflation": 0.0,
            "sum_equivalent_box_iou": 0.0,
            "min_equivalent_box_iou": float("inf"),
            "max_equivalent_box_iou": 0.0,
            "min_ultralytics_area_ratio": float("inf"),
        }
    )
    dropped_examples: list[dict[str, Any]] = []
    worst_inflation_examples: list[dict[str, Any]] = []

    for epoch_idx in range(num_stress_epochs):
        for r in manifest_rows:
            stem = r["stem"]
            img_path = train_img_dir / f"{stem}.jpg"
            lbl_path = train_lbl_dir / f"{stem}.txt"
            with Image.open(img_path) as im:
                im_rgb = im.convert("RGB")
                boxes = parse_yolo_label_file(lbl_path, im_rgb.width, im_rgb.height)
                total_aug_image_passes += 1
                if epoch_idx == 0:
                    unique_target_boxes += len(boxes)
                if not boxes:
                    unique_empty_stems.add(stem)
                    empty_label_image_passes += 1
                    continue
                unique_defect_stems.add(stem)

                params = sample_ultralytics_params(aug_cfg, rng_audit, im_rgb.width, im_rgb.height)
                res = apply_e1_augmentation(im_rgb, boxes, params, stem=stem)

                for ba in res.box_audits:
                    total_boxes_tested += 1
                    st = class_stats[ba.class_name]
                    st["count"] += 1
                    if not ba.norm_coords_valid:
                        invalid_norm_count += 1
                    if ba.was_clipped:
                        clipped_count += 1
                        st["clipped"] += 1
                    if not ba.passes_ultralytics_filter:
                        dropped_by_ultralytics += 1
                        st["dropped_ultralytics"] += 1
                        dropped_examples.append(
                            {
                                "epoch": epoch_idx + 1,
                                "stem": stem,
                                "class": ba.class_name,
                                "orig_xyxy": ba.orig_xyxy,
                                "new_w": ba.new_width_px,
                                "new_h": ba.new_height_px,
                                "area_ratio": ba.ultralytics_area_ratio,
                            }
                        )

                    st["min_new_w_px"] = min(st["min_new_w_px"], ba.new_width_px)
                    st["min_new_h_px"] = min(st["min_new_h_px"], ba.new_height_px)
                    st["min_clipped_area_px"] = min(st["min_clipped_area_px"], ba.clipped_area_px)
                    st["max_area_inflation"] = max(st["max_area_inflation"], ba.area_inflation_vs_scaled)
                    st["sum_area_inflation"] += ba.area_inflation_vs_scaled
                    st["sum_equivalent_box_iou"] += ba.equivalent_box_iou
                    st["min_equivalent_box_iou"] = min(st["min_equivalent_box_iou"], ba.equivalent_box_iou)
                    st["max_equivalent_box_iou"] = max(st["max_equivalent_box_iou"], ba.equivalent_box_iou)
                    st["min_ultralytics_area_ratio"] = min(st["min_ultralytics_area_ratio"], ba.ultralytics_area_ratio)

                    if ba.area_inflation_vs_scaled >= 1.30:
                        worst_inflation_examples.append(
                            {
                                "epoch": epoch_idx + 1,
                                "stem": stem,
                                "class": ba.class_name,
                                "angle_deg": params.angle_deg,
                                "scale": params.scale,
                                "orig_wh": (
                                    round(ba.orig_xyxy[2] - ba.orig_xyxy[0], 2),
                                    round(ba.orig_xyxy[3] - ba.orig_xyxy[1], 2),
                                ),
                                "new_wh": (ba.new_width_px, ba.new_height_px),
                                "orig_area_px": ba.orig_area_px,
                                "transformed_area_px": ba.clipped_area_px,
                                "inflation_vs_scaled": ba.area_inflation_vs_scaled,
                                "equivalent_box_iou": round(1.0 / max(ba.area_inflation_vs_scaled, 1e-9), 4),
                            }
                        )

    per_class_summary: dict[str, Any] = {}
    for cname, st in class_stats.items():
        cnt = st["count"]
        mean_infl = st["sum_area_inflation"] / max(cnt, 1)
        mean_iou = st["sum_equivalent_box_iou"] / max(cnt, 1)
        per_class_summary[cname] = {
            "total_boxes_tested": cnt,
            "dropped_by_ultralytics": st["dropped_ultralytics"],
            "clipped_count": st["clipped"],
            "min_new_w_px": round(st["min_new_w_px"], 2),
            "min_new_h_px": round(st["min_new_h_px"], 2),
            "min_clipped_area_px": round(st["min_clipped_area_px"], 2),
            "mean_area_inflation": round(mean_infl, 4),
            "max_area_inflation": round(st["max_area_inflation"], 4),
            "mean_equivalent_box_iou": round(mean_iou, 4),
            "min_equivalent_box_iou": round(st["min_equivalent_box_iou"], 4),
            "max_equivalent_box_iou": round(st["max_equivalent_box_iou"], 4),
            "min_ultralytics_area_ratio": round(st["min_ultralytics_area_ratio"], 4),
        }

    config_rel = _to_repo_posix(config_path)
    report = {
        "config_path": config_rel,
        "split_audited": "train_only (140 images, 256 boxes)",
        "num_stress_epochs": num_stress_epochs,
        "seed": seed,
        "dataset_accounting": {
            "unique_train_images": len(manifest_rows),
            "unique_images_with_target_defects": len(unique_defect_stems),
            "unique_empty_label_images_good_only": len(unique_empty_stems),
            "empty_label_stems": sorted(unique_empty_stems),
            "unique_target_bounding_boxes": unique_target_boxes,
        },
        "augmentation_params": {
            "degrees": aug_cfg.degrees,
            "translate": aug_cfg.translate,
            "scale": aug_cfg.scale,
            "hsv_h": aug_cfg.hsv_h,
            "hsv_s": aug_cfg.hsv_s,
            "hsv_v": aug_cfg.hsv_v,
            "fliplr": aug_cfg.fliplr,
            "flipud": aug_cfg.flipud,
            "mosaic": aug_cfg.mosaic,
            "mixup": aug_cfg.mixup,
            "copy_paste": aug_cfg.copy_paste,
            "erasing": aug_cfg.erasing,
        },
        "summary": {
            "total_augmented_image_passes": total_aug_image_passes,
            "empty_label_image_passes": empty_label_image_passes,
            "total_boxes_tested": total_boxes_tested,
            "invalid_norm_coords": invalid_norm_count,
            "clipped_boxes": clipped_count,
            "dropped_by_ultralytics_filter": dropped_by_ultralytics,
            "box_retention_rate": round(1.0 - (dropped_by_ultralytics / max(total_boxes_tested, 1)), 6),
        },
        "per_class_stats": per_class_summary,
        "ultralytics_equivalence_notes": [
            "Local preview uses Pillow (Image.Resampling.BILINEAR + ImageOps.mirror + additive HSV hue wraparound & s_lut[0]=0) to model Ultralytics 8.4.220 RandomPerspective + RandomHSV + RandomFlip.",
            "Remaining differences vs Colab Ultralytics 8.4.220: (1) OpenCV cv2.warpAffine/BGR2HSV quantization vs Pillow, and (2) Ultralytics automatic Albumentations (Blur, MedianBlur, ToGray, CLAHE at p=0.01) active in Colab.",
            "Direct Colab v8_transforms comparison on Ultralytics 8.4.220 is pending Colab execution (ultralytics is not installed in local .venv).",
        ],
        "representative_samples_selected": [
            {"stem": s, "tag": t} for s, t in rep_stems
        ],
        "fliplr_preview_files": fliplr_files,
        "e1_preview_files": e1_files,
        "dropped_examples": dropped_examples[:20],
        "worst_inflation_examples": sorted(
            worst_inflation_examples, key=lambda x: x["inflation_vs_scaled"], reverse=True
        )[:10],
    }

    json_path = output_dir / "e1_preview_validation_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    md_lines = [
        "# E1 Conventional Augmentation Preview & Bounding-Box Validation Report",
        "",
        f"- **Config:** `{config_rel}`",
        f"- **Dataset Accounting (Frozen Train):** `{len(manifest_rows)}` total images = `{len(unique_defect_stems)}` with target defects + `{len(unique_empty_stems)}` `good`-only empty-label negative images; `{unique_target_boxes}` target bounding boxes",
        f"- **Stress-Test Scope:** `{num_stress_epochs}` deterministic epochs x `{len(manifest_rows)}` images = `{total_aug_image_passes}` image passes (`{empty_label_image_passes}` empty-label passes) and `{total_boxes_tested}` box transforms",
        f"- **Horizontal Flip (`fliplr: {aug_cfg.fliplr}`):** Retained (E0 parity + valid solder morphology; reversed PCB silkscreen numerals acknowledged)",
        f"- **Invalid normalized coordinates:** `{invalid_norm_count}`",
        f"- **Clipped boxes:** `{clipped_count}` / `{total_boxes_tested}`",
        f"- **Dropped by Ultralytics `box_candidates`:** `{dropped_by_ultralytics}` / `{total_boxes_tested}` (Retention: `{report['summary']['box_retention_rate']*100:.2f}%`)",
        "",
        "## Per-Class Transformation Summary (5-Epoch Audit)",
        "| Class | Boxes Tested | Clipped | Dropped | Min W (px) | Min H (px) | Min Area (px^2) | Mean Inflation | Max Inflation | Arithmetic Mean IoU | Min IoU |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cname in ("exc_solder", "spike", "poor_solder"):
        if cname in per_class_summary:
            cs = per_class_summary[cname]
            md_lines.append(
                f"| `{cname}` | {cs['total_boxes_tested']} | {cs['clipped_count']} | "
                f"{cs['dropped_by_ultralytics']} | {cs['min_new_w_px']:.2f} | {cs['min_new_h_px']:.2f} | "
                f"{cs['min_clipped_area_px']:.2f} | {cs['mean_area_inflation']:.4f}x | {cs['max_area_inflation']:.4f}x | "
                f"{cs['mean_equivalent_box_iou']:.4f} | {cs['min_equivalent_box_iou']:.4f} |"
            )

    md_lines.extend([
        "",
        "## Ultralytics 8.4.220 Pipeline Equivalence Notes",
        "- Local Pillow implementation matches Ultralytics `RandomPerspective` center-pivot affine math, `(114, 114, 114)` padding, 4-corner bbox projection + `box_candidates(wh_thr=2, ar_thr=100, area_thr=0.10)`, `RandomHSV` additive hue shift + `lut_sat[0]=0`, and `RandomFlip` horizontal mirror.",
        "- Unverified locally (`ultralytics` not installed in `.venv`): exact pixel rounding of OpenCV `cv2.warpAffine`/`BGR2HSV` and Ultralytics' automatic Colab `Albumentations(p=0.01)` (`Blur`, `MedianBlur`, `ToGray`, `CLAHE`).",
    ])

    md_path = output_dir / "e1_preview_validation_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run E1 augmentation preview & bbox audit on Train split.")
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
        default=PROJECT_ROOT / "outputs" / "preprocessing" / "soldef" / "e1_aug_preview",
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = run_e1_preview_and_audit(
        config_path=args.config,
        data_dir=args.data_dir,
        train_manifest_csv=args.train_manifest,
        output_dir=args.output_dir,
        num_stress_epochs=args.epochs,
        seed=args.seed,
    )
    print(json.dumps(report["summary"], indent=2))
    print("\nPer-class stats:")
    print(json.dumps(report["per_class_stats"], indent=2))
    print(f"\nGenerated {len(report['fliplr_preview_files'])} fliplr panels and {len(report['e1_preview_files'])} E1 panels.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
