#!/usr/bin/env python3
"""Isolated evaluation script for the held-out real-only test split.

STRICT QUARANTINE PROTOCOL:
- This script is isolated from the training workflow.
- Must only be executed on an explicitly selected final checkpoint (best.pt).
- Must NEVER be called iteratively during training or hyperparameter tuning.
- Applies the optimal confidence threshold pre-selected strictly on validation data.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

# Ensure repository root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.validation.detector_dataset_validator import DetectorDatasetValidator
from src.models.baseline_config import BaselineExperimentConfig


AP_EVAL_CONF = 0.001
STANDARD_NMS_IOU = 0.7
MATCHING_IOU_THRESHOLD = 0.50
STANDARD_MAX_DET = 300
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def compute_iou_xyxy(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Compute Intersection over Union between two xyxy boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union_area = area_a + area_b - inter_area
    return (inter_area / union_area) if union_area > 0.0 else 0.0


def load_yolo_gt_boxes(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    """Load YOLO normalized labels as (class_id, x1, y1, x2, y2) in [0, 1] coordinates."""
    if not label_path.is_file():
        return []
    boxes: list[tuple[int, float, float, float, float]] = []
    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        xc, yc, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        boxes.append((cls_id, xc - w / 2.0, yc - h / 2.0, xc + w / 2.0, yc + h / 2.0))
    return boxes


def evaluate_operating_point_iou50(
    predictions_by_stem: dict[str, list[tuple[int, float, float, float, float, float]]],
    ground_truth_by_stem: dict[str, list[tuple[int, float, float, float, float]]],
    class_names: dict[int, str],
    iou_threshold: float = MATCHING_IOU_THRESHOLD,
    conf_threshold: float = 0.25,
) -> dict[str, Any]:
    """Compute exact per-class, macro, and micro P/R/F1 at a fixed threshold using greedy IoU matching."""
    counts: dict[int, dict[str, int]] = {
        cid: {"tp": 0, "fp": 0, "fn": 0, "support": 0} for cid in class_names
    }

    all_stems = sorted(set(ground_truth_by_stem.keys()) | set(predictions_by_stem.keys()))
    for stem in all_stems:
        gt_all = ground_truth_by_stem.get(stem, [])
        pred_all = predictions_by_stem.get(stem, [])

        for cid in class_names:
            gt_cls = [b[1:] for b in gt_all if b[0] == cid]
            pred_cls = sorted(
                [p for p in pred_all if p[0] == cid and p[1] >= conf_threshold],
                key=lambda item: item[1],
                reverse=True,
            )
            counts[cid]["support"] += len(gt_cls)
            matched_gt: set[int] = set()

            for _cls, _conf, x1, y1, x2, y2 in pred_cls:
                best_iou = 0.0
                best_idx = -1
                for idx, gt_box in enumerate(gt_cls):
                    if idx in matched_gt:
                        continue
                    iou = compute_iou_xyxy((x1, y1, x2, y2), gt_box)
                    if iou >= iou_threshold and iou > best_iou:
                        best_iou = iou
                        best_idx = idx
                if best_idx >= 0:
                    matched_gt.add(best_idx)
                    counts[cid]["tp"] += 1
                else:
                    counts[cid]["fp"] += 1

            counts[cid]["fn"] += len(gt_cls) - len(matched_gt)

    per_class: dict[str, dict[str, Any]] = {}
    p_list: list[float] = []
    r_list: list[float] = []
    f1_list: list[float] = []
    total_tp = 0
    total_fp = 0
    total_fn = 0

    for cid, cname in class_names.items():
        tp = counts[cid]["tp"]
        fp = counts[cid]["fp"]
        fn = counts[cid]["fn"]
        support = counts[cid]["support"]
        total_tp += tp
        total_fp += fp
        total_fn += fn

        p = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        r = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
        p_list.append(p)
        r_list.append(r)
        f1_list.append(f1)

        per_class[cname] = {
            "class_id": cid,
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "support_instances": support,
        }

    n_cls = len(class_names) or 1
    macro_p = sum(p_list) / n_cls
    macro_r = sum(r_list) / n_cls
    macro_f1 = sum(f1_list) / n_cls

    micro_p = (total_tp / (total_tp + total_fp)) if (total_tp + total_fp) > 0 else 0.0
    micro_r = (total_tp / (total_tp + total_fn)) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = (2.0 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0

    return {
        "per_class": per_class,
        "macro": {
            "precision": round(macro_p, 4),
            "recall": round(macro_r, 4),
            "f1": round(macro_f1, 4),
        },
        "micro": {
            "precision": round(micro_p, 4),
            "recall": round(micro_r, 4),
            "f1": round(micro_f1, 4),
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
        },
    }


def _extract_max_f1_threshold(ap_results: Any) -> float | None:
    """Best-effort extraction of Ultralytics' F1-maximizing confidence threshold from Pass 1."""
    try:
        box = ap_results.box
        curves = getattr(box, "curves_results", None)
        if curves and len(curves) > 0:
            f1_curve = curves[0]  # F1-Confidence curve: [px_grid, y_per_class, ...]
            x_grid = f1_curve[0]
            y_vals = f1_curve[1]
            if len(y_vals) > 0:
                mean_f1_curve = y_vals.mean(axis=0) if hasattr(y_vals, "mean") else y_vals[0]
                best_idx = int(mean_f1_curve.argmax())
                return round(float(x_grid[best_idx]), 4)
    except Exception:
        pass
    return None


def run_dual_pass_evaluation(
    model: Any,
    eval_yaml_path: Path,
    split_imgs: Path,
    split_labels_dir: Path,
    config: BaselineExperimentConfig,
    eval_split: str,
    conf_threshold: float,
    device: str,
    output_dir: Path,
) -> dict[str, Any]:
    """Execute Pass 1 (conf=0.001 AP/mAP) and Pass 2 (fixed conf=0.25, IoU=0.50 P/R/F1)."""
    # Pass 1: Full-spectrum AP/mAP evaluation
    ap_results = model.val(
        data=str(eval_yaml_path),
        split="val",
        imgsz=config.schedule.image_size,
        conf=AP_EVAL_CONF,
        iou=STANDARD_NMS_IOU,
        max_det=STANDARD_MAX_DET,
        classes=None,
        agnostic_nms=False,
        augment=False,
        half=False,
        rect=False,
        device=device,
        plots=False,
        project=str(output_dir.parent),
        name=f"{eval_split}_evaluation_ap",
        exist_ok=True,
    )

    map50 = float(ap_results.box.map50) if hasattr(ap_results, "box") else 0.0
    map50_95 = float(ap_results.box.map) if hasattr(ap_results, "box") else 0.0
    max_f1_mp = float(ap_results.box.mp) if hasattr(ap_results, "box") else 0.0
    max_f1_mr = float(ap_results.box.mr) if hasattr(ap_results, "box") else 0.0
    max_f1_val = (2.0 * max_f1_mp * max_f1_mr / (max_f1_mp + max_f1_mr)) if (max_f1_mp + max_f1_mr) > 0 else 0.0
    max_f1_conf = _extract_max_f1_threshold(ap_results)

    ap50_arr = getattr(ap_results.box, "ap50", None) if hasattr(ap_results, "box") else None
    ap_arr = getattr(ap_results.box, "maps", None) if hasattr(ap_results, "box") else None

    # Pass 2: Fixed operating-point evaluation at conf_threshold (e.g. 0.25) with IoU=0.50
    pred_results = model.predict(
        source=str(split_imgs),
        imgsz=config.schedule.image_size,
        conf=conf_threshold,
        iou=STANDARD_NMS_IOU,
        max_det=STANDARD_MAX_DET,
        classes=None,
        agnostic_nms=False,
        augment=False,
        half=False,
        rect=False,
        device=device,
        verbose=False,
    )

    predictions_by_stem: dict[str, list[tuple[int, float, float, float, float, float]]] = {}
    for res in pred_results:
        stem = Path(res.path).stem
        preds: list[tuple[int, float, float, float, float, float]] = []
        boxes = getattr(res, "boxes", None)
        if boxes is not None and len(boxes) > 0:
            cls_list = boxes.cls.tolist()
            conf_list = boxes.conf.tolist()
            xyxyn_list = boxes.xyxyn.tolist()
            for cid_f, c_score, coords in zip(cls_list, conf_list, xyxyn_list):
                preds.append((int(cid_f), float(c_score), float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3])))
        predictions_by_stem[stem] = preds

    ground_truth_by_stem: dict[str, list[tuple[int, float, float, float, float]]] = {}
    for img_path in sorted(split_imgs.glob("*")):
        if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTENSIONS:
            ground_truth_by_stem[img_path.stem] = load_yolo_gt_boxes(split_labels_dir / f"{img_path.stem}.txt")

    op_metrics = evaluate_operating_point_iou50(
        predictions_by_stem=predictions_by_stem,
        ground_truth_by_stem=ground_truth_by_stem,
        class_names=config.model.names,
        iou_threshold=MATCHING_IOU_THRESHOLD,
        conf_threshold=conf_threshold,
    )

    classes_report: dict[str, dict[str, Any]] = {}
    for cid, cname in config.model.names.items():
        c_ap50 = float(ap50_arr[cid]) if ap50_arr is not None and len(ap50_arr) > cid else 0.0
        c_ap = float(ap_arr[cid]) if ap_arr is not None and len(ap_arr) > cid else 0.0
        c_op = op_metrics["per_class"][cname]
        caveat = None
        if cname == "poor_solder":
            caveat = (
                f"Small sample minority class ({c_op['support_instances']} instances in {eval_split}); "
                "metrics are exploratory and subject to high variance."
            )
        classes_report[cname] = {
            "class_id": cid,
            "class_name": cname,
            "ap50": round(c_ap50, 4),
            "ap50_95": round(c_ap, 4),
            "precision_at_025": c_op["precision"],
            "recall_at_025": c_op["recall"],
            "f1_at_025": c_op["f1"],
            "tp": c_op["tp"],
            "fp": c_op["fp"],
            "fn": c_op["fn"],
            "support_instances": c_op["support_instances"],
            "statistical_caveat": caveat,
        }

    return {
        "experiment_name": config.experiment_name,
        "split_evaluated": eval_split,
        "evaluation_protocol": {
            "ap_pass_conf": AP_EVAL_CONF,
            "operating_point_conf": round(conf_threshold, 4),
            "nms_iou": STANDARD_NMS_IOU,
            "matching_iou": MATCHING_IOU_THRESHOLD,
            "image_size": config.schedule.image_size,
            "max_det": STANDARD_MAX_DET,
            "classes_filter": None,
            "agnostic_nms": False,
            "augment": False,
            "half": False,
            "rect": False,
        },
        "map50": round(map50, 4),
        "map50_95": round(map50_95, 4),
        "macro_precision_at_025": op_metrics["macro"]["precision"],
        "macro_recall_at_025": op_metrics["macro"]["recall"],
        "macro_f1_at_025": op_metrics["macro"]["f1"],
        "macro_avg": {
            "precision_at_025": op_metrics["macro"]["precision"],
            "recall_at_025": op_metrics["macro"]["recall"],
            "f1_at_025": op_metrics["macro"]["f1"],
        },
        "micro_avg": {
            "precision_at_025": op_metrics["micro"]["precision"],
            "recall_at_025": op_metrics["micro"]["recall"],
            "f1_at_025": op_metrics["micro"]["f1"],
            "tp": op_metrics["micro"]["tp"],
            "fp": op_metrics["micro"]["fp"],
            "fn": op_metrics["micro"]["fn"],
        },
        "ultralytics_max_f1_operating_point": {
            "confidence_threshold": max_f1_conf,
            "precision": round(max_f1_mp, 4),
            "recall": round(max_f1_mr, 4),
            "f1": round(max_f1_val, 4),
            "note": "Reference only from Pass 1 (conf=0.001); NOT fixed at 0.25.",
        },
        "classes": classes_report,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate trained YOLOv8 checkpoint on the quarantined SolDef test split."
    )
    parser.add_argument(
        "--weights",
        type=Path,
        required=True,
        help="Path to trained checkpoint (e.g. best.pt).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "soldef_baseline_yolov8s.yaml",
        help="Path to baseline experiment configuration.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Override path to preprocessed detector dataset root.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Destination directory for evaluation artifacts.",
    )
    parser.add_argument(
        "--conf-threshold",
        type=float,
        default=0.25,
        help="Confidence threshold pre-selected on validation split.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="0",
        help="Compute device for evaluation (e.g. '0', 'cpu').",
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=["val", "test"],
        required=True,
        help="Dataset split to evaluate ('val' or 'test'; required to prevent accidental held-out test runs).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    eval_split = args.split
    split_title = "VALIDATION SPLIT" if eval_split == "val" else "HELD-OUT TEST SPLIT"

    print("=" * 75)
    print(f"SOLDEF_AI {split_title} EVALUATION (ISOLATED ENTRY POINT)")
    print("=" * 75)
    print(f"Checkpoint Weights:     {args.weights}")
    print(f"Confidence Threshold:   {args.conf_threshold} (Frozen from Validation)")
    print(f"Target Split:           {eval_split}")
    print("-" * 75)

    if not args.weights.is_file():
        print(f"[ERROR] Checkpoint weights file not found: {args.weights}", file=sys.stderr)
        return 1

    # Load configuration
    config = BaselineExperimentConfig.load(args.config)
    data_dir = (PROJECT_ROOT / config.data_dir).resolve() if not Path(config.data_dir).is_absolute() else Path(config.data_dir)
    if args.data_dir:
        data_dir = Path(args.data_dir).resolve()

    output_dir = args.output_dir if args.output_dir else args.weights.parent.parent / "metrics"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Preflight check on target split
    validator = DetectorDatasetValidator(data_root=data_dir)
    split_report = validator.validate(splits=[eval_split])
    if not split_report.is_valid:
        print(f"[ERROR] {eval_split} split failed integrity check:", file=sys.stderr)
        for err in split_report.critical_errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    s_stats = split_report.splits[eval_split]
    print(f"[{eval_split.upper()} SPLIT OK] {s_stats.image_count} images, {s_stats.target_box_count} target annotations verified.")

    # Generate temporary single-split yaml for Ultralytics
    # Note: Ultralytics check_det_dataset schema validation strictly requires both 'train' and 'val' keys
    eval_yaml_path = output_dir / f"{eval_split}_eval_dataset.yaml"
    split_imgs = (data_dir / eval_split / "images").as_posix()
    eval_yaml_lines = [
        f"path: {data_dir.as_posix()}",
        f"train: {split_imgs}",  # Schema placeholder: satisfies Ultralytics check_det_dataset requirement
        f"val: {split_imgs}",    # Evaluation target: evaluated strictly on requested split
        f"test: {split_imgs}",
        f"nc: {config.model.num_classes}",
        "names:",
    ]
    for cid, cname in config.model.names.items():
        eval_yaml_lines.append(f"  {cid}: {cname}")
    eval_yaml_path.write_text("\n".join(eval_yaml_lines), encoding="utf-8")

    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] Ultralytics is not installed. Please install: pip install ultralytics", file=sys.stderr)
        return 1

    print(f"[EVALUATION] Loading model and running dual-pass evaluation on {eval_split} split...")
    model = YOLO(str(args.weights))
    split_labels_dir = data_dir / eval_split / "labels"
    report = run_dual_pass_evaluation(
        model=model,
        eval_yaml_path=eval_yaml_path,
        split_imgs=data_dir / eval_split / "images",
        split_labels_dir=split_labels_dir,
        config=config,
        eval_split=eval_split,
        conf_threshold=args.conf_threshold,
        device=args.device,
        output_dir=output_dir,
    )

    metrics_json_path = output_dir / f"{eval_split}_metrics.json"
    metrics_json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    metrics_csv_path = output_dir / f"{eval_split}_per_class_metrics.csv"
    fieldnames = [
        "class_id",
        "class_name",
        "ap50",
        "ap50_95",
        "precision_at_025",
        "recall_at_025",
        "f1_at_025",
        "tp",
        "fp",
        "fn",
        "support_instances",
        "statistical_caveat",
    ]
    with open(metrics_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for c_dict in report["classes"].values():
            writer.writerow(c_dict)

    print("-" * 75)
    print(f"[{eval_split.upper()} EVALUATION COMPLETE] Results exported to: {output_dir}")
    print(f"  Pass 1 (conf={AP_EVAL_CONF}, full PR): mAP@0.50={report['map50']:.4f}, mAP@0.50:0.95={report['map50_95']:.4f}")
    print(
        f"  Pass 2 (conf={args.conf_threshold}, IoU={MATCHING_IOU_THRESHOLD:.2f}, Macro): "
        f"P={report['macro_precision_at_025']:.4f}, R={report['macro_recall_at_025']:.4f}, F1={report['macro_f1_at_025']:.4f}"
    )
    micro = report["micro_avg"]
    print(
        f"  Pass 2 (conf={args.conf_threshold}, IoU={MATCHING_IOU_THRESHOLD:.2f}, Micro): "
        f"P={micro['precision_at_025']:.4f}, R={micro['recall_at_025']:.4f}, F1={micro['f1_at_025']:.4f} "
        f"(TP={micro['tp']}, FP={micro['fp']}, FN={micro['fn']})"
    )
    print("  Per-Class Breakdown:")
    for cname, cm in report["classes"].items():
        print(
            f"    - {cname:12s} (n={cm['support_instances']:2d}): "
            f"P@0.25={cm['precision_at_025']:.4f}, R@0.25={cm['recall_at_025']:.4f}, F1@0.25={cm['f1_at_025']:.4f}, "
            f"mAP50={cm['ap50']:.4f}, mAP50-95={cm['ap50_95']:.4f}"
        )
    print("=" * 75)
    return 0


if __name__ == "__main__":
    sys.exit(main())
