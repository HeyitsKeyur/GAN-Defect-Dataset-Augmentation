"""Unit tests for Phase 5 Stage H (E1) conventional augmentation configuration and preview."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import random

from PIL import Image

from scripts.preview_e1_augmentation import run_e1_preview_and_audit
from src.data.preprocessing.e1_augmentation_preview import (
    YoloBox,
    apply_e1_augmentation,
    apply_hsv_gain,
    sample_ultralytics_params,
)
from src.models.baseline_config import BaselineAugmentationConfig, BaselineExperimentConfig


def test_e1_config_preserves_e0_controls_and_applies_expanded_aug() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    e0_cfg = BaselineExperimentConfig.load(repo_root / "configs" / "soldef_baseline_yolov8s.yaml")
    e1_cfg = BaselineExperimentConfig.load(repo_root / "configs" / "soldef_e1_conventional_aug_yolov8s.yaml")

    assert e1_cfg.experiment_name == "e1_conventional_aug"
    assert e1_cfg.output_dir != e0_cfg.output_dir
    assert e1_cfg.data_dir == e0_cfg.data_dir
    assert e1_cfg.split_manifest_dir == e0_cfg.split_manifest_dir

    # Model and schedule controls must remain identical to E0
    assert e1_cfg.model == e0_cfg.model
    assert e1_cfg.schedule == e0_cfg.schedule

    # Expanded E1 augmentation targets
    assert e1_cfg.augmentation.degrees == 8.0
    assert e1_cfg.augmentation.translate == 0.1
    assert e1_cfg.augmentation.scale == 0.2
    assert e1_cfg.augmentation.hsv_h == 0.015
    assert e1_cfg.augmentation.hsv_s == 0.5
    assert e1_cfg.augmentation.hsv_v == 0.35

    # Composite / physically invalid augmentations stay disabled
    assert e1_cfg.augmentation.flipud == 0.0
    assert e1_cfg.augmentation.shear == 0.0
    assert e1_cfg.augmentation.perspective == 0.0
    assert e1_cfg.augmentation.mosaic == 0.0
    assert e1_cfg.augmentation.mixup == 0.0
    assert e1_cfg.augmentation.copy_paste == 0.0
    assert e1_cfg.augmentation.erasing == 0.0


def test_horizontal_flip_transforms_box_exact() -> None:
    img = Image.new("RGB", (640, 640), color=(100, 120, 140))
    box = YoloBox(class_id=1, cx=0.25, cy=0.50, w=0.10, h=0.20)
    aug_cfg = BaselineAugmentationConfig(degrees=0.0, translate=0.0, scale=0.0, fliplr=1.0)
    params = sample_ultralytics_params(aug_cfg, random.Random(0), force_fliplr=True, force_zero_geom=True)

    res = apply_e1_augmentation(img, [box], params, stem="flip_test")
    assert len(res.box_audits) == 1
    audit = res.box_audits[0]
    cx, cy, w, h = audit.normalized_yolo
    assert abs(cx - 0.75) < 1e-5
    assert abs(cy - 0.50) < 1e-5
    assert abs(w - 0.10) < 1e-5
    assert abs(h - 0.20) < 1e-5
    assert audit.norm_coords_valid
    assert audit.passes_ultralytics_filter


def test_rotation_scales_and_clips_boxes_validly() -> None:
    img = Image.new("RGB", (640, 640), color=(80, 90, 100))
    # Tall narrow spike near left boundary
    spike = YoloBox(class_id=1, cx=0.05, cy=0.50, w=0.04, h=0.12)
    aug_cfg = BaselineAugmentationConfig(degrees=8.0, translate=0.10, scale=0.20, fliplr=0.5)
    params = sample_ultralytics_params(aug_cfg, random.Random(7), force_fliplr=False)

    res = apply_e1_augmentation(img, [spike], params, stem="rot_test")
    assert res.augmented_image.size == (640, 640)
    audit = res.box_audits[0]
    assert audit.norm_coords_valid
    assert 0.0 <= audit.transformed_xyxy[0] <= audit.transformed_xyxy[2] <= 640.0
    assert 0.0 <= audit.transformed_xyxy[1] <= audit.transformed_xyxy[3] <= 640.0
    assert audit.area_inflation_vs_scaled >= 1.0


def test_hsv_gain_preserves_dimensions_and_achromatic_gray() -> None:
    img = Image.new("RGB", (64, 64), color=(120, 150, 180))
    out = apply_hsv_gain(img, h_gain=1.01, s_gain=1.3, v_gain=0.8)
    assert out.size == (64, 64)
    assert out.mode == "RGB"

    # Achromatic gray (114, 114, 114) must stay gray (lut_sat[0] = 0)
    gray = Image.new("RGB", (16, 16), color=(114, 114, 114))
    out_gray = apply_hsv_gain(gray, h_gain=1.015, s_gain=1.5, v_gain=1.0)
    r, g, b = out_gray.getpixel((0, 0))
    assert r == g == b == 114


def test_run_e1_preview_and_audit_on_mock_train_only(tmp_path: Path) -> None:
    data_dir = tmp_path / "detector"
    for split in ("train", "val", "test"):
        (data_dir / split / "images").mkdir(parents=True)
        (data_dir / split / "labels").mkdir(parents=True)

    manifest_csv = tmp_path / "train.csv"
    with open(manifest_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["stem", "group_id"])
        writer.writeheader()
        for idx, (cid, gid) in enumerate([(0, "CS6_C0805_C1"), (1, "CS1_R1206_specimen_01"), (2, "CS2_R0805_atomic_block")]):
            stem = f"mock_train_{idx}"
            Image.new("RGB", (640, 640), color=(114, 114, 114)).save(data_dir / "train" / "images" / f"{stem}.jpg")
            (data_dir / "train" / "labels" / f"{stem}.txt").write_text(f"{cid} 0.5 0.5 0.06 0.12\n", encoding="utf-8")
            writer.writerow({"stem": stem, "group_id": gid})
        # Empty negative image
        Image.new("RGB", (640, 640), color=(114, 114, 114)).save(data_dir / "train" / "images" / "mock_neg.jpg")
        (data_dir / "train" / "labels" / "mock_neg.txt").write_text("", encoding="utf-8")
        writer.writerow({"stem": "mock_neg", "group_id": "CS1_R0805_specimen_02"})

    cfg_path = tmp_path / "e1.yaml"
    BaselineExperimentConfig(
        experiment_name="e1_test",
        augmentation=BaselineAugmentationConfig(degrees=8.0, translate=0.1, scale=0.2, hsv_s=0.5, hsv_v=0.35),
    ).save_yaml(cfg_path)

    out_dir = tmp_path / "preview_out"
    report = run_e1_preview_and_audit(
        config_path=cfg_path,
        data_dir=data_dir,
        train_manifest_csv=manifest_csv,
        output_dir=out_dir,
        num_stress_epochs=2,
        seed=42,
    )

    assert report["dataset_accounting"]["unique_train_images"] == 4
    assert report["dataset_accounting"]["unique_images_with_target_defects"] == 3
    assert report["dataset_accounting"]["unique_empty_label_images_good_only"] == 1
    assert report["summary"]["total_augmented_image_passes"] == 8
    assert report["summary"]["empty_label_image_passes"] == 2
    assert report["summary"]["invalid_norm_coords"] == 0
    assert report["summary"]["box_retention_rate"] == 1.0
    assert "mean_equivalent_box_iou" in report["per_class_stats"]["spike"]
    assert 0.0 < report["per_class_stats"]["spike"]["mean_equivalent_box_iou"] <= 1.0
    assert (out_dir / "e1_preview_validation_report.json").is_file()
    assert (out_dir / "e1_preview_validation_report.md").is_file()


def test_colab_verify_helpers_hyp_and_pipeline_inspection() -> None:
    from scripts.verify_e1_ultralytics_colab import build_ultralytics_hyp_dict, inspect_ultralytics_pipeline

    repo_root = Path(__file__).resolve().parent.parent
    e1_cfg = BaselineExperimentConfig.load(repo_root / "configs" / "soldef_e1_conventional_aug_yolov8s.yaml")
    hyp = build_ultralytics_hyp_dict(e1_cfg)
    assert hyp["degrees"] == 8.0
    assert hyp["translate"] == 0.1
    assert hyp["scale"] == 0.2
    assert hyp["fliplr"] == 0.5
    assert hyp["mosaic"] == 0.0

    # Mock Compose + Albumentations object to test inspection cleanly on CPU
    class MockOp:
        def __init__(self, p: float, blur_limit: tuple[int, int] | None = None) -> None:
            self.p = p
            if blur_limit is not None:
                self.blur_limit = blur_limit

    class Blur(MockOp):
        pass

    class CLAHE(MockOp):
        pass

    class Albumentations:
        def __init__(self) -> None:
            class _AlbuCompose:
                transforms = [Blur(0.01, (3, 7)), CLAHE(0.01)]
            self.transform = _AlbuCompose()

    class RandomHSV:
        def __init__(self) -> None:
            self.hgain = 0.015
            self.sgain = 0.5
            self.vgain = 0.35

    class Compose:
        def __init__(self, transforms: list[object]) -> None:
            self.transforms = transforms

    class MockDataset:
        transforms = Compose([RandomHSV(), Albumentations()])

    info = inspect_ultralytics_pipeline(MockDataset())
    assert info["transform_count"] == 2
    assert info["albumentations_detected"] is True
    assert len(info["albumentations_ops"]) == 2
    assert info["albumentations_ops"][0]["name"] == "Blur"
    assert info["albumentations_ops"][0]["p"] == 0.01


def test_tensor_chw_to_pil_rgb_preserves_rgb_and_bgr_attr() -> None:
    from scripts.verify_e1_ultralytics_colab import (
        inspect_ultralytics_pipeline,
        tensor_chw_to_pil_rgb,
    )

    class _ArrayBuf:
        def __init__(self, width: int, height: int, rgb: tuple[int, int, int]) -> None:
            self._raw = bytes(rgb) * (width * height)
            self.__array_interface__ = {
                "shape": (height, width, 3),
                "strides": (width * 3, 3, 1),
                "typestr": "|u1",
                "data": self._raw,
                "version": 3,
            }

        def tobytes(self) -> bytes:
            return self._raw

        def astype(self, _dtype: str) -> "_ArrayBuf":
            return self

    class _FakeTensor:
        def permute(self, *_dims: int) -> "_FakeTensor":
            return self

        def cpu(self) -> "_FakeTensor":
            return self

        def numpy(self) -> _ArrayBuf:
            return _ArrayBuf(2, 2, (10, 40, 220))

    pil_img = tensor_chw_to_pil_rgb(_FakeTensor())
    assert pil_img.mode == "RGB"
    assert pil_img.size == (2, 2)
    assert pil_img.getpixel((0, 0)) == (10, 40, 220)

    class RandomFlip:
        p = 0.5
        direction = "horizontal"

    class Format:
        bgr = 0.0

    class Compose:
        def __init__(self, transforms: list[object]) -> None:
            self.transforms = transforms

    class MockDataset:
        transforms = Compose([RandomFlip(), Format()])

    info = inspect_ultralytics_pipeline(MockDataset())
    assert info["transform_count"] == 2
    assert info["pipeline_steps"][0]["name"] == "RandomFlip"
    assert info["pipeline_steps"][0]["attrs"]["p"] == 0.5
    assert info["pipeline_steps"][0]["attrs"]["direction"] == "horizontal"
    assert info["pipeline_steps"][1]["name"] == "Format"
    assert info["pipeline_steps"][1]["attrs"]["bgr"] == 0.0


def test_e1_config_parity_with_e0_and_eval_split_cli(tmp_path: Path) -> None:
    from src.models.baseline_config import BaselineExperimentConfig
    from scripts import evaluate_detector_test, train_detector_baseline

    repo_root = Path(__file__).resolve().parent.parent
    e0_cfg = BaselineExperimentConfig.load(repo_root / "configs" / "soldef_baseline_yolov8s.yaml")
    e1_cfg = BaselineExperimentConfig.load(repo_root / "configs" / "soldef_e1_conventional_aug_yolov8s.yaml")

    assert e0_cfg.model == e1_cfg.model
    assert e0_cfg.schedule == e1_cfg.schedule
    assert e0_cfg.data_dir == e1_cfg.data_dir
    assert e0_cfg.split_manifest_dir == e1_cfg.split_manifest_dir
    assert e1_cfg.experiment_name == "e1_conventional_aug"
    assert e1_cfg.output_dir != e0_cfg.output_dir
    assert e1_cfg.schedule.seed == 42
    assert e1_cfg.augmentation.mosaic == 0.0
    assert e1_cfg.augmentation.mixup == 0.0
    assert e1_cfg.augmentation.copy_paste == 0.0
    assert e1_cfg.augmentation.erasing == 0.0

    # Verify evaluate_detector_test --split is mandatory and supports both val and test
    import sys
    import pytest
    old_argv = sys.argv
    try:
        sys.argv = ["evaluate_detector_test.py", "--weights", "best.pt"]
        with pytest.raises(SystemExit):
            evaluate_detector_test.parse_args()

        sys.argv = ["evaluate_detector_test.py", "--weights", "best.pt", "--split", "val"]
        parsed_val = evaluate_detector_test.parse_args()
        assert parsed_val.split == "val"

        sys.argv = ["evaluate_detector_test.py", "--weights", "best.pt", "--split", "test"]
        parsed_test = evaluate_detector_test.parse_args()
        assert parsed_test.split == "test"
    finally:
        sys.argv = old_argv

    # Verify dry-run records config_sha256 in metadata/environment.json
    dry_out = tmp_path / "e1_dry"
    try:
        sys.argv = [
            "train_detector_baseline.py",
            "--config",
            str(repo_root / "configs" / "soldef_e1_conventional_aug_yolov8s.yaml"),
            "--output-dir",
            str(dry_out),
            "--dry-run",
        ]
        rc = train_detector_baseline.main()
        assert rc == 0
    finally:
        sys.argv = old_argv

    env_files = list(dry_out.glob("run_*/metadata/environment.json"))
    assert len(env_files) == 1
    import json
    env_meta = json.loads(env_files[0].read_text(encoding="utf-8"))
    assert "config_hash" in env_meta
    assert len(env_meta["config_hash"]["resolved_json_sha256"]) == 64
    assert len(env_meta["config_hash"]["source_yaml_sha256"]) == 64


def test_dual_pass_evaluation_ap_and_fixed_operating_point(tmp_path: Path) -> None:
    from scripts.evaluate_detector_test import (
        AP_EVAL_CONF,
        MATCHING_IOU_THRESHOLD,
        STANDARD_NMS_IOU,
        run_dual_pass_evaluation,
    )
    from src.models.baseline_config import BaselineExperimentConfig

    repo_root = Path(__file__).resolve().parent.parent
    cfg = BaselineExperimentConfig.load(repo_root / "configs" / "soldef_e1_conventional_aug_yolov8s.yaml")

    imgs_dir = tmp_path / "val" / "images"
    labels_dir = tmp_path / "val" / "labels"
    imgs_dir.mkdir(parents=True)
    labels_dir.mkdir(parents=True)
    (imgs_dir / "img1.jpg").write_bytes(b"fake")
    (imgs_dir / "img2.jpg").write_bytes(b"fake")
    # img1: exc_solder (0) + spike (1); img2: poor_solder (2)
    (labels_dir / "img1.txt").write_text("0 0.5 0.5 0.2 0.2\n1 0.2 0.2 0.1 0.1\n", encoding="utf-8")
    (labels_dir / "img2.txt").write_text("2 0.7 0.7 0.2 0.2\n", encoding="utf-8")

    class _FakeTensorList:
        def __init__(self, data: list[Any]) -> None:
            self._data = data

        def tolist(self) -> list[Any]:
            return self._data

    class _FakeBoxes:
        def __init__(self, rows: list[tuple[int, float, list[float]]]) -> None:
            self.cls = _FakeTensorList([r[0] for r in rows])
            self.conf = _FakeTensorList([r[1] for r in rows])
            self.xyxyn = _FakeTensorList([r[2] for r in rows])

        def __len__(self) -> int:
            return len(self.cls._data)

    class _FakePredResult:
        def __init__(self, path: Path, rows: list[tuple[int, float, list[float]]]) -> None:
            self.path = str(path)
            self.boxes = _FakeBoxes(rows)

    class _FakeBoxMetrics:
        map50 = 0.801
        map = 0.560
        mp = 0.99  # Deliberately distinct from fixed-threshold P@0.25
        mr = 0.99  # Deliberately distinct from fixed-threshold R@0.25
        ap50 = [0.90, 0.70, 0.80]
        maps = [0.65, 0.45, 0.58]

    class _FakeValResult:
        box = _FakeBoxMetrics()

    class _FakeModel:
        def __init__(self) -> None:
            self.val_calls: list[dict[str, Any]] = []
            self.predict_calls: list[dict[str, Any]] = []

        def val(self, **kwargs: Any) -> _FakeValResult:
            self.val_calls.append(kwargs)
            return _FakeValResult()

        def predict(self, **kwargs: Any) -> list[_FakePredResult]:
            self.predict_calls.append(kwargs)
            # img1: 1 TP exc_solder, 1 FP exc_solder (low IoU), 0 spike (1 FN)
            # img2: 1 TP poor_solder
            return [
                _FakePredResult(
                    imgs_dir / "img1.jpg",
                    [
                        (0, 0.80, [0.4, 0.4, 0.6, 0.6]),
                        (0, 0.30, [0.0, 0.0, 0.1, 0.1]),
                    ],
                ),
                _FakePredResult(
                    imgs_dir / "img2.jpg",
                    [
                        (2, 0.60, [0.6, 0.6, 0.8, 0.8]),
                    ],
                ),
            ]

    fake_model = _FakeModel()
    out_dir = tmp_path / "metrics"
    out_dir.mkdir(parents=True)

    report = run_dual_pass_evaluation(
        model=fake_model,
        eval_yaml_path=tmp_path / "val_eval_dataset.yaml",
        split_imgs=imgs_dir,
        split_labels_dir=labels_dir,
        config=cfg,
        eval_split="val",
        conf_threshold=0.25,
        device="cpu",
        output_dir=out_dir,
    )

    # 1. Pass 1 uses conf=0.001, standardized iou=0.7, rect=False
    assert len(fake_model.val_calls) == 1
    assert fake_model.val_calls[0]["conf"] == AP_EVAL_CONF == 0.001
    assert fake_model.val_calls[0]["iou"] == STANDARD_NMS_IOU == 0.7
    assert fake_model.val_calls[0]["rect"] is False

    # 2. Pass 2 uses conf=0.25, standardized iou=0.7, rect=False
    assert len(fake_model.predict_calls) == 1
    assert fake_model.predict_calls[0]["conf"] == 0.25
    assert fake_model.predict_calls[0]["iou"] == STANDARD_NMS_IOU == 0.7
    assert fake_model.predict_calls[0]["rect"] is False
    for key in ("max_det", "classes", "agnostic_nms", "augment", "half", "rect", "iou", "imgsz"):
        assert fake_model.val_calls[0][key] == fake_model.predict_calls[0][key]

    # 3. AP/mAP from Pass 1; P/R/F1 from Pass 2 (IoU=0.50), NOT Pass 1 max-F1 (0.99)
    assert report["map50"] == 0.801
    assert report["map50_95"] == 0.56
    assert report["macro_precision_at_025"] == 0.5
    assert report["macro_recall_at_025"] == 0.6667
    assert report["evaluation_protocol"]["matching_iou"] == MATCHING_IOU_THRESHOLD == 0.50
    assert "optimal_confidence_threshold" not in report
    assert report["ultralytics_max_f1_operating_point"]["precision"] == 0.99

    # 4. Per-class mapping & macro/micro averages:
    # exc_solder: TP=1, FP=1, FN=0 -> P=0.5, R=1.0, F1=0.6667
    # spike:      TP=0, FP=0, FN=1 -> P=0.0, R=0.0, F1=0.0
    # poor_solder:TP=1, FP=0, FN=0 -> P=1.0, R=1.0, F1=1.0
    assert report["classes"]["exc_solder"]["precision_at_025"] == 0.5
    assert report["classes"]["exc_solder"]["recall_at_025"] == 1.0
    assert report["classes"]["exc_solder"]["ap50"] == 0.9
    assert report["classes"]["spike"]["recall_at_025"] == 0.0
    assert report["classes"]["spike"]["fn"] == 1
    assert report["classes"]["poor_solder"]["f1_at_025"] == 1.0
    assert report["macro_avg"]["precision_at_025"] == 0.5
    assert report["macro_avg"]["recall_at_025"] == 0.6667
    # Micro: TP=2, FP=1, FN=1 -> P=2/3=0.6667, R=2/3=0.6667, F1=0.6667
    assert report["micro_avg"]["tp"] == 2
    assert report["micro_avg"]["fp"] == 1
    assert report["micro_avg"]["fn"] == 1
    assert report["micro_avg"]["precision_at_025"] == 0.6667


def test_operating_point_iou50_edge_cases() -> None:
    from scripts.evaluate_detector_test import compute_iou_xyxy, evaluate_operating_point_iou50

    class_names = {0: "exc_solder", 1: "spike", 2: "poor_solder"}

    # 1. Exact IoU == 0.50 check:
    # GT [0.0, 0.0, 0.2, 0.2] (area=0.04) vs Pred [0.0, 0.0, 0.2, 0.1] (area=0.02, inter=0.02, union=0.04 -> IoU=0.50)
    assert compute_iou_xyxy((0.0, 0.0, 0.2, 0.2), (0.0, 0.0, 0.2, 0.1)) == 0.5

    # 2. Duplicate/competing predictions, empty-label image FPs, exact conf=0.25, exact IoU=0.50:
    gt = {
        "dup_img": [(0, 0.1, 0.1, 0.3, 0.3)],
        "compete_img": [(1, 0.0, 0.0, 0.2, 0.2), (1, 0.5, 0.5, 0.7, 0.7)],
        "empty_img": [],
        "boundary_img": [(2, 0.0, 0.0, 0.2, 0.2)],
    }
    preds = {
        # Duplicate detections on 1 GT -> 1 TP, 1 FP
        "dup_img": [
            (0, 0.90, 0.1, 0.1, 0.3, 0.3),
            (0, 0.70, 0.1, 0.1, 0.3, 0.3),
        ],
        # Competing detections: higher conf (0.80) has IoU=0.50 on GT#0, lower conf (0.60) has IoU=1.0 on GT#0 -> 0.80 wins GT#0, 0.60 becomes FP, GT#1 is FN
        "compete_img": [
            (1, 0.80, 0.0, 0.0, 0.2, 0.1),
            (1, 0.60, 0.0, 0.0, 0.2, 0.2),
        ],
        # Empty-label image with false positive predictions
        "empty_img": [
            (0, 0.50, 0.4, 0.4, 0.6, 0.6),
            (2, 0.30, 0.2, 0.2, 0.3, 0.3),
        ],
        # Confidence boundary: 0.2499 must be excluded, 0.25 exact with IoU=0.50 must match as TP
        "boundary_img": [
            (2, 0.2499, 0.0, 0.0, 0.2, 0.2),
            (2, 0.25, 0.0, 0.0, 0.2, 0.1),
        ],
    }

    res = evaluate_operating_point_iou50(preds, gt, class_names, iou_threshold=0.50, conf_threshold=0.25)

    # exc_solder: dup_img (1 TP, 1 FP) + empty_img (1 FP) -> TP=1, FP=2, FN=0
    assert res["per_class"]["exc_solder"]["tp"] == 1
    assert res["per_class"]["exc_solder"]["fp"] == 2
    assert res["per_class"]["exc_solder"]["fn"] == 0

    # spike: compete_img (1 TP, 1 FP, 1 FN) -> TP=1, FP=1, FN=1
    assert res["per_class"]["spike"]["tp"] == 1
    assert res["per_class"]["spike"]["fp"] == 1
    assert res["per_class"]["spike"]["fn"] == 1

    # poor_solder: empty_img (1 FP) + boundary_img (1 TP at conf=0.25 & IoU=0.50; 0.2499 ignored) -> TP=1, FP=1, FN=0
    assert res["per_class"]["poor_solder"]["tp"] == 1
    assert res["per_class"]["poor_solder"]["fp"] == 1
    assert res["per_class"]["poor_solder"]["fn"] == 0




