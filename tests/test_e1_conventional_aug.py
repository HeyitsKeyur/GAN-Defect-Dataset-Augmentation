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


