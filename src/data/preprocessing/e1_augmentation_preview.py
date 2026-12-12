"""Ultralytics-faithful conventional augmentation preview and bbox validation for SolDef E1.

Reproduces the single-image Ultralytics detection augmentation pipeline
(RandomPerspective affine with mosaic=0 -> RandomHSV -> RandomFlip) using Pillow
and standard-library math so Step C preview and annotation validation can execute
deterministically on CPU without requiring OpenCV/PyTorch locally.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
import random
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps

from src.models.baseline_config import BaselineAugmentationConfig

CLASS_NAMES = {0: "exc_solder", 1: "spike", 2: "poor_solder"}
CLASS_COLORS = {
    0: (255, 80, 80),     # exc_solder: red
    1: (255, 215, 0),     # spike: gold/yellow
    2: (0, 210, 255),     # poor_solder: cyan
}
BORDER_FILL = (114, 114, 114)


@dataclass
class YoloBox:
    """Normalized YOLO bounding box paired with pixel coordinates."""

    class_id: int
    cx: float
    cy: float
    w: float
    h: float
    img_w: int = 640
    img_h: int = 640

    @property
    def class_name(self) -> str:
        return CLASS_NAMES.get(self.class_id, f"class_{self.class_id}")

    def to_xyxy(self) -> tuple[float, float, float, float]:
        bw = self.w * self.img_w
        bh = self.h * self.img_h
        x1 = self.cx * self.img_w - bw / 2.0
        y1 = self.cy * self.img_h - bh / 2.0
        x2 = x1 + bw
        y2 = y1 + bh
        return (x1, y1, x2, y2)

    @property
    def area_px(self) -> float:
        x1, y1, x2, y2 = self.to_xyxy()
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


@dataclass
class AugmentedBoxAudit:
    """Validation metrics for a single bounding box after E1 transformation."""

    class_id: int
    class_name: str
    orig_xyxy: tuple[float, float, float, float]
    transformed_xyxy: tuple[float, float, float, float]
    orig_area_px: float
    raw_transformed_area_px: float
    clipped_area_px: float
    new_width_px: float
    new_height_px: float
    area_inflation_vs_scaled: float
    equivalent_box_iou: float
    ultralytics_area_ratio: float
    aspect_ratio: float
    was_clipped: bool
    passes_ultralytics_filter: bool
    normalized_yolo: tuple[float, float, float, float]
    norm_coords_valid: bool


@dataclass
class AugmentationParamsSampled:
    """Exact sampled parameters for a single deterministic augmentation realization."""

    angle_deg: float
    scale: float
    tx_px: float
    ty_px: float
    hsv_h_gain: float
    hsv_s_gain: float
    hsv_v_gain: float
    flipped_lr: bool


@dataclass
class ImageAugmentationResult:
    """Augmented image plus full box transformation audit."""

    stem: str
    params: AugmentationParamsSampled
    augmented_image: Image.Image
    box_audits: list[AugmentedBoxAudit] = field(default_factory=list)


def parse_yolo_label_file(label_path: Path, img_w: int = 640, img_h: int = 640) -> list[YoloBox]:
    """Read YOLO label lines into YoloBox records."""
    text = label_path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    boxes: list[YoloBox] = []
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cid = int(parts[0])
        cx, cy, w, h = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        boxes.append(YoloBox(class_id=cid, cx=cx, cy=cy, w=w, h=h, img_w=img_w, img_h=img_h))
    return boxes


def _build_affine_matrix(
    width: int,
    height: int,
    angle_deg: float,
    scale: float,
    tx_px: float,
    ty_px: float,
) -> tuple[tuple[float, float, float, float, float, float], tuple[float, float, float, float, float, float]]:
    """Build forward and inverse 2D affine matrices matching Ultralytics RandomPerspective.

    Forward maps source pixel (x, y) -> destination pixel (x', y'):
        1. Shift source center (W/2, H/2) to origin (0, 0).
        2. Rotate by angle_deg and scale by scale.
        3. Translate origin to (W/2 + tx_px, H/2 + ty_px).
    Inverse maps destination pixel (x', y') -> source pixel (x, y) for PIL.Image.transform.
    """
    cx = width / 2.0
    cy = height / 2.0
    rad = math.radians(angle_deg)
    cos_a = math.cos(rad) * scale
    sin_a = math.sin(rad) * scale

    # Forward: x' = cos_a*(x - cx) - sin_a*(y - cy) + cx + tx_px
    #          y' = sin_a*(x - cx) + cos_a*(y - cy) + cy + ty_px
    a = cos_a
    b = -sin_a
    c = (cx + tx_px) - (a * cx + b * cy)
    d = sin_a
    e = cos_a
    f = (cy + ty_px) - (d * cx + e * cy)

    # Inverse of [[a, b], [d, e]] (determinant = scale^2)
    det = a * e - b * d
    if abs(det) < 1e-12:
        raise ValueError("Degenerate affine matrix with zero determinant.")
    ia = e / det
    ib = -b / det
    id_ = -d / det
    ie = a / det
    ic = -(ia * c + ib * f)
    if_ = -(id_ * c + ie * f)

    return (a, b, c, d, e, f), (ia, ib, ic, id_, ie, if_)


def apply_hsv_gain(image: Image.Image, h_gain: float, s_gain: float, v_gain: float) -> Image.Image:
    """Apply Ultralytics-style HSV adjustment via Pillow LUTs.

    Matches Ultralytics RandomHSV behavior:
    - Hue: additive circular shift ((x + delta_h * 180) % 180 in OpenCV, mapped to 0..255 in Pillow).
    - Saturation: multiplicative clip(x * s_gain, 0, 255) with lut_sat[0] = 0.
    - Value: multiplicative clip(x * v_gain, 0, 255).
    """
    if abs(h_gain - 1.0) < 1e-6 and abs(s_gain - 1.0) < 1e-6 and abs(v_gain - 1.0) < 1e-6:
        return image.copy()

    hsv = image.convert("HSV")
    h_ch, s_ch, v_ch = hsv.split()

    delta_h_256 = int(round((h_gain - 1.0) * 256.0))
    h_lut = [(i + delta_h_256) % 256 for i in range(256)]
    s_lut = [max(0, min(255, int(round(i * s_gain)))) for i in range(256)]
    s_lut[0] = 0  # Matches Ultralytics >= 8.3.79: preserve achromatic pure white/gray saturation=0
    v_lut = [max(0, min(255, int(round(i * v_gain)))) for i in range(256)]

    h_new = h_ch.point(h_lut)
    s_new = s_ch.point(s_lut)
    v_new = v_ch.point(v_lut)
    return Image.merge("HSV", (h_new, s_new, v_new)).convert("RGB")


def sample_ultralytics_params(
    aug_cfg: BaselineAugmentationConfig,
    rng: random.Random,
    width: int = 640,
    height: int = 640,
    force_fliplr: bool | None = None,
    force_zero_geom: bool = False,
) -> AugmentationParamsSampled:
    """Sample augmentation parameters using Ultralytics RandomPerspective/HSV/Flip distributions."""
    if force_zero_geom:
        angle_deg = 0.0
        scale = 1.0
        tx_px = 0.0
        ty_px = 0.0
        h_gain, s_gain, v_gain = 1.0, 1.0, 1.0
    else:
        angle_deg = rng.uniform(-aug_cfg.degrees, aug_cfg.degrees) if aug_cfg.degrees > 0 else 0.0
        scale = rng.uniform(1.0 - aug_cfg.scale, 1.0 + aug_cfg.scale) if aug_cfg.scale > 0 else 1.0
        tx_px = rng.uniform(-aug_cfg.translate, aug_cfg.translate) * width if aug_cfg.translate > 0 else 0.0
        ty_px = rng.uniform(-aug_cfg.translate, aug_cfg.translate) * height if aug_cfg.translate > 0 else 0.0
        h_gain = 1.0 + rng.uniform(-1.0, 1.0) * aug_cfg.hsv_h
        s_gain = 1.0 + rng.uniform(-1.0, 1.0) * aug_cfg.hsv_s
        v_gain = 1.0 + rng.uniform(-1.0, 1.0) * aug_cfg.hsv_v

    if force_fliplr is not None:
        flipped_lr = force_fliplr
    else:
        flipped_lr = rng.random() < aug_cfg.fliplr

    return AugmentationParamsSampled(
        angle_deg=round(angle_deg, 4),
        scale=round(scale, 4),
        tx_px=round(tx_px, 2),
        ty_px=round(ty_px, 2),
        hsv_h_gain=round(h_gain, 4),
        hsv_s_gain=round(s_gain, 4),
        hsv_v_gain=round(v_gain, 4),
        flipped_lr=flipped_lr,
    )


def apply_e1_augmentation(
    image: Image.Image,
    boxes: list[YoloBox],
    params: AugmentationParamsSampled,
    stem: str = "",
) -> ImageAugmentationResult:
    """Apply exact affine, HSV, and horizontal flip transforms to image and bounding boxes."""
    w, h = image.size
    fwd_m, inv_m = _build_affine_matrix(
        width=w,
        height=h,
        angle_deg=params.angle_deg,
        scale=params.scale,
        tx_px=params.tx_px,
        ty_px=params.ty_px,
    )
    a, b, c, d, e, f = fwd_m

    # 1. Affine warp with YOLO border color (114, 114, 114)
    aug_img = image.convert("RGB").transform(
        (w, h),
        Image.Transform.AFFINE,
        data=inv_m,
        resample=Image.Resampling.BILINEAR,
        fillcolor=BORDER_FILL,
    )

    # 2. HSV adjustment
    aug_img = apply_hsv_gain(aug_img, params.hsv_h_gain, params.hsv_s_gain, params.hsv_v_gain)

    # 3. Horizontal flip
    if params.flipped_lr:
        aug_img = ImageOps.mirror(aug_img)

    # 4. Transform and audit every bounding box
    audits: list[AugmentedBoxAudit] = []
    for box in boxes:
        ox1, oy1, ox2, oy2 = box.to_xyxy()
        orig_area = max(0.0, ox2 - ox1) * max(0.0, oy2 - oy1)

        corners = [(ox1, oy1), (ox2, oy1), (ox2, oy2), (ox1, oy2)]
        proj_x = [a * px + b * py + c for px, py in corners]
        proj_y = [d * px + e * py + f for px, py in corners]

        rx1, rx2 = min(proj_x), max(proj_x)
        ry1, ry2 = min(proj_y), max(proj_y)
        raw_area = max(0.0, rx2 - rx1) * max(0.0, ry2 - ry1)

        if params.flipped_lr:
            rx1, rx2 = w - rx2, w - rx1

        cx1 = max(0.0, min(float(w), rx1))
        cy1 = max(0.0, min(float(h), ry1))
        cx2 = max(0.0, min(float(w), rx2))
        cy2 = max(0.0, min(float(h), ry2))

        was_clipped = (rx1 < 0.0) or (ry1 < 0.0) or (rx2 > float(w)) or (ry2 > float(h))
        new_w = max(0.0, cx2 - cx1)
        new_h = max(0.0, cy2 - cy1)
        clipped_area = new_w * new_h

        scaled_orig_area = orig_area * (params.scale ** 2)
        inflation_ratio = raw_area / max(scaled_orig_area, 1e-9)
        equiv_iou = min(1.0, scaled_orig_area / max(raw_area, 1e-9)) if raw_area > 0 else 0.0
        # Ultralytics v8 box_candidates(box1=instances.bboxes.T, box2=new_instances.bboxes.T)
        # computes (w2 * h2) / (w1 * h1 + eps) directly against pre-transform unscaled orig_area
        ultralytics_area_ratio = clipped_area / max(orig_area, 1e-9)
        aspect_ratio = max(new_w / max(new_h, 1e-6), new_h / max(new_w, 1e-6)) if clipped_area > 0 else 9999.0

        # Ultralytics default box_candidates thresholds: wh_thr=2, ar_thr=100, area_thr=0.10
        passes = (new_w > 2.0) and (new_h > 2.0) and (ultralytics_area_ratio > 0.10) and (aspect_ratio < 100.0)

        norm_cx = ((cx1 + cx2) / 2.0) / w
        norm_cy = ((cy1 + cy2) / 2.0) / h
        norm_w = new_w / w
        norm_h = new_h / h
        norm_valid = (
            (0.0 <= norm_cx <= 1.0)
            and (0.0 <= norm_cy <= 1.0)
            and (0.0 < norm_w <= 1.0)
            and (0.0 < norm_h <= 1.0)
        )

        audits.append(
            AugmentedBoxAudit(
                class_id=box.class_id,
                class_name=box.class_name,
                orig_xyxy=(round(ox1, 2), round(oy1, 2), round(ox2, 2), round(oy2, 2)),
                transformed_xyxy=(round(cx1, 2), round(cy1, 2), round(cx2, 2), round(cy2, 2)),
                orig_area_px=round(orig_area, 2),
                raw_transformed_area_px=round(raw_area, 2),
                clipped_area_px=round(clipped_area, 2),
                new_width_px=round(new_w, 2),
                new_height_px=round(new_h, 2),
                area_inflation_vs_scaled=round(inflation_ratio, 4),
                equivalent_box_iou=round(equiv_iou, 6),
                ultralytics_area_ratio=round(ultralytics_area_ratio, 4),
                aspect_ratio=round(aspect_ratio, 2),
                was_clipped=was_clipped,
                passes_ultralytics_filter=passes,
                normalized_yolo=(round(norm_cx, 6), round(norm_cy, 6), round(norm_w, 6), round(norm_h, 6)),
                norm_coords_valid=norm_valid,
            )
        )

    return ImageAugmentationResult(
        stem=stem,
        params=params,
        augmented_image=aug_img,
        box_audits=audits,
    )


def draw_annotated_panel(
    image: Image.Image,
    boxes_xyxy: list[tuple[int, tuple[float, float, float, float]]],
    title_lines: list[str],
) -> Image.Image:
    """Draw bounding boxes, class labels, and a dark header banner on a copy of an image."""
    w, h = image.size
    header_h = 20 + 18 * len(title_lines)
    canvas = Image.new("RGB", (w, h + header_h), color=(24, 26, 30))
    canvas.paste(image, (0, header_h))

    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for idx, line in enumerate(title_lines):
        draw.text((8, 6 + idx * 18), line, fill=(235, 240, 245), font=font)

    for cid, (x1, y1, x2, y2) in boxes_xyxy:
        color = CLASS_COLORS.get(cid, (0, 255, 0))
        cname = CLASS_NAMES.get(cid, f"cls_{cid}")
        bx1, by1, bx2, by2 = x1, y1 + header_h, x2, y2 + header_h
        draw.rectangle([bx1, by1, bx2, by2], outline=color, width=2)
        label_y = max(header_h + 2, by1 - 14)
        draw.rectangle([bx1, label_y, bx1 + len(cname) * 6 + 6, label_y + 13], fill=color)
        draw.text((bx1 + 3, label_y + 1), cname, fill=(10, 10, 10), font=font)

    return canvas


def build_side_by_side_comparison(left_panel: Image.Image, right_panel: Image.Image, gap: int = 12) -> Image.Image:
    """Combine two annotated panels horizontally with a divider gap."""
    h = max(left_panel.height, right_panel.height)
    w = left_panel.width + gap + right_panel.width
    combined = Image.new("RGB", (w, h), color=(45, 48, 54))
    combined.paste(left_panel, (0, 0))
    combined.paste(right_panel, (left_panel.width + gap, 0))
    return combined
