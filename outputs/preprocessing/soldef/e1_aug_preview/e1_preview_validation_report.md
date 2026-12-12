# E1 Conventional Augmentation Preview & Bounding-Box Validation Report

- **Config:** `configs/soldef_e1_conventional_aug_yolov8s.yaml`
- **Dataset Accounting (Frozen Train):** `140` total images = `135` with target defects + `5` `good`-only empty-label negative images; `256` target bounding boxes
- **Stress-Test Scope:** `5` deterministic epochs x `140` images = `700` image passes (`25` empty-label passes) and `1280` box transforms
- **Horizontal Flip (`fliplr: 0.5`):** Retained (E0 parity + valid solder morphology; reversed PCB silkscreen numerals acknowledged)
- **Invalid normalized coordinates:** `0`
- **Clipped boxes:** `0` / `1280`
- **Dropped by Ultralytics `box_candidates`:** `0` / `1280` (Retention: `100.00%`)

## Per-Class Transformation Summary (5-Epoch Audit)
| Class | Boxes Tested | Clipped | Dropped | Min W (px) | Min H (px) | Min Area (px^2) | Mean Inflation | Max Inflation | Arithmetic Mean IoU | Min IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `exc_solder` | 640 | 0 | 0 | 50.49 | 55.89 | 2821.80 | 1.1403x | 1.3148x | 0.8817 | 0.7606 |
| `spike` | 480 | 0 | 0 | 14.21 | 19.41 | 309.83 | 1.1471x | 1.3731x | 0.8765 | 0.7283 |
| `poor_solder` | 160 | 0 | 0 | 50.77 | 69.67 | 3988.89 | 1.1412x | 1.2805x | 0.8810 | 0.7809 |

## Ultralytics 8.4.220 Pipeline Equivalence Notes
- Local Pillow implementation matches Ultralytics `RandomPerspective` center-pivot affine math, `(114, 114, 114)` padding, 4-corner bbox projection + `box_candidates(wh_thr=2, ar_thr=100, area_thr=0.10)`, `RandomHSV` additive hue shift + `lut_sat[0]=0`, and `RandomFlip` horizontal mirror.
- Unverified locally (`ultralytics` not installed in `.venv`): exact pixel rounding of OpenCV `cv2.warpAffine`/`BGR2HSV` and Ultralytics' automatic Colab `Albumentations(p=0.01)` (`Blur`, `MedianBlur`, `ToGray`, `CLAHE`).

---

## Live Colab Ultralytics 8.4.220 Verification Findings (Commit `dd1a839`)

### 1. Runtime Versions Verified in Colab
- **Python:** `3.13.18`
- **PyTorch:** `2.14.1+cu130` (matches E0)
- **Ultralytics:** `8.4.220` (pinned from `8.4.234` to match E0)
- **Albumentations:** `2.0.8` (live Colab runtime; exact E0 Albumentations version was not logged in E0 metadata)

### 2. Pipeline Steps & Effective Transform Probabilities
Live `YOLODataset(..., augment=True)` pipeline instantiated 10 `Compose` wrappers:
`['Mosaic', 'CopyPaste', 'RandomPerspective', 'MixUp', 'CutMix', 'Albumentations', 'RandomHSV', 'RandomFlip', 'RandomFlip', 'Format']`

| Pipeline Step | Status in E1 | Effective Probability / Parameters | Verification Source |
|---|---|---|---|
| `Mosaic` | **Disabled (No-op)** | `p = 0.0` (from E1 YAML `mosaic: 0.0`) | `build_ultralytics_hyp_dict` + `v8_transforms` |
| `CopyPaste` | **Disabled (No-op)** | `p = 0.0` (from E1 YAML `copy_paste: 0.0`) | `build_ultralytics_hyp_dict` + `v8_transforms` |
| `RandomPerspective` | **Active** | `degrees=8.0, translate=0.1, scale=0.2, shear=0.0, perspective=0.0` | `build_ultralytics_hyp_dict` |
| `MixUp` | **Disabled (No-op)** | `p = 0.0` (from E1 YAML `mixup: 0.0`) | `build_ultralytics_hyp_dict` + `v8_transforms` |
| `CutMix` | **Disabled (No-op)** | `p = 0.0` (from E1 YAML `cutmix: 0.0`) | `build_ultralytics_hyp_dict` + `v8_transforms` |
| `Albumentations` | **Active (Auto)** | `Blur(p=0.01, blur_limit=[3,7])`, `MedianBlur(p=0.01, blur_limit=[3,7])`, `ToGray(p=0.01, weighted_average)`, `CLAHE(p=0.01, clip_limit=[1.0,4.0], tile_grid_size=[8,8])`; `RandomBrightnessContrast(p=0.0)`, `RandomGamma(p=0.0)`, `ImageCompression(p=0.0)` | **Verified directly in Colab stdout** |
| `RandomHSV` | **Active** | `hgain=0.015, sgain=0.5, vgain=0.35` | `build_ultralytics_hyp_dict` |
| `RandomFlip` (Vertical) | **Disabled** | `p = 0.0` (`flipud: 0.0`) | `build_ultralytics_hyp_dict` |
| `RandomFlip` (Horizontal) | **Active** | `p = 0.5` (`fliplr: 0.5`) | `build_ultralytics_hyp_dict` |
| `Format` | **Active** | `bgr=0.0` (outputs RGB CHW tensor, normalized `xywh`) | Ultralytics `Format` |

*Note: Per-wrapper attributes stored in `e1_colab_ultralytics_report.json` on Drive were not echoed to Colab stdout.*

### 3. Live Colab vs Local Pillow Preview Comparison (140 Train Images x 5 Epochs = 700 Passes, 1,280 Boxes)
- **Live Colab `YOLODataset` stats:** `1,280 / 1,280` boxes retained (`0` dropped, `0` invalid coords/classes, `0` edge-touching/clipped within `0.5 px` of `640x640` borders):
  - `exc_solder` (640 boxes): `min_w=47.7 px`, `min_h=60.22 px`, `min_area=2924.36 px^2`, `mean_area=12041.24 px^2`
  - `spike` (480 boxes): `min_w=11.78 px`, `min_h=18.04 px`, `min_area=214.19 px^2`, `mean_area=6602.95 px^2`
  - `poor_solder` (160 boxes): `min_w=47.31 px`, `min_h=65.68 px`, `min_area=3455.9 px^2`, `mean_area=10571.46 px^2`
- **Why live Colab `spike` min area (`214.19 px^2`) is smaller than local Pillow 5-epoch audit (`309.83 px^2`):** Ultralytics `YOLODataset` samples via NumPy RNG inside `RandomPerspective`, drawing a scale `< 1.0` on `WIN_20220330_13_29_21_Pro` (consistent with the local visual preview draw of `188.08 px^2` at `scale=0.81` and theoretical floor `168.71 px^2` at `scale=0.80`).
- **Blue-to-Orange Color Shift Root Cause:** Diagnosed as a visualization bug in `scripts/verify_e1_ultralytics_colab.py`. Ultralytics `Format._format_img()` (`bgr=0.0`) already converts BGR to RGB before returning `sample["img"]`; `verify_e1_ultralytics_colab.py` mistakenly reversed channels a second time (`[:, :, ::-1]`), swapping Red and Blue in saved PNGs (blue PCB -> orange/brown, gold copper -> steel blue). `hsv_h: 0.015` (+-5.4 deg hue shift) did NOT cause this, and actual YOLO training receives valid RGB tensors.

### 4. Visual Review Findings & Implemented Pre-Lock Visualization Fixes
- **Visual Review of Live Colab Displayed Panels (6 of 12 inspected before RGB fix):** Section 12 of `DataSet_Augmentation_GAN.ipynb` displayed `nearest_x_boundary` (`exc_solder`) and `poor_solder_sample_1/2` (`exc_solder` + `poor_solder`) across Epochs 1–2 (`boxes=2/2`, accurate bounding-box tracking including horizontal mirroring in `poor_solder_sample_2` ep1; orange PCB tint solely from the R/B channel-swap visualization bug). Live Colab `spike` panels were saved to Google Drive but not yet displayed in Colab.
- **Visual Review of Local True-RGB `spike` & Forced-`fliplr` Panels (Completed Locally):**
  - Inspected all 4 local true-RGB Pillow `spike` E1 panels (`e1_smallest_spike_WIN_20220330_13_29_21_Pro_v1/v2.png` and `e1_small_spike_with_exc_WIN_20220408_14_16_59_Pro_v1/v2.png`): `spike` remains visually recognizable (`minA=188px` at `s=0.81` in `v1`, `minA=311px` at `s=0.97` in `v2`), bounding boxes accurately cover spike tips, and rotation inflation (`1.09x`–`1.26x`) adds minimal corner background.
  - Inspected all 6 local forced-`fliplr` panels (`fliplr_check/*.png`): solder fillet gravity, pad wetting angles, spike protrusions, and copper/pad geometry remain physically valid under horizontal mirroring; background PCB silkscreen numerals (`301`, `270`, `R47`, `R4`) reverse horizontally (acknowledged minor limitation; E0 baseline also uses `fliplr: 0.5`).
- **Implemented Pre-Lock Fixes (Local Working Tree — Pending Commit/Push & Colab Re-Run):**
  1. Replaced the channel-swapping conversion in `scripts/verify_e1_ultralytics_colab.py` with `tensor_chw_to_pil_rgb()` (direct CHW-to-HWC RGB conversion without `[:, :, ::-1]`).
  2. Extended `inspect_ultralytics_pipeline()` to extract `bgr` alongside transform probabilities/parameters, added stdout printing of every `[01]`..`[10]` step's `name` and JSON `attrs`, and added a `"Live Ultralytics v8_transforms Pipeline Steps"` table to `e1_colab_ultralytics_report.md`.
  3. Updated `notebooks/colab/DataSet_Augmentation_GAN.ipynb` Section 12 to purge stale `*.png` files in `samples_dir` before verification and display **all 12** panels explicitly grouped (`SPIKE PANELS (4 expected)`, `POOR_SOLDER PANELS (4 expected)`, and `EXC_SOLDER / BOUNDARY & VERIFIED-GROUP PANELS (4 expected)`).
- **Remaining Pending Step Before Locking E1:** Live Google Colab `Ultralytics 8.4.220` re-execution of Section 12 (after user approves commit/push) to regenerate all 12 panels in true RGB, capture live per-step effective probabilities (`p`) in stdout, and visually inspect the 4 live Colab true-RGB `spike` panels.

