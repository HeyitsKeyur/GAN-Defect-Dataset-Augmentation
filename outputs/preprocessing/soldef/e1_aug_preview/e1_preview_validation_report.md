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
