# PHASE 5 (STAGE H) — E1 Training & Dual-Pass Validation Handoff

**Project Title:** Defect Dataset Augmentation using Generative Adversarial Networks (GAN)  
**Benchmark:** SolDef_AI Primary Side-View ($V_2 + V_{2.1}$)  
**Git Branch:** `soldef-dataset-migration`  
**Verified Evaluation Commit SHA:** `f22f9ce8a81eb553bb445129fb1470ce24885cc5`  
**Status:** **E1 Training & Corrected Dual-Pass Validation Complete (Held-Out Test Split Quarantined)**

> [!IMPORTANT]
> **VALIDATION-ONLY RESULTS (NOT HELD-OUT TEST RESULTS):**  
> All metrics reported in this handoff were computed strictly on the **frozen Validation split (`val`: 30 images, 51 target boxes)**.  
> The **held-out Test split (`test`: 30 images, 62 target boxes)** was **NOT** accessed or evaluated for E1 and remains strictly quarantined until E0, E1, E2, and E3 experimentation and model selection are complete.

---

## 1. Experiment & Checkpoint Inventory

| Experiment | Config Path | Colab Run ID | Best Checkpoint (`best.pt`) | Training Summary |
|---|---|---|---|---|
| **E0 (Real-Only Baseline)** | `configs/soldef_baseline_yolov8s.yaml` | `run_20261128_045611` | `baseline_yolov8s_real/run_20261128_045611/weights/best.pt` (`21.48 MB`) | Completed in Stage G3-A (`57` epochs, best epoch `32`). |
| **E1 (Expanded Conventional Aug)** | `configs/soldef_e1_conventional_aug_yolov8s.yaml` | `run_20261219_075015` | `e1_conventional_aug_yolov8s/run_20261219_075015/weights/best.pt` (`21.48 MB`) | Trained at commit `f7e811e8`; early stopping triggered after **`53` epochs**; best checkpoint selected at **epoch `28`**. |

*(Note: Google Drive `val_evaluation_dualpass/val_metrics.json` and `val_per_class_metrics.csv` files have not yet been independently inspected locally; values below are verified from the Colab Section 15 console output and exact `TP/FP/FN` arithmetic.)*

---

## 2. Evaluation Methodology & Standardized Settings

### Why Two Separate Passes Are Required
1. **Training-time validation (`results.csv`)** runs inside Ultralytics `model.train()` at default `conf=0.001` (with `box.mp`/`box.mr` reported at Ultralytics' F1-maximizing threshold). For E1 epoch `28`, training-time validation reported `P=0.854, R=0.760, mAP50=0.801, mAP50-95=0.560`.
2. **Initial Section 14 single-pass `model.val(conf=0.25)` (superseded):** Passing `conf=0.25` directly to `model.val()` filtered NMS predictions before `ap_per_class()` built the Precision-Recall curve, truncating the PR tail and artificially lowering E1 `mAP@0.50` to `0.7564` and `mAP@0.50:0.95` to `0.5310`. Those `model.val(conf=0.25)` numbers are **not** valid full-curve mAP metrics.
3. **Official Corrected Dual-Pass Protocol (`scripts/evaluate_detector_test.py --split val`):**
   - **Pass 1 — Full-Curve AP/mAP (`conf=0.001`):** `model.val(..., conf=0.001, iou=0.70, rect=False, half=False, max_det=300)` computes unbiased overall and per-class `mAP@0.50` and `mAP@0.50:0.95` across `[0.001, 1.0]`.
   - **Pass 2 — Fixed Operating-Point P/R/F1 (`conf=0.25`, `IoU=0.50`):** `model.predict(..., conf=0.25, iou=0.70, rect=False, half=False, max_det=300)` followed by per-image, per-class confidence-ordered greedy 1-to-1 matching at `IoU >= 0.50` computes exact `TP`, `FP`, `FN`, per-class `P@0.25 / R@0.25 / F1@0.25`, **Macro** averages (unweighted mean across the 3 classes), and **Micro** averages (pooled `TP/FP/FN`).

### Standardized Runtime & Split Settings (Identical for E0 and E1)
- **Runtime:** `Ultralytics 8.4.220` (pinned from `8.4.249`), `PyTorch 2.14.1+cu130`, `Python 3.13.18`, `CUDA:0 (Tesla T4, 14913 MiB)`
- **Validation Split:** `30` images, `51` target boxes (`exc_solder`: `26`, `spike`: `15`, `poor_solder`: `10`), `0` backgrounds, `0` corrupt
- **Inference Parameters:** `imgsz=640`, `NMS iou=0.70`, `matching IoU=0.50`, `fixed operating conf=0.25`, `rect=False`, `half=False`, `max_det=300`
- **Output Locations (Google Drive, separate from historical runs):**
  - E0: `baseline_yolov8s_real/run_20261128_045611/val_evaluation_dualpass/`
  - E1: `e1_conventional_aug_yolov8s/run_20261219_075015/val_evaluation_dualpass/`

---

## 3. Corrected Dual-Pass Validation Results (E0 vs. E1)

### Overall Validation Metrics (`30` images, `51` boxes)

| Metric | Pass / Aggregation | E0 (`run_20261128_045611`) | E1 (`run_20261219_075015`) | $\Delta$ (E1 − E0) |
|---|---|---:|---:|---:|
| **`mAP@0.50`** | Pass 1 (`conf=0.001`, full PR) | `0.7732` | **`0.7903`** | **`+0.0171`** |
| **`mAP@0.50:0.95`** | Pass 1 (`conf=0.001`, full PR) | `0.5265` | **`0.5568`** | **`+0.0303`** |
| **Macro Precision@0.25** | Pass 2 (`conf=0.25`, unweighted 3-class mean) | `0.6778` | **`0.7310`** | **`+0.0532`** |
| **Macro Recall@0.25** | Pass 2 (`conf=0.25`, unweighted 3-class mean) | `0.7744` | **`0.7803`** | **`+0.0059`** |
| **Macro F1@0.25** | Pass 2 (`conf=0.25`, unweighted 3-class mean) | `0.7114` | **`0.7253`** | **`+0.0139`** |
| **Micro Precision@0.25** | Pass 2 (`conf=0.25`, pooled `TP/FP/FN`) | `0.6949` | **`0.7500`** | **`+0.0551`** |
| **Micro Recall@0.25** | Pass 2 (`conf=0.25`, pooled `TP/FP/FN`) | **`0.8039`** | `0.7647` | `-0.0392` |
| **Micro F1@0.25** | Pass 2 (`conf=0.25`, pooled `TP/FP/FN`) | `0.7455` | **`0.7573`** | **`+0.0118`** |
| **Pooled `TP / FP / FN`** | Pass 2 (`conf=0.25, IoU=0.50`) | `41 / 18 / 10` | `39 / 13 / 12` | `-2 TP / -5 FP / +2 FN` |

### Per-Class Validation Metrics & `TP / FP / FN` Breakdown

| Class (`val` Support) | Exp | `mAP@0.50` (`conf=0.001`) | `mAP@0.50:0.95` (`conf=0.001`) | `P@0.25` | `R@0.25` | `F1@0.25` | `TP / FP / FN` |
|---|---|---:|---:|---:|---:|---:|---|
| **`exc_solder` (`n=26`)** | E0 | **`0.9046`** | **`0.7098`** | `0.7500` | **`0.9231`** | `0.8276` | `24 / 8 / 2` |
| **`exc_solder` (`n=26`)** | E1 | `0.8762` | `0.6969` | **`1.0000`** | `0.8077` | **`0.8936`** | `21 / 0 / 5` |
| **`spike` (`n=15`)** | E0 | `0.5691` | **`0.4004`** | **`0.7500`** | **`0.6000`** | **`0.6667`** | `9 / 3 / 6` |
| **`spike` (`n=15`)** | E1 | **`0.6089`** | `0.3826` | `0.6667` | `0.5333` | `0.5926` | `8 / 4 / 7` |
| **`poor_solder` (`n=10`)** | E0 | `0.8459` | `0.4693` | **`0.5333`** | `0.8000` | `0.6400` | `8 / 7 / 2` |
| **`poor_solder` (`n=10`)** | E1 | **`0.8857`** | **`0.5908`** | `0.5263` | **`1.0000`** | **`0.6897`** | `10 / 9 / 0` |

*(For reference only: Ultralytics Pass 1 `conf=0.001` max-F1 curve operating points were `P=0.885, R=0.677` for E0 and `P=0.843, R=0.780` for E1.)*

---

## 4. Key Findings, Limitations & E2 Recommendation

### Findings
1. **Overall improvement under expanded conventional augmentation:** E1 outperformed E0 on validation `mAP@0.50` (`+0.0171`), `mAP@0.50:0.95` (`+0.0303`), Macro F1 (`+0.0139`), and Micro F1 (`+0.0118`), reducing total false positives from `18` to `13`.
2. **`poor_solder` (`n=10`) gained strongly:** Validation `Recall@0.25` increased from `0.8000` to `1.0000` (`10/10` detected) and `mAP@0.50:0.95` increased by `+0.1215`.
3. **`spike` (`n=15`) remains the primary bottleneck:** Although `spike` `mAP@0.50` rose (`0.5691 -> 0.6089`), `mAP@0.50:0.95` dipped (`0.4004 -> 0.3826`) and `F1@0.25` dropped from `0.6667` (`9 TP, 3 FP, 6 FN`) to `0.5926` (`8 TP, 4 FP, 7 FN`). Geometric/HSV perturbations alone do not supply new `spike` morphological diversity or resolve missed low-confidence small spikes at `conf=0.25`.

### Limitations
- **Small validation sample size:** `30` images and `51` boxes (`spike: 15`, `poor_solder: 10`), so 1–2 box shifts produce noticeable percentage swings.
- **Unverified local Drive JSON/CSV inspection:** Google Drive `val_metrics.json` and `val_per_class_metrics.csv` files were verified from Colab Section 15 console output and exact arithmetic, not yet inspected locally on disk.
- **Test set remains uninspected for E1:** Held-out test evaluation is intentionally deferred until E0, E1, E2, and E3 experimentation and model selection conclude.

### Recommendation for E2 (GAN-Based Augmentation Research)
- Proceed to **E2** as **class-aware GAN augmentation research**, **prioritizing `spike`** (where fixed-threshold `F1@0.25` dropped and small-defect morphology limits recall) while **monitoring `poor_solder` and `exc_solder`** for class-balance and regression effects.
- **Do not lock or assume** synthetic augmentation ratios, synthetic sample counts, or GAN training/compositing strategies yet; determine them after reviewing the real frozen Train patch pool (`256` defect patches: `128 exc_solder`, `96 spike`, `32 poor_solder`) and GAN feasibility/quality audits.
