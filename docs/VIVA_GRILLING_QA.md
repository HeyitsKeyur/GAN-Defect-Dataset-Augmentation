# Continuous M.Tech Viva Grilling & Technical Knowledge Base

**Project Title:** Defect Dataset Augmentation using Generative Adversarial Networks (GAN)  
**Academic Context:** M.Tech (Computer Science & Engineering), Nirma University (2025–2027)  
**Candidate:** Keyur Surti | **Supervisor:** Prof. Sonia Mittal  
**Active Branch:** `soldef-dataset-migration`  
**Document Policy:** Living project knowledge base updated after every milestone. Strictly separates **Verified Project Facts**, **Theoretical/Literature Concepts**, and **Pending Hypotheses/Experiments**. Zero fabricated results.

---

## Table of Contents
1. [Project Overview and Research Objectives](#1-project-overview-and-research-objectives)
2. [Dataset Selection and Justification](#2-dataset-selection-and-justification)
3. [Dataset Audit and Data Quality](#3-dataset-audit-and-data-quality)
4. [Bounding Boxes, IoU and Annotation Validation](#4-bounding-boxes-iou-and-annotation-validation)
5. [Group-Aware Data Splitting and Leakage Prevention](#5-group-aware-data-splitting-and-leakage-prevention)
6. [Defect-Patch Extraction and Quality Control](#6-defect-patch-extraction-and-quality-control)
7. [YOLOv8s Architecture and Baseline E0](#7-yolov8s-architecture-and-baseline-e0)
8. [Detection Metrics (Precision, Recall, F1, IoU, AP, mAP)](#8-detection-metrics-precision-recall-f1-iou-ap-map)
9. [Conventional Augmentation — E1](#9-conventional-augmentation--e1)
10. [GAN Fundamentals and Mathematical Concepts](#10-gan-fundamentals-and-mathematical-concepts)
11. [DCGAN vs Conditional GAN vs Other GAN Architectures](#11-dcgan-vs-conditional-gan-vs-other-gan-architectures)
12. [GAN Architecture Selection and Justification](#12-gan-architecture-selection-and-justification)
13. [Synthetic Image Quality Evaluation](#13-synthetic-image-quality-evaluation)
14. [GAN Augmentation — E2](#14-gan-augmentation--e2)
15. [Class-Targeted Augmentation — E3](#15-class-targeted-augmentation--e3)
16. [Experimental Comparison and Ablation Studies](#16-experimental-comparison-and-ablation-studies)
17. [Research Papers and Benchmark Comparisons](#17-research-papers-and-benchmark-comparisons)
18. [Limitations, Threats to Validity and Future Work](#18-limitations-threats-to-validity-and-future-work)
19. [Difficult Panelist Questions and Critical Grilling](#19-difficult-panelist-questions-and-critical-grilling)
20. [Phase-wise Implementation and Decision History](#20-phase-wise-implementation-and-decision-history)

---

## 1. Project Overview and Research Objectives

### Q1.1 (Basic): What problem is your M.Tech project solving in one minute?
- **Simple Explanation:** Automated Optical Inspection (AOI) models for electronic assembly fail when real defect examples are scarce and heavily imbalanced. This project tests whether Generative Adversarial Networks (GANs) can synthesize realistic, label-valid solder defect images to improve downstream YOLOv8s object detection, particularly for rare or subtle defects like solder spikes and poor solder wetting.
- **Technical Depth:** Industrial defect datasets exhibit severe long-tail distributions and high collection/labeling cost. We structure a controlled 4-arm scientific pipeline (`E0` Real-Only $\rightarrow$ `E1` Expanded Conventional Augmentation $\rightarrow$ `E2` GAN-Generated Augmentation $\rightarrow$ `E3` Combined/Class-Targeted Augmentation) evaluated against an identical, frozen, group-aware held-out real test split.

### Q1.2 (Research Design): Why did you select GANs instead of simply collecting more real defect images?
1. **What we selected:** Generative data synthesis (GANs) trained strictly on the training split to augment scarce defect categories.
2. **Why:** In aerospace/electronics manufacturing (ECSS-Q-ST-70-38C solder inspection), defects are rare by design (production lines minimize scrap), costly to induce destructively, and slow to annotate at fine pixel levels. Furthermore, even when an archive exists, minority classes (`poor_solder`: 32 train instances; `spike`: 96 train instances) remain small.
3. **Alternatives:** Physical sample collection, manual destructive defect fabrication, synthetic 3D CAD rendering, or transfer learning alone.
4. **Why alternatives were insufficient:** Destructive assembly and expert annotation are outside lab hardware/budget scope, while transfer learning alone (`E0`) still dropped to **25.3% AP@0.50 on `spike`** and **62.6% AP@0.50 on `poor_solder`** on held-out test images.
5. **Trade-offs:** Synthetic GAN samples can introduce domain shift, artifacts, or mode collapse; hence downstream object-detection utility—not visual realism alone—is our primary validation criterion.

### Q1.3 (Hypothesis Discipline): Are you claiming GANs will definitely improve detection accuracy?
- **Answer:** **No.** Per `PROJECT_CONTEXT.md` and `AGENTS.md`, we treat synthetic augmentation improvement as a falsifiable research hypothesis. Neutral or negative results (e.g., if `E1` outperforms `E0` while `E2` fails to beat `E1`) are valid scientific findings if our splits, controls, and evaluation are leakage-free and reproducible.

---

## 2. Dataset Selection and Justification

### Q2.1 (Project History): Why did the project migrate from Ceramic-Defect to SolDef_AI?
- **Verified Project Facts:**
  - Early phases (Phases 0–3) audited and split the Mendeley **Ceramic-defect** dataset (2,892 images, 7,689 boxes across 6 classes: `spot`, `scar`, `adhesion`, `defect`, `uneven`, `abnormal thickness`, license discrepancy noted between CC BY 4.0 and CC BY-NC).
  - Following guide recommendation (`PHASE4_DATASET_MIGRATION_HANDOFF.md`), the primary benchmark transitioned to **SolDef_AI** (aerospace-grade PCB solder joint defect dataset adhering to ESA standard ECSS-Q-ST-70-38C, published in *MDPI JMMP*, May 2024).
  - Ceramic code and 46 unit tests were preserved intact under isolated directories (`outputs/splits/phase1/`, `outputs/preprocessing/ceramic/`), while SolDef uses completely separate `soldef/` output paths.
- **Justification:** Ceramic-Defect functioned as a proxy dataset, whereas SolDef_AI side-view ($V_2, V_{2.1}$) captures localized, high-resolution electronic solder-joint defects (`exc_solder`, `spike`, `poor_solder`) where morphological diversity and small-object generalization gaps are acute and directly testable.

### Q2.2 (Benchmark Scope): Why are V1 (top-down) and V2/V2.1 (side-view) kept separate?
- **Verified Facts:**
  - **Primary Benchmark ($V_2 + V_{2.1}$ Side-View):** 200 labeled images ($2560 \times 1440$), 443 source polygon annotations across 4 classes (`exc_solder`: 182, `spike`: 130, `poor_solder`: 57, `good`: 74). Target defect detection uses the 3 defect classes (369 boxes total).
  - **Exploratory Secondary Benchmark ($V_1$ Top-Down):** 228 labeled images with component-level binary classification labels (`no_good`: 116, `good`: 112) from `Setup1`. Additionally, **1,208 unlabeled raw images** exist in the archive and are strictly excluded from supervised training.
- **Why kept separate:** $V_1$ uses different viewpoints, task granularity (component pass/fail vs. side-view localized defect bounding boxes), and label taxonomies. Merging them would corrupt class semantics and introduce view-distribution bias.

---

## 3. Dataset Audit and Data Quality

### Q3.1 (Verified Counts): What are the exact image and bounding-box counts in your primary SolDef_AI benchmark?
- **Verified Counts (from `outputs/splits/soldef/phase1/split_manifest.json` & `DetectorDatasetValidator`):**
  - **Total Images:** 200 ($2560 \times 1440$ raw $\rightarrow$ $640 \times 640$ letterboxed).
  - **Total Source Polygons:** 443 (`good`: 74 + defects: 369).
  - **Target Defect Boxes (3 classes):** **369** (`exc_solder`: 182 [49.3%], `spike`: 130 [35.2%], `poor_solder`: 57 [15.4%]).
  - **Empty/Background Images (after excluding `good`):** 5 images in Train contain only `good` annotations (50 `good` boxes in Train total across 43 images) and become 5 valid empty-label negative images for YOLO training.
  - **Imbalance Ratio (vs. minority `poor_solder`):** `exc_solder` is **3.19:1**, `spike` is **2.28:1**, `poor_solder` is **1.00:1**.

### Q3.2 (Annotation Handling): Why did you exclude `good` as a detector target class instead of deleting `good` annotations?
- **Decision:** Never delete raw `good` annotations; keep them intact in source LabelMe JSONs and `SolDefAdapter` source records, while using `defect_only=True` for YOLO label generation.
- **Technical Reason:** In SolDef_AI, not every compliant joint in every frame is guaranteed to be exhaustively annotated as `good`. Training a detector to treat `good` as an explicit foreground class when unannotated normal joints exist on the same PCB creates severe label noise (penalizing true background regions). Leaving `good`-only frames as 0-box negative images teaches the detector to suppress false positives without false-negative class contradictions.

### Q3.3 (Overlapping Annotations): How did you handle overlapping `spike` and `exc_solder` fillet annotations?
- **Verified Fact:** **37 of 130 `spike` boxes (28.5%)** spatially overlap an underlying solder fillet annotation (e.g., `exc_solder`).
- **Decision:** Both boxes are preserved as distinct instances in both GAN patch metadata and YOLO `.txt` labels—never merged or deduplicated.
- **Why:** Physically, a solder spike often protrudes directly out of an excessive solder fillet. Removing one destroys ground-truth recall; during detector inference, class-agnostic vs. class-aware NMS behavior matters because same-location multi-class predictions must not suppress the `spike`.

---

## 4. Bounding Boxes, IoU and Annotation Validation

### Q4.1 (Mathematical): How do you convert LabelMe polygons to YOLO bounding boxes and compute IoU?
- **Polygon $\rightarrow$ Axis-Aligned Box:** Given polygon vertices $\{(x_i, y_i)\}_{i=1}^k$:
  $$x_{\min} = \min_i x_i,\quad y_{\min} = \min_i y_i,\quad x_{\max} = \max_i x_i,\quad y_{\max} = \max_i y_i$$
- **YOLO Normalized Format:** For image dimensions $(W, H)$:
  $$c_x = \frac{x_{\min} + x_{\max}}{2W},\quad c_y = \frac{y_{\min} + y_{\max}}{2H},\quad w = \frac{x_{\max} - x_{\min}}{W},\quad h = \frac{y_{\max} - y_{\min}}{H}$$
  All coordinates must satisfy $c_x, c_y \in [0, 1]$, $w, h \in (0, 1]$, with zero NaN/Inf values.
- **Intersection over Union (IoU):** Given predicted box $B_p$ and ground-truth box $B_g$:
  $$\text{IoU}(B_p, B_g) = \frac{\text{Area}(B_p \cap B_g)}{\text{Area}(B_p \cup B_g)} = \frac{\text{Area}(B_p \cap B_g)}{\text{Area}(B_p) + \text{Area}(B_g) - \text{Area}(B_p \cap B_g)}$$
- **Numerical Example (Letterbox Geometry):** Original $2560 \times 1440$ image $\rightarrow$ $640 \times 640$ letterbox has scale $s = \min(640/2560, 640/1440) = 0.25$, resized content $640 \times 360$, and vertical pad $\text{pad}_{\text{top}} = (640 - 360)/2 = 140\text{ px}$. A box at $[1000, 500, 1200, 700]$ maps to $[250, 265, 300, 315]$ in $640 \times 640$, giving YOLO $[c_x, c_y, w, h] = [275/640, 290/640, 50/640, 50/640] = [0.429688, 0.453125, 0.078125, 0.078125]$.

### Q4.2 (Validation): What checks does `DetectorDatasetValidator` enforce before any training runs?
- Implemented in `src/data/validation/detector_dataset_validator.py`:
  1. Exact split image counts (`140 / 30 / 30`) and box counts (`256 / 51 / 62`, total `369`).
  2. Bijective image-label pairing (zero orphaned/missing files).
  3. 5-column YOLO syntax, valid class IDs $\in \{0, 1, 2\}$, finite floats, positive $w, h$, coordinates in $[0, 1]$.
  4. Legitimate empty-label support (5 negative images in Train).
  5. Cross-split stem non-overlap and group non-overlap checks.

---

## 5. Group-Aware Data Splitting and Leakage Prevention

### Q5.1 (Core Defense): How does group-aware splitting reduce data leakage, and what is its honest limitation?
- **Verified Split Composition (`outputs/splits/soldef/phase1/`, seed=0, 66 groups total):**
  - **Train:** 140 images, 30 groups (256 target boxes)
  - **Validation:** 30 images, 19 groups (51 target boxes)
  - **Test:** 30 images, 17 groups (62 target boxes)
  - **Overlap:** **0 image overlap, 0 group overlap** across Train/Val/Test.
- **Three Provenance Tiers (`grouping_provenance.json`):**
  1. **Verified Specimen Groups (14 groups, 21 images):** Explicit `_C1`..`_C14` component identifiers (`CS6_C0805`). Zero physical specimen leakage.
  2. **Inferred Specimen Groups (50 groups, 80 images):** Paired views matched via equal capture counts and chronological timestamps (`CS1_R0805`, `CS1_R1206`, `CS2_R0603`, `CS2_R1206`).
  3. **Atomic Fallback Blocks (2 groups, 99 images):** `CS2_R0805` (36 imgs) and `CS6_R0805` (63 imgs) had asymmetric dropped captures breaking 1-to-1 view pairing; placed entirely inside Train.
- **Critical Limitation (Honest Disclosure):** Zero leakage across the 66 implemented grouping units **proves zero multi-view leakage across inferred/verified pairs**, but **does NOT prove absolute physical board independence** for inferred groups or shared PCB coupon backgrounds. Moreover, **74.2% (190/256)** of Train defect boxes come from the two atomic fallback blocks (`CS6_R0805`: 117, `CS2_R0805`: 73), limiting physical board diversity in training.

### Q5.2 (Split Hygiene): Why is the held-out test set kept completely frozen?
- **Answer:** Any iterative model selection, hyperparameter tuning, confidence-threshold optimization, or GAN synthetic sample filtering performed using test metrics causes **data snooping / optimistic bias**, invalidating statistical comparison across `E0`, `E1`, `E2`, and `E3`. In our pipeline, `dataset_soldef.yaml` physically omits `test/`, confidence threshold (`0.25`) is frozen prior to test evaluation, and `scripts/evaluate_detector_test.py` runs strictly once per final checkpoint.

---

## 6. Defect-Patch Extraction and Quality Control

### Q6.1 (Pipeline A Design): How are the $256 \times 256$ GAN patches extracted, and how was quality verified?
- **Verified Stage D/E Facts (`PHASE4_STAGE_D_HANDOFF.md`, `qc_metrics_report.md`):**
  - **Split Isolation:** Extracted **strictly from Train** (135 defect-containing images of 140; 0 from Val/Test) $\rightarrow$ **256 patches** (`exc_solder`: 128, `spike`: 96, `poor_solder`: 32), representing 29 grouping units.
  - **Geometry Formula:** Given defect box $[x_{\min}, y_{\min}, x_{\max}, y_{\max}]$ with centroid $(c_x, c_y)$:
    $$w_{\text{margin}} = w_{\text{box}}(1 + 2 \times 0.20),\quad h_{\text{margin}} = h_{\text{box}}(1 + 2 \times 0.20),\quad \text{crop\_extent} = \max\left(256, \lceil \max(w_{\text{margin}}, h_{\text{margin}}) \rceil\right)$$
    Square crop centered at $(c_x, c_y)$, clamped safely within $2560 \times 1440$ (0 boundary failures), bilinearly resized to $256 \times 256$.
  - **Why `min_crop_size = 256`:** Prevents excessive up-sampling blur when a small `spike` is $< 150\text{ px}$, keeping small defects near native camera resolution ($1:1$ pixel scale) with surrounding solder pad context.
  - **Visual QC:** 12 multi-panel comparison images audited in Stage E; Stage D was **Accepted with Documented Limitations** (notably that 256 patches are NOT 256 i.i.d. samples because multiple patches share parent images and 74.2% stem from two atomic blocks).

---

## 7. YOLOv8s Architecture and Baseline E0

### Q7.1 (Architecture Selection): Why was YOLOv8s selected instead of YOLOv8n, Faster R-CNN, RT-DETR, or a newer YOLO version?
1. **What we selected:** **YOLOv8s** (`yolov8s.pt`, COCO pretrained, 129 layers, 11.14M params, 28.6 GFLOPs training / 28.4 GFLOPs fused inference).
2. **Why selected:**
   - **Anchor-free decoupled head:** Eliminates manual anchor clustering—critical when aspect ratios vary from tall narrow `spike` boxes to wide `exc_solder` fillets.
   - **Capacity-regularization sweet spot:** Larger than `yolov8n` (3.2M params) for subtle surface textures, yet small enough to avoid catastrophic overfitting on 140 training images and train cleanly in ~3 min on a Colab Tesla T4 (peaking at 4.12 GB VRAM at batch 16).
   - **Framework maturity & stability:** Ultralytics YOLOv8 (`8.4.220` in Colab) is widely benchmarked in industrial inspection literature (2024–2026) with reproducible CLI/API tracking.
3. **Why alternatives were excluded (`PHASE5_STAGE_F_BASELINE_PLAN.md`):**
   - **Faster R-CNN (~41.8M params):** Higher overfitting risk on 140 images, anchor-ratio sensitivity, slower Colab runs.
   - **RT-DETR (~32.9M params):** Transformer attention lacks CNN translational equivariance inductive bias and requires far larger datasets to avoid overfitting.
   - **Newer YOLO variants (e.g., YOLOv10/YOLO11/YOLO12):** Excluded to preserve a stable, well-understood reference detector; if needed later, changing detector backbone would break cross-arm comparability unless re-run across all arms.

### Q7.2 (Experimental Control): Why must the detector architecture and training schedule remain unchanged across E0, E1, and E2?
- **Answer:** To isolate the causal effect of the **data augmentation strategy** alone. If `E2` changed both training data (GAN images) and architecture/optimizer/LR/patience, any $\Delta\text{mAP}$ would be confounded and scientifically uninterpretable.

### Q7.3 (Verified E0 Results): What are your verified E0 real-only baseline results, and why is `spike` the weakest class?
- **Verified E0 Execution (`PHASE5_STAGE_G3A_BASELINE_TRAINING_HANDOFF.md` & `PHASE5_STAGE_G3B_BASELINE_TEST_EVALUATION_HANDOFF.md`):**
  - Trained on Colab Tesla T4 (14,913 MiB), PyTorch `2.14.1+cu130`, Ultralytics `8.4.220`, seed `42`, SGD (`lr0=0.01`, cosine `lrf=0.01`, `wd=0.0005`), batch `16`, `640x640`. Early stopping triggered at **Epoch 57** (patience `25`); `best.pt` selected at **Epoch 32** (21.48 MB).
  - **E0 Augmentation Clarification:** E0 disabled composite ops (`mosaic=0, mixup=0, copy_paste=0, erasing=0`) and rotation (`degrees=0`), but **already enabled mild physical jitter** (`fliplr=0.5, scale=0.1, translate=0.05, hsv_h=0.015, hsv_s=0.4, hsv_v=0.2`). Ultralytics `8.4.220` also logged automatic `albumentations` (`Blur, MedianBlur, ToGray, CLAHE` at `p=0.01`).

| Split | Class | Instances | Precision ($P$) | Recall ($R$) | F1 | AP@0.50 / mAP@0.50 | AP@0.50:0.95 / mAP@0.50:0.95 |
|---|---|---:|---:|---:|---:|---:|---:|
| **Validation** (`best.pt`) | **All** | 51 | 0.803 | 0.766 | 0.784* | **0.824** | **0.588** |
| Validation | `exc_solder` | 26 | 0.801 | 0.846 | 0.823* | 0.926 | 0.729 |
| Validation | `spike` | 15 | 0.798 | 0.600 | 0.685* | 0.604 | 0.430 |
| Validation | `poor_solder` | 10 | 0.809 | 0.852 | 0.830* | 0.942 | 0.605 |
| **Test (Held-Out, `conf=0.25`)** | **All** | **62** | **0.6543** | **0.6269** | **0.6403** | **0.5723** | **0.3912** |
| Test | `exc_solder` | 28 | 0.739 | 0.857 | 0.794 | **0.837** | 0.703 |
| Test | `spike` | 19 | **0.445** | **0.316** | **0.370** | **0.253** | **0.117** |
| Test | `poor_solder` | 15 | 0.779 | 0.708 | 0.742 | **0.626** | 0.353 |

*\*Validation per-class F1 calculated from reported P and R; Test metrics taken directly from Stage G3-B evaluation log and `MetricsCollector`.*

- **Why `spike` is the weakest class (Test AP@0.50 = `25.3%`, Recall = `31.6%`):**
  1. **Fine Spatial Scale & Letterbox Downsampling:** A $2560 \times 1440$ frame shrinks by $0.25\times$ to $640 \times 360$; delicate needle-like solder protrusions shrink to as little as $\sim 16$–$25\text{ px}$ width (minimum Train spike area in $640\times 640$ is $263.6\text{ px}^2$).
  2. **Overlap with `exc_solder`:** 28.5% of spikes sit directly on top of or adjacent to large `exc_solder` fillets, making boundary separation and specular-highlight discrimination difficult.
  3. **Val-to-Test Generalization Gap ($-25.2\%$ overall mAP@0.50, $-35.1\%$ on `spike`):** With only 140 training images (74.2% of boxes from two atomic blocks), the detector overfits training board textures/angles and fails on unseen test specimens.

---

## 8. Detection Metrics (Precision, Recall, F1, IoU, AP, mAP)

### Q8.1 (Formulas & Intuition): Define Precision, Recall, F1-score, AP, mAP@0.50, and mAP@0.50:0.95.
- **Definitions (for a fixed IoU threshold $\tau$ and confidence threshold $c$):**
  - **True Positive (TP):** Predicted box matches a ground-truth box of the same class with $\text{IoU} \ge \tau$ (1-to-1 greedy matching).
  - **False Positive (FP):** Predicted box has no unmatched GT match with $\text{IoU} \ge \tau$ (wrong location, background, duplicate box, or wrong class).
  - **False Negative (FN):** Ground-truth defect missed ($\text{IoU} < \tau$ or below confidence threshold).
  $$\text{Precision } (P) = \frac{TP}{TP + FP}, \quad \text{Recall } (R) = \frac{TP}{TP + FN}, \quad F_1 = \frac{2 \cdot P \cdot R}{P + R}$$
- **Average Precision (AP):** Area under the monotonically interpolated Precision-Recall curve $P(R)$ as confidence varies from $1 \rightarrow 0$:
  $$\text{AP} = \int_0^1 P_{\text{interp}}(R)\, dR$$
- **Mean Average Precision (mAP):** Mean of AP across all $C = 3$ classes:
  $$\text{mAP} = \frac{1}{C} \sum_{k=1}^{C} \text{AP}_k$$
- **Why `mAP@0.50` differs from `mAP@0.50:0.95`:**
  - **`mAP@0.50`** evaluates at a single forgiving overlap $\tau = 0.50$ (did we find the defect roughly in the right place?). In E0 Test, `mAP@0.50 = 0.5723`.
  - **`mAP@0.50:0.95`** averages mAP across 10 thresholds $\tau \in \{0.50, 0.55, \dots, 0.95\}$, heavily penalizing loose bounding-box boundaries. For small `spike` boxes (e.g., $16\times 16$ px), a 2-pixel box shift drops IoU below $0.75$—explaining why E0 `spike` `AP@0.50:0.95` is only `0.117`!

### Q8.2 (Confidence Thresholding): Why was `conf=0.25` frozen before test evaluation?
- **Answer:** Adjusting `conf` after seeing Test predictions maximizes F1/Precision artificially via hindsight bias. Locking `conf=0.25` (selected prior to test) guarantees fair cross-experiment comparison (`E0`, `E1`, `E2`, `E3`).

---

## 9. Conventional Augmentation — E1

### Q9.1 (Design & Controls): Why must conventional augmentation (E1) be evaluated before GAN augmentation (E2)?
- **Answer:** Scientific parsimony (Occam's Razor / ablation hygiene). If simple, zero-training-cost geometric and photometric transformations (`degrees`, `translate`, `scale`, `hsv_*`) already resolve the generalization deficit, heavy generative models are unnecessary. Establishing `E1` creates a strong, honest non-generative reference ceiling: `E2` (GANs) must beat **both `E0` and `E1`** to justify its complexity.

### Q9.2 (E1 vs E0 Distinction): Is E1 comparing "no augmentation" vs "conventional augmentation"?
- **Verified Fact:** **No — and stating otherwise would be factually false.** Audit of `configs/soldef_baseline_yolov8s.yaml` proved `E0` already used mild jitter (`fliplr=0.5, scale=0.1, translate=0.05, hsv_h=0.015, hsv_s=0.4, hsv_v=0.2`). Therefore, `E1` (`configs/soldef_e1_conventional_aug_yolov8s.yaml`) tests **expanded conventional geometric and photometric augmentation**:
  - `degrees`: `0.0` $\rightarrow$ **`8.0`** ($\pm 8^\circ$ rotation)
  - `translate`: `0.05` $\rightarrow$ **`0.10`** ($\pm 10\%$ shift)
  - `scale`: `0.10` $\rightarrow$ **`0.20`** ($[0.80, 1.20]$ zoom)
  - `hsv_s`: `0.40` $\rightarrow$ **`0.50`**, `hsv_v`: `0.20` $\rightarrow$ **`0.35`** (`hsv_h` kept at `0.015`)
  - Composite/synthetic ops (`mosaic`, `mixup`, `copy_paste`, `erasing`), `flipud`, `shear`, `perspective` remain strictly **`0.0`**.

### Q9.3 (Step C Verification & Final Pre-Lock Audit): What did your Step C preview, Ultralytics equivalence audit, negative-image reconciliation, and spike-area check reveal BEFORE E1 training?
- **Verified Step C Empirical Results (`scripts/preview_e1_augmentation.py`, `seed=42`, Train-only):**
  - **Negative-Image Reconciliation:** Frozen Train contains `140` unique images = `135` defect images (`256` target boxes) + **`5` unique `good`-only empty-label negative images** (`WIN_20220408_14_14_21_Pro`, `WIN_20220408_14_17_48_Pro`, `WIN_20220408_14_27_01_Pro`, `WIN_20220330_16_11_49_Pro`, `WIN_20220330_13_29_03_Pro`). Across a `5`-epoch stress test (`700` image passes, `1,280` box transforms), those `5` unique images produce `5 x 5 = 25` empty-label image passes.
  - **Box Integrity:** `0` invalid normalized coordinates, `0` clipped boxes (absorbed by the 140 px top/bottom letterbox margins), `0` boxes dropped by Ultralytics `box_candidates(wh_thr=2, ar_thr=100, area_thr=0.10)` (`100.0%` retention rate).
  - **Small `spike` Area Reconciliation (`188 px²` vs `309.83 px²`):** Both measure the same smallest Train `spike` (`WIN_20220330_13_29_21_Pro`, original $2560\times 1440$ box `50.77 x 83.08 px` = `4,217.75 px²`; preprocessed $640\times 640$ box `12.69 x 20.77 px` = `263.61 px²`). In the visual preview (`rng_vis`), `scale=0.81, rot=+2.23°` produced `10.93 x 17.21 px = 188.08 px²` (`188px` in banner); in the 5-epoch audit (`rng_audit`), the 5 random draws on that stem all had `scale > 1.0`, so the smallest audit box was Epoch 1 (`scale=1.0104, rot=+3.87°` $\rightarrow$ `14.21 x 21.80 px = 309.83 px²`). Theoretical floor at `scale=0.80, rot=0°` is `168.71 px²` (`10.15 x 16.62 px`), well above the `2 px` filter threshold.
  - **Max Spike Box Inflation (`1.3731×`) & Corrected Arithmetic Mean IoU:** Maximum inflation occurred on `WIN_20220408_14_11_46_Pro` (Epoch 5, original `640x640` `spike` `47.50 x 19.69 px = 935.17 px²`, `rot=+7.6519°`, `scale=1.0005` $\rightarrow$ `49.72 x 25.85 px = 1,285.36 px²`, individual IoU $= 1 / 1.3731 = 0.7283$). Computing individual $\text{IoU}_i = (\text{orig\_area}_i \cdot s_i^2) / \text{raw\_transformed\_area}_i$ per box and taking the **arithmetic mean across all individual ratios** yields **`mean_equivalent_box_iou = 0.8765`** for `spike` (`480` boxes; vs `0.8817` for `exc_solder` and `0.8810` for `poor_solder`), rather than taking the naive inverse of mean inflation ($1 / 1.1471 = 0.8718$, which underestimates true mean IoU by Jensen's inequality). This confirms negligible impact on `mAP@0.50` and minor label-looseness noise at strict `IoU >= 0.75` (`mAP@0.50:0.95`).
  - **Horizontal Flip Decision (`fliplr: 0.5` Retained):** Forced-mirror visual inspections confirmed solder fillet gravity, wetting angles, and spike morphology remain physically valid across all 3 classes, and retaining `0.5` preserves parity with `E0`. Background PCB silkscreen text mirroring (`301`, `270`, `R47`) is an acknowledged limitation.
  - **Ultralytics `8.4.220` Equivalence & Live Colab Runtime Audit (Commit `dd1a839` + Local Pre-Lock Fixes):** Executed `scripts/verify_e1_ultralytics_colab.py` in Colab (`Python 3.13.18`, `PyTorch 2.14.1+cu130`, `Ultralytics 8.4.220`, `Albumentations 2.0.8`) across `700` Train passes (`1,280` boxes): `100.0%` (`1,280/1,280`) box retention, `0` invalid coords/classes, `0` edge-touching/clipped boxes (`min_area_px`: `214.19` for `spike`, `2924.36` for `exc_solder`, `3455.9` for `poor_solder`). Confirmed live `Albumentations` ops: `Blur(p=0.01)`, `MedianBlur(p=0.01)`, `ToGray(p=0.01)`, `CLAHE(p=0.01)`, and `RandomBrightnessContrast/RandomGamma/ImageCompression(p=0.0)`. Also uncovered two preview script bugs: (1) `verify_e1_ultralytics_colab.py` previously applied `[:, :, ::-1]` onto an already-RGB `Format` (`bgr=0.0`) tensor (causing a blue-to-orange PNG artifact; training inputs themselves remain valid RGB), and (2) `sample_pngs[:6]` displayed only `nearest_x_boundary` and `poor_solder` panels, excluding the 4 live Colab `spike` PNGs. Both issues, plus full `pipeline_steps` stdout logging, were fixed and verified in Colab Section 12 before Step D training.
- **E1 Training & Held-Out Test Status:** **E1 training (`run_20261219_075015`, 53 epochs, best epoch 28) and corrected dual-pass validation evaluation are COMPLETE. Held-out test evaluation remains DEFERRED (`test` split quarantined until E0, E1, E2, and E3 experimentation and model selection are complete).**

### Q9.4 (Dual-Pass Validation Audit & E0 vs. E1 Results): Why did initial Section 14 validation (`mAP50=0.7564`) differ from training validation (`0.801`), how did you fix it, and what did E1 achieve against E0?
- **Why Initial `model.val(conf=0.25)` Was Invalid for mAP:** In Ultralytics `DetectionValidator`, passing `conf=0.25` sets the NMS pre-filter threshold, discarding detections with score `< 0.25` **before** `ap_per_class()` integrates the Precision-Recall curve. That truncated the PR tail and artificially depressed E1 validation `mAP@0.50` from `0.801` (training-time `conf=0.001` at epoch 28) to `0.7564` (`mAP@0.50:0.95`: `0.560 -> 0.5310`). Furthermore, Ultralytics' `box.mp`/`box.mr` report the F1-maximizing threshold rather than fixed `conf=0.25`. Therefore, the initial `model.val(conf=0.25)` numbers are **not** the official corrected mAP results.
- **Official Corrected Dual-Pass Protocol (`scripts/evaluate_detector_test.py --split val`, Commit `f22f9ce`):**
  1. **Pass 1 (`conf=0.001`):** Full-spectrum `model.val(..., conf=0.001, iou=0.70, rect=False, half=False, max_det=300)` for unbiased `mAP@0.50` and `mAP@0.50:0.95`.
  2. **Pass 2 (`conf=0.25, IoU=0.50`):** `model.predict(..., conf=0.25, iou=0.70, rect=False, half=False, max_det=300)` with per-image, per-class confidence-ordered greedy 1-to-1 matching (`IoU >= 0.50`) for exact `TP/FP/FN`, `P@0.25`, `R@0.25`, `F1@0.25` (both Macro and Micro).
- **Verified E0 vs. E1 Validation Results (`val`: 30 images, 51 boxes; `Ultralytics 8.4.220`):**
  - **Overall:** E1 improved `mAP@0.50` (`0.7732 -> 0.7903`, `+0.0171`), `mAP@0.50:0.95` (`0.5265 -> 0.5568`, `+0.0303`), Macro F1 (`0.7114 -> 0.7253`), and Micro F1 (`0.7455 -> 0.7573`; `TP/FP/FN`: `41/18/10 -> 39/13/12`).
  - **Per-Class (`AP50` / `F1@0.25`):** `exc_solder` (`0.9046 -> 0.8762` / `0.8276 -> 0.8936`), `poor_solder` (`0.8459 -> 0.8857` / `0.6400 -> 0.6897`, `R@0.25=1.0000`), **`spike`** (`0.5691 -> 0.6089` / **`0.6667 -> 0.5926`**, `R@0.25: 0.6000 -> 0.5333`).
  - **Research Implication for E2:** Conventional augmentation improved overall mAP and `poor_solder` but reduced `spike` `F1@0.25`, motivating **E2 class-aware GAN augmentation** prioritizing `spike` while monitoring `poor_solder` and `exc_solder`.

---

## 10. GAN Fundamentals and Mathematical Concepts *(Theoretical / Pre-Implementation)*

### Q10.1 (Mathematical): Write the GAN minimax objective and explain the generator-discriminator relationship.
- **Simple Explanation:** A GAN pits two neural networks against each other in a two-player game: a **Generator ($G$)** that tries to create fake defect patches from random noise $z \sim p_z$, and a **Discriminator ($D$)** that tries to distinguish real training patches $x \sim p_{\text{data}}$ from fake patches $G(z)$.
- **Minimax Value Function (Goodfellow et al., 2014):**
  $$\min_G \max_D V(D, G) = \mathbb{E}_{x \sim p_{\text{data}}(x)}[\log D(x)] + \mathbb{E}_{z \sim p_z(z)}[\log(1 - D(G(z)))]$$
  - For fixed $G$, optimal discriminator is $D^*_G(x) = \frac{p_{\text{data}}(x)}{p_{\text{data}}(x) + p_g(x)}$.
  - Substituting $D^*_G$ minimizes the **Jensen-Shannon Divergence (JSD)**: $C(G) = -\log 4 + 2 \cdot \text{JSD}(p_{\text{data}} \parallel p_g)$, achieving global minimum when $p_g = p_{\text{data}}$.
  - In practice, $G$ maximizes $\mathbb{E}[\log D(G(z))]$ (non-saturating heuristic) to avoid vanishing gradients early in training.

### Q10.2 (Failure Modes): What is mode collapse, and why is it dangerous on a 256-patch defect dataset?
- **Definition:** Mode collapse occurs when $G$ learns to map diverse noise inputs $z$ to only one or a few "safe" outputs that consistently fool $D$, ignoring other true defect variations.
- **Project Danger:** Our Train patch pool has only **32 `poor_solder` patches** and **96 `spike` patches** (with 74.2% coming from two board batches). If $G$ memorizes or collapses onto 3 prototypes, injecting 200 near-identical fake patches into YOLO will worsen overfitting rather than improve test recall!

---

## 11. DCGAN vs Conditional GAN vs Other GAN Architectures *(Theoretical / Planned Comparison)*

### Q11.1: Compare DCGAN, Conditional GAN (cGAN), WGAN-GP, and StyleGAN2-ADA for small industrial defect patches.
| Architecture | Conditioning | Stability on Small Data ($<300$ patches) | Key Strength | Key Limitation / Risk |
|---|---|---|---|---|
| **DCGAN** | Unconditional ($G(z)$) | Moderate (requires per-class separate training) | Simple convolutional baseline | Must train 3 separate generators (32 `poor_solder` patches is very sparse); prone to oscillation |
| **cGAN / AC-GAN** | Class label $y$ ($G(z, y)$) | Better weight sharing across classes | Shared solder-joint/pad backbone learns copper/tin textures across all 256 patches while conditioning defect type $y$ | Class confusion if discriminator weakens; conditioning drift on minority `poor_solder` |
| **WGAN-GP** | Unconditional or Conditional | High gradient stability | Replaces JSD with Earth-Mover (Wasserstein-1) distance + gradient penalty, reducing mode collapse | Higher compute per step (multiple critic updates + GP) |
| **DiffAugment / ADA-GAN** | Any GAN + differentiable aug | Best small-data anti-overfitting | Applies differentiable augmentations to real & fake images *before* $D$, preventing $D$ memorization on $<300$ samples | Requires careful tuning so augmentations don't leak into generated images |

---

## 12. GAN Architecture Selection and Justification *(Planned — Future Phase 6/7)*

- **Current Status:** **NOT YET IMPLEMENTED OR TRAINED.**
- **Planned Selection Principles (from `PROJECT_CONTEXT.md` & `AGENTS.md`):**
  1. Start with a reproducible DCGAN / Conditional GAN baseline operating on the verified Stage D $256 \times 256$ Train patches (`outputs/preprocessing/soldef/phase_d/patches/`).
  2. Never train on Validation or Test patches.
  3. Address small-sample discriminator memorization (especially for `poor_solder` with 32 patches) via regularization/differentiable augmentation and strict memorization checks (nearest-neighbor cosine/LPIPS distance to real Train patches).
  4. **Label Validity Rule:** A raw $256 \times 256$ GAN crop does not automatically become a valid full-image $640 \times 640$ YOLO detection sample unless either (a) its bounding box within the patch or (b) its compositing/placement geometry back onto clean/background PCB regions is verified and label-validated!

---

## 13. Synthetic Image Quality Evaluation *(Theoretical / Protocol Defined)*

### Q13.1: Why are FID, KID, LPIPS, SSIM, and PSNR relevant, and what are their limitations?
| Metric | Measures | Suitable for Unpaired GAN Patches? | Critical Limitations in Our Project |
|---|---|---|---|
| **FID** (Fréchet Inception Distance) | Distance between Gaussian fits $(\mu, \Sigma)$ of real vs. generated Inception-V3 features | **Yes (with caution)** | Biased upward on tiny sample sizes ($N = 32$ `poor_solder`, $N = 96$ `spike`), and Inception-V3 is trained on ImageNet, not solder micrographs. |
| **KID** (Kernel Inception Distance) | Unbiased squared MMD with polynomial kernel on Inception features | **Yes (preferred over FID for small N)** | Unbiased estimator handles $N < 300$ better than FID, though still depends on ImageNet feature representations. |
| **LPIPS** | Learned Perceptual Image Patch Similarity (VGG/AlexNet feature distance) | **Yes, for intra-class diversity & nearest-neighbor memorization checks** | High LPIPS between real & fake doesn't guarantee realism; *very low* min-LPIPS to a real training patch warns of **GAN memorization**. |
| **SSIM / PSNR** | Pixel-level structural/luminance fidelity relative to a reference image | **NO — Do NOT use indiscriminately on unpaired GAN outputs** | Requires paired pixel-aligned ground truth. Applying PSNR/SSIM between random real and generated images penalizes valid spatial diversity! |

### Q13.2: How do you know synthetic images are actually useful rather than just visually realistic?
- **Answer:** Visual quality (FID/KID/human QC) is **necessary but not sufficient**. Utility is proven ONLY if adding validated synthetic samples to the Train split (`E2`) improves **downstream YOLOv8s detection metrics (`mAP@0.50`, `AP_spike`, `AP_poor_solder`, Recall) on the unchanged, real-only held-out Test split** compared against `E0` and `E1`.

---

## 14. GAN Augmentation — E2 *(Planned — Not Started)*

- **Current Status:** **PENDING** completion of `E1` and Phase 6/7 GAN training.
- **Protocol:** Train GAN exclusively on Train patches $\rightarrow$ filter/validate synthetic quality & labels $\rightarrow$ inject into Train partition only $\rightarrow$ train YOLOv8s using exact `E0` detector hyperparameters $\rightarrow$ evaluate once on frozen Test split (`30` images, `62` boxes).

---

## 15. Class-Targeted Augmentation — E3 *(Planned — Not Started)*

- **Motivation from E0 Results:** In `E0`, `exc_solder` already achieves `83.7%` Test AP@0.50, whereas `spike` achieves only `25.3%` and `poor_solder` `62.6%`. Uniformly oversampling `exc_solder` could worsen class imbalance. Class-targeted augmentation (`E3`) focuses synthetic budget specifically on underrepresented/hard classes (`spike`, `poor_solder`) and tests whether combining validated GAN samples with conservative conventional augmentations outperforms `E1` and `E2`.
- **Current Status:** **PLANNED (Future Phase).**

---

## 16. Experimental Comparison and Ablation Studies

### Master Experiment Tracking Table *(Strict Verified vs Pending Status)*
| Arm | Training Data | Augmentation Policy | Test `mAP@0.50` | Test `mAP@0.50:0.95` | Test `AP@0.50` (`exc` / `spk` / `poor`) | Status |
|---|---|---|---|---|---|---|
| **E0** | Real Train (140 imgs, 256 bxs) | Mild baseline (`fliplr=0.5, scale=0.1, trans=0.05, hsv`) | **0.5723** | **0.3912** | **0.837 / 0.253 / 0.626** | **VERIFIED (`ab8da96`)** |
| **E1** | Real Train (140 imgs, 256 bxs) | Expanded conventional (`deg=8, trans=0.1, scale=0.2, hsv_s=0.5, hsv_v=0.35`) | *PENDING* | *PENDING* | *PENDING* | **Step B/C Ready (Not Trained)** |
| **E2** | Real Train + Validated GAN | Same detector controls as E0 | *PENDING* | *PENDING* | *PENDING* | **Planned (Phase 7–9)** |
| **E3** | Real Train + Conv + Targeted GAN | Class-targeted (`spike` / `poor_solder`) | *PENDING* | *PENDING* | *PENDING* | **Planned (Phase 9)** |

---

## 17. Research Papers and Benchmark Comparisons

- **Authoritative Dataset Source:** SolDef_AI dataset (Aerospace PCB solder defect inspection under ESA ECSS-Q-ST-70-38C, published in *MDPI Journal of Manufacturing and Materials Processing [JMMP]*, May 2024).
- **Critical Viva Warning on Literature Comparison:**
  - The original SolDef_AI paper employs instance segmentation (e.g., Mask R-CNN) and different dataset subsets/splits across $V_1/V_2/V_{2.1}$.
  - Other papers collected in `Final Ref Papers/` cover medical, steel-surface, wafer, micro-LED, and PCB defect generation/detection (such as weak-feature GANs, mask-guided defect generation, self-attention DCGANs, and survey papers).
  - **Rule:** Never compare our 3-class $V_2+V_{2.1}$ YOLOv8s Test `mAP@0.50 = 0.5723` directly against another paper's mAP without matching the **exact dataset subset, task (segmentation vs. detection), class list, resolution, and leakage-safe split protocol**. Direct causal comparison in this thesis occurs strictly across `E0`, `E1`, `E2`, and `E3` on our identical frozen benchmark.

---

## 18. Limitations, Threats to Validity and Future Work

1. **Small Dataset & Small Minority Test Support:** Total side-view benchmark has 200 images; Test split has only 30 images and 15 `poor_solder` / 19 `spike` boxes. Single misdetections shift per-class recall by 5–7%.
2. **Grouping Provenance Uncertainty:** 14 groups are filename-verified (`_C1`..`_C14`), 50 are inferred chronologically, and 2 atomic fallback blocks (`CS2_R0805`, `CS6_R0805`) contain **74.2%** of Train defect annotations. Multi-view leakage is mathematically zero across groups, but shared board textures cannot be ruled out completely.
3. **Incomplete `good` Annotation Coverage:** Unannotated regions on defective boards may contain compliant joints, preventing `good` from being treated as an exhaustive detector class.
4. **Colab Non-Determinism & Implicit Albumentations:** Even with `seed=42, deterministic=True`, GPU CUDA atomics and Ultralytics' default `albumentations` (`Blur/CLAHE p=0.01`) introduce minor environment coupling (documented and held constant across E0 and E1).
5. **GAN Memorization & Label-Compositing Risk (Future E2):** Generating realistic isolated $256 \times 256$ defect patches does not automatically yield realistic full-board $640 \times 640$ YOLO images without careful blending and box verification.

---

## 19. Difficult Panelist Questions and Critical Grilling

### Q19.1: *"Your Validation mAP@0.50 in E0 was 82.4%, but Test mAP@0.50 crashed to 57.2%. Doesn't that mean your model overfit or your split is flawed?"*
- **Answer:** The **25.2 percentage point drop** is precisely why strict group-aware test quarantine matters! First, our split has **0 image overlap and 0 group overlap** across 66 units, so the test set genuinely represents unseen capture groups/components (`CS*` specimens not in Train). Second, with only 140 training images dominated by two atomic blocks (74.2%), YOLOv8s memorizes board appearance on Train/Val, which collapses on novel test joints—most severely on small `spike` protrusions (`60.4%` Val $\rightarrow$ `25.3%` Test). Rather than a flawed split, this proves real-only training with 140 images does not generalize and motivates `E1` and `E2`.

### Q19.2: *"Your E0 baseline already used `fliplr=0.5`, `scale=0.1`, `translate=0.05`, and HSV jitter. Isn't comparing E1 against E0 unfair or redundant?"*
- **Answer:** That was deliberately caught during our pre-E1 audit. `E0` disabled composite synthetic operators (`mosaic, mixup, copy_paste, erasing=0`) and rotation (`degrees=0`), while using mild baseline jitter. Therefore, we explicitly frame `E1` as **expanded conventional augmentation** (adding $\pm 8^\circ$ rotation, $2\times$ translation, $2\times$ scaling, and stronger saturation/brightness jitter), NOT "zero augmentation vs. conventional augmentation". If desired for an extra ablation, a strict zero-aug `E0-raw` run can also be logged separately using identical controls.

### Q19.3: *"What happens if E1 improves over E0, but E2 (GAN) does NOT beat E1?"*
- **Answer:** That is a completely valid, publishable negative/comparative finding. It would demonstrate that for a 140-image dataset where 74.2% of samples come from two board blocks, geometric/photometric invariance (`E1`) provides more reliable regularization than GAN samples trained on scarce patches (`32` `poor_solder`, `96` `spike`), or point toward class-targeted `E3` / diffusion / stronger small-data GAN regularization (`DiffAugment`).

### Q19.4: *"What happens if GAN augmentation improves FID/KID (looks visually realistic) yet reduces detector mAP on the Test set?"*
- **Answer:** Visual realism $\neq$ detector utility. Possible causes include: (1) **domain shift / blending seams** around pasted defects creating false cues that the detector exploits instead of true solder features, (2) **mode collapse** reducing gradient diversity, or (3) **noisy synthetic bounding boxes** misaligned with actual generated defect boundaries. That is why we enforce separate generator quality evaluation (FID/KID/LPIPS) AND strict downstream real-test detector validation.

### Q19.5: *"How can 30 test images (only 19 spikes and 15 poor_solder) support statistically strong conclusions?"*
- **Answer:** It cannot support high-powered asymptotic claims, and we explicitly label minority `poor_solder` and `spike` test metrics as **exploratory / indicative** with high single-instance variance ($1/15 = 6.7\%$ recall shift per box). To mitigate single-run noise in final comparative evaluation, multi-seed runs (e.g., 3 seeds) and qualitative error inspection (confusion matrices + FP/FN visual audit) are planned where compute permits.

### Q19.6: *"Why didn't you enable `mosaic=1.0` in E1? Almost every YOLO paper uses Mosaic."*
- **Answer:** Mosaic stitches 4 images into composite multi-image grids with artificial border seams and shrinks objects inside sub-quadrants (making tiny `spike` boxes even smaller). More importantly, Mosaic is a **composite synthetic multi-image operator** rather than a single-image geometric/photometric augmentation; enabling it in `E1` would confound the clean comparison between single-image conventional invariance and GAN-synthesized image augmentation (`E2`).

### Q19.7: *"Why did you audit horizontal flipping (`fliplr`) visually before locking E1?"*
- **Answer:** Standard CV pipelines apply `fliplr=0.5` blindly. In microscopy inspection, asymmetric lighting, pad polarity, or silkscreen markings (`301`, `270`, `R47`) could theoretically invalidate mirroring. Step C visual inspection verified that solder fillet gravity, pad wetting morphology, and spike geometry remain physically realistic when horizontally mirrored, with only background silkscreen numerals appearing reversed.

---

## 20. Phase-wise Implementation and Decision History

| Stage / Phase | Scope & Environment | Key Verified Outcomes & Decisions | Status |
|---|---|---|---|
| **Phase 0–3 (Ceramic)** | Local CPU + Colab design | Audited 2,892 images / 7,689 boxes; resolved 189 leaky vendor groups into 1,997 leakage-free groups; dual preprocessing (`256` & `640`); 46 tests passing. | **Completed & Preserved** |
| **Stage A–C (SolDef)** | Local CPU (`SolDefAdapter`) | Transitioned primary benchmark to SolDef_AI $V_2+V_{2.1}$ (200 imgs, 66 groups, 369 target boxes, 0 leakage); separated exploratory $V_1$ (228 imgs) & excluded 1,208 unlabeled imgs; 54 tests passing. | **Completed & Audited** |
| **Stage D–E (SolDef)** | Local CPU | Extracted 256 Train-only $256\times 256$ GAN patches; letterboxed 200 $640\times 640$ detector images; 12 visual QC panels; accepted with documented limitations in Stage E audit; 61 tests passing. | **Completed & Accepted** |
| **Stage F–G2 (E0 Infra)** | Local CPU + Colab dry run | Planned & built `train_detector_baseline.py`, `evaluate_detector_test.py`, `DetectorDatasetValidator`, `MetricsCollector`; verified 140/30/30 dataset + `--dry-run` in Colab; 74 tests passing. | **Completed & Verified** |
| **Stage G3-A (E0 Train)** | Colab Tesla T4 (`97e77ea`) | Trained YOLOv8s real-only baseline (57/120 epochs, early stopped, best Epoch 32). Val `mAP@0.50 = 0.824`, `mAP@0.50:0.95 = 0.588`. Test 100% quarantined. | **Completed & Accepted** |
| **Stage G3-B (E0 Test)** | Colab Tesla T4 (`ab8da96`) | Single-pass test eval at `conf=0.25`: Test `mAP@0.50 = 0.5723`, `mAP@0.50:0.95 = 0.3912`, `P=0.6543`, `R=0.6269`, `F1=0.6403` (`exc=0.837`, `poor=0.626`, `spike=0.253`). | **Completed & Accepted** |
| **Phase 5 Stage H (E1 Step B/C)** | Local CPU | Created `configs/soldef_e1_conventional_aug_yolov8s.yaml`; built Ultralytics-faithful preview & bbox audit (`1,280` box transforms, `100%` retention, `0` clipping); inspected `fliplr` & E1 visual panels; created `docs/VIVA_GRILLING_QA.md`. | **Step B/C Done — Awaiting User Review** |
| **Phase 5 Stage H (E1 Step D–F)** | Colab Tesla T4 (Next) | Full E1 training, Val/Test evaluation (`conf=0.25`), and E0 vs. E1 comparison. | **PENDING (Not Started)** |
| **Phase 6–9 (GAN E2/E3)** | Local + Colab GPU | GAN training on 256 Train patches, FID/KID/LPIPS + memorization audit, validated label compositing, E2 & E3 detector training and ablation. | **PLANNED (Not Started)** |
