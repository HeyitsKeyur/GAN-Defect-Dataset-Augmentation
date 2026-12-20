# PHASE 5 (STAGE I-C) — E2 Inpainting Training-Pair Feasibility & Architecture Decision

**Project Title:** Defect Dataset Augmentation using Generative Adversarial Networks (GAN)  
**Benchmark:** SolDef_AI Primary Side-View ($V_2 + V_{2.1}$)  
**Git Branch:** `soldef-dataset-migration` | **Commit:** `5bfb6b041803e4cf56d1d03067f9a5e7a8382911`  
**Stage:** Phase 5 (Stage I-C) — Read-Only Training-Pair & Architecture Decision Analysis

> **Strict Read-Only Statement:** No GAN or detector was trained, no synthetic images were generated, no datasets/annotations/splits/configs/code were modified, Validation and Test splits were not accessed, and no Git commit or push occurred.

---

## 1. Executive Summary

Stage I-B established that `100%` (`306/306`) of Train LabelMe annotations are valid polygons (`256` defects + `50` `good`). Stage I-C tests whether those polygons actually yield **valid inpainting training pairs** for generating *new* defects on *normal* solder joints.

**Core Finding:** **Valid polygon masks do NOT automatically yield valid normal-to-defect inpainting training pairs.**
- Of the `43` Train images containing `50` `good` polygons, **`38 / 43` (`88.4%`) also contain defects elsewhere in the image**, and **`8 / 50` `good` polygons directly overlap (`IoU > 0`) a defect polygon**. Only **`5` images** are completely defect-free `good`-only images.
- The dataset contains **`0` genuine paired `(normal_joint, same_joint_with_defect)` examples**.
- Training a standard Pix2Pix/L1 inpainting network by masking out an existing defect (**Strategy A**) teaches **context-to-defect reconstruction** on already-defective surroundings, creating a **train-inference context mismatch** when applied to normal `good` joints—and risks deterministic memorization rather than novel `spike` diversity.

**Architecture Decision (Evidence-Backed):**
Select **Option B — Class-Conditional WGAN-GP + DiffAugment trained on the `225` clean single-box Train patches, followed by scale-matched controlled compositing onto real Train backgrounds** as the **primary E2 prototype**, with **Option C (Hybrid: Dilated-Mask Inpainting with Unpaired Adversarial Critic on normal joints)** held as a structured secondary option if compositing seams degrade detector precision.

---

## 2. Evidence and Audited Counts (Frozen Train Split: `140` Images)

| Audited Quantity | Verified Count | Source |
|---|---:|---|
| Train images (`2560 × 1440`) | `140` (`135` defect + `5` `good`-only) | `outputs/splits/soldef/phase1/train.csv` |
| Total LabelMe polygon shapes | `306` (`100%` valid polygons) | Raw Train LabelMe JSONs |
| Target defect patches (`256×256`) | `256` (`128 exc_solder`, `96 spike`, `32 poor_solder`) | `patch_manifest.csv` |
| Clean single-box patches | `225` (`113 exc_solder`, `83 spike`, `29 poor_solder`) | `patches/labels/*.txt` |
| Multi-box overlapping patches (`IoU > 0`) | `31` (`25 exc_solder+spike`, `6 poor_solder+spike`) | `patches/labels/*.txt` |
| `good` polygons | `50` across `43` images (`16` groups) | Raw Train LabelMe JSONs |
| Non-overlapping `good` polygons | `42` (`50` minus `8` overlapping a defect) | Raw Train LabelMe JSONs |
| Paired `(same_joint_good, same_joint_defect)` | **`0`** | Raw Train LabelMe JSONs |

---

## 3. Normal-Background Availability (`50` `good` Polygons)

1. **What Each `good` Polygon Covers:** `width = 224.6–611.3 px` (med `418.8 px`), `height = 307.6–553.1 px` (med `452.6 px`), `area = 77,696–288,359 px²` (med `189,527 px²`). Each `good` polygon covers a **complete solder-fillet joint** (comparable to `exc_solder` med `164,756 px²` and `poor_solder` med `138,125 px²`), inside `2560×1440` images with full pad, resistor body, and PCB context.
2. **`good` $\neq$ Defect-Free Image:** Only **`5` images** are completely defect-free (`good`-only). **`38 / 43` images** with `good` polygons also contain defects (`23 exc_solder`, `20 spike`, `6 poor_solder` co-occurrences), and **`8 / 50` `good` polygons overlap (`IoU > 0`) a defect polygon**. Thus, only **`42` `good` joint regions** are defect-free at the joint level.
3. **Background Diversity:** The `50` `good` polygons span `16` Train groups, but **`28 / 50` (`56.0%`)** come from `CS6_R0805_atomic_block` (`24`) and `CS2_R0805_atomic_block` (`4`); the remaining `14` groups have `1–3` `good` polygons each.

---

## 4. Training-Pair Feasibility & Reconstruction vs. Synthesis Distinction

### Strategy A — Defect Reconstruction (`Mask Existing Defect -> Reconstruct Original`)
- **Inputs & Targets:** `(defective_patch * (1 - M_defect), M_defect, class_id)` $\to$ `original_defective_patch`.
- **Losses:** L1/L2 pixel reconstruction + perceptual/LPIPS + PatchGAN adversarial loss.
- **Dataset Support:** **Yes (`256` pairs)**.
- **Critical Limitation (Reconstruction $\neq$ Synthesis):**
  - L1 reconstruction pushes $G$ to memorize and invert the masked region from boundary cues.
  - **Train-Inference Mismatch:** During training, unmasked pixels around `M_defect` belong to a *defective* joint; during inference on a `good` joint, unmasked pixels belong to a *normal* joint. If `M_defect` is dilated to hide the whole joint, L1 reconstruction loses spatial guidance and collapses toward average templates.

### Strategy B — Normal-Background Defect Synthesis (`Normal Joint + Mask -> Defective Joint`)
- **Inputs & Targets:** `(normal_good_joint, target_mask, target_class)` $\to$ `synthetic_defective_joint`.
- **Losses:** Cannot use paired L1 reconstruction because **zero paired `(normal_joint, same_joint_with_defect)` ground truth exists**; would require **unpaired** adversarial/CycleGAN/CUT training.
- **Dataset Support:** **Not supported as paired supervision** (`0` pairs; only `42` unpaired defect-free `good` joints vs `256` defective joints). Claiming unpaired `good` and defective joints are paired ground truth would be scientifically invalid.

### Strategy C — Conditional Patch Generation (`z, y -> Patch`) + Controlled Compositing
- **Inputs & Targets:** `(noise z, class_id y)` $\to$ `256×256` defect patch trained against real Train patches (`225` clean single-box patches: `113 exc_solder`, `83 spike`, `29 poor_solder`), then composited onto valid Train PCB/joint backgrounds (`42` defect-free `good` joints + clean `2560×1440` Train scenes).
- **Losses:** Wasserstein-1 + Gradient Penalty (`WGAN-GP`) + **DiffAugment** (applied identically to real and fake patches).
- **Dataset Support:** **Directly supported without fake paired targets.** Preserves genuine stochastic diversity via $z$ and avoids cross-class contamination from the `31` mixed patches.
- **Risk:** Small `poor_solder` count (`29` clean patches) requires shared conditional backbone + DiffAugment + strict nearest-neighbor memorization filtering.

---

## 5. Annotation Integrity & Class-Conditioning Feasibility

1. **Input Mask $\neq$ Guaranteed Output BBox:** In Strategy A/B, a generated defect (especially a `spike` tip or solder overflow) can bleed outside the input mask or fail to fill it. Therefore, input masks act as **soft spatial conditions / initialization**, NOT automatic ground-truth labels.
2. **Validating Generated Boundaries & Producing Detector BBoxes:**
   - For **Strategy C (Compositing)**, the pasted patch's foreground defect envelope + scale-matched paste coordinates `(paste_x, paste_y, S_det)` define the candidate bbox, which must pass: (a) **non-overlap check** against existing neighbor GT boxes in the target Train image, (b) **visual QC** confirming defect morphology matches the assigned class, and (c) **auxiliary Train-only detector/classifier sanity check** (rejecting unrecognizable or wrong-class composites).
3. **Class Conditioning (`exc_solder`, `spike`, `poor_solder`):**
   - **Shared conditional training** across all `225` clean patches (`113 / 83 / 29`) is strongly preferred over 3 separate models so `poor_solder` (`29`) and `spike` (`83`) share low-level solder/pad representations with `exc_solder` (`113`).
   - Mixed patches (`31`) require multi-channel masks if used in spatial models; excluding them in Strategy C gives clean single-class conditioning (`225` patches).

---

## 6. Architecture Decision Matrix

*(Scores 1–5, where 5 = best/most favorable; separated into evidence-backed scores vs. hypotheses.)*

| Criterion | A. Mask-Cond. U-Net + PatchGAN Inpainting | B. Cond. WGAN-GP + DiffAugment + Compositing | C. Hybrid (Dilated Inpainting + Unpaired Critic) |
|---|---|---|---|
| **Training-Pair Availability** | `3` (256 reconstruction pairs; `0` normal-to-defect pairs) | **`5`** (225 clean patches + 42 `good` backgrounds; no fake pairs) | `3` (requires unpaired normal/defect balancing) |
| **Spatial Control** | **`5`** (pixel-level mask) | `4` (controlled paste location & scale) | **`5`** (pixel-level mask) |
| **Defect-Class Control** | `4` (multi-channel mask handles `31` mixed) | `4` (shared class embedding on `225` clean) | `4` |
| **Annotation Reliability** | `4` (must verify no bleed outside mask) | **`4–5`** (exact paste geometry + QC gate) | `4` |
| **Background Realism** | **`5`** (preserves unmasked real scene) | `3–4` (depends on Poisson/feathered blending) | **`4–5`** |
| **Memorisation Risk (lower risk = higher score)** | `2` (L1 reconstruction memorizes training defects) | **`3–4`** (stochastic $z$ + DiffAugment, still watch `n=29`) | `3` |
| **Implementation Complexity** | `3` (mask rasterization + dilation + blending) | **`4`** (standard WGAN-GP + DiffAugment + paste) | `2` (most complex loss & training balance) |
| **Suitability for Available Data** | `3` (train-inference mismatch on `good` joints) | **`4–5`** (honest fit for unpaired small data) | `3–4` (good Phase 2 ablation if seams hurt) |

---

## 7. Recommended E2 Architecture & Experimental Design

### Recommended Primary E2 Architecture: **Option B (Class-Conditional WGAN-GP + DiffAugment + Scale-Matched Compositing)**
- **Rationale:**
  1. **Data-Honest:** Requires zero fabricated `(normal, defect)` pairs.
  2. **True Generative Diversity:** Stochastic latent $z$ + DiffAugment avoids deterministic L1 mask reconstruction/memorization.
  3. **Clean Class Conditioning:** Uses the `225` clean single-box Train patches (`113 exc_solder`, `83 spike`, `29 poor_solder`) with a shared conditional backbone.
  4. **Exact Detector Integration:** Scale-matched compositing onto real Train backgrounds (`42` defect-free `good` joints + clean `2560×1440` Train regions) eliminates `256×256` center-location bias and provides exact `640×640` bounding boxes.
- **Hypothesis to Test:** Option B will improve validation `spike` and `poor_solder` detection over E0/E1 if composited seams are realistic; if seam artifacts cause false positives, **Option C (Hybrid dilated-hole inpainting)** is the designated fallback.

### Proposed E2 Experimental Design (Distinct from E1 & E3)
- **E2 Scope vs. E3:** **E2** evaluates general class-aware GAN augmentation across the three target classes (`exc_solder`, `spike`, `poor_solder`) under controlled validation sweeps; any later **E3** experiment remains reserved for class-targeted / specialized augmentation strategies.
- **GAN Training Data:** Strictly the `225` clean single-box Train patches (Train split only; `0` Val/Test access).
- **Sample Selection Gate:** (1) Group-aware Train-only nearest-neighbor LPIPS check (reject verbatim memorization of `CS6_R0805`/`CS2_R0805`), (2) intra-class LPIPS diversity check, (3) visual QC of morphology & seam blending, and (4) bbox non-overlap check on target Train images.
- **Detector Training & Ratio Selection:** Train **YOLOv8s** (`yolov8s.pt`, `imgsz=640`, `SGD`, `seed=42`, `epochs=120`, `patience=25`) on `Real Train (140 images) + Accepted Synthetic Composites`. Evaluate conservative synthetic-to-real ratios strictly on the **Validation split (`30` images, `51` boxes)** using the **dual-pass protocol** (`conf=0.001` mAP + `conf=0.25, IoU=0.50` P/R/F1). **Test split (`30` images, `62` boxes) remains quarantined.**

---

## 8. Remaining Risks, Unresolved Questions & Proposed Validation Gates
1. **Risks:** (a) `n=29` clean `poor_solder` patches may still overfit even with DiffAugment; (b) `74.2%` `CS6_R0805`/`CS2_R0805` dominance; (c) compositing boundary seams acting as detector shortcuts.
2. **Proposed Stages & Gates (Before Any Detector Training):**
   - **Gate 1 (GAN Prototype & Quality Audit):** Train Conditional WGAN-GP + DiffAugment on Train-only `225` patches; verify convergence, KID, intra-class LPIPS, and group-aware NN-LPIPS memorization check.
   - **Gate 2 (Compositing & Annotation QC):** Composite onto Train backgrounds; verify zero label overlap, scale alignment, and human visual QC of `640×640` scenes.
   - **Gate 3 (E2 Detector Training & Val Comparison):** Train YOLOv8s and compare against frozen E0 and E1 on Validation (`dual-pass` protocol).
