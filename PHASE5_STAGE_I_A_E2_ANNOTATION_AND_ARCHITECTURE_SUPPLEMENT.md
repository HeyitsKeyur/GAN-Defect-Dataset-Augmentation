# PHASE 5 (STAGE I-A) — E2 Annotation, Geometry & Architecture Supplement

**Project Title:** Defect Dataset Augmentation using Generative Adversarial Networks (GAN)  
**Benchmark:** SolDef_AI Primary Side-View ($V_2 + V_{2.1}$)  
**Git Branch:** `soldef-dataset-migration` | **Commit:** `5bfb6b041803e4cf56d1d03067f9a5e7a8382911`  
**Stage:** Phase 5 (Stage I-A) — Read-Only Supplementary Verification (No Training, No Code Edits)

> **Evidence Separation:** Every section distinguishes **Verified Measurements** (computed directly from `outputs/preprocessing/soldef/phase_d/` and `src/data/preprocessing/soldef_patch_extractor.py`), **Inferences**, **Recommendations**, and **Unresolved Issues**.

---

## 1. Multi-Box Patch Analysis

### Verified Measurements (`256` Patch Label Files in `patches/labels/*.txt`)
- **Patch Count vs. Instance Count:** The `256` count (`128 exc_solder`, `96 spike`, `32 poor_solder`) represents **extracted patch count** (one patch per eligible target defect), **not** total object instances inside the patches. Across all `256` label files, there are **`287` YOLO bounding-box instances** (`138 exc_solder`, `114 spike`, `35 poor_solder`) — `31` extra co-occurring neighbor defect instances.
- **Single-Box vs. Multi-Box Patches:**
  - **Single-box patches:** `225 / 256` (`87.9%`)
  - **Multi-box patches (all 2 boxes):** `31 / 256` (`12.1%`)
  - **Same-class multi-box patches:** `0`
  - **Different-class multi-box patches:** `31` (and **all `31` pairs overlap with `IoU > 0`**)

| Patch Class Combination | Patch Count | % of 256 | Multi-Class Coexistence? |
|---|---:|---:|---|
| `('exc_solder',)` only | `113` | `44.1%` | No (single box) |
| `('spike',)` only | `83` | `32.4%` | No (single box) |
| `('poor_solder',)` only | `29` | `11.3%` | No (single box) |
| `('exc_solder', 'spike')` | `25` | `9.8%` | **Yes** (`IoU > 0`) |
| `('poor_solder', 'spike')` | `6` | `2.3%` | **Yes** (`IoU > 0`) |
| **Total** | **`256`** | **`100.0%`** | **`31` multi-class patches** |

### Inference
- **Can all `256` patches be used with simple single-class conditioning?** **Not cleanly without care.** In `31` patches (`12.1%`), a `spike` coexists with an `exc_solder` or `poor_solder` fillet (`IoU > 0`). Simple single-class conditioning on all `256` patches will expose the `exc_solder` class token to `spike` features (and vice versa), creating class-conditioning ambiguity. Filtering to the `225` single-box patches (`113 exc_solder`, `83 spike`, `29 poor_solder`) for isolated class generation—or using spatial/multi-label conditioning—avoids cross-class contamination.

---

## 2. Patch and Defect Geometry (`287` Boxes in `256×256` Space)

### Verified Measurements

| Class (`n` boxes) | Width (px) `[min, med, max]` | Height (px) `[min, med, max]` | Area (px²) `[min, med, max]` | Rel. Area `[min, med, max]` | Dist. from Center (px) `[min, med, max]` | Min Edge Dist. (px) `[min, med, max]` |
|---|---|---|---|---|---|---|
| **`exc_solder` (`138`)** | `93.0, 168.6, 256.0` | `131.6, 182.5, 256.0` | `17,002, 28,672, 65,536` | `0.2594, 0.4375, 1.0000` | `0.0, 0.2, 48.8` | `0.0, 36.6, 36.9` |
| **`spike` (`114`)** | `34.6, 131.3, 182.9` | `29.6, 182.2, 182.9` | `1,026, 22,686, 33,216` | `0.0157, 0.3462, 0.5068` | `0.1, 0.2, 114.1` | `0.0, 36.7, 86.4` |
| **`poor_solder` (`35`)** | `107.4, 158.1, 256.0` | `151.9, 182.4, 256.0` | `19,584, 27,861, 65,536` | `0.2988, 0.4251, 1.0000` | `0.0, 0.2, 13.7` | `0.0, 36.6, 36.8` |

*(Note: `area = 65,536 px²` / `rel_area = 1.0000` and `dist_c = 114.1 px` come from co-occurring neighbor boxes in the `31` multi-box patches, not the centered primary target.)*

### Inference: Center-Location Bias vs. Compositing
- Every primary target defect sits within **`0.2 px` (median)** of `(128, 128)` with a `~36.6 px` margin (`1 / 1.4 = 71.4%` max span).
- **Direct detector training on `256×256` patches** would inject severe **center-location bias** and scale mismatch against `640×640` scenes.
- **Compositing generated patches onto `640×640` (or `2560×1440`) real Train PCB images** at real solder-joint positions eliminates center-location bias—provided the pasted patch matches local joint scale and blends cleanly.

---

## 3. Annotation and Compositing Feasibility

### Verified Measurements (`src/data/preprocessing/soldef_patch_extractor.py` & Raw LabelMe Check)
1. **Entire Defect & Context:** `extract_soldef_patches()` computes `crop_dim = max(256, ceil(max(t_w, t_h) * 1.4))`, retaining `100%` of the target defect (`0` boundary-clamped crops) and `20%` context margin per side.
2. **Multiple Annotations Retained:** Lines 212–245 project **all** source boxes into the crop and retain neighbors passing `min_retention_ratio` and `min_clipped_area`, producing the `31` two-box patch labels.
3. **Masks vs. Bounding Boxes:** Raw LabelMe JSONs contain polygon points (verified: e.g., `26`-point `spike` polygon, `21`-point `exc_solder` polygon), **but Stage D exported YOLO axis-aligned bounding boxes only—no pixel-level masks exist in `outputs/preprocessing/soldef/phase_d/`**. A defect's exact silhouette cannot be inferred from a YOLO bounding box alone (especially diagonal `spike` protrusions).
4. **Scale-Matched Compositing Math:** `patch_manifest.csv` records `crop_extent` (`256–892 px`) and `scale_factor = 256 / crop_extent`. When pasting a synthetic `256×256` patch of known `crop_extent` onto a `640×640` detector image (which has `scale = 0.25` relative to `2560×1440`) at top-left `(paste_x, paste_y)`:
   - Target paste size in `640×640` space: $S_{\text{det}} = \text{crop\_extent} \times 0.25$ (`64–223 px`).
   - Transformed bbox from normalized patch coords $[p_{x1}, p_{y1}, p_{x2}, p_{y2}] \in [0, 1]$:
     $$x_{\text{det}} = \text{paste}_x + p_x \cdot S_{\text{det}}, \quad y_{\text{det}} = \text{paste}_y + p_y \cdot S_{\text{det}}$$

---

## 4. Atomic Group Concentration (`74.2%` in 2 Blocks)

### Verified Measurements

| Group Partition | `exc_solder` | `spike` | `poor_solder` | Total Patches | % of 256 |
|---|---:|---:|---:|---:|---:|
| **`CS6_R0805_atomic_block`** | `74` | `30` | `13` | **`117`** | `45.7%` |
| **`CS2_R0805_atomic_block`** | `24` | `44` | `5` | **`73`** | `28.5%` |
| **Combined 2 Atomic Blocks** | `98` (`76.6%`) | **`74` (`77.1%`)** | `18` (`56.3%`) | **`190`** | **`74.2%`** |
| **Remaining `27` Train Groups** | `30` (`23.4%`) | `22` (`22.9%`) | `14` (`43.8%`) | **`66`** | `25.8%` |

### Inference
- **`CS2_R0805` + `CS6_R0805` dominate `spike` (`77.1%`) and `exc_solder` (`76.6%`).** A GAN trained without group awareness risks memorizing `R0805` resistor-pad appearance from these two blocks.
- **Group-Aware Train-Only Nearest-Neighbor Check:** Feasible and recommended—using `group_id` from `patch_manifest.csv`, compare each generated sample's nearest-neighbor LPIPS/embedding distance against (a) `CS6_R0805`/`CS2_R0805` vs. (b) the other `27` Train groups (`0` Val/Test access).

---

## 5. Architecture Decision Matrix (Reassessed)

| Architecture | Small Data (`225`–`256`) | Multi-Defect (`31` 2-box) | Annotation Reliability | Class & Spatial Control | Stability & Colab T4 Cost | Feasibility Verdict |
|---|---|---|---|---|---|---|
| **DCGAN (Unconditional)** | Poor (`29–83` per class) | Blends classes | Low (no bbox guarantee) | No class / No spatial | Unstable; Very Low cost | **Reject** |
| **Conditional DCGAN** | Moderate (needs DiffAugment) | Requires excluding `31` multi-box patches | Medium (centered prior; needs compositing) | Class only | Moderate (BCE collapse risk); Low cost | **Weak** without WGAN-GP/DiffAugment |
| **Cond. WGAN-GP (+ DiffAugment)** | **Good** (shared backbone + critic stability) | Exclude `31` multi-box patches (`225` clean) | **High** when composited onto Train backgrounds | Class control + centered prior | **High**; Medium cost (`n_critic=5`) | **Recommended First Prototype** |
| **Spatially Cond. GAN (Mask/BBox Pix2Pix)** | Moderate–Good | **Handles multi-box naturally** via mask/bbox | **Highest** (bbox fixed by input mask) | **Class + Exact Spatial** | Good (L1+PatchGAN); Medium cost | **Recommended Fallback / Alternative** |
| **Isolated Patch GAN + Compositing** | Same as generator above | Needs clean `225` single-box subset | **High** if scale-matched & blended | Spatial via paste location | Depends on generator + blending | **Required integration wrapper** for non-spatial GANs |

### Recommendation (Provisional — Pending Review)
1. **Recommended First Prototype:** **Class-Conditioned WGAN-GP + DiffAugment** trained on the **`225` single-box Train patches** (`113 exc_solder`, `83 spike`, `29 poor_solder`) at `128×128` (or `256×256`), integrated via **scale-matched compositing onto real Train backgrounds** (`good` joints / clean pads) with automated memorization + visual QC.
2. **Fallback / Parallel Spatial Architecture:** **BBox-Conditioned Local Inpainting GAN (Pix2Pix / PatchGAN)** conditioned on target bounding-box masks inside real Train crops (able to utilize all `256` patches including the `31` two-box cases and guaranteeing exact bounding-box coordinates without separate pasting).

### Unresolved Issues Before Locking Architecture
1. **Compositing Seam Realism:** Whether Poisson/feathered pasting of generated `spike` patches onto `good` Train joints introduces seam artifacts that YOLOv8s exploits.
2. **Polygon vs. BBox Masks:** Whether Option 2 (spatial conditioning) needs polygon masks rasterized from raw LabelMe JSONs or whether bbox masks suffice.
3. **Optimal Native GAN Resolution:** `128×128` vs. `256×256` stability given `n=29` clean `poor_solder` and `n=83` clean `spike` patches.
