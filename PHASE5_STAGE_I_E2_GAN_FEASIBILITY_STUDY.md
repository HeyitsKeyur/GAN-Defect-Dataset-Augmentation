# PHASE 5 (STAGE I) — E2 GAN Feasibility & Architecture Study

**Project Title:** Defect Dataset Augmentation using Generative Adversarial Networks (GAN)  
**Benchmark:** SolDef_AI Primary Side-View ($V_2 + V_{2.1}$)  
**Git Branch:** `soldef-dataset-migration`  
**Base Commit SHA:** `5bfb6b041803e4cf56d1d03067f9a5e7a8382911`  
**Stage:** Phase 5 (Stage I) — Research & Feasibility Analysis Only (No Training, No Code Edits)

> [!NOTE]
> **EVIDENCE LABELING:** Throughout this report, claims are explicitly separated into:
> - **[VERIFIED REPO FACT]:** Directly observed in repository files, manifests, or computational audit.
> - **[TECHNICAL FINDING]:** Established ML/GAN/object-detection literature & engineering analysis.
> - **[ASSUMPTION]:** Working assumption requiring empirical validation in Colab.
> - **[RECOMMENDATION]:** Proposed direction for user review before implementation.

---

## 1. Executive Summary

**[VERIFIED REPO FACT]** E0 (real-only YOLOv8s) and E1 (expanded conventional augmentation) are frozen on the Validation split (`30` images, `51` boxes): E1 improved overall `mAP@0.50` (`0.7732 -> 0.7903`) and `poor_solder` (`F1@0.25: 0.6400 -> 0.6897`), but **`spike` `F1@0.25` dropped (`0.6667 -> 0.5926`, `TP/FP/FN: 9/3/6 -> 8/4/7`)**. Conventional geometric/HSV transforms do not create new `spike` morphological diversity or recover missed small `spike` detections.

**[TECHNICAL FINDING]** Training a `256×256` GAN from scratch on only `256` Train patches (`128 exc_solder`, `96 spike`, `32 poor_solder`), where **`74.2%` (`190/256`) originate from just two atomic board blocks (`CS6_R0805`, `CS2_R0805`)**, carries a **very high risk of discriminator overfitting, memorization, and mode collapse**. Furthermore, for object detection, generating a `256×256` patch with only a class label does **not** yield a valid `640×640` detector training image with trustworthy bounding boxes unless defect localization and background scale are preserved.

**[RECOMMENDATION]** Shortlist two practical, Colab-T4-feasible paths for E2 (prioritizing `spike`, monitoring `poor_solder` and `exc_solder`):
1. **Primary Shortlist:** **Class-Conditioned WGAN-GP (or Projection-cGAN) with Differentiable Augmentation (DiffAugment / ADA)** to generate isolated `spike` / minority defect patches, paired with **scale-matched compositing onto real Train PCB/pad backgrounds** (using `good`-only negatives or defect-free pad regions) so bounding boxes are geometrically exact by construction.
2. **Spatial Alternative Shortlist:** **Mask/BBox-Conditioned Image-to-Image GAN (e.g., Pix2Pix / SPADE-style local inpainting)** conditioned on a target defect box/mask inside real Train solder-joint crops, directly preserving exact bounding-box coordinates and surrounding PCB context.

---

## 2. Dataset Feasibility Findings

### 2.1 Empirical Audit of Stage D Extracted Patches (`outputs/preprocessing/soldef/phase_d/`)
**[VERIFIED REPO FACT]** Computational inspection of `patch_manifest.csv` (`256` rows), `patches/images/`, and `patches/labels/` establishes:

| Property | `exc_solder` | `spike` | `poor_solder` | Total / Overall |
|---|---:|---:|---:|---:|
| **Patch Count (Train-only)** | `128` (`50.0%`) | `96` (`37.5%`) | `32` (`12.5%`) | **`256`** (`135` defect imgs) |
| **Format & Resolution** | `JPEG_RGB`, `256×256` | `JPEG_RGB`, `256×256` | `JPEG_RGB`, `256×256` | `256/256` uniform, `256` unique MD5s |
| **Orig. BBox Area (`px²` in `2560×1440`)** | `60,288 – 285,113` (med `164,756`) | **`4,218 – 259,141`** (med `85,852`) | `75,654 – 255,826` (med `138,125`) | `61×` area range in `spike` |
| **Crop Extent (`px` before resize)** | `364 – 780` (med `622`) | `256 – 892` (med `490`; `87/96 > 256`) | `446 – 740` (med `574`) | Variable scale per patch |
| **Target Occupancy in `256×256`** | `25.94% – 50.96%` (med `43.47%`) | **`6.44% – 50.68%`** (med `37.15%`) | `29.88% – 49.71%` (med `42.33%`) | `49% – 93.6%` context/bg |

Additional verified patch characteristics:
- **Centering & Boundaries:** `256 / 256` (`100%`) target boxes are centered within `±2%` of `(0.5, 0.5)`; `0` boundary-clamped crops.
- **Multi-Defect Presence:** `225` patches contain `1` YOLO box, while **`31` patches contain `2` boxes** (`36` patches have `overlapping_annotations_count > 0`, mostly `spike` protruding from an `exc_solder` fillet).
- **Group Concentration:** Across `29` unique Train groups, `CS6_R0805_atomic_block` (`117` patches) and `CS2_R0805_atomic_block` (`73` patches) account for **`190 / 256` (`74.2%`)** of all patches; the remaining `27` groups have `1–4` patches each.
- **No Existing GAN Code:** `src/models/` currently contains only `baseline_config.py` and `metrics_collector.py`.

### 2.2 Feasibility of Training a GAN from Scratch & Patch Extraction Limitations
1. **Insufficient Diversity for Unregularized From-Scratch `256×256` GAN:** **[TECHNICAL FINDING]** Standard `256×256` GANs have millions of parameters. With `32` `poor_solder` and `96` `spike` patches (`74.2%` from two board batches), an unregularized discriminator memorizes the training set in a few dozen epochs, causing generator mode collapse or verbatim memorization. Training from scratch is **only feasible** with strong data-efficient regularization (e.g., **DiffAugment / ADA**), lower native generator resolution (`64×64` or `128×128`) or lightweight capacity, and/or **conditional sharing across all `256` patches**.
2. **Variable `crop_extent` (`256–892 px`):** Because `crop_extent = max(256, ceil(1.4 * max(w, h)))`, a small `spike` (`6.44%` occupancy) and a large `spike` (`50.68%` occupancy) have very different physical scales inside `256×256`. Any downstream compositing back onto `640×640` detector images must respect physical component scale.
3. **31 Multi-Defect Patches:** Unmasked class-only GANs trained on patches containing both `spike` and `exc_solder` may blend or confuse the two defect types.

---

## 3. Architecture Comparison

### A. DCGAN (Deep Convolutional GAN)
- **Design:** Unconditional generator $G(z)$ using transposed convolutions (`ConvTranspose2d` + BatchNorm + ReLU/Tanh) and strided-conv discriminator $D(x)$ (LeakyReLU + BatchNorm/BCE loss).
- **Strengths:** Simple, fast to prototype on T4, low memory footprint.
- **Weaknesses for SolDef:** **No class control** (cannot target `spike` vs `poor_solder` without training 3 separate models—leaving `poor_solder` with only `32` images, which is far too small). Vanilla BCE loss is prone to mode collapse and checkerboard artifacts on metallic solder textures.

### B. Conditional GAN / Conditional DCGAN (cGAN / cDCGAN)
- **Design:** Injects class embedding $y \in \{0, 1, 2\}$ into $G(z, y)$ (concatenation or Conditional BatchNorm) and $D(x, y)$ (spatial channel concatenation or **Projection Discriminator**).
- **Strengths:** **Single shared backbone across all `256` patches**, allowing `spike` (`96`) and `poor_solder` (`32`) to share low-level PCB/copper/solder-pad representations with `exc_solder` (`128`), while enabling targeted class generation.
- **Risks:** With only `32` `poor_solder` patches, naive concatenation cDCGAN still risks class-conditional memorization unless paired with **DiffAugment / ADA**.

### C. WGAN-GP (Wasserstein GAN with Gradient Penalty)
- **Design:** Replaces BCE with Wasserstein-1 critic loss $\mathbb{E}[D(x)] - \mathbb{E}[D(G(z))]$ plus a gradient penalty $\lambda (\|\nabla_{\hat{x}} D(\hat{x})\|_2 - 1)^2$ on interpolated samples $\hat{x}$ (`n_critic = 5` critic updates per $G$ step; LayerNorm instead of BatchNorm in critic).
- **Strengths:** Eliminates vanishing gradients when $D$ separates real vs. fake early (common on small datasets), tracks convergence via critic loss, and reduces mode collapse.
- **Overhead & Suitability:** `~3–5×` slower per generator step due to `n_critic` updates and second-order gradient penalty, though still easily within Colab T4 limits at `128×128` or `256×256` with `batch_size=16–32`. Works best when combined with **class conditioning + DiffAugment**.

### D. Spatially Conditional GAN (Mask / Layout / Pix2Pix-Style Conditioning)
- **Design:** Conditions $G$ on a spatial map $M$ (e.g., binary/class defect mask, bounding-box layout, or masked background crop $x_{\text{bg}} \odot (1 - M)$) using a U-Net / ResNet encoder-decoder + PatchGAN discriminator (L1 + adversarial loss).
- **Do Existing Annotations Support It?** **[VERIFIED REPO FACT]** Yes, partially: raw LabelMe JSONs contain polygon/bbox annotations and Stage D `patch_manifest.csv` records exact `[patch_xmin, patch_ymin, patch_xmax, patch_ymax]` in `256×256`. Bounding-box masks are immediately available; fine pixel masks would require polygon rasterization from raw LabelMe JSONs.
- **Strengths & Complexity:** Directly controls **where** the defect appears (preserving exact bounding-box coordinates and surrounding pad context). However, paired image-to-image translation on `256` patches can overfit to exact mask-to-appearance mappings unless randomized mask/background pairing or strong augmentation is used.

### Summary Comparison Table

| Architecture | Class Control | BBox Localization Control | Small-Data Stability (`256` patches) | Colab T4 Compute Cost | Main Risk for SolDef |
|---|---|---|---|---|---|
| **DCGAN (Unconditional)** | None (needs 3 separate models) | None | Poor (`32–96` per model) | Very Low | Severe mode collapse on `poor_solder`/`spike` |
| **cDCGAN (Class-Conditioned)** | Yes (shared `256`-patch backbone) | Weak (centered prior only) | Moderate (needs DiffAugment/ADA) | Low | Class memorization of `CS6_R0805` |
| **Cond. WGAN-GP (+ DiffAugment)** | Yes (shared `256`-patch backbone) | Weak (centered prior only) | **Good** (smooth critic gradients) | Medium (`n_critic=5`) | Slower steps; still needs bbox strategy |
| **Spatially Cond. GAN (Mask/BBox)** | Yes (via mask/class channels) | **Strong** (preserves bbox by design) | Moderate–Good (PatchGAN + L1) | Medium | Complex pipeline; risk of copy-like artifacts |

---

## 4. Critical Requirement: Bounding-Box Annotation Strategy

**[TECHNICAL FINDING]** A class label alone does **not** produce a valid object-detection training example for YOLOv8s. Comparing the five candidate strategies:

| Strategy | BBox Trustworthiness | Integration into `640×640` Detector | Verdict |
|---|---|---|---|
| **1. Class-only generation without spatial conditioning** | **Untrustworthy** (defect extent/shift unknown) | Cannot place accurately in `640×640` scenes | **Reject** for direct detector training |
| **2. Isolated defect patches with known location** | Moderate (target is centered in `256×256`, but exact extent varies `6.4%–50.7%`) | Training YOLO directly on `256×256` upscaled to `640×640` creates a **domain/scale mismatch** vs real `640×640` scenes | **Insufficient alone**; needs compositing or tight bbox estimation |
| **3. Mask / BBox-layout conditioned generation** | **High** (defect synthesized inside specified target bbox/mask) | Direct if conditioned on `256×256` joint crop and pasted back, or full-scene local inpainting | **Viable (Shortlist Option 2)** |
| **4. Compositing generated patches onto valid real Train backgrounds** | **High** (composited defect region defines exact bbox; zero-leakage using Train `good` joints/pads) | Seamlessly matches real `640×640` PCB scale, silkscreen, and multi-joint context | **Recommended (Shortlist Option 1)** |
| **5. Automated pseudo-labeling (E1 detector) + Human QC** | Secondary verification only (circular if relied on alone) | Useful as a **filter** to reject generated samples that E1/human cannot recognize as the target class | **Use as QC gate**, not primary labeler |

**How to prevent realistic images with wrong labels:**
- Reject any synthetic sample where (a) human visual QC sees wrong class morphology (e.g., `exc_solder` blob labeled `spike`), (b) compositing creates hard seam edges or occludes unrelated neighbor annotations, or (c) an auxiliary Train-only classifier/detector fails to assign the intended class.

---

## 5. Synthetic Image Quality Evaluation

Because SolDef Train has only `256` patches (`32` `poor_solder`, `96` `spike`), standard generative metrics must be interpreted carefully:
1. **FID (Fréchet Inception Distance) — Unreliable on `n=32–96`:** **[TECHNICAL FINDING]** FID estimates a 2048-D Gaussian covariance and exhibits severe positive bias when $N \ll 2048$. Do **not** use absolute FID alone to select checkpoints on `poor_solder` (`n=32`) or `spike` (`n=96`).
2. **KID (Kernel Inception Distance) — Preferred over FID:** Unbiased polynomial-kernel MMD estimator that remains meaningful at smaller sample sizes (e.g., `n=96`), though still noisy at `n=32`.
3. **LPIPS (Learned Perceptual Image Patch Similarity):** Useful **intra-class pairwise LPIPS** among generated samples to detect **mode collapse** (if pairwise LPIPS $\rightarrow 0$, $G$ is collapsing) and **nearest-neighbor LPIPS against Train patches** to detect **verbatim memorization**!
4. **SSIM / PSNR — Do NOT apply indiscriminately:** **[VERIFIED REPO FACT / AGENTS.md]** Valid only for paired/inpainted comparisons (e.g., Strategy 3 outside-mask background preservation), **never** for unpaired random $G(z)$ samples.
5. **Duplicate / Memorization Check & Human Expert Review:** Perceptual hash / cosine-embedding nearest-neighbor check against all `256` real Train patches + mandatory visual inspection of `spike` tip sharpness, metallic specular highlights, and pad wetting realism before accepting samples into E2.

---

## 6. Hardware & Computational Feasibility (Google Colab T4)
- **[VERIFIED REPO FACT]** Colab provides a **Tesla T4 (`14.9 GB` VRAM)** with `PyTorch 2.14.1+cu130` and Google Drive persistence (`/content/drive/MyDrive/MajorProject_Outputs`).
- **[ASSUMPTION]** At `128×128` or `256×256` with `batch_size=16–32`, both **Conditional WGAN-GP (+ DiffAugment)** and **Mask-Conditioned U-Net/PatchGAN** require `< 4 GB` VRAM and train `2,000–5,000` generator steps in ~10–30 minutes on a T4—well within Colab session limits when checkpointing every `200–500` steps to Google Drive.

---

## 7. Recommended Architecture Shortlist & Proposed E2 Design

### Architecture Shortlist (Not Yet Locked)
1. **Shortlist #1 (Primary): Class-Conditioned WGAN-GP (or Projection-cGAN) + DiffAugment** trained on the `256` Train patches, paired with **scale-matched Poisson/alpha compositing** onto valid Train PCB backgrounds (`good` joints / clean pads) with automated + human QC.
2. **Shortlist #2 (Spatial Alternative): BBox/Mask-Conditioned Local Inpainting GAN (Pix2Pix / PatchGAN)** trained to synthesize `spike` (and `poor_solder`) inside a target bounding-box mask on real Train `256×256` joint crops, directly guaranteeing bounding-box alignment.
- *Excluded from primary shortlist:* Unconditional `DCGAN` (no class control; severe collapse at `n=32`).

### Proposed E2 Experimental Design (Fair Comparison with E0 & E1)
- **Strict Data Isolation:** Train GANs **strictly on the frozen Train split** (`140` images / `256` patches). Never expose Validation (`30`) or Test (`30`) to GAN training, synthetic filtering, or compositing backgrounds.
- **Class-Aware Focus:** Prioritize **`spike`** (where E1 `F1@0.25` dropped to `0.5926`), while monitoring **`poor_solder`** (`n=32` Train) and **`exc_solder`**.
- **Synthetic Acceptance & Ratio Selection:** Filter generated/composited images via nearest-neighbor memorization check + visual QC + bbox integrity check. Determine synthetic-to-real ratios empirically via **validation-only** ablation sweeps (e.g., conservative `+25% / +50% / +100%` class-targeted additions) rather than guessing counts upfront.
- **Detector Controls:** Train the exact same **YOLOv8s (`yolov8s.pt`, `imgsz=640`, `SGD`, `seed=42`, `epochs=120`, `patience=25`)** on `Real Train + Accepted Synthetic Train`, evaluate strictly on the unchanged **Validation split** using the **dual-pass protocol** (`conf=0.001` mAP + `conf=0.25, IoU=0.50` P/R/F1), and keep the **Test split quarantined** until E0, E1, E2, and E3 selection is complete.

---

## 8. Risks & Unresolved Research Questions
1. **74.2% Group Concentration:** Will a GAN trained on `190/256` patches from `CS6_R0805` and `CS2_R0805` generalize to unseen PCB layouts in Validation/Test?
2. **Multi-Defect Overlap (`31` patches):** Should `31` two-box patches be masked or excluded when training isolated `spike` generators?
3. **Compositing Artifacts:** Can pasted `spike` patches create unnatural boundary seams that YOLOv8s exploits as shortcuts? (Mitigation: Poisson/feathered blending + negative `good` paste controls.)
4. **Native Resolution (`128×128` vs `256×256`):** Given `256` patches, does `128×128` generation + compositing at true physical scale outperform `256×256` generation?
