# PHASE 5 (STAGE I-D) — E2 GAN Architecture, Implementation Readiness & Experimental Design

**Project Title:** Defect Dataset Augmentation using Generative Adversarial Networks (GAN)  
**Benchmark:** SolDef_AI Primary Side-View ($V_2 + V_{2.1}$)  
**Git Branch:** `soldef-dataset-migration` | **Base Commit:** `5bfb6b041803e4cf56d1d03067f9a5e7a8382911`  
**Stage:** Phase 5 (Stage I-D) — Design & Implementation Readiness Plan (No Training, No Code Edits)

> [!IMPORTANT]
> **STRICT DESIGN-ONLY STAGE:** No GAN or detector was trained, no synthetic images were generated, no datasets/annotations/splits/configs/code were modified, the Test split was not accessed, and no Git commit or push occurred.
>
> **EPISTEMIC LABELS USED THROUGHOUT:**  
> `[EVIDENCE-BACKED]` = directly verified in Stage I / I-A / I-B / I-C audits and repo files.  
> `[RECOMMENDED DESIGN]` = proposed engineering/scientific choice for review.  
> `[PROVISIONAL]` = initial hyperparameter pending empirical pilot calibration.  
> `[PENDING VALIDATION]` = hypothesis or threshold requiring Colab pilot evidence.

---

## 1. Consolidated Baseline & Data Constraints `[EVIDENCE-BACKED]`

- **Frozen Split:** Train `140` images (`30` groups, `256` boxes) | Val `30` images (`19` groups, `51` boxes) | Test `30` images (`17` groups, `62` boxes, quarantined).
- **E0 vs. E1 Dual-Pass Validation (`val`: `30` imgs, `51` boxes):** E1 improved overall `mAP@0.50` (`0.7732 -> 0.7903`) and `poor_solder` (`F1@0.25: 0.6400 -> 0.6897`), but **`spike` `F1@0.25` dropped (`0.6667 -> 0.5926`, `TP/FP/FN: 9/3/6 -> 8/4/7`)**.
- **Stage D Patch Pool (`256` Train patches, `256×256` `JPEG_RGB`):**
  - **`225` clean single-box patches:** `113 exc_solder`, `83 spike`, `29 poor_solder`.
  - **`31` multi-box overlapping patches (`IoU > 0`):** `25 ('exc_solder', 'spike')`, `6 ('poor_solder', 'spike')` — excluded from single-class GAN training to prevent cross-class feature leakage.
  - **Atomic Group Concentration:** `CS6_R0805` (`117`) + `CS2_R0805` (`73`) = **`190 / 256` (`74.2%`)** of all patches (`77.1%` of `spike`).
  - **Scale & Centering:** Primary targets are centered within `0.2 px` (med) of `(128, 128)`, with `crop_extent` ranging `256–892 px` (`spike` occupancy `6.44%–50.68%`).
- **Normal-Background Audit (`50` `good` Polygons):** Only `5` images are defect-free `good`-only; `38/43` parent images contain defects elsewhere, and `8/50` `good` polygons overlap a defect polygon (`IoU > 0`), leaving **`42` defect-free `good` joint regions** (`0` paired normal-to-defect ground truth).

---

## 2. Technical Design (Sections A–K)

### A. GAN Architecture `[RECOMMENDED DESIGN]`
**Native Resolution Choice (`128 × 128` primary, `256 × 256` optional pilot):**  
`[RECOMMENDED DESIGN]` Train the primary WGAN-GP at **`128 × 128`**. On `225` clean patches (`29` `poor_solder`), a `128×128` backbone cuts parameter count by `~3–4×` compared to `256×256`, lowers discriminator memorization capacity, and closely matches the `64–223 px` (median `~130 px`) target paste size in `640×640` detector space (`crop_extent × 0.25`).

- **Generator $G(z, y)$:**
  - **Inputs:** Latent noise $z \sim \mathcal{N}(0, I_{128})$ (`z_dim=128`) + learned class embedding `nn.Embedding(3, 64)` concatenated into a `192`-D vector (`[PROVISIONAL]`). No per-layer StyleGAN noise injection is used initially to keep capacity bounded for `n=225`.
  - **Stem & Upsampling:** Linear projection (`192 -> 4×4×512`) followed by **5 residual upsampling blocks** (`4→8→16→32→64→128`, channels `512→256→128→64→32`). Uses **nearest-neighbor upsampling + `3×3` `Conv2d`** (avoids `ConvTranspose2d` checkerboard artifacts on metallic solder).
  - **Normalization & Activation:** **Conditional BatchNorm (`cBN`)** conditioned on class embedding + `ReLU` (or `SiLU`) in hidden blocks.
  - **Output:** `3×3` `Conv2d` + `Tanh` producing `(3, 128, 128)` RGB images normalized to `[-1, 1]`.

- **Critic $D(x, y)$:**
  - **Input:** `(3, 128, 128)` RGB in `[-1, 1]` (real or generated, both passed through identical DiffAugment).
  - **Blocks & Downsampling:** **5 residual downsampling blocks** (`128→64→32→16→8→4`, channels `32→64→128→256→512`) using `3×3` `Conv2d` + `AvgPool2d(2)` + `LeakyReLU(0.2)`.
  - **Normalization:** **LayerNorm** (or **no normalization**); **BatchNorm is strictly prohibited** in the WGAN-GP critic because cross-batch statistics invalidate the per-sample gradient penalty.
  - **Conditioning Comparison & Choice:**
    - *Concatenated class embedding:* Simple, but wastes early spatial capacity repeating a constant class map.
    - *AC-GAN auxiliary classifier:* Prone to mode collapse toward easily classified prototypes.
    - **Projection Critic (Miyato & Koyama, 2018) `[RECOMMENDED DESIGN]`:** Global sum pooling $\phi(x) \in \mathbb{R}^{512}$ followed by $D(x, y) = w^\top \phi(x) + \text{Emb}(y)^\top \phi(x)$. Enforces class alignment cleanly via inner product without spatial distortion or AC-GAN collapse, and is lightweight for `225` patches.

### B. WGAN-GP Training Design
- **Objective & Penalty `[EVIDENCE-BACKED / ESTABLISHED]`:**
  $$\mathcal{L}_D = \mathbb{E}_{\tilde{x}}[D(\tilde{x}, y)] - \mathbb{E}_{x}[D(x, y)] + \lambda_{\text{GP}} \mathbb{E}_{\hat{x}}\left[\left(\|\nabla_{\hat{x}} D(\hat{x}, y)\|_2 - 1\right)^2\right], \quad \mathcal{L}_G = -\mathbb{E}_{z}[D(G(z, y), y)]$$
  with $\lambda_{\text{GP}} = 10.0$, $n_{\text{critic}} = 5$, and $\hat{x} = \epsilon x + (1 - \epsilon)\tilde{x}$.
- **Optimizer & Schedule `[PROVISIONAL]`:** `Adam(lr_G = 1e-4, lr_D = 1e-4, betas=(0.0, 0.9))`, constant LR (optional cosine decay only if late-stage oscillation appears), `batch_size = 16` (`fallback: 8`), **`3,000–6,000` generator iterations** (step-based rather than epoch-based due to class weighting), checkpointing every `500` steps + Generator EMA (`decay=0.999`).
- **Mixed Precision & Memory `[RECOMMENDED DESIGN]`:** **Disable AMP (`FP32` only)** during WGAN-GP training; second-order `autograd.grad` for the gradient penalty under FP16 grad scaling frequently causes NaN/underflow. At `128×128` `batch=16` in FP32, VRAM usage is `< 2.5 GB` (safe on T4 `14.9 GB`).
- **Reproducibility:** Fixed `seed=42` (`set_seed`), deterministic DataLoader worker seeds, and per-checkpoint metadata logging. *Caveat: WGAN-GP improves gradient smoothness but does NOT guarantee convergence or prevent memorization on `225` patches.*

### C. DiffAugment Design `[RECOMMENDED DESIGN]`
- **Why DiffAugment:** Differentiable Augmentation (Zhao et al., 2020) applies identical differentiable transforms $T(\cdot)$ to **both** real and fake critic inputs so gradients flow back to $G$ without leaking augmentation artifacts into generated images, preventing critic overfitting on `225` patches.
- **Selected Operations & Limits:**
  - **Translation (`±10%`):** Safe; defects remain centered inside the crop.
  - **Color Jitter (Conservative):** Brightness `±0.15`, Contrast `±0.15`, Saturation `±0.15` (**no Hue shift** — preserves metallic tin-lead solder vs. copper/PCB mask semantics).
  - **Cutout:** **Disabled (`0.0`) or ultra-conservative (`<= 10%` box)** for `spike`, because small `spike` protrusions (`~17–34 px` at `128×128`) can be completely occluded, breaking critic supervision.
  - *Loader-level parity:* Horizontal flip (`p=0.5`, matching E0/E1) applied to real patches; vertical flip strictly `0.0`.
- **Validation:** Visually inspect DiffAugment-transformed real `spike` and `poor_solder` batches before launching WGAN-GP training.

### D. Handling Class Imbalance (`113 exc_solder`, `83 spike`, `29 poor_solder`)
- **Comparison:**
  - *Proportional (`50.2% / 36.9% / 12.9%`):* Under-trains `poor_solder` critic/embedding.
  - *Uniform (`33.3% / 33.3% / 33.3%`):* Oversamples each `poor_solder` patch `~3.9×` relative to `exc_solder`, sharply elevating `poor_solder` verbatim memorization risk.
  - **Temperature-Scaled Weighted Sampling ($p_c \propto n_c^{0.5}$) `[RECOMMENDED DESIGN]`:** Yields **`42.31%` `exc_solder`, `36.26%` `spike`, `21.43%` `poor_solder`** ($\sqrt{113}=10.6301$, $\sqrt{83}=9.1104$, $\sqrt{29}=5.3852$, sum $=25.1257$; drawn as class-stratified or weighted mini-batches). Gives `spike` strong representation (`36.26%`) while capping `poor_solder` oversampling. *Repeated sampling of `29` `poor_solder` patches does not create new independent information; memorization must be explicitly monitored.*

### E. Memorisation and Mode-Collapse Detection `[PENDING VALIDATION]`
No single metric proves novelty. Every candidate checkpoint must pass a multi-metric Train-only gate:
1. **Exact & Perceptual Duplicates:** MD5/SHA256 + `pHash` against all `225` Train patches and among generated samples.
2. **Group-Aware Nearest-Neighbor LPIPS (`NN-LPIPS`):** For every generated sample, compute minimum LPIPS distance separately against (a) `CS6_R0805` + `CS2_R0805` (`74.2%` block) and (b) the other `27` Train groups. Also compute **intra-class pairwise LPIPS** across generated batches to catch mode collapse (`pairwise LPIPS -> 0`).
3. **Calibrated Thresholds (Not Hardcoded):** Calibrate the memorization warning floor using the **real Train-to-Train 1-NN LPIPS distribution** within each class before rejecting samples.
4. **Nearest-Neighbor Visual Grids & Class Consistency:** Display each generated patch beside its top-3 closest real Train patches + run a Train-only E1 detector/classifier sanity probe to verify class-condition consistency.

### F. Synthetic Defect Selection `[RECOMMENDED DESIGN]`
- **Automatic Rejection:** NaN/flat/corrupt images; duplicate or below-floor `NN-LPIPS` memorized patches; severe boundary/checkerboard artifacts; Train-only E1 probe mismatching intended class.
- **Human Visual Review:** Inspect `spike` tip sharpness, metallic solder texture, pad wetting realism, and absence of blurred/ghosted multi-joint artifacts.
- **Provenance Metadata (`JSONL`):** Record `synth_id`, `generator_ckpt`, `step`, `seed`, `latent_z_hash`, `target_class`, `nn_lpips_score`, `nn_source_stem`, `nn_source_group`, `e1_probe_conf`, `qc_status` (`accepted` / `rejected` + reason).

### G. Controlled Compositing Design `[RECOMMENDED DESIGN]`
- **Candidate Backgrounds:** Only the **`42` verified defect-free `good` joint regions** (`50` total minus `8` overlapping defects), plus clean Train PCB pad regions verified free of any annotation overlap. Even when `38/43` parent images have defects elsewhere, the **target paste region** must have `0` overlap (`IoU == 0`) with existing annotations.
- **Scale & Geometry Matching:** Sample `crop_extent` from the target class's real Train distribution (`256–892 px`), resize the generated `128×128` patch to $S_{\text{det}} = \text{crop\_extent} \times 0.25$ (`64–223 px` in `640×640` detector space) matching the scale of the target `good` joint (`good` median width `418.8 px` $\to$ `~105 px` in `640×640`), and align solder-pad orientation (`flipud` disabled).
- **Blending & Illumination:** Compare **feathered radial alpha blending** vs. **Poisson seamless cloning (`cv2.seamlessClone`)** with local color/brightness matching inside a clean pad margin, visually checking for seam halos.

### H. Segmentation Mask & Bounding-Box Integrity `[RECOMMENDED DESIGN]`
Reusing the original source bounding box is **invalid** for newly generated defects.
- **Comparison:**
  1. *Mask-constrained compositing (foreground difference/saliency mask transformed to `640×640`)* — fast, geometric, needs verification against bleed.
  2. *Separate mask predictor* — extra model error on `n=225`.
  3. *Human annotation of selected composites* — highest accuracy, feasible for `~50–150` accepted synthetic images.
- **Recommended Hybrid Method:**
  1. Extract the candidate foreground defect mask inside the `128×128` patch via **central foreground saliency / difference against local pad color** (or feathered paste mask), project the tight mask bounding box into `640×640` via `(paste_x + p_x * S_det, paste_y + p_y * S_det)`, and verify `0` overlap with existing parent-image GT boxes.
  2. **Mandatory Human QC & BBox Refinement** on every accepted composite before freezing the synthetic detector set—rejecting any image with out-of-mask artifacts or inaccurate bbox tightness.

### I. Synthetic-to-Real Ratio Experiment (Validation-Only)
- **Candidate Ratios `[PROVISIONAL]`:** `0%` (E0/E1), `+10%`, `+20%`, `+30%`, `+50%` **supplementing** (never replacing) the `140` real Train images (`256` real boxes). Calculated **per class** (or globally with `spike` prioritized in validation sweeps) so class balance is explicit.
- **Training Comparability & Multi-Seed:** Keep `epochs=120`, `patience=25`, `batch=16`, `SGD`, `imgsz=640`, `seed=42` identical to E0/E1 (note: adding synthetic images slightly increases steps per epoch proportionally; record exact total optimizer steps). Run multi-seed (`42, 123`) on the top validation ratio if Colab GPU budget allows.
- **Selection Rule:** Select strictly on **Validation (`30` imgs, `51` boxes)**; reject any ratio that causes significant `exc_solder` or `poor_solder` regression without net `spike` + overall `mAP` gain. **Never use Test results.**

### J. E0 / E1 / E2 Fairness & E3 Separation
- **Controlled Constants:** Same frozen split (`140/30/30`), same `YOLOv8s` (`yolov8s.pt`), same schedule/optimizer/seed (`42`), same dual-pass validation protocol (`conf=0.001` mAP + `conf=0.25, IoU=0.50` P/R/F1).
- **Clear Boundary:** **E2** = general class-aware GAN augmentation baseline (with E0-style baseline augmentation or E1 comparison arm documented cleanly); **E3** = reserved for later specialized class-targeted augmentation.

### K. Quality Metrics & Evaluation
- **Synthetic Quality:** **KID** (preferred over small-sample-biased **FID**; if FID is logged, mark as biased/exploratory), **intra-class LPIPS**, **group-aware NN-LPIPS**, nearest-neighbor visual grids, morphological plausibility, and seam QC.
- **Downstream Detector Utility:** Existing corrected **dual-pass validation protocol** (`mAP50`, `mAP50-95`, per-class AP, Macro/Micro `P/R/F1` at `conf=0.25, IoU=0.50`, `TP/FP/FN`). *Why they can disagree:* Low KID / sharp patches can still fail to help YOLOv8s if the GAN memorizes `CS6_R0805` or if compositing seams act as synthetic shortcuts.

---

## 3. Modular Repository Architecture & Execution Split

Consistent with `src/models/`, `src/data/`, `scripts/`, `configs/`, and `notebooks/colab/`:

| Responsibility | Proposed Module / Path (Future Phases) | Where It Runs | GitHub vs. Drive |
|---|---|---|---|
| **GAN Architecture & Loss** | `src/models/gan/wgan_gp.py`, `src/models/gan/diffaugment.py`, `src/models/gan/gan_config.py` | Local (unit tests) / Colab (train) | Tracked on GitHub |
| **Clean Patch Dataset** | `src/data/gan_patch_dataset.py` (reads `225` clean patches + `group_id`) | Local / Colab | Tracked on GitHub |
| **GAN Training & Checkpoints** | `scripts/train_gan_e2.py` (resumable `--resume`, Drive ckpts) | **Colab GPU** | Script on GitHub; `.pt` ckpts on **Drive** |
| **Sample Gen & Memorisation QC** | `scripts/generate_and_audit_gan.py`, `src/models/gan/quality_metrics.py` | **Colab GPU** | Script on GitHub; PNGs/KID/LPIPS on **Drive** |
| **Compositing & BBox Validation** | `src/data/preprocessing/e2_compositor.py`, `scripts/build_e2_synthetic_dataset.py` | Local CPU or Colab | Code on GitHub; synthetic images on **Drive** |
| **Detector Training & Dual-Pass Val** | Existing `scripts/train_detector_baseline.py` + `scripts/evaluate_detector_test.py --split val` + `configs/soldef_e2_gan_yolov8s.yaml` | **Colab GPU** | Config on GitHub; weights/metrics on **Drive** |
| **Unit Tests** | `tests/test_e2_gan_architecture.py`, `tests/test_e2_compositor.py` | **Local CPU (`pytest`)** | Tracked on GitHub |

*(Original `Dateset/`, `outputs/preprocessing/soldef/phase_d/`, `.pt` checkpoints, and generated synthetic PNGs remain strictly excluded from GitHub via `.gitignore`.)*

---

## 4. Google Colab & Hardware Execution Plan
- **Dependencies:** `torch==2.14.1+cu130`, `ultralytics==8.4.220`, `Pillow`, `pyyaml`, `numpy`, `pandas`, plus `lpips`, `torchmetrics[image]`, `opencv-python-headless` for KID/LPIPS/Poisson compositing.
- **Preflight GPU Check:** Dynamically inspect `torch.cuda.get_device_name(0)` and `total_memory`; select `batch_size=16` (`VRAM >= 8 GB`) or `batch_size=8` (`VRAM < 8 GB`). Never hardcode T4 assumptions.
- **Checkpointing & Session Recovery:** Save `G`, `D`, `G_ema`, optimizer states, RNG states, and `step` every `500` steps to Google Drive (`MajorProject_Outputs/gan_e2/run_<ts>/checkpoints/`) with `--resume` support.

---

## 5. Phased Implementation Plan & Gates

| Phase | Objective | Inputs | Outputs | Tests & Acceptance Criteria | Blocking Condition |
|---|---|---|---|---|---|
| **E2-0** | Design approval | Stage I–I-D docs | Approved design | User sign-off on architecture & scope | Any unresolved design rejection |
| **E2-1** | `225`-patch loader & `42` `good` bg index | `patch_manifest.csv`, `train.csv` | `gan_patch_dataset.py` | Unit tests: `0` Val/Test leakage, `225` clean patches | Any Val/Test image or `31` mixed patch leaked |
| **E2-2** | WGAN-GP + DiffAugment + unit tests | Design spec | `wgan_gp.py`, `diffaugment.py` | CPU smoke test: forward/backward/GP shapes, `NaN`-free | Shape/GP failure or BatchNorm in critic |
| **E2-3** | Small Colab pilot (`1,000–2,000` steps) | Train `225` patches | Pilot ckpts & grids | Stable critic loss, no NaNs, DiffAugment visual check | Divergence or severe collapse |
| **E2-4** | Full GAN run + Memorisation/KID/LPIPS gate | Pilot-tuned config | Accepted patch pool | Calibrated `NN-LPIPS` & intra-class diversity pass | Verbatim memorization of `CS6_R0805` |
| **E2-5** | Controlled compositing & bbox QC | Accepted patches + `42` `good` bgs | `e2_compositor.py`, QC grids | `0` label overlap, exact bbox tests, human visual QC | Severe seam halos or wrong labels |
| **E2-6** | Freeze E2 synthetic dataset ratios | Validated composites | Frozen E2 manifests | `DetectorDatasetValidator` passes on Train+Synth | Invalid YOLO labels or Val/Test contamination |
| **E2-7** | YOLOv8s E2 training & dual-pass Val eval | Frozen E2 Train + E0/E1 | `val_metrics.json` | Fair dual-pass comparison vs. E0 & E1 (`--split val`) | Any Test-set access before final selection |

---

## 6. Risk Register

| Risk | Likelihood | Impact | Mitigation | Detection Method |
|---|---|---|---|---|
| **GAN Memorisation (`n=225`)** | High | High | DiffAugment + `128×128` capacity + `NN-LPIPS` rejection | `NN-LPIPS` vs. Train + top-3 NN visual grids |
| **Mode Collapse** | Medium-High | High | WGAN-GP + Projection Critic + DiffAugment | Intra-class pairwise LPIPS & visual grid diversity |
| **`poor_solder` Underrep (`29`)** | High | Medium | Shared backbone + $\alpha=0.5$ sampling (not uniform `33%`) | Per-class `NN-LPIPS` & visual audit |
| **Group Concentration (`74.2%`)** | High | Medium-High | Group-aware `NN-LPIPS` (2 blocks vs. 27 groups) | Cross-group vs. intra-block LPIPS ratio |
| **Unrealistic `spike` Morphology** | Medium | High | Disable Cutout/Hue shift; human QC gate | Visual review of `spike` tip sharpness |
| **Compositing Seams** | Medium-High | High | Scale matching + Poisson/feathered blend + local color match | Visual QC + `good`-paste negative control |
| **Incorrect Synthetic Labels** | Medium | Critical | Hybrid foreground mask + human bbox verification | Mandatory human QC before dataset freeze |
| **Mask Leakage / Bleed** | Medium | Medium | Tight foreground mask + non-overlap check vs. parent GT | Automated IoU overlap check + visual overlay |
| **Synthetic/Real Domain Mismatch** | Medium | High | Scale-matched compositing into `640×640` real scenes | Validation `mAP` & `FP` count vs. E0/E1 |
| **Validation Overfitting (`30` imgs)** | Medium | High | Conservative ratio sweep (`10–50%`); guard `exc_solder`/`poor_solder` | Per-class Val `F1@0.25` & multi-seed check |
| **Colab Session Interruption** | High | Low-Med | Drive checkpointing every `500` steps + `--resume` | Automated checkpoint verification |
| **Train/Val/Test Leakage** | Low | Critical | `DetectorDatasetValidator` + manifest assertions | Automated split isolation tests |
| **E2/E3 Experimental Overlap** | Low | Medium | E2 = general class-aware GAN; E3 = reserved for targeted arm | Separate configs & handoff tracking |

---

## 7. Final Recommendation & Implementation Approval Checklist

1. **Proposed GAN Architecture `[RECOMMENDED DESIGN]`:** **`128 × 128` Residual WGAN-GP** (nearest-neighbor upsampling + `3×3` conv + `cBN` in $G$; `AvgPool` + `LayerNorm` in Critic; `FP32`).
2. **Class-Conditioning Method `[RECOMMENDED DESIGN]`:** **Conditional BatchNorm in $G$ + Projection Discriminator in $D$** shared across the `225` clean single-box Train patches.
3. **Training Sampling Policy `[PROVISIONAL]`:** **Temperature-scaled sampling ($p_c \propto n_c^{0.5}$: `42.31% exc_solder`, `36.26% spike`, `21.43% poor_solder`)** + `fliplr (p=0.5)`.
4. **DiffAugment Policy `[RECOMMENDED DESIGN]`:** **Translation (`±10%`) + conservative Brightness/Contrast/Saturation (`±0.15`)**, identical on real & fake Critic inputs; **no Hue shift, no Cutout on `spike`**.
5. **Compositing Method `[RECOMMENDED DESIGN]`:** **Scale-matched (`S_det = crop_extent × 0.25`) Poisson / feathered-alpha compositing** onto the `42` defect-free `good` joints / verified clean Train pad regions (`0` overlap with parent GT).
6. **Annotation Method `[RECOMMENDED DESIGN]`:** **Hybrid foreground-difference/saliency mask $\to$ tight bbox projection + mandatory human QC verification**.
7. **Proposed Pilot Settings `[PROVISIONAL]`:** `z_dim=128`, `batch_size=16`, `lr=1e-4`, `Adam(0.0, 0.9)`, `n_critic=5`, `lambda_gp=10.0`, `1,500–2,000` pilot steps, `G_ema=0.999`, `seed=42`.
8. **Required Quality Gates `[PENDING VALIDATION]`:** Calibrated `NN-LPIPS` memorization check, intra-class LPIPS collapse check, KID, E1-probe class consistency, and human morphology/seam QC.
9. **Main Unresolved Technical Risks:** (a) `n=29` `poor_solder` memorization ceiling, (b) `74.2%` `CS6_R0805`/`CS2_R0805` template lock-in, (c) whether Poisson/feathered compositing produces zero-halo seams on metallic solder.

### Implementation Approval Checklist (Sign-Off Required Before Phase E2-1)
- [ ] Approve **`128 × 128` Projection WGAN-GP + DiffAugment** on `225` clean Train patches as primary E2 prototype.
- [ ] Approve **`n_c^0.5` weighted sampling** (`42.31% / 36.26% / 21.43%`) and `FP32` training policy.
- [ ] Approve **scale-matched compositing onto `42` defect-free `good` joints** + **hybrid mask + human QC annotation**.
- [ ] Approve proceeding to **Phase E2-1 & E2-2 (local code + unit tests, no GPU training yet)**.
