# PHASE 5 (STAGE I-D.1) — E2 Pre-Implementation Technical Verification

**Project Title:** Defect Dataset Augmentation using Generative Adversarial Networks (GAN)  
**Benchmark:** SolDef_AI Primary Side-View ($V_2 + V_{2.1}$)  
**Git Branch:** `soldef-dataset-migration` | **Base Commit:** `5bfb6b041803e4cf56d1d03067f9a5e7a8382911`  
**Stage:** Phase 5 (Stage I-D.1) — Pre-Implementation Technical Verification (Read-Only)

> **Strict Restrictions Followed:** No GAN/detector training, no synthetic image generation, no dataset/annotation/split/code/config/notebook edits, no Test-split access, and no Git commits or pushes occurred. Temporary visual panels were written only to the local conversation scratch directory.

---

## 1. Failed Repository Inventory Command Diagnosis & Complete Inventory

### Failed Command Diagnosis
- **Failed Command:** `Get-ChildItem -Filter 'pyproject.toml','requirements*.txt'` (in Windows PowerShell 5.1).
- **Root Cause:** PowerShell's `-Filter` parameter accepts only a single `System.String`, raising `ParameterBindingException: Cannot convert 'System.Object[]' to the type 'System.String'`.
- **Impact:** The earlier inventory missed root dependency files (`setup.py`, `requirements-phase0.txt`, `requirements-phase2.txt`) and `notebooks/`/`tests/` listings.

### Verified Repository Inventory (Rerun Cleanly)
- **Dependency & Packaging Files:**
  - `setup.py` (`gan-defect-augmentation==0.1.0`, `find_packages()`)
  - `requirements-phase0.txt`, `requirements-phase2.txt` (`Pillow>=10.0.0,<12`, `pytest>=8.0.0,<9`, `numpy>=1.24.0`), `pytest.ini`
  - *Note:* `pyproject.toml` does not exist.
- **Notebooks & Tests:** `notebooks/colab/DataSet_Augmentation_GAN.ipynb`; `10` test files under `tests/` (`84` passing tests).
- **Scripts (`14`) & Configs (`5`):** All `scripts/*.py` and `configs/*.yaml|json` verified intact.

---

## 2. `128×128` vs. `256×256` Patch Suitability (`225` Clean Single-Box Patches)

### Quantitative Comparison (`outputs/preprocessing/soldef/phase_d/`)
Downsampling all `225` clean single-box Train patches (`113 exc_solder`, `83 spike`, `29 poor_solder`) from `256×256` to `128×128` (`0.5×` scale):

| Class (`n` clean) | `128×128` BBox Width (px) `[min, med, max]` | `128×128` BBox Height (px) `[min, med, max]` | Edge Energy Retention (`FIND_EDGES` ratio) `[min, med, max]` |
|---|---:|---:|---:|
| **`exc_solder` (`113`)** | `46.5, 81.9, 91.4` | `65.8, 91.2, 91.4` | `0.406, 0.511, 0.640` |
| **`spike` (`83`)** | **`25.4, 69.1, 91.4`** | **`37.9, 91.2, 91.4`** | `0.394, 0.496, 0.673` |
| **`poor_solder` (`29`)** | `53.7, 76.1, 91.4` | `75.9, 91.2, 91.4` | `0.418, 0.488, 0.605` |

### Visual Comparison Findings (`res_256_vs_128.png` in scratch)
- **`smallest_spike` (`25.4 × 37.9 px` at `128×128`) & `median_spike`:** The pointed solder-spike protrusion and tip-to-background contrast remain clearly recognizable at `128×128`; `bicubic` downsampling preserves slightly crisper tip boundaries than `bilinear`, while fine surface grain softens (`~49.6%` median edge energy retained).
- **`poor_solder` & `exc_solder`:** Exposed gold pads, wetting deficits, and oversized solder fillets remain structurally distinct at `128×128`.
- **Recommendation:** Retain **`128 × 128` (with `bicubic` downsampling)** as the primary WGAN-GP resolution for `n=225` stability and speed (`< 2.5 GB` VRAM FP32), keeping `256×256` as a secondary pilot ablation only if `128×128` softness causes downstream false positives.

---

## 3. Corrected Class-Sampling Probabilities (`p_c = sqrt(n_c) / sum(sqrt(n_j))`)

Verified via Python (`math.sqrt`):
- $\sqrt{113} = 10.630146$, $\sqrt{83} = 9.110434$, $\sqrt{29} = 5.385165$; Sum $= 25.125744$.
- **`exc_solder` (`113`):** **`0.423078` (`42.31%`)**
- **`spike` (`83`):** **`0.362594` (`36.26%`)**
- **`poor_solder` (`29`):** **`0.214329` (`21.43%`)**
- *(Corrected in `PHASE5_STAGE_I_D_E2_GAN_IMPLEMENTATION_READINESS.md`, replacing the earlier `44.8% / 38.4% / 16.8%` draft figures.)*

---

## 4. DiffAugment Visual Validation (`diffaugment_preview.png` in scratch)

Inspected `Original`, `Translate (+10%)`, `Brightness (+15%)`, `Contrast (+15%)`, and `Saturation (-15%)` across `smallest_spike`, `median_spike`, and `poor_solder`:
- **Brightness / Contrast / Saturation (`±0.15`):** Metallic solder reflections, gold pad boundaries, and tiny `spike` tip morphology remain sharp and semantically valid across all classes.
- **Translation (`±10%`):** Preserves the defect inside the frame, but zero/gray-padding creates a `~25 px` border edge. This is safe **inside the DiffAugment critic** (applied identically to real and fake patches) and must **never** be applied to saved generator outputs.
- **Cutout & Hue:** Confirmed **disabled** (`0.0`) so small `spike` tips (`~25 px` wide at `128×128`) are never occluded or shifted off metallic tin-lead hue.

---

## 5. Compositing & Annotation Assumptions Review

Because a class-conditional WGAN-GP outputs raw pixels without a mask, the original source polygon is **not** valid for newly generated defects. The compositing/annotation pipeline must enforce:
1. **Mask Extraction:** Obtain a candidate foreground defect mask inside the generated `128×128` patch via **central foreground saliency / difference against the local pad background** (plus radial feathering for blending), **not** by reusing a source polygon.
2. **Mask Transformation:** When pasting at `(paste_x, paste_y)` with scale-matched size $S_{\text{det}} = \text{crop\_extent} \times 0.25$ in `640×640` detector space, transform mask coordinates linearly (`x_det = paste_x + (x_p / 128) * S_det`) and derive the tight axis-aligned bounding box from the transformed mask.
3. **Out-of-Mask Bleed & Overlap Detection:** Reject any composite where (a) high-gradient/color-delta defect pixels extend beyond the dilated paste mask onto background traces, or (b) the derived bbox overlaps (`IoU > 0`) any existing annotation in the target Train image.
4. **Mandatory Human Review:** Human QC is required on accepted composites to verify: (a) defect class matches morphology, (b) tight bounding-box fit around `spike` tips, and (c) absence of compositing seam halos.

---

## 6. Outstanding Implementation Blockers
1. **Sign-off on Stage I-D + I-D.1 design** (specifically `128×128` `bicubic` WGAN-GP + `42.31% / 36.26% / 21.43%` sampling + DiffAugment without Cutout/Hue).
2. **Colab pilot calibration** of `NN-LPIPS` memorization thresholds on the `225` Train patches (cannot be hardcoded offline).
3. **Gate 2 compositing seam check** on the `42` defect-free `good` joint backgrounds before any detector training.
