# PHASE 5 (STAGE I-B) — Polygon Mask & Spatial Conditioning Feasibility

**Project Title:** Defect Dataset Augmentation using Generative Adversarial Networks (GAN)  
**Benchmark:** SolDef_AI Primary Side-View ($V_2 + V_{2.1}$)  
**Git Branch:** `soldef-dataset-migration` | **Commit:** `5bfb6b041803e4cf56d1d03067f9a5e7a8382911`  
**Stage:** Phase 5 (Stage I-B) — Read-Only Polygon & Mask Feasibility (Train Split Only; No Training, No Files Saved to Dataset)

---

## 1. Raw LabelMe Annotation Audit (Frozen Train Split Only: `140` Images)

### Verified Measurements
- **Images & Dimensions:** `140 / 140` Train images are `2560 × 1440` pixels (`0` missing/corrupt).
- **Shapes per Image:** `min = 2`, `median = 2.5`, `max = 3` (`306` total polygon shapes across `140` Train images).
- **100% Polygon Coverage & Validity:** Every shape (`306 / 306`, including all `256` target defects and `50` `good` joints) has `shape_type == "polygon"` with **`0` malformed shapes, `0` zero-area polygons, and `0` out-of-bounds vertices**.

| Label Class | Shape Type | Count | Vertices `[min, med, max]` | Target Defect? |
|---|---|---:|---|---|
| `exc_solder` | `polygon` | `128` | `15, 32.0, 59` | Yes |
| `spike` | `polygon` | `96` | `13, 30.5, 50` | Yes |
| `poor_solder` | `polygon` | `32` | `12, 26.0, 49` | Yes |
| `good` | `polygon` | `50` | `13, 28.0, 53` | No (clean joint reference) |
| **Total** | **`polygon`** | **`306`** | **`12 – 59`** | **`256` targets + `50` `good`** |

- **Overlapping Polygons:** As established in Stage I-A, `31 / 256` extracted patches contain `2` overlapping defects (`25 exc_solder + spike`, `6 poor_solder + spike`) with `IoU > 0`.

---

## 2. Polygon-to-Mask Rasterization Feasibility (`256×256` Patch Space)

### Coordinate Transformation Methodology
For each vertex $(x_{\text{orig}}, y_{\text{orig}})$ in a raw LabelMe polygon, mapping into its extracted `256×256` patch uses the exact deterministic transform recorded in `patch_manifest.csv`:
$$x_{\text{patch}} = (x_{\text{orig}} - \text{crop\_src\_x1} + \text{pad\_left}) \cdot \text{scale\_factor}, \quad y_{\text{patch}} = (y_{\text{orig}} - \text{crop\_src\_y1} + \text{pad\_top}) \cdot \text{scale\_factor}$$

### Verified In-Memory Rasterization Results (`256 / 256` Target Polygons)
- **Alignment & Containment:** Every target polygon (`256 / 256`) matched its `patch_manifest.csv` bounding box within `< 0.01 px`, and **`0` target polygons clipped** outside `[0, 256]`.
- **Polygon Mask vs. Bounding-Box Fill Ratio (Why BBoxes $\neq$ Masks):**

| Class (`n` patches) | Mask / BBox Fill Ratio `[min, med, max]` | Background Inside BBox |
|---|---:|---|
| `exc_solder` (`128`) | `0.544, 0.691, 0.843` | `15.7% – 45.6%` |
| `spike` (`96`) | **`0.374, 0.702, 0.839`** | **`16.1% – 62.6%`** |
| `poor_solder` (`32`) | `0.417, 0.589, 0.778` | `22.2% – 58.3%` |

- **Multi-Defect Mask Separation:** Using a class-indexed mask (`0=bg, 1=exc_solder, 2=spike, 3=poor_solder`) or 3-channel binary masks distinguishes overlapping `spike` and `exc_solder`/`poor_solder` regions at the pixel level.

### Representative Verified Examples (`256×256` Space)

| Case | `crop_id` | Vertices | BBox Area (`px²`) | Polygon Mask (`px²`) | Fill Ratio |
|---|---|---:|---:|---:|---:|
| **Small `spike`** | `WIN_20220408_14_16_59_Pro_d02_spike` | `17` | `7,800.0` | `6,155` | `0.789` |
| **Large `exc_solder`** | `WIN_20220408_14_03_30_Pro_d00_exc_solder` | `38` | `29,119.4` | `19,012` | `0.653` |
| **`poor_solder`** | `WIN_20220330_16_01_50_Pro_d01_poor_solder` | `17` | `27,186.1` | `14,581` | `0.536` |
| **Overlapping (`exc_solder` + `spike`)** | `WIN_20220330_16_04_06_Pro_d01_exc_solder` | `26` | `31,399.2` | `18,667` | `0.595` |

---

## 3. Mask-Conditioned GAN Paradigms & Training Pairs

| Paradigm | Mapping | Training Pairs Required | Strengths & Limitations for SolDef |
|---|---|---|---|
| **1. Noise + Class Label** | $G(z, y) \to \hat{x}$ | `(class_id, patch)` (`225` clean patches) | Generates novel shapes from $z$, but gives **no spatial mask**—must be composited onto Train backgrounds. |
| **2. Spatial Mask-to-Image** | $G(M, z) \to \hat{x}$ | `(3-ch polygon mask, patch)` (`256` patches) | Controls defect shape/position, but $G$ still has to hallucinate surrounding PCB traces/silkscreen from scratch. |
| **3. Local Defect Inpainting (Pix2Pix / PatchGAN)** | $G(x \odot (1 - M_{\text{hole}}), M_{\text{cls}}, z) \to \hat{x}$ | `(masked real background + polygon mask, real patch)` (`256` defect + `50` `good` backgrounds) | **Preserves real PCB background outside the mask** and synthesizes only the defect inside `M`, yielding exact bbox from `M`. Needs noise/dropout to avoid deterministic copy-like outputs. |

---

## 4. Pipeline A vs. Pipeline B Comparison

- **Pipeline A:** `225` clean single-defect patches $\to$ Conditional WGAN-GP (+ DiffAugment) $\to$ Synthetic patches $\to$ Scale-matched compositing onto Train backgrounds $\to$ Annotation verification.
- **Pipeline B:** Real Train crop/background + verified polygon mask $\to$ Spatially conditioned inpainting GAN (Pix2Pix/PatchGAN) $\to$ Synthetic image (with exact mask-derived bbox) $\to$ Annotation verification.

| Criterion | Pipeline A (Cond. WGAN-GP + Compositing) | Pipeline B (Mask-Conditioned Inpainting GAN) |
|---|---|---|
| **Data Requirements** | Needs `225` clean single-box patches (`83` `spike`, `29` `poor_solder`) + Train backgrounds | Uses **all `256` patches** (including `31` multi-box) + `50` `good` polygon joints |
| **Annotation Reliability** | Exact if composited defect extent matches pasted region | **Exact by construction** (tight bbox of input polygon mask `M`) |
| **Class Control** | Global class token (`y`) | Pixel-level class channels (`M_cls`) |
| **Spatial Control** | Indirect (via paste coordinates on `640×640`) | **Direct** (pixel-level placement, shape, and scale) |
| **Small-Data Risk** | High collapse/memorization on `29` `poor_solder` / `83` `spike` without DiffAugment | Lower visual collapse (L1 + context reconstruction stabilizes training), **but risk of low diversity** (over-reliance on input mask shape) |
| **Computational Complexity** | Medium (`n_critic=5` WGAN-GP + blending pipeline) | Medium (U-Net + PatchGAN, `~15–25 min` on T4) |
| **Suitability for `256×256` Patches** | Good (with DiffAugment + `128×128`/`256×256`) | **Very Good** (native `256×256` paired crop structure) |
| **Downstream YOLOv8 Suitability** | Requires seamless scale-matched pasting into `640×640` | Needs either pasting the inpainted `256×256` crop back into its `640×640` parent/Train scene (zero seam mismatch!) or training on inpainted full scenes |

---

## 5. Limitations & Recommendation

### Limitations
1. **Low Stochastic Diversity in Standard Pix2Pix:** Paired L1+GAN inpainting often ignores noise $z$ and produces near-deterministic outputs per mask; diversity requires **perturbed/morphed `spike` polygon masks** (e.g., rotating/scaling/translating the `spike` polygon mask onto `good` or `exc_solder` joints) or stochastic style injection.
2. **Inpainting Boundary Blending:** If `M_hole` is tight around the polygon, `G` can produce sharp intensity steps unless `M_hole` is slightly dilated (`4–8 px` feathered context ring).
3. **74.2% Group Concentration:** Both pipelines remain constrained by `CS6_R0805` + `CS2_R0805` (`77.1%` of `spike` patches).

### Recommendation (For Review)
- **Recommended Primary E2 Architecture:** **Pipeline B — Polygon-Mask-Conditioned Local Inpainting GAN (U-Net + PatchGAN + dilated mask context)**, because `100%` of Train defects (`256/256`) and `good` joints (`50/50`) already have verified polygons, it handles all `31` overlapping `spike + fillet` patches naturally, and pasting an inpainted `256×256` joint crop back into its parent `640×640` Train image eliminates scale/seam mismatch with **exact bounding boxes**.
- **Recommended Counterpart / Fallback:** **Pipeline A (Conditional WGAN-GP + DiffAugment on `225` clean patches + compositing)** if Pipeline B exhibits insufficient morphological diversity on `spike`.
