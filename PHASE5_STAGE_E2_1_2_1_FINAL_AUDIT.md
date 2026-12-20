# PHASE 5 (STAGE E2-1.2.1) — Final Correctness Audit

**Project Title:** Defect Dataset Augmentation using Generative Adversarial Networks (GAN)  
**Branch:** `soldef-dataset-migration`  
**Stage:** Phase E2-1.2.1 — Focused Correctness Audit of Three Corrective Fixes

> [!IMPORTANT]
> **NO TRAINING, GENERATION, OR COMMITS:** No GAN/detector training, no synthetic image generation, no Test-split access, and no Git commits or pushes occurred.

---

## 1. `ProjectionCritic.forward()` Shape & Math Audit (`src/models/gan/wgan_gp.py:176-185`)

For input `x` of shape `(B, 3, 128, 128)` and `labels` of shape `(B,)`:

| Step | Expression | Exact Shape | Role |
|---|---|---|---|
| Stem | `F.leaky_relu(self.stem(x), 0.2)` | `(B, 32, 128, 128)` | Initial feature extraction |
| ResBlocks `0..4` | `self.blocks[0..4](h)` | `(B, 64, 64, 64) -> ... -> (B, 512, 4, 4)` | Downsampling (`AvgPool2d(2)`), `GroupNorm(1, ch)` (zero BatchNorm) |
| Post-activation | `F.leaky_relu(h, 0.2)` | `(B, 512, 4, 4)` | Non-inplace activation (`create_graph=True` safe) |
| Global Sum Pool | `pooled = h.sum(dim=(2, 3))` | `(B, 512)` | Spatial feature vector $\phi(x)$ |
| Unconditional Score | `adv_score = self.adv_head(pooled).squeeze(1)` | `(B, 1) -> (B,)` | $w^\top \phi(x) + b$ (independent `nn.Linear(512, 1)`) |
| Projection Score | `proj_score = (pooled * self.class_embed(labels)).sum(dim=1)` | `(B,)` | $\psi(y)^\top \phi(x)$ (independent `nn.Embedding(3, 512)`) |
| **Output** | `adv_score + proj_score` | **`(B,)`** | Scalar critic score per image (`(1,)` for `B=1`, `(2,)` for `B=2`) |

- **Independence Confirmed:** `adv_score` and `proj_score` are independent additive terms (unconditional linear head vs. class-embedding inner product), **not** duplicate representations; the critic score is not doubled.
- **Test Added:** `test_critic_shape_projection_and_no_batchnorm` now verifies exact numerical equivalence (`torch.allclose(..., atol=1e-6)`) against the unsqueezed `(B, 1)` reference calculation for both `B=1` and `B=2`.

---

## 2. Checkpoint RNG Restoration Audit (`src/models/gan/checkpoint.py:34-54`)

- **CPU RNG Restoration:** `states["torch_cpu"].detach().to(device="cpu", dtype=torch.uint8).contiguous()` guarantees a contiguous CPU `ByteTensor` before calling `torch.set_rng_state(cpu_state)`, preventing `TypeError` when `torch.load(..., map_location="cuda:0")` moves checkpoint tensors onto CUDA.
- **CUDA RNG Restoration:** `states["torch_cuda"]` is restored **only** when `states.get("torch_cuda") is not None and torch.cuda.is_available()`, coercing each per-device state tensor to contiguous CPU `torch.uint8` before `torch.cuda.set_rng_state_all(cuda_states)`.
- **CPU-Only Safety:** Verified in code that `torch.cuda.is_available() == False` skips CUDA restoration without error.
- **Honest Verification Scope:** CPU-only static inspection and `py_compile` passed locally; actual runtime PyTorch/CUDA RNG execution has **not** run locally (no `torch`/CUDA in `.venv`) and remains pending execution of `E2_1_1_PyTorch_Verification.ipynb` in Google Colab.

---

## 3. Worker Randomness & DataLoader Seeding Audit (`src/data/gan_patch_dataset.py:200-285`)

- **Horizontal Flip Mechanism:** `SolDefCleanPatchDataset.__getitem__` uses `float(torch.rand(1).item()) < self.horizontal_flip_prob` (no source image or label files are modified).
- **Explicit Worker Seeding Policy Added:** Added `seed_dataloader_worker(worker_id)` (seeding `random` and `numpy` from `torch.initial_seed() % 2**32`) and `build_gan_dataloader(dataset, batch_size, sampler, num_workers, seed)` (setting `generator=torch.Generator().manual_seed(seed)` and `worker_init_fn=seed_dataloader_worker` for `num_workers > 0`).
- **Test Added:** `test_checkpoint_rng_cpu_coercion_and_worker_flip_reproducibility` tests `build_gan_dataloader(..., num_workers=nw, seed=42)` reproducibility for both `num_workers=0` and `num_workers=2` (queued for Colab PyTorch execution).

---

## 4. Final Local Checks

- **Python Syntax (`py_compile`):** Passed on all 6 modules (`gan_config.py`, `wgan_gp.py`, `losses.py`, `diffaugment.py`, `checkpoint.py`, `gan_patch_dataset.py`).
- **E2 Tests (`.\.venv\Scripts\pytest.exe tests\test_e2_gan_architecture.py -v`):** **`3 passed, 6 skipped in 0.44s`** (the 6 `torch`-dependent tests require Colab PyTorch).
- **Full Suite (`.\.venv\Scripts\pytest.exe tests\ -v`):** **`87 passed, 6 skipped, 1 warning in 5.07s`**.
