"""Unit tests for Phase E2-1 Class-Conditional WGAN-GP architecture, dataset, DiffAugment, and checkpoints."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from src.data.gan_patch_dataset import (
    compute_per_sample_weights,
    compute_sqrt_sampling_probabilities,
    load_clean_single_box_patch_records,
    pil_rgb_to_normalized_chw_list,
    preprocess_pil_patch,
    split_gan_dev_by_group,
)
from src.models.gan.gan_config import E2GanConfig


REPO_ROOT = Path(__file__).resolve().parent.parent
PHASE_D_DIR = REPO_ROOT / "outputs" / "preprocessing" / "soldef" / "phase_d"
E2_CONFIG_PATH = REPO_ROOT / "configs" / "soldef_e2_gan_wgan_gp.yaml"


# ==============================================================================
# 1. Configuration & Dataset Tests (Pure-Python / PIL — Always Run Locally)
# ==============================================================================

def test_e2_config_load_and_sampling_probabilities() -> None:
    cfg = E2GanConfig.load(E2_CONFIG_PATH)
    assert cfg.dataset.source_split == "train"
    assert cfg.dataset.single_box_only is True
    assert cfg.dataset.image_size == 128
    assert cfg.model.image_size == 128
    assert cfg.model.latent_dim == 128
    assert cfg.training.lambda_gp == 10.0
    assert cfg.training.n_critic == 5
    assert cfg.training.beta1 == 0.0
    assert cfg.training.beta2 == 0.9
    assert cfg.training.use_amp is False
    assert cfg.diffaugment.use_cutout is False
    assert cfg.diffaugment.use_hue is False
    probs = cfg.dataset.sampling_probabilities
    assert abs(sum(probs.values()) - 1.0) < 1e-5
    assert abs(probs["exc_solder"] - 0.423078) < 1e-5
    assert abs(probs["spike"] - 0.362594) < 1e-5
    assert abs(probs["poor_solder"] - 0.214329) < 1e-5


@pytest.mark.skipif(
    not (PHASE_D_DIR / "metadata" / "patch_manifest.csv").is_file(),
    reason="Stage D patch_manifest.csv not present locally",
)
def test_clean_single_box_patch_dataset_counts_and_metadata() -> None:
    cfg = E2GanConfig.load(E2_CONFIG_PATH)
    records = load_clean_single_box_patch_records(
        patch_manifest_csv=REPO_ROOT / cfg.dataset.patch_manifest_csv,
        patches_images_dir=REPO_ROOT / cfg.dataset.patches_images_dir,
        patches_labels_dir=REPO_ROOT / cfg.dataset.patches_labels_dir,
        class_to_id=cfg.dataset.class_to_id,
        single_box_only=True,
    )
    assert len(records) == 225
    cls_counts = Counter(r.target_class for r in records)
    assert cls_counts == {"exc_solder": 113, "spike": 83, "poor_solder": 29}

    # Verify all retained patches are Train-only, single-box, and preserve group metadata
    for rec in records:
        assert rec.split == "train"
        assert rec.class_id == cfg.dataset.class_to_id[rec.target_class]
        assert rec.group_id != ""
        lines = [ln for ln in rec.label_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 1

    # Verify sqrt sampling probabilities and per-sample weights
    probs = compute_sqrt_sampling_probabilities(records, cfg.dataset.class_to_id)
    assert abs(probs["exc_solder"] - 0.423078) < 1e-5
    assert abs(probs["spike"] - 0.362594) < 1e-5
    assert abs(probs["poor_solder"] - 0.214329) < 1e-5
    assert abs(sum(probs.values()) - 1.0) < 1e-9

    sample_weights = compute_per_sample_weights(records, probs)
    assert len(sample_weights) == 225
    assert abs(sum(sample_weights) - 1.0) < 1e-9

    # Verify 128x128 Bicubic resizing & [-1, 1] normalization without altering source 256x256
    sample_im = preprocess_pil_patch(records[0].image_path, target_size=128, resize_resample="bicubic")
    assert sample_im.size == (128, 128)
    assert sample_im.mode == "RGB"
    chw = pil_rgb_to_normalized_chw_list(sample_im)
    assert len(chw) == 3 and len(chw[0]) == 128 and len(chw[0][0]) == 128
    flat_vals = [v for c in chw for row in c for v in row]
    assert min(flat_vals) >= -1.0 and max(flat_vals) <= 1.0

    # Verify internal group-aware GAN dev split has zero group overlap
    gan_train, gan_val = split_gan_dev_by_group(records, val_group_fraction=0.15, seed=42)
    assert len(gan_train) + len(gan_val) == 225
    assert {r.group_id for r in gan_train}.isdisjoint({r.group_id for r in gan_val})


def test_patch_loader_rejects_val_or_test_leakage(tmp_path: Path) -> None:
    manifest = tmp_path / "patch_manifest.csv"
    manifest.write_text(
        "crop_id,source_stem,group_id,split,target_class,crop_extent,scale_factor,patch_bbox_area_ratio\n"
        "bad_01,stem1,g1,val,spike,256,1.0,0.2\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Anti-leakage violation"):
        load_clean_single_box_patch_records(manifest, tmp_path, tmp_path)


# ==============================================================================
# 2. PyTorch Generator, Critic, WGAN-GP, DiffAugment & Checkpoint Tests
# ==============================================================================

def test_generator_shape_range_conditioning_and_grad() -> None:
    torch = pytest.importorskip("torch")
    from src.models.gan.wgan_gp import ConditionalGenerator

    gen = ConditionalGenerator(latent_dim=128, num_classes=3, embed_dim=64, image_size=128)
    z = torch.randn(4, 128)
    y0 = torch.zeros(4, dtype=torch.long)
    y1 = torch.ones(4, dtype=torch.long)

    out0 = gen(z, y0)
    out1 = gen(z, y1)
    assert out0.shape == (4, 3, 128, 128)
    assert float(out0.detach().min()) >= -1.0 and float(out0.detach().max()) <= 1.0
    assert not torch.allclose(out0, out1)

    loss = out0.mean()
    loss.backward()
    assert gen.class_embed.weight.grad is not None
    assert gen.final_conv.weight.grad is not None


def test_critic_shape_projection_and_no_batchnorm() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    from src.models.gan.wgan_gp import ProjectionCritic

    critic = ProjectionCritic(num_classes=3, image_size=128)
    assert not any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in critic.modules())

    x = torch.randn(4, 3, 128, 128)
    y0 = torch.zeros(4, dtype=torch.long)
    y2 = torch.full((4,), 2, dtype=torch.long)

    s0 = critic(x, y0)
    s2 = critic(x, y2)
    assert s0.shape == (4,)
    assert not torch.allclose(s0, s2)

    # Verify batch size 1 and batch size 2 both produce exact 1-D (B,) shapes
    # AND match the unsqueezed (B, 1) reference calculation exactly
    import torch.nn.functional as F
    for b_sz in (1, 2):
        xb = torch.randn(b_sz, 3, 128, 128)
        yb = torch.randint(0, 3, (b_sz,), dtype=torch.long)
        out = critic(xb, yb)
        assert out.shape == (b_sz,)

        hb = F.leaky_relu(critic.stem(xb), negative_slope=0.2, inplace=False)
        for blk in critic.blocks:
            hb = blk(hb)
        hb = F.leaky_relu(hb, negative_slope=0.2, inplace=False)
        pooled = hb.sum(dim=(2, 3))
        ref_unsqueezed = critic.adv_head(pooled) + (pooled * critic.class_embed(yb)).sum(dim=1, keepdim=True)
        assert ref_unsqueezed.shape == (b_sz, 1)
        assert torch.allclose(out, ref_unsqueezed.squeeze(1), atol=1e-6)


def test_wgan_gp_losses_and_gradient_penalty() -> None:
    torch = pytest.importorskip("torch")
    from src.models.gan.losses import (
        compute_gradient_penalty,
        compute_wasserstein_critic_loss,
        compute_wasserstein_generator_loss,
    )
    from src.models.gan.wgan_gp import ConditionalGenerator, ProjectionCritic

    gen = ConditionalGenerator(image_size=128)
    critic = ProjectionCritic(image_size=128)
    real = torch.randn(4, 3, 128, 128).clamp(-1.0, 1.0)
    labels = torch.tensor([0, 1, 2, 1], dtype=torch.long)
    z = torch.randn(4, 128)
    fake = gen(z, labels)

    d_real = critic(real, labels)
    d_fake = critic(fake.detach(), labels)
    gp = compute_gradient_penalty(critic, real, fake.detach(), labels)
    d_loss = compute_wasserstein_critic_loss(d_real, d_fake) + 10.0 * gp
    g_loss = compute_wasserstein_generator_loss(critic(fake, labels))

    assert torch.isfinite(gp)
    assert torch.isfinite(d_loss)
    assert torch.isfinite(g_loss)
    d_loss.backward()
    assert critic.adv_head.weight.grad is not None


def test_diffaugment_shape_range_grad_and_consistency() -> None:
    torch = pytest.importorskip("torch")
    from src.models.gan.diffaugment import DiffAugmentPolicy, apply_consistent_diffaugment

    with pytest.raises(ValueError):
        DiffAugmentPolicy(use_cutout=True)
    with pytest.raises(ValueError):
        DiffAugmentPolicy(use_hue=True)

    policy = DiffAugmentPolicy(translate_ratio=0.10, brightness=0.15, contrast=0.15, saturation=0.15)
    real = torch.randn(4, 3, 128, 128).clamp(-1.0, 1.0)
    fake = torch.randn(4, 3, 128, 128).clamp(-1.0, 1.0).requires_grad_(True)

    aug_real, aug_fake = apply_consistent_diffaugment(real, fake, policy)
    assert aug_real.shape == (4, 3, 128, 128)
    assert aug_fake.shape == (4, 3, 128, 128)
    assert float(aug_real.detach().min()) >= -1.0 and float(aug_real.detach().max()) <= 1.0
    assert float(aug_fake.detach().min()) >= -1.0 and float(aug_fake.detach().max()) <= 1.0

    aug_fake.mean().backward()
    assert fake.grad is not None
    assert float(fake.grad.abs().sum()) > 0.0


def test_gan_checkpoint_save_load_roundtrip(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from src.models.gan.checkpoint import load_gan_checkpoint, save_gan_checkpoint
    from src.models.gan.wgan_gp import ConditionalGenerator, ProjectionCritic

    cfg = E2GanConfig.load(E2_CONFIG_PATH)
    gen = ConditionalGenerator(image_size=128)
    gen_ema = ConditionalGenerator(image_size=128)
    critic = ProjectionCritic(image_size=128)
    opt_g = torch.optim.Adam(gen.parameters(), lr=cfg.training.lr_g, betas=(cfg.training.beta1, cfg.training.beta2))
    opt_d = torch.optim.Adam(critic.parameters(), lr=cfg.training.lr_d, betas=(cfg.training.beta1, cfg.training.beta2))

    # Take 1 dummy optimizer step so Adam state dicts are non-empty
    z = torch.randn(2, 128)
    y = torch.tensor([0, 1], dtype=torch.long)
    loss = gen(z, y).mean()
    opt_g.zero_grad()
    loss.backward()
    opt_g.step()

    torch.manual_seed(99)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(99)

    ckpt_path = tmp_path / "ckpt_step_1.pt"
    save_gan_checkpoint(
        path=ckpt_path,
        step=1,
        epoch=1,
        generator=gen,
        critic=critic,
        opt_g=opt_g,
        opt_d=opt_d,
        gen_ema=gen_ema,
        config_dict=cfg.to_dict(),
        dataset_metadata={"clean_patches": 225},
        repo_dir=REPO_ROOT,
    )
    expected_cpu_seq = torch.randn(4)
    expected_cuda_seq = torch.randn(4, device="cuda") if torch.cuda.is_available() else None

    # Perturb RNGs before reload
    torch.manual_seed(1234)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(1234)

    gen2 = ConditionalGenerator(image_size=128)
    gen_ema2 = ConditionalGenerator(image_size=128)
    critic2 = ProjectionCritic(image_size=128)
    opt_g2 = torch.optim.Adam(gen2.parameters(), lr=cfg.training.lr_g, betas=(cfg.training.beta1, cfg.training.beta2))
    opt_d2 = torch.optim.Adam(critic2.parameters(), lr=cfg.training.lr_d, betas=(cfg.training.beta1, cfg.training.beta2))

    loaded = load_gan_checkpoint(ckpt_path, gen2, critic2, opt_g2, opt_d2, gen_ema2, restore_rng=True)
    restored_cpu_seq = torch.randn(4)
    assert torch.equal(expected_cpu_seq, restored_cpu_seq)
    if expected_cuda_seq is not None:
        restored_cuda_seq = torch.randn(4, device="cuda")
        assert torch.equal(expected_cuda_seq, restored_cuda_seq)
    assert loaded["step"] == 1
    assert loaded["dataset_metadata"]["clean_patches"] == 225
    assert loaded["config"]["experiment_name"] == "e2_wgan_gp_128"
    assert len(opt_g2.state_dict()["state"]) > 0

    gen.eval()
    gen2.eval()
    with torch.no_grad():
        assert torch.allclose(gen(z, y), gen2(z, y))


def test_checkpoint_rng_cpu_coercion_and_worker_flip_reproducibility(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from PIL import Image
    from src.data.gan_patch_dataset import CleanPatchRecord, SolDefCleanPatchDataset, build_gan_dataloader
    from src.models.gan.checkpoint import capture_rng_states, restore_rng_states

    # 1. CPU RNG state restoration works safely with non-contiguous/cloned state & None torch_cuda
    states = capture_rng_states()
    states["torch_cpu"] = states["torch_cpu"].clone()
    states["torch_cuda"] = None
    restore_rng_states(states)

    # 2. Verify SolDefCleanPatchDataset + build_gan_dataloader reproducibility for num_workers=0 and num_workers=2
    img_path = tmp_path / "p1.jpg"
    im = Image.new("RGB", (64, 64), (10, 20, 30))
    im.putpixel((0, 0), (255, 0, 0))
    im.save(img_path)

    recs = [
        CleanPatchRecord(
            crop_id=f"p{i}",
            image_path=img_path,
            label_path=tmp_path / f"p{i}.txt",
            source_stem="s1",
            group_id="g1",
            split="train",
            target_class=["exc_solder", "spike", "poor_solder", "spike"][i],
            class_id=[0, 1, 2, 1][i],
            crop_extent=256,
            scale_factor=1.0,
            patch_bbox_area_ratio=0.3,
        )
        for i in range(4)
    ]
    for nw in (0, 2):
        ds1 = SolDefCleanPatchDataset(recs, image_size=64, horizontal_flip_prob=0.5, seed=42)
        ds2 = SolDefCleanPatchDataset(recs, image_size=64, horizontal_flip_prob=0.5, seed=42)
        dl1 = build_gan_dataloader(ds1, batch_size=2, num_workers=nw, seed=42)
        dl2 = build_gan_dataloader(ds2, batch_size=2, num_workers=nw, seed=42)
        b1, y1, _ = next(iter(dl1))
        b2, y2, _ = next(iter(dl2))
        assert torch.equal(y1, y2)
        assert torch.allclose(b1, b2)
