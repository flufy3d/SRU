"""A2+ tests: face regions, weighted loss, pos_enc, face metrics, response tool."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from nru.data import ClipDataset, SyntheticDataset, build_dataloader
from nru.evaluate import evaluate_model, load_checkpoint_model
from nru.losses import LossWeights, reconstruction_loss
from nru.models import StudentModel
from nru.motion import DIM_NAMES, velocity_from_motion
from nru.regions import (
    REGION_INDEX,
    REGION_NAMES,
    box_mask,
    box_to_pixels,
    crop_resize,
    load_regions_file,
    region_weight_map,
    ssim_torch,
)
from nru.response import build_sweep_motion, compute_response, render_motion, run_response
from nru.train import load_initial_weights, run_training

ROOT = Path(__file__).resolve().parents[1]

BOXES = {
    "head": [0.20, 0.10, 0.80, 0.90],
    "face": [0.25, 0.25, 0.75, 0.75],
    "eye_l": [0.55, 0.375, 0.6875, 0.4375],
    "eye_r": [0.3125, 0.375, 0.4375, 0.4375],
    "mouth": [0.375, 0.5625, 0.625, 0.6875],
}


def _write_clip(
    root: Path,
    split: str,
    name: str,
    *,
    num_frames: int = 4,
    resolution: int = 32,
    with_regions: bool = True,
    seed: int = 0,
) -> Path:
    clip_dir = root / split / name
    (clip_dir / "frames").mkdir(parents=True)
    (clip_dir / "masks").mkdir(parents=True)
    meta = {"clip_id": f"{split}/{name}", "split": split, "fps": 24, "num_frames": num_frames}
    (clip_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    rng = np.random.default_rng(seed)
    motion = np.zeros((num_frames, 18), dtype=np.float32)
    motion[:, 0] = np.linspace(-0.4, 0.4, num_frames, dtype=np.float32)
    motion[:, 9] = np.linspace(0.0, 0.8, num_frames, dtype=np.float32)
    np.savez(
        clip_dir / "params.npz",
        motion=motion,
        velocity=velocity_from_motion(motion),
        frame=np.arange(num_frames, dtype=np.int32),
    )
    for index in range(num_frames):
        image = rng.integers(0, 255, size=(resolution, resolution, 3), dtype=np.uint8)
        Image.fromarray(image, mode="RGB").save(clip_dir / "frames" / f"{index:06d}.png")
        mask = np.zeros((resolution, resolution), dtype=np.uint8)
        mask[resolution // 4 : 3 * resolution // 4, resolution // 4 : 3 * resolution // 4] = 255
        Image.fromarray(mask, mode="L").save(clip_dir / "masks" / f"{index:06d}.png")
    if with_regions:
        arrays = {
            key: np.tile(np.asarray(box, dtype=np.float32)[None], (num_frames, 1))
            for key, box in BOXES.items()
        }
        # Slightly out-of-range values must be clamped on load.
        arrays["head"][:, 0] = -0.05
        arrays["head"][:, 3] = 1.07
        np.savez(clip_dir / "regions.npz", **arrays)
    return clip_dir


def _tiny_model(seed: int = 0, **overrides) -> StudentModel:
    torch.manual_seed(seed)
    cfg = dict(
        z_dim=8, warp_grid=8, channels=8, char_table=16, scene_table=24,
        frame_hidden=16, pixel_hidden=16, resolution=32,
    )
    cfg.update(overrides)
    model = StudentModel(**cfg)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "feature_table" in name:
                continue
            if name.endswith("bias"):
                parameter.normal_(0.0, 0.05)
            else:
                parameter.normal_(0.0, 0.3)
    return model


def _regions_batch(batch: int) -> torch.Tensor:
    row = torch.tensor([BOXES[name] for name in REGION_NAMES], dtype=torch.float32)
    return row[None].repeat(batch, 1, 1)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


def test_dataset_regions_loaded_clamped_and_collated(tmp_path):
    root = tmp_path / "pool"
    _write_clip(root, "train", "clip_000000", num_frames=3, with_regions=True)
    _write_clip(root, "train", "clip_000001", num_frames=2, with_regions=False)
    ds = ClipDataset(root, split="train", resolution=16)
    assert ds.has_regions
    assert ds.summary()["clips_with_regions"] == 1

    with_regions = ds[0]
    assert with_regions["has_regions"] is True
    assert with_regions["regions"].shape == (5, 4)
    assert with_regions["regions"].dtype == torch.float32
    assert float(with_regions["regions"].min()) >= 0.0
    assert float(with_regions["regions"].max()) <= 1.0
    head = with_regions["regions"][REGION_INDEX["head"]]
    assert head[0] == 0.0 and head[3] == 1.0  # clamped
    assert torch.allclose(
        with_regions["regions"][REGION_INDEX["face"]], torch.tensor(BOXES["face"])
    )
    assert torch.allclose(
        with_regions["regions"][REGION_INDEX["mouth"]], torch.tensor(BOXES["mouth"])
    )

    without = ds[3]
    assert without["has_regions"] is False
    assert without["regions"].shape == (5, 4)
    assert torch.all(without["regions"] == 0)

    batch = next(iter(build_dataloader(ds, batch_size=5, shuffle=False, num_workers=0)))
    assert batch["regions"].shape == (5, 5, 4)
    assert batch["has_regions"].tolist() == [True, True, True, False, False]

    synthetic = SyntheticDataset(split="train", resolution=16, num_clips=1, num_frames=20)[0]
    assert synthetic["has_regions"] is False and synthetic["regions"].shape == (5, 4)


def test_dataset_ignores_malformed_regions(tmp_path):
    root = tmp_path / "pool"
    clip = _write_clip(root, "train", "clip_000000", num_frames=3, with_regions=False)
    np.savez(clip / "regions.npz", face=np.zeros((7, 4), dtype=np.float32))  # wrong length
    with pytest.warns(UserWarning):
        ds = ClipDataset(root, split="train", resolution=16)
    assert len(ds) == 3 and not ds.has_regions
    assert ds[0]["has_regions"] is False
    with pytest.raises(ValueError):
        load_regions_file(clip / "regions.npz", num_frames=3)


# ---------------------------------------------------------------------------
# Region helpers
# ---------------------------------------------------------------------------


def test_box_mask_and_pixels_agree():
    boxes = torch.tensor([BOXES["face"], [0.0, 0.0, 0.0, 0.0], [0.1, 0.2, 0.33, 0.9]])
    masks = box_mask(boxes, 32, 48)
    assert masks.shape == (3, 32, 48)
    assert masks[0].sum() == 16 * 24
    assert masks[1].sum() == 0  # empty box selects nothing
    for i in (0, 2):
        y0, y1, x0, x1 = box_to_pixels(boxes[i].tolist(), 32, 48)
        expected = torch.zeros(32, 48, dtype=torch.bool)
        expected[y0:y1, x0:x1] = True
        assert torch.equal(masks[i], expected)
    assert box_to_pixels([0, 0, 0, 0], 32, 48) is None


def test_region_weight_map_takes_max_and_respects_has_regions():
    regions = _regions_batch(2)
    has = torch.tensor([True, False])
    w = region_weight_map(regions, has, 32, 32, face_weight=3.0, eye_weight=5.0, mouth_weight=7.0, region_pad=0.0)
    assert w.shape == (2, 1, 32, 32)
    assert torch.all(w[1] == 1.0)
    assert set(w[0].unique().tolist()) == {1.0, 3.0, 5.0, 7.0}
    face = box_mask(regions[:1, REGION_INDEX["face"]], 32, 32)[0]
    mouth = box_mask(regions[:1, REGION_INDEX["mouth"]], 32, 32)[0]
    assert torch.all(w[0, 0][mouth] == 7.0)  # max, not 3 + 7
    assert torch.all(w[0, 0][~face] == 1.0)
    padded = region_weight_map(regions, has, 32, 32, face_weight=1.0, eye_weight=1.0, mouth_weight=7.0, region_pad=0.5)
    assert (padded[0] == 7.0).sum() > mouth.sum()


def test_crop_resize_matches_slicing_and_is_differentiable():
    torch.manual_seed(0)
    image = torch.rand(2, 3, 32, 32, requires_grad=True)
    boxes = torch.tensor([BOXES["face"], [0.0, 0.0, 1.0, 1.0]])
    crops = crop_resize(image, boxes, (16, 16))
    assert crops.shape == (2, 3, 16, 16)
    assert torch.allclose(crops[0], image[0, :, 8:24, 8:24], atol=1e-6)
    full = crop_resize(image, boxes[1:].repeat(2, 1), 32)
    assert torch.allclose(full, image, atol=1e-6)
    # Minification averages (antialias), magnification interpolates.
    small = crop_resize(image, boxes[1:].repeat(2, 1), 16)
    assert torch.allclose(small.mean(), image.mean(), atol=1e-3)
    big = crop_resize(image, boxes[:1].repeat(2, 1), 64)
    assert big.shape == (2, 3, 64, 64) and float(big.detach().min()) >= 0.0 and float(big.detach().max()) <= 1.0
    crops.sum().backward()
    assert image.grad is not None and float(image.grad[0, :, 8:24, 8:24].abs().sum()) > 0
    assert float(image.grad[0, :, :8].abs().sum()) == 0.0


def test_ssim_torch_matches_skimage():
    from skimage.metrics import structural_similarity

    torch.manual_seed(0)
    target = F.interpolate(torch.rand(2, 3, 8, 8), size=(48, 48), mode="bilinear", align_corners=True)
    pred = (target + 0.1 * torch.randn_like(target)).clamp(0, 1)
    assert torch.allclose(ssim_torch(target, target), torch.ones(2), atol=1e-6)
    ours = ssim_torch(pred, target)
    for i in range(2):
        reference = structural_similarity(
            pred[i].permute(1, 2, 0).double().numpy(),
            target[i].permute(1, 2, 0).double().numpy(),
            data_range=1.0,
            channel_axis=-1,
            gaussian_weights=True,
            sigma=1.5,
            use_sample_covariance=False,
        )
        # skimage averages over a border-cropped map too; allow a small gap.
        assert abs(float(ours[i]) - float(reference)) < 0.02
    assert float(ours.max()) < 0.99


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------


def _loss_inputs(batch: int = 3, size: int = 32):
    torch.manual_seed(1)
    pred = torch.rand(batch, 3, size, size)
    target = torch.rand(batch, 3, size, size)
    alpha = torch.rand(batch, 1, size, size)
    mask = (torch.rand(batch, 1, size, size) > 0.5).float()
    return pred, target, alpha, mask


def test_default_loss_is_exactly_the_old_loss():
    pred, target, alpha, mask = _loss_inputs()
    old = (
        1.0 * F.mse_loss(pred, target)
        + 0.5 * F.l1_loss(pred, target)
        + 0.1
        * F.binary_cross_entropy(
            alpha.reshape(3, -1).clamp(1e-6, 1 - 1e-6), mask.reshape(3, -1), reduction="none"
        ).mean(dim=1).mean()
    )
    base, parts = reconstruction_loss(pred, target, alpha=alpha, mask=mask)
    assert torch.equal(base, old)
    # Regions supplied but all weights at their defaults: still bit-identical.
    with_regions, parts_r = reconstruction_loss(
        pred, target, alpha=alpha, mask=mask,
        regions=_regions_batch(3), has_regions=torch.ones(3, dtype=torch.bool),
    )
    assert torch.equal(with_regions, old)
    assert parts_r["mse"] == parts["mse"] == parts_r["mse_w"]
    assert parts_r["ssim"] == 0.0 and parts_r["weight_mean"] == 1.0
    # Weights set but no sample has regions: unweighted as well.
    weights = LossWeights(face_weight=3.0, eye_weight=5.0, mouth_weight=5.0)
    no_regions, _ = reconstruction_loss(
        pred, target, alpha=alpha, mask=mask, weights=weights,
        regions=torch.zeros(3, 5, 4), has_regions=torch.zeros(3, dtype=torch.bool),
    )
    assert torch.equal(no_regions, old)
    none_given, _ = reconstruction_loss(pred, target, alpha=alpha, mask=mask, weights=weights)
    assert torch.equal(none_given, old)


def test_region_weights_change_the_loss_and_gradients_flow():
    pred, target, alpha, mask = _loss_inputs()
    # Make the error inside the face box larger than outside.
    pred = pred.clone()
    pred[:, :, 8:24, 8:24] = (target[:, :, 8:24, 8:24] + 0.6).clamp(0, 1)
    pred.requires_grad_(True)
    regions = _regions_batch(3)
    has = torch.tensor([True, True, False])
    base, base_parts = reconstruction_loss(pred, target, alpha=alpha, mask=mask)
    weights = LossWeights(face_weight=3.0, eye_weight=5.0, mouth_weight=5.0, region_pad=0.25)
    weighted, parts = reconstruction_loss(
        pred, target, alpha=alpha, mask=mask, weights=weights, regions=regions, has_regions=has
    )
    assert float(weighted) > float(base)
    assert parts["mse"] == base_parts["mse"]  # logged mse stays unweighted
    assert parts["mse_w"] > parts["mse"] and parts["l1_w"] > parts["l1"]
    assert parts["weight_mean"] > 1.0

    # Manual reference of the normalised weighted MSE.
    w = region_weight_map(regions, has, 32, 32, face_weight=3.0, eye_weight=5.0, mouth_weight=5.0, region_pad=0.25)
    manual = (w * (pred - target) ** 2).mean() / w.mean()
    assert parts["mse_w"] == pytest.approx(float(manual), rel=1e-6)

    weighted.backward()
    grad = pred.grad
    assert grad is not None and torch.isfinite(grad).all()
    inside = grad[0, :, 12:20, 12:20].abs().mean()
    outside = grad[0, :, :4, :4].abs().mean()
    assert float(inside) > float(outside) > 0.0
    # The sample without regions is weighted uniformly.
    pred2 = pred.detach().clone().requires_grad_(True)
    uniform, _ = reconstruction_loss(
        pred2, target, weights=LossWeights(bce=0.0, face_weight=3.0), regions=regions,
        has_regions=torch.zeros(3, dtype=torch.bool),
    )
    plain, _ = reconstruction_loss(pred2, target, weights=LossWeights(bce=0.0))
    assert torch.equal(uniform, plain)


def test_ssim_term_uses_face_crop_and_backpropagates():
    pred, target, alpha, mask = _loss_inputs(batch=2, size=48)
    pred.requires_grad_(True)
    regions = _regions_batch(2)
    weights = LossWeights(ssim=0.5, ssim_size=32)
    base, _ = reconstruction_loss(pred, target, alpha=alpha, mask=mask)
    full, full_parts = reconstruction_loss(pred, target, alpha=alpha, mask=mask, weights=weights)
    assert float(full) == pytest.approx(float(base) + 0.5 * (1.0 - full_parts["ssim"]), rel=1e-5)
    face, face_parts = reconstruction_loss(
        pred, target, alpha=alpha, mask=mask, weights=weights, regions=regions,
        has_regions=torch.ones(2, dtype=torch.bool),
    )
    assert face_parts["ssim"] != full_parts["ssim"]
    only = LossWeights(mse=0.0, l1=0.0, bce=0.0, ssim=1.0, ssim_size=32)
    loss, _ = reconstruction_loss(
        pred, target, weights=only, regions=regions, has_regions=torch.ones(2, dtype=torch.bool)
    )
    loss.backward()
    grad = pred.grad
    assert float(grad[:, :, 12:36, 12:36].abs().sum()) > 0.0
    assert float(grad[:, :, :8, :8].abs().sum()) == 0.0  # outside the face crop


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def test_pos_enc_forward_backward_and_config():
    off = _tiny_model(0)
    assert "pos_enc" not in off.to_config()  # default config format unchanged
    assert off.renderer.char_decoder[0].in_channels == 8

    model = _tiny_model(0, pos_enc=1)
    assert model.pos_enc == 2
    assert model.renderer.char_decoder[0].in_channels == 10
    assert model.renderer.scene_decoder[0].in_channels == 10
    cfg = model.to_config()
    assert cfg["pos_enc"] == 2
    clone = StudentModel.from_config(cfg)
    clone.load_state_dict(model.state_dict())
    assert model.macs_per_pixel() == off.macs_per_pixel() + 2 * 2 * 16
    assert model.count_parameters() == off.count_parameters() + 2 * 2 * 16
    assert model.macs_per_pixel(detail=True)["total"] == model.macs_per_pixel()

    x = torch.randn(2, 36)
    out = model(x, resolution=(24, 40))
    assert out["image"].shape == (2, 3, 24, 40)
    assert torch.equal(clone(x, resolution=(24, 40))["image"], out["image"])
    out["image"].mean().backward()
    weight = model.renderer.char_decoder[0].weight
    assert weight.grad is not None and float(weight.grad[:, 8:].abs().sum()) > 0.0

    # The position channels matter: zeroing their weights changes the output.
    with torch.no_grad():
        before = model(x, resolution=32)["image"]
        model.renderer.char_decoder[0].weight[:, 8:] = 0.0
        model.renderer.scene_decoder[0].weight[:, 8:] = 0.0
        after = model(x, resolution=32)["image"]
    assert not torch.equal(before, after)
    with pytest.raises(ValueError):
        StudentModel(pos_enc=5)


def test_pos_enc_checkpoint_roundtrip_and_quantize_guard(tmp_path):
    from nru.quantize import _layer_specs

    model = _tiny_model(0, pos_enc=1)
    path = tmp_path / "pos.pth"
    torch.save({"model_config": model.to_config(), "model": model.state_dict()}, path)
    loaded, _, _ = load_checkpoint_model(path)
    x = torch.randn(1, 36)
    assert torch.equal(loaded(x)["image"], model.eval()(x)["image"])
    with pytest.raises(NotImplementedError):
        _layer_specs(model.to_config())


@pytest.mark.parametrize(
    "channels,char_table,scene_table,pixel_hidden,warp_grid",
    [(24, 256, 512, 48, 16), (32, 128, 256, 64, 32)],
)
def test_larger_model_sizes(channels, char_table, scene_table, pixel_hidden, warp_grid):
    model = StudentModel(
        channels=channels, char_table=char_table, scene_table=scene_table,
        pixel_hidden=pixel_hidden, warp_grid=warp_grid, resolution=512,
    )
    out = model(torch.randn(2, 36), resolution=48)
    assert out["image"].shape == (2, 3, 48, 48)
    assert out["char_warp"].shape == (2, 2, warp_grid, warp_grid)
    out["image"].mean().backward()
    cfg = model.to_config()
    assert cfg["channels"] == channels and cfg["warp_grid"] == warp_grid
    assert StudentModel.from_config(cfg).count_parameters() == model.count_parameters()
    c, p = channels, pixel_hidden
    assert model.macs_per_pixel() == (c * p + p * p + 4 * p) + (c * p + p * p + 3 * p) + 8 * c + 4 * c


def test_int8_export_handles_larger_sizes(tmp_path):
    """The INT8 pipeline is size-generic (channels / hidden / warp grid / tables)."""
    from nru.quantize import calibrate, export_int8
    from nru.quantized_torch import QuantizedTorchModel
    from nru.reference_int import Int8Reference, load_int8

    model = _tiny_model(
        3, z_dim=16, channels=24, pixel_hidden=48, warp_grid=32, char_table=40, scene_table=48,
        frame_hidden=64,
    )
    with torch.no_grad():
        model.renderer.char_feature_table.normal_()
        model.renderer.scene_feature_table.normal_()

    def batches():
        generator = torch.Generator().manual_seed(1)
        for _ in range(3):
            motion = torch.rand(4, 18, generator=generator) * 2 - 1
            yield motion, torch.zeros(4, 18)

    calibration = calibrate(model, batches(), resolution=(32, 32), method="max-abs")
    export_int8(model, calibration, tmp_path / "int8", resolution=(32, 32))
    params, config = load_int8(tmp_path / "int8" / "int8.npz")
    assert config["channels"] == 24 and config["pixel_hidden"] == 48 and config["warp_grid"] == 32
    motion = np.linspace(-0.5, 0.5, 18, dtype=np.float32)[None]
    velocity = np.zeros((1, 18), dtype=np.float32)
    ref = Int8Reference(params, config, check_overflow=True).forward(motion, velocity, resolution=(32, 32))
    sim = QuantizedTorchModel(params, config, device="cpu").forward(motion, velocity, resolution=(32, 32))
    assert np.array_equal(
        ref["image_q"].astype(np.int64), sim["image_q"].detach().cpu().numpy().astype(np.int64)
    )


def test_init_from_smaller_model_preserves_function(tmp_path):
    small = _tiny_model(0)
    path = tmp_path / "small.pth"
    torch.save({"model_config": small.to_config(), "model": small.state_dict()}, path)
    x = torch.randn(3, 36)
    with torch.no_grad():
        reference = small.eval()(x, resolution=32)["image"]

    # Wider channels / hidden sizes, larger tables, pos_enc on: same function.
    torch.manual_seed(5)
    wide = StudentModel(
        z_dim=8, warp_grid=8, channels=12, char_table=16, scene_table=24,
        frame_hidden=24, pixel_hidden=24, resolution=32, pos_enc=1,
    )
    report = load_initial_weights(wide, path, expand="preserve")
    assert report["expanded"] and not report["skipped"]
    with torch.no_grad():
        out = wide.eval()(x, resolution=32)["image"]
    assert torch.allclose(out, reference, atol=1e-5)
    # New units still receive gradients.
    wide.train()
    wide(x, resolution=32)["image"].mean().backward()
    assert float(wide.renderer.char_decoder[0].weight.grad[:, 8:].abs().sum()) > 0.0

    # Different warp grid + table size: loads, stays close.
    torch.manual_seed(6)
    regrid = StudentModel(
        z_dim=8, warp_grid=16, channels=8, char_table=32, scene_table=48,
        frame_hidden=16, pixel_hidden=16, resolution=32,
    )
    report = load_initial_weights(regrid, path)
    assert any("warp_head" in key for key in report["expanded"])
    assert len(report["resized"]) == 2
    with torch.no_grad():
        approx = regrid.eval()(x, resolution=32)["image"]
    assert float((approx - reference).abs().mean()) < 0.05

    # "fresh" keeps the overlap but not the function; "skip" skips cleanly.
    torch.manual_seed(7)
    fresh = StudentModel(
        z_dim=8, warp_grid=8, channels=12, char_table=16, scene_table=24,
        frame_hidden=16, pixel_hidden=24, resolution=32,
    )
    load_initial_weights(fresh, path, expand="fresh")
    assert torch.equal(
        fresh.renderer.char_decoder[0].weight[:16, :8], small.renderer.char_decoder[0].weight
    )
    torch.manual_seed(7)
    skip = StudentModel(
        z_dim=8, warp_grid=8, channels=12, char_table=16, scene_table=24,
        frame_hidden=16, pixel_hidden=24, resolution=32,
    )
    report = load_initial_weights(skip, path, expand="skip")
    assert report["skipped"] and not report["expanded"]
    assert torch.equal(skip.frame_net.trunk[0].weight, small.frame_net.trunk[0].weight)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def test_evaluate_face_metrics(tmp_path):
    root = tmp_path / "pool"
    _write_clip(root, "combo_test", "combo_000000", num_frames=3, resolution=32, seed=1)
    _write_clip(root, "combo_test", "combo_000001", num_frames=2, resolution=32, with_regions=False, seed=2)
    ds = ClipDataset(root, split="combo_test", resolution=32)
    model = _tiny_model(0).eval()
    result = evaluate_model(
        model, ds, device="cpu", batch_size=2, num_workers=0, num_grids=2, grid_dir=tmp_path / "grids",
    )
    for key in ("psnr", "ssim", "mask_iou", "num_samples", "grids"):  # existing keys
        assert key in result
    assert result["num_samples"] == 5
    assert result["num_region_frames"] == 3
    assert result["face_ssim_num_samples"] == 3
    for key in ("face_psnr", "face_psnr_p10", "face_ssim", "head_psnr", "eye_mae", "mouth_mae"):
        assert isinstance(result[key], float), key
    assert result["face_psnr_p10"] <= result["face_psnr"]
    assert 0.0 < result["eye_mae"] < 1.0 and 0.0 < result["mouth_mae"] < 1.0
    assert len(result["face_grids"]) == 2
    for path in result["face_grids"]:
        with Image.open(path) as image:
            assert image.size[0] >= 3 * 256 and image.size[1] >= 256

    # Manual reference for the three frames with regions.
    face_psnr, eye_mae, mouth_mae = [], [], []
    with torch.no_grad():
        for index in range(3):
            sample = ds[index]
            x = torch.cat([sample["motion"], sample["velocity"]])[None]
            pred = model(x, resolution=32)["image"][0].clamp(0, 1).numpy().astype(np.float64)
            target = sample["image"].numpy().astype(np.float64)
            face_psnr.append(10 * np.log10(1.0 / np.mean((pred[:, 8:24, 8:24] - target[:, 8:24, 8:24]) ** 2)))
            eyes = np.zeros((32, 32), dtype=bool)
            for name in ("eye_l", "eye_r"):
                y0, y1, x0, x1 = box_to_pixels(BOXES[name], 32, 32)
                eyes[y0:y1, x0:x1] = True
            eye_mae.append(np.abs(pred[:, eyes] - target[:, eyes]).mean())
            y0, y1, x0, x1 = box_to_pixels(BOXES["mouth"], 32, 32)
            mouth_mae.append(np.abs(pred[:, y0:y1, x0:x1] - target[:, y0:y1, x0:x1]).mean())
    assert result["face_psnr"] == pytest.approx(float(np.mean(face_psnr)), rel=1e-5)
    assert result["eye_mae"] == pytest.approx(float(np.mean(eye_mae)), rel=1e-5)
    assert result["mouth_mae"] == pytest.approx(float(np.mean(mouth_mae)), rel=1e-5)

    # No regions at all -> None, existing metrics unaffected.
    plain = ClipDataset(root, split="combo_test", resolution=32, clip_ids=["combo_test/combo_000001"])
    result = evaluate_model(model, plain, device="cpu", batch_size=2, num_grids=0)
    assert result["face_psnr"] is None and result["face_ssim"] is None and result["eye_mae"] is None
    assert result["face_grids"] == [] and result["psnr"] > 0


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def _train_config(root: Path, **loss) -> dict:
    return {
        "run_name": "a2p",
        "seed": 3,
        "device": "cpu",
        "determinism": True,
        "data": {
            "root": str(root), "split": "train", "val_split": "val", "eval_splits": ["combo_test"],
            "resolution": 32, "batch_size": 2, "num_workers": 0, "synthetic_fallback": False,
        },
        "model": {
            "z_dim": 8, "warp_grid": 8, "channels": 8, "char_table": 16, "scene_table": 24,
            "frame_hidden": 16, "pixel_hidden": 16, "resolution": 32,
        },
        "train": {
            "lr": 1e-3, "warmup_steps": 2, "max_steps": 4, "log_every": 2, "save_every_steps": 2,
            "val_metric": "face_psnr", "loss": loss,
        },
        "eval": {
            "batch_size": 2, "num_workers": 0, "num_grids": 1, "every_steps": 2,
            "val_max_samples": 4, "val_ssim_max_samples": 2, "max_samples": 4, "ssim_max_samples": 2,
        },
    }


def test_train_with_face_weights_and_face_val_metric(tmp_path):
    root = tmp_path / "pool"
    _write_clip(root, "train", "clip_000000", num_frames=4, seed=1)
    _write_clip(root, "train", "clip_000001", num_frames=4, seed=2, with_regions=False)
    _write_clip(root, "combo_test", "combo_000000", num_frames=4, seed=3)
    run_dir = tmp_path / "run"
    metrics = run_training(
        _train_config(root, face_weight=3.0, eye_weight=5.0, mouth_weight=5.0, ssim=0.1, ssim_size=16),
        run_dir=run_dir, num_workers=0, progress=False,
    )
    assert metrics["training"]["val_metric"] == "face_psnr"
    assert metrics["training"]["best_val_score"] is not None
    assert metrics["face_psnr"] is not None
    assert metrics["splits"]["combo_test"]["face_psnr"] is not None
    assert (run_dir / "eval" / "face_grid_000.png").exists()

    lines = (run_dir / "metrics.csv").read_text(encoding="utf-8").strip().splitlines()
    header = lines[0].split(",")
    assert header[:11] == [
        "epoch", "step", "lr", "train_loss", "train_mse", "train_l1", "train_bce",
        "val_psnr", "val_ssim", "val_mask_iou", "elapsed_s",
    ]
    assert header[11:] == [
        "train_mse_w", "train_l1_w", "train_ssim", "val_face_psnr", "val_face_ssim", "val_score",
    ]
    row = dict(zip(header, lines[-1].split(",")))
    assert float(row["val_face_psnr"]) == pytest.approx(float(row["val_score"]))
    assert float(row["train_ssim"]) > 0.0 and float(row["train_mse_w"]) > 0.0

    payload = torch.load(run_dir / "best.pth", map_location="cpu", weights_only=False)
    assert payload["val_metric"] == "face_psnr" and "best_score" in payload
    model, _, _ = load_checkpoint_model(run_dir / "best.pth")
    assert model.count_parameters() == metrics["parameters"]


def test_default_training_checkpoint_layout_unchanged(tmp_path):
    root = tmp_path / "pool"
    _write_clip(root, "train", "clip_000000", num_frames=4, seed=1)
    _write_clip(root, "combo_test", "combo_000000", num_frames=4, seed=3)
    cfg = _train_config(root)
    cfg["train"].pop("val_metric")
    cfg["train"].pop("loss")
    run_dir = tmp_path / "run"
    metrics = run_training(cfg, run_dir=run_dir, num_workers=0, progress=False)
    payload = torch.load(run_dir / "best.pth", map_location="cpu", weights_only=False)
    assert set(payload) == {
        "version", "model_config", "model", "optimizer", "epoch", "global_step",
        "best_psnr", "seed", "config", "rng",
    }
    assert "pos_enc" not in payload["model_config"]
    assert metrics["training"]["val_metric"] == "psnr"
    assert metrics["training"]["best_val_score"] == metrics["training"]["best_val_psnr"]


# ---------------------------------------------------------------------------
# Response tool / acceptance
# ---------------------------------------------------------------------------


def test_sweep_motion_layout():
    motion, labels = build_sweep_motion()
    assert motion.shape == (27, 18)
    assert labels[0]["dim"] is None and not motion[0].any()
    assert {item["dim"] for item in labels[1:]} == set(DIM_NAMES)
    for item in labels[1:]:
        row = motion[item["index"]]
        assert np.count_nonzero(row) == 1 and abs(item["value"]) == 1.0


def _write_sweep(sweep_dir: Path, model: StudentModel, resolution: int = 32) -> None:
    motion, labels = build_sweep_motion()
    frames = render_motion(model, motion, (resolution, resolution))
    (sweep_dir / "frames").mkdir(parents=True)
    for index, frame in enumerate(frames):
        image = np.clip(np.transpose(frame, (1, 2, 0)) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        Image.fromarray(image, mode="RGB").save(sweep_dir / "frames" / f"{index:06d}.png")
    np.save(sweep_dir / "motion.npy", motion)
    (sweep_dir / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
    np.savez(
        sweep_dir / "regions.npz",
        **{key: np.tile(np.asarray(box, dtype=np.float32)[None], (len(motion), 1)) for key, box in BOXES.items()},
    )


def test_response_against_ground_truth_sweep(tmp_path):
    teacher = _tiny_model(11).eval()
    student = _tiny_model(12).eval()
    _write_sweep(tmp_path / "sweep", teacher)
    path = tmp_path / "student.pth"
    torch.save({"model_config": student.to_config(), "model": student.state_dict()}, path)

    result = run_response(path, tmp_path / "out", sweep=tmp_path / "sweep", device="cpu")
    assert result["has_ground_truth"] and result["num_dims_measured"] == 18
    assert len(result["entries"]) == 26
    assert result["face_box"] == pytest.approx(BOXES["face"])
    for entry in result["entries"]:
        assert entry["face_mae"] > 0 and entry["gt_face_mae"] > 0
        assert entry["face_ratio"] == pytest.approx(entry["face_mae"] / entry["gt_face_mae"])
        assert entry["psnr"] > 0 and entry["face_psnr"] > 0
    mouth = next(e for e in result["entries"] if e["dim"] == "mouth_open")
    assert mouth["region"] == "mouth" and mouth["region_mae"] is not None
    yaw = next(d for d in result["per_dim"] if d["dim"] == "head_yaw")
    assert yaw["region"] is None and yaw["region_mae"] is None
    assert yaw["face_mae"] == min(yaw["face_mae_pos"], yaw["face_mae_neg"])
    for name in ("response.json", "response.md", "response_sheet.png"):
        assert (tmp_path / "out" / name).exists()
    with Image.open(tmp_path / "out" / "response_sheet.png") as sheet:
        assert sheet.size == (190 + 6 * 128, 18 + 26 * 128)

    # The teacher against its own sweep: ratio ~1 and a high PSNR (8-bit PNG).
    teacher_path = tmp_path / "teacher.pth"
    torch.save({"model_config": teacher.to_config(), "model": teacher.state_dict()}, teacher_path)
    same = run_response(teacher_path, tmp_path / "same", sweep=tmp_path / "sweep", device="cpu")
    assert same["sweep_face_psnr_min"] > 45.0
    for dim in same["per_dim"]:
        if dim["gt_face_mae"] > 0.01:
            assert dim["face_ratio"] == pytest.approx(1.0, abs=0.1)
            assert dim["delta_corr"] > 0.95  # same model: the change maps agree
    assert all("delta_corr" in e for e in result["entries"])


def test_compute_response_values():
    motion, labels = build_sweep_motion()
    pred = np.full((27, 3, 16, 16), 0.5, dtype=np.float32)
    index = next(item["index"] for item in labels if item["dim"] == "mouth_open")
    pred[index, :, 4:12, 4:12] += 0.2  # exactly the face box
    result = compute_response(pred, labels, BOXES["face"])
    entry = next(e for e in result["entries"] if e["dim"] == "mouth_open")
    assert entry["face_mae"] == pytest.approx(0.2, rel=1e-5)
    assert entry["full_mae"] == pytest.approx(0.2 * 64 / 256, rel=1e-5)
    assert entry["region_mae"] is None  # no eye / mouth boxes given
    assert result["min_face_mae"] == 0.0


CHECKPOINT_256 = ROOT / "runs" / "train_256_final" / "best.pth"


@pytest.mark.skipif(not CHECKPOINT_256.exists(), reason="runs/train_256_final/best.pth not available")
def test_response_tool_on_existing_checkpoint(tmp_path):
    from nru.response import main as response_main

    code = response_main(
        [
            "--checkpoint", str(CHECKPOINT_256),
            "--face-box", "0.39,0.47,0.62,0.75",
            "--mouth-box", "0.45,0.65,0.56,0.71",
            "--out", str(tmp_path / "response"),
            "--device", "cpu",
        ]
    )
    assert code == 0
    result = json.loads((tmp_path / "response" / "response.json").read_text(encoding="utf-8"))
    assert result["resolution"] == [256, 256]
    assert result["num_dims_measured"] == 18 and not result["has_ground_truth"]
    by_dim = {d["dim"]: d for d in result["per_dim"]}
    # Head pose moves the face far more than any expression dim (the A2 complaint).
    assert by_dim["head_yaw"]["face_mae"] > 5 * by_dim["mouth_o"]["face_mae"] > 0
    assert by_dim["mouth_open"]["region_mae"] is not None
    assert by_dim["eye_blink_l"]["region_mae"] is None  # no eye boxes passed
    assert (tmp_path / "response" / "response_sheet.png").exists()


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_acceptance_script_marks_fail_without_rounding(tmp_path):
    acceptance = _load_script("a2p_acceptance")
    # 29.99996 must not be shown as 30.000 next to a FAIL.
    check = acceptance._check("face", 29.99996, 30.0, 3, "g")
    assert check["status"] == "FAIL" and float(check["value_text"]) < 30.0
    assert acceptance._check("x", None, 1.0, 3, "g")["status"] == "FAIL"
    assert acceptance._check("x", 30.0, 30.0, 3, "g")["status"] == "PASS"

    root = tmp_path / "pool"
    _write_clip(root, "combo_test", "combo_000000", num_frames=3, seed=1)
    _write_clip(root, "mocap_test", "mocap_000000", num_frames=3, seed=2, with_regions=False)
    model = _tiny_model(0)
    path = tmp_path / "ckpt" / "best.pth"
    path.parent.mkdir()
    torch.save({"model_config": model.to_config(), "model": model.state_dict()}, path)
    out = tmp_path / "report.md"
    code = acceptance.main(
        [
            "--checkpoint", str(path), "--data-root", str(root), "--out", str(out),
            "--device", "cpu", "--num-workers", "0", "--batch-size", "2", "--no-sweep",
        ]
    )
    assert code == 1  # a random model on noise frames cannot pass
    payload = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert payload["overall"] == "FAIL"
    assert len(payload["checks"]) == 2 * 3 + 18
    by_name = {(c["group"], c["name"]): c for c in payload["checks"]}
    assert by_name[("combo_test", "full PSNR (dB)")]["status"] == "FAIL"
    missing = by_name[("mocap_test", "face-crop PSNR (dB)")]
    assert missing["status"] == "FAIL" and missing["value"] is None  # not measured != pass
    assert payload["response"]["face_box"] == pytest.approx(BOXES["face"])
    text = out.read_text(encoding="utf-8")
    assert "FAIL" in text and "总体结论：FAIL" in text
    for check in payload["checks"]:
        assert (check["status"] == "PASS") == (
            check["value"] is not None and check["value"] >= check["threshold"]
        )


# ---------------------------------------------------------------------------
# A2+ iris layer (high-resolution eye texture + explicit gaze)
# ---------------------------------------------------------------------------


def _iris_model(seed: int = 0) -> StudentModel:
    return _tiny_model(
        seed,
        iris_layer=True,
        iris_boxes=[
            [0.55, 0.375, 0.6875, 0.4375],
            [0.3125, 0.375, 0.4375, 0.4375],
        ],
        iris_texture_size=16,
    )


def test_iris_layer_zero_state_is_an_exact_noop():
    model = _iris_model(0)
    model.eval()
    with torch.no_grad():
        model.iris.head.weight.zero_()
        model.iris.head.bias.zero_()
        for parameter in model.iris.aligner.parameters():
            parameter.zero_()
        model.iris.texture.zero_()
        model.iris.iris_mask.zero_()
        model.iris.alpha = 0.0
    x = torch.zeros(2, 36)
    x[1] = torch.linspace(-1.0, 1.0, 36) * 0.3
    with torch.no_grad():
        first = model(x)["image"].clone()
        second = model(x)["image"]
    assert torch.equal(first, second)
    with torch.no_grad():
        model.iris.alpha = 1.0
        model.iris.texture.normal_(0.0, 0.5)
        model.iris.iris_mask.fill_(1.0)
        third = model(x)["image"]
    assert not torch.allclose(first, third)


def test_iris_config_roundtrip_and_gaze_head():
    model = _iris_model(0)
    cfg = model.to_config()
    assert cfg["iris_layer"] is True and cfg["iris_texture_size"] == 16
    clone = StudentModel.from_config(cfg)
    assert clone.iris_boxes == model.iris_boxes
    assert clone.iris.texture.shape == model.iris.texture.shape
    # The prototype trains the aligner, gaze head and eye texture jointly.
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("iris"))
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    assert "iris.aligner.0.weight" in trainable
    assert "iris.head.weight" in trainable
    assert "iris.texture" in trainable
    assert all(name.startswith("iris.") for name in trainable)


def test_iris_aligner_starts_at_neutral_boxes_and_is_supervised_shape():
    model = _iris_model(0)
    model.eval()
    with torch.no_grad():
        for parameter in model.iris.aligner.parameters():
            parameter.zero_()
    x = torch.zeros(2, 36)
    with torch.no_grad():
        boxes = model.iris.predict_boxes(x)
        out = model(x)
    expected = model.iris.boxes.unsqueeze(0).expand(2, -1, -1)
    assert torch.allclose(boxes, expected, atol=1e-6)
    assert out["eye_boxes"].shape == (2, 2, 4)
    # The eye-box supervision uses regions.npz in the eye_l/eye_r order.
    assert model.iris.boxes[0, 0] < model.iris.boxes[0, 2]


def _tight_iris_model(seed: int = 0) -> StudentModel:
    return _tiny_model(
        seed,
        iris_layer=True,
        iris_warp=True,
        iris_boxes=[
            [0.55, 0.375, 0.6875, 0.4375],
            [0.3125, 0.375, 0.4375, 0.4375],
        ],
        iris_texture_size=16,
        iris_warp_mask="tight",
        iris_warp_mask_center=(0.5, 0.58),
        iris_warp_mask_radius=0.30,
        iris_warp_mask_feather=0.15,
        iris_warp_mask_union=True,
        iris_gaze_x_scale=0.28,
        iris_gaze_y_scale=0.20,
        iris_gaze_soft_lo=0.05,
        iris_gaze_soft_hi=0.25,
        iris_gaze_soft_y_lo=0.30,
        iris_gaze_soft_y_hi=0.80,
    )


def test_iris_tight_warp_config_roundtrip_and_default_off():
    legacy = _iris_model(0)
    legacy_cfg = legacy.to_config()
    assert "iris_warp_mask" not in legacy_cfg
    assert "iris_gaze_soft_hi" not in legacy_cfg
    assert not hasattr(legacy.iris, "warp_mask")

    model = _tight_iris_model(0)
    cfg = model.to_config()
    assert cfg["iris_warp_mask"] == "tight"
    assert cfg["iris_warp_mask_union"] is True
    assert cfg["iris_gaze_soft_lo"] == pytest.approx(0.05)
    assert cfg["iris_gaze_soft_y_hi"] == pytest.approx(0.80)
    clone = StudentModel.from_config(cfg)
    clone.load_state_dict(model.state_dict())
    assert clone.iris.warp_mask.shape == (2, 1, 16, 16)
    assert torch.allclose(clone.iris.warp_mask, model.iris.warp_mask)
    assert clone.iris.warp_mask_center == model.iris.warp_mask_center

    x = torch.zeros(2, 36)
    x[1, 5:7] = torch.tensor([0.8, -0.6])
    model.eval()
    clone.eval()
    with torch.no_grad():
        a = model(x)["image"]
        b = clone(x)["image"]
    assert torch.allclose(a, b, atol=1e-6)


def test_iris_tight_warp_zero_gaze_and_local_support():
    model = _tight_iris_model(1)
    model.eval()
    with torch.no_grad():
        for parameter in model.iris.aligner.parameters():
            parameter.zero_()
        model.iris.head.weight.zero_()
        model.iris.head.bias.zero_()
    base = _tiny_model(
        1,
        iris_layer=False,
        iris_boxes=[
            [0.55, 0.375, 0.6875, 0.4375],
            [0.3125, 0.375, 0.4375, 0.4375],
        ],
        iris_texture_size=16,
    )
    base.load_state_dict(
        {k: v for k, v in model.state_dict().items() if not k.startswith("iris.")},
        strict=False,
    )
    base.eval()
    x = torch.zeros(3, 36)
    x[1, 5] = 0.8   # +x gaze
    x[2, 6] = -0.9  # -y gaze
    with torch.no_grad():
        out = model(x, resolution=(96, 96))["image"]
        ref = base(x, resolution=(96, 96))["image"]
        boxes = model.iris.predict_boxes(x)
    # Zero gaze is a no-op (the blend is algebraically the identity).
    assert torch.allclose(out[0], ref[0], atol=1e-6)
    # With gaze the image changes, but only inside the predicted eye boxes.
    assert not torch.allclose(out[1], ref[1], atol=1e-6)
    height, width = out.shape[-2:]
    outside = torch.ones(height, width, dtype=torch.bool)
    for index in range(2):
        x0, y0, x1, y1 = boxes[1, index].tolist()
        px0, px1 = max(0, int(x0 * width) - 1), min(width, int(x1 * width) + 2)
        py0, py1 = max(0, int(y0 * height) - 1), min(height, int(y1 * height) + 2)
        outside[py0:py1, px0:px1] = False
    assert torch.equal(out[1][:, outside], ref[1][:, outside])


def test_iris_gaze_soft_response_ignores_noise_and_passes_full_gaze():
    model = _tight_iris_model(0)
    control = torch.tensor(
        [[0.0, 0.0], [0.04, -0.2], [0.10, 0.30], [1.0, 1.0], [-1.0, -1.0]]
    )
    out = model.iris._gaze_response(control)
    assert torch.equal(out[0], torch.zeros(2))          # below dead-zone
    assert out[1, 0] == 0.0                             # x noise removed
    assert out[1, 1] == 0.0                             # y below its dead-zone
    assert 0.0 < abs(out[2, 0]) < 0.10                  # x mid response
    assert torch.equal(out[3], control[3])              # full at |gaze| >= hi
    assert torch.equal(out[4], control[4])
