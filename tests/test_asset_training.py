"""Tests for W5 character-asset training (frozen base, asset gradients, I/O)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from nru.assets import (
    Asset,
    load_asset,
    load_asset_model,
    save_asset,
    save_base,
    split_state_dict,
    state_sha256,
)
from nru.assets.train_asset import (
    FROZEN_PREFIXES,
    FrameSubset,
    build_loss_weights,
    freeze_base,
    split_frame_indices,
    train_asset,
    train_step,
)
from nru.data import ClipDataset
from nru.motion import NUM_DIMS, velocity_from_motion
from nru.models.student import StudentModel


TINY_CONFIG = {
    "input_dim": 36,
    "z_dim": 8,
    "warp_grid": 4,
    "warp_scale": 0.15,
    "channels": 8,
    "char_table": 32,
    "scene_table": 48,
    "frame_hidden": 16,
    "pixel_hidden": 8,
    "resolution": 32,
    "dyn_basis": 4,
    "dyn_table": 16,
    "dyn_window": [0.3, 0.3, 0.7, 0.7],
}


def _make_asset_pair(root: Path) -> tuple[Path, Path, StudentModel]:
    """Create a tiny W4 base+asset pair and return (base, asset_dir, model)."""
    model = StudentModel.from_config(TINY_CONFIG)
    base_state, asset_state, meta = split_state_dict(model.state_dict(), model.to_config())
    asset_dir = root / "asset"
    base_path = root / "base.pth"
    save_base(base_path, base_state, meta, source="test")
    asset = Asset(
        name="tiny",
        resolution=(32, 32),
        face_box=(0.3, 0.3, 0.7, 0.7),
        source="test",
        model_config=model.to_config(),
        base_sha256=state_sha256(base_state),
        asset_keys=meta["asset_keys"],
        asset_shapes=meta["asset_shapes"],
    )
    save_asset(asset_dir, asset, asset_state)
    return base_path, asset_dir, model


def _make_clip(root: Path, *, frames: int = 8, resolution: int = 32) -> Path:
    """Write a minimal ClipDataset-compatible clip."""
    clip = root / "clip_000000"
    (clip / "frames").mkdir(parents=True)
    (clip / "masks").mkdir(parents=True)

    rng = np.random.default_rng(7)
    motion = np.zeros((frames, NUM_DIMS), dtype=np.float32)
    motion[:, 0] = np.linspace(-0.25, 0.25, frames)  # yaw
    motion[:, 9] = np.linspace(0.0, 0.5, frames)  # mouth open
    motion[:, 3] = np.linspace(0.0, 0.6, frames)
    motion += rng.normal(0.0, 0.002, size=motion.shape).astype(np.float32)
    velocity = velocity_from_motion(motion, fps=24.0)

    yy, xx = np.mgrid[0:resolution, 0:resolution]
    circle = (((xx - resolution / 2) ** 2 + (yy - resolution / 2) ** 2) ** 0.5) < (resolution * 0.38)
    mask = (circle.astype(np.uint8) * 255)
    image = np.zeros((resolution, resolution, 3), dtype=np.uint8)
    image[..., 0] = np.linspace(20, 220, resolution, dtype=np.uint8)[None, :]
    image[..., 1] = np.linspace(40, 180, resolution, dtype=np.uint8)[:, None]

    for index in range(frames):
        Image.fromarray(image, mode="RGB").save(clip / "frames" / f"{index:06d}.png")
        Image.fromarray(mask, mode="L").save(clip / "masks" / f"{index:06d}.png")

    np.savez(
        clip / "params.npz",
        motion=motion,
        velocity=velocity,
        frame=np.arange(frames, dtype=np.int32),
    )
    box = np.array([0.25, 0.25, 0.75, 0.75], dtype=np.float32)
    eye = np.array([0.35, 0.38, 0.46, 0.48], dtype=np.float32)
    mouth = np.array([0.42, 0.58, 0.58, 0.66], dtype=np.float32)
    np.savez(
        clip / "regions.npz",
        head=box[None].repeat(frames, 0),
        face=box[None].repeat(frames, 0),
        eye_l=eye[None].repeat(frames, 0),
        eye_r=np.tile(eye + np.array([0.19, 0, 0.19, 0]), (frames, 1)),
        mouth=mouth[None].repeat(frames, 0),
    )
    meta = {
        "clip_id": "test/clip_000000",
        "split": "train",
        "fps": 24.0,
        "num_frames": frames,
        "resolution": [resolution, resolution],
    }
    (clip / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return root


@pytest.fixture()
def tiny_run(tmp_path: Path) -> dict:
    base_path, asset_dir, _ = _make_asset_pair(tmp_path / "assets")
    data_root = _make_clip(tmp_path / "data")
    config = {
        "seed": 3,
        "device": "cpu",
        "base": str(base_path),
        "asset": str(asset_dir),
        "out": str(tmp_path / "run"),
        "data": {
            "root": str(data_root),
            "resolution": 32,
            "batch_size": 2,
            "num_workers": 0,
            "load_mask": True,
            "val_every": 4,
        },
        "train": {
            "mode": "asset",
            "max_steps": 1,
            "lr": 1e-3,
            "weight_decay": 0.0,
            "warmup_steps": 0,
            "min_lr_ratio": 1.0,
            "grad_clip": 0.0,
            "log_every": 1,
            "eval_every": 1,
            "save_every": 0,
            "best_metric": "psnr",
            "table_pyramid": 1,
            "loss": {
                "mse": 1.0,
                "l1": 0.5,
                "bce": 0.1,
                "face_weight": 1.0,
                "eye_weight": 1.0,
                "mouth_weight": 1.0,
                "region_pad": 0.25,
            },
        },
        "eval": {
            "batch_size": 2,
            "num_workers": 0,
            "ssim_max_samples": 2,
            "num_grids": 2,
            "flicker": False,
        },
    }
    return {
        "base": base_path,
        "asset": asset_dir,
        "data": data_root,
        "run": tmp_path / "run",
        "config": config,
    }


def test_one_step_smoke_and_save(tiny_run: dict) -> None:
    summary = train_asset(
        tiny_run["config"],
        max_steps=1,
        skip_initial_eval=True,
        progress=False,
    )
    run = tiny_run["run"]
    assert summary["steps"] == 1
    for name in ("best.pth", "last.pth", "asset.npz", "asset.json", "metrics.csv"):
        assert (run / name).is_file(), name
    assert (run / "last" / "asset.npz").is_file()
    assert (run / "eval" / "step_000001" / "grid_000.png").is_file()

    base_payload = torch.load(tiny_run["base"], map_location="cpu", weights_only=True)
    model, asset = load_asset_model(tiny_run["base"], run, device="cpu")
    base_state, asset_state, _ = split_state_dict(model.state_dict(), model.to_config())
    assert state_sha256(base_state) == base_payload["state_sha256"]
    assert asset.asset_keys == sorted(asset_state)
    # The asset must actually have moved away from the A2+ initialisation.
    _, initial = load_asset(tiny_run["asset"])
    changed = any(
        not torch.equal(asset_state[key].cpu(), initial[key].cpu()) for key in asset_state
    )
    assert changed


def test_freeze_base_and_asset_gradients(tmp_path: Path) -> None:
    base_path, asset_dir, _ = _make_asset_pair(tmp_path / "assets")
    data_root = _make_clip(tmp_path / "data")
    model, asset = load_asset_model(base_path, asset_dir, device="cpu", eval=False)
    report = freeze_base(model, "asset")

    frozen = [name for name, p in model.named_parameters() if not p.requires_grad]
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    assert set(frozen) == set(report.frozen_names)
    assert set(trainable) == set(report.trainable_names)
    assert all(name.startswith(FROZEN_PREFIXES) for name in frozen)
    assert set(trainable) == {
        "renderer.char_feature_table",
        "renderer.scene_feature_table",
        "renderer.char_dyn_basis",
    }

    dataset = ClipDataset(data_root, resolution=32, load_mask=True)
    train_indices, val_indices = split_frame_indices(dataset, 4)
    assert train_indices and val_indices
    subset = FrameSubset(dataset, train_indices)
    batch = [subset[i] for i in range(min(2, len(subset)))]
    collated = {
        "image": torch.stack([item["image"] for item in batch]),
        "mask": torch.stack([item["mask"] for item in batch]),
        "motion": torch.stack([item["motion"] for item in batch]),
        "velocity": torch.stack([item["velocity"] for item in batch]),
        "has_mask": torch.tensor([item["has_mask"] for item in batch]),
        "regions": torch.stack([item["regions"] for item in batch]),
        "has_regions": torch.tensor([item["has_regions"] for item in batch]),
    }
    weights = build_loss_weights({"loss": {"face_weight": 1.0, "eye_weight": 1.0, "mouth_weight": 1.0}})
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-3
    )
    parts, grad_norm = train_step(
        model, optimizer, collated, weights, torch.device("cpu")
    )
    assert np.isfinite(parts["loss"]) and np.isfinite(grad_norm)
    for name, parameter in model.named_parameters():
        if name.startswith(FROZEN_PREFIXES):
            assert parameter.grad is None, name
        else:
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
            assert not torch.equal(parameter.detach(), before[name]), name

    # The frozen base content hash must be unchanged after the step.
    base_payload = torch.load(base_path, map_location="cpu", weights_only=True)
    base_state, _, _ = split_state_dict(model.state_dict(), model.to_config())
    assert state_sha256(base_state) == base_payload["state_sha256"]
    assert asset.base_sha256 == base_payload["state_sha256"]


def test_frame_split_and_subset(tiny_run: dict) -> None:
    dataset = ClipDataset(tiny_run["data"], resolution=32, load_mask=True)
    train_indices, val_indices = split_frame_indices(dataset, 4)
    assert len(train_indices) == 6 and len(val_indices) == 2
    assert set(train_indices) | set(val_indices) == set(range(len(dataset)))
    subset = FrameSubset(dataset, val_indices)
    assert len(subset) == 2
    sample = subset[0]
    assert sample["image"].shape == (3, 32, 32)
    assert sample["mask"].shape == (1, 32, 32)
    assert subset.has_masks and subset.has_regions
