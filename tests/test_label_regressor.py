"""Tests for the W2 18D face-crop regressor (shape, loss, alignment, smoke)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from nru.labels.regressor.dataset import (
    FaceCropDataset,
    apparent_motion,
    augment_batch,
    augment_image,
    build_cache,
    camera_compensate,
    crop_box_pixels,
    crop_from_regions,
    crop_image,
    denormalize,
    head_mask_from_motion,
    make_clip_split,
    normalize_uint8,
)
from nru.labels.regressor.h3 import compare_curves
from nru.labels.regressor.metrics import group_rms, per_dim_metrics
from nru.labels.regressor.model import DEFAULT_DIM_WEIGHTS, RegressionLoss, build_model
from nru.labels.regressor.train import run_training
from nru.motion import DIM_NAMES, NUM_DIMS

ROOT = Path(__file__).resolve().parents[1]
NUM_FRAMES = 6


def _write_clip(path: Path, clip_id: str, *, offset: float = 0.0, frames: int = NUM_FRAMES) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "frames").mkdir(exist_ok=True)
    (path / "masks").mkdir(exist_ok=True)
    motion = np.zeros((frames, NUM_DIMS), dtype=np.float32)
    seed = int.from_bytes(clip_id.encode("utf-8")[:8].ljust(8, b"\0"), "little")
    rng = np.random.default_rng(seed)
    for t in range(frames):
        motion[t, 0] = 0.30 * np.sin(t / 2.0) + offset
        motion[t, 1] = 0.20 * np.cos(t / 3.0)
        motion[t, 2] = 0.15 * np.sin(t / 4.0)
        motion[t, 3:15] = rng.uniform(0.0, 0.8, size=12)
        motion[t, 15:18] = 0.0
    # A few camera-moving frames exercise the head mask.
    motion[1:, 15] = 0.5
    motion[2:, 16] = -0.4
    velocity = np.zeros_like(motion)
    velocity[1:] = motion[1:] - motion[:-1]
    np.savez(path / "params.npz", motion=motion, velocity=velocity, frame=np.arange(frames, dtype=np.int32))
    regions = np.zeros((frames, 5, 4), dtype=np.float32)
    regions[:, 0] = [0.30, 0.18, 0.70, 0.72]  # head
    regions[:, 1] = [0.35, 0.30, 0.65, 0.66]  # face
    regions[:, 2] = [0.52, 0.38, 0.60, 0.45]  # eye_l
    regions[:, 3] = [0.40, 0.38, 0.48, 0.45]  # eye_r
    regions[:, 4] = [0.41, 0.52, 0.59, 0.60]  # mouth
    np.savez(path / "regions.npz", **{name: regions[:, i] for i, name in enumerate(("head", "face", "eye_l", "eye_r", "mouth"))})
    (path / "meta.json").write_text(
        json.dumps({"clip_id": clip_id, "split": "train", "fps": 24, "num_frames": frames}),
        encoding="utf-8",
    )
    for t in range(frames):
        image = np.zeros((96, 96, 3), dtype=np.uint8)
        image[:, :, 0] = 40 + 3 * t
        image[30:66, 34:62] = 200
        Image.fromarray(image).save(path / "frames" / f"{t:06d}.png")
        Image.fromarray((image[..., 0] > 100).astype(np.uint8) * 255).save(path / "masks" / f"{t:06d}.png")


@pytest.fixture()
def tiny_root(tmp_path: Path) -> Path:
    root = tmp_path / "pool"
    _write_clip(root / "train" / "clip_000000", "train/clip_000000")
    _write_clip(root / "train" / "clip_000001", "train/clip_000001", offset=0.1)
    return root


# ---------------------------------------------------------------------------
# Geometry / dataset
# ---------------------------------------------------------------------------


def test_crop_box_pixels_is_square_and_padded() -> None:
    box = [0.4, 0.3, 0.6, 0.7]
    x0, y0, x1, y1 = crop_box_pixels(box, 512, 512, pad=0.30)
    assert abs((x1 - x0) - (y1 - y0)) < 1e-6
    # max(w, h) = 0.4 * 512 = 204.8; side = 204.8 * 1.6
    assert abs((x1 - x0) - 204.8 * 1.6) < 1e-3
    assert abs(0.5 * (x0 + x1) - 0.5 * (0.4 + 0.6) * 512) < 1e-3


def test_crop_box_clamps_to_image() -> None:
    x0, y0, x1, y1 = crop_box_pixels([0.0, 0.0, 0.5, 0.5], 100, 100, pad=0.30)
    assert x0 >= 0 and y0 >= 0 and x1 <= 100 and y1 <= 100
    assert abs((x1 - x0) - (y1 - y0)) < 1e-3


def test_crop_from_regions_prefers_face_then_head() -> None:
    regions = np.zeros((5, 4), dtype=np.float32)
    regions[0] = [0.2, 0.2, 0.8, 0.8]  # head
    regions[1] = [0.3, 0.3, 0.7, 0.7]  # face
    x0, y0, x1, y1 = crop_from_regions(regions, 100, 100, pad=0.30)
    assert abs((x1 - x0) - 40.0 * 1.6) < 1e-3
    regions[1] = 0.0
    x0, y0, x1, y1 = crop_from_regions(regions, 100, 100, pad=0.30)
    assert abs((x1 - x0) - 60.0 * 1.6) < 1e-3


def test_crop_image_shape_and_content() -> None:
    image = np.zeros((128, 128, 3), dtype=np.uint8)
    image[40:88, 44:84] = 220
    crop = crop_image(image, [0.35, 0.30, 0.68, 0.70], pad=0.30, size=64)
    assert crop.size == (64, 64)
    assert np.asarray(crop).max() > 200


def test_head_mask_uses_camera_orbit() -> None:
    motion = np.zeros((4, NUM_DIMS), dtype=np.float32)
    motion[0, 15] = 0.5  # yaw invalid
    motion[1, 16] = -0.5  # pitch invalid
    mask = head_mask_from_motion(motion, cam_threshold=0.15)
    assert mask[0, 0] == 0.0 and mask[0, 1] == 1.0
    assert mask[1, 0] == 1.0 and mask[1, 1] == 0.0
    assert mask[2].tolist() == [1.0, 1.0, 1.0]
    assert mask[:, 2].tolist() == [1.0, 1.0, 1.0, 1.0]


def test_apparent_motion_and_camera_compensation() -> None:
    motion = np.zeros((2, NUM_DIMS), dtype=np.float32)
    motion[0, 0] = 0.4
    motion[0, 15] = 0.6  # camera azimuth
    motion[1, 1] = -0.5
    motion[1, 16] = 0.4  # camera elevation
    apparent = apparent_motion(motion)
    assert abs(float(apparent[0, 0]) - (0.4 - (20 / 30) * 0.6)) < 1e-6
    assert abs(float(apparent[1, 1]) - (-0.5 - 0.75 * 0.4)) < 1e-6
    restored = camera_compensate(apparent, motion[:, 15:18])
    assert np.allclose(restored[:, :3], motion[:, :3], atol=1e-6)


def test_augment_image_range_and_determinism() -> None:
    image = torch.rand(3, 64, 64)
    import random

    a = augment_image(image.clone(), random.Random(123))
    b = augment_image(image.clone(), random.Random(123))
    assert a.shape == image.shape
    assert float(a.min()) >= 0.0 and float(a.max()) <= 1.0
    assert torch.allclose(a, b)
    assert denormalize((a - 0.5) / 0.25).shape == a.shape


def test_augment_batch_shape_and_determinism() -> None:
    images = torch.randint(0, 256, (4, 3, 32, 32), dtype=torch.uint8)
    generator_a = torch.Generator()
    generator_a.manual_seed(7)
    generator_b = torch.Generator()
    generator_b.manual_seed(7)
    a = augment_batch(images, generator_a)
    b = augment_batch(images, generator_b)
    assert a.shape == (4, 3, 32, 32)
    assert a.dtype == torch.float32
    assert torch.allclose(a, b)
    normalized = normalize_uint8(images)
    assert normalized.shape == images.shape
    mean = torch.tensor([0.485, 0.456, 0.406])
    std = torch.tensor([0.229, 0.224, 0.225])
    expected = (images[:, :, 0, 0].float() / 255.0 - mean) / std
    assert torch.allclose(normalized[:, :, 0, 0], expected, atol=1e-5)


def test_make_clip_split_is_clip_level(tiny_root: Path) -> None:
    from nru.data.dataset import discover_clips

    entries = discover_clips(tiny_root, split="train")
    split = make_clip_split(entries, val_fraction=0.5, seed=1)
    assert set(split["train"]).isdisjoint(split["val"])
    assert len(split["train"]) + len(split["val"]) == len(entries)


def test_cache_and_dataset_alignment(tiny_root: Path, tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    meta = build_cache(tiny_root, "train", cache, size=64, workers=1, verbose=False)
    assert meta["frames_written"] == 2 * NUM_FRAMES
    dataset = FaceCropDataset(
        tiny_root,
        "train",
        cache,
        clip_ids=["train/clip_000000"],
        size=64,
        train=False,
        head_cam_threshold=0.15,
    )
    assert len(dataset) == NUM_FRAMES
    sample = dataset[0]
    assert sample["image"].shape == (3, 64, 64)
    assert sample["motion"].shape == (NUM_DIMS,)
    assert sample["head_mask"].shape == (3,)
    with np.load(tiny_root / "train" / "clip_000000" / "params.npz") as data:
        expected = data["motion"]
    for index in range(NUM_FRAMES):
        assert np.allclose(dataset[index]["motion_true"].numpy(), expected[index])
    # Camera-moving frames 1,2 mask head_yaw (and frame 2 masks pitch), but the
    # training target is the apparent pose: yaw - (20/30) * cam_orbit_x.
    assert dataset[0]["head_mask"].tolist() == [1.0, 1.0, 1.0]
    assert dataset[1]["head_mask"][0] == 0.0
    assert dataset[2]["head_mask"][1] == 0.0
    assert abs(float(dataset[1]["motion"][0]) - (float(expected[1, 0]) - (20 / 30) * float(expected[1, 15]))) < 1e-5
    assert abs(float(dataset[2]["motion"][1]) - (float(expected[2, 1]) - (15 / 20) * float(expected[2, 16]))) < 1e-5


# ---------------------------------------------------------------------------
# Model / losses / metrics
# ---------------------------------------------------------------------------


def test_model_forward_shapes_and_ranges() -> None:
    model = build_model({"backbone": "resnet18", "pretrained": False, "dropout": 0.0})
    model.eval()
    with torch.no_grad():
        output = model(torch.randn(2, 3, 64, 64))
    assert output["motion"].shape == (2, NUM_DIMS)
    assert output["blink_logits"].shape == (2, 2)
    motion = output["motion"]
    assert torch.all(motion[:, 0:3].abs() <= 1.0)
    assert torch.all(motion[:, 3:5] >= 0.0) and torch.all(motion[:, 3:5] <= 1.0)
    assert torch.all(motion[:, 5:7].abs() <= 1.0)  # gaze is signed
    assert torch.all(motion[:, 7:15] >= 0.0) and torch.all(motion[:, 7:15] <= 1.0)
    assert torch.equal(motion[:, 15:18], torch.zeros(2, 3))


def test_mobilenet_backbone_forward() -> None:
    model = build_model({"backbone": "mobilenet_v3_small", "pretrained": False, "dropout": 0.0})
    model.eval()
    with torch.no_grad():
        output = model(torch.randn(1, 3, 64, 64))
    assert output["motion"].shape == (1, NUM_DIMS)


def test_loss_backward_and_head_mask() -> None:
    torch.manual_seed(0)
    model = build_model({"backbone": "resnet18", "pretrained": False, "dropout": 0.0})
    loss_fn = RegressionLoss(DEFAULT_DIM_WEIGHTS, blink_weight=0.1)
    target = torch.rand(2, NUM_DIMS)
    target[:, 15:18] = 0.0
    head_mask = torch.zeros(2, 3)
    output = model(torch.randn(2, 3, 64, 64))
    losses = loss_fn(output, target, head_mask)
    losses["loss"].backward()
    assert torch.isfinite(losses["loss"])
    assert model.pose_head.weight.grad is not None
    # Every head sample is masked: the pose head must not move.
    assert torch.allclose(model.pose_head.weight.grad, torch.zeros_like(model.pose_head.weight.grad))
    assert model.expr_head.weight.grad is not None
    assert float(model.expr_head.weight.grad.abs().sum()) > 0
    # Camera dims are not supervised: target changes there must not matter.
    target2 = target.clone()
    target2[:, 15:18] = 0.9
    output2 = model(torch.randn(2, 3, 64, 64))
    losses2 = loss_fn(output2, target2, torch.ones(2, 3))
    assert torch.isfinite(losses2["loss"])


def test_per_dim_metrics_and_mask() -> None:
    target = np.zeros((6, NUM_DIMS), dtype=np.float32)
    pred = target.copy()
    pred[:, 0] = 1.0
    mask = np.ones((6, 3), dtype=np.float32)
    mask[:3, 0] = 0.0
    metrics = per_dim_metrics(pred, target, mask)
    assert metrics["head_yaw"]["count"] == 3
    assert abs(metrics["head_yaw"]["rms"] - 1.0) < 1e-6
    assert metrics["head_pitch"]["count"] == 6
    assert metrics["head_pitch"]["rms"] < 1e-6
    assert group_rms(metrics, DIM_NAMES[:3]) > 0


# ---------------------------------------------------------------------------
# End-to-end smoke
# ---------------------------------------------------------------------------


def test_one_step_training_smoke(tiny_root: Path, tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    build_cache(tiny_root, "train", cache, size=64, workers=1, verbose=False)
    config = {
        "run_name": "smoke",
        "seed": 0,
        "device": "cpu",
        "data": {
            "root": str(tiny_root),
            "split": "train",
            "cache_dir": str(cache),
            "cache_size": 64,
            "crop_pad": 0.30,
            "split_file": str(tmp_path / "split.json"),
            "val_fraction": 0.5,
            "batch_size": 4,
            "num_workers": 0,
            "val_num_workers": 0,
            "val_clips": 1,
            "head_cam_threshold": 0.15,
            "val_augment": False,
        },
        "model": {"backbone": "resnet18", "pretrained": False, "dropout": 0.0},
        "loss": {"dim_weights": list(DEFAULT_DIM_WEIGHTS), "blink_bce": 0.1},
        "train": {
            "epochs": 1,
            "lr": 0.0003,
            "weight_decay": 0.0001,
            "warmup_epochs": 0.0,
            "min_lr_ratio": 0.02,
            "amp": "none",
            "grad_clip": 1.0,
            "log_every": 1,
            "channels_last": False,
        },
    }
    summary = run_training(
        config,
        device="cpu",
        max_train_batches=1,
        run_dir=tmp_path / "run",
        verbose=False,
    )
    assert summary["epochs"] == 1
    assert np.isfinite(summary["history"][0]["val_rms_face15"])
    assert (tmp_path / "run" / "best.pth").exists()
    assert (tmp_path / "run" / "metrics.csv").exists()


def test_h3_compare_curves() -> None:
    rng = np.random.default_rng(0)
    motion = np.zeros((20, NUM_DIMS), dtype=np.float32)
    motion[:3, 0] = 0.0
    motion[3:, 0] = np.linspace(-0.5, 0.5, 17)
    motion[:, 3] = rng.uniform(0, 1, 20)
    labels = {
        "motion": motion.copy(),
        "detected": np.ones(20, dtype=bool),
    }
    # Add a constant head offset to the prediction: alignment should remove it.
    pred = motion.copy()
    pred[:, 0] += 0.30
    valid = np.ones(20, dtype=bool)
    comparison = compare_curves(pred, valid, labels)
    assert comparison["num_joint_frames"] == 20
    assert abs(comparison["dims"]["head_yaw"]["corr"] - 1.0) < 1e-4
    assert comparison["dims"]["head_yaw"]["mae"] < 0.05
    assert comparison["dims"]["eye_blink_l"]["corr"] > 0.99
