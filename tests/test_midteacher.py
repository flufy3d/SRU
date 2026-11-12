"""Tests for the B4.5 middle teacher (data / model / losses / 1-step smoke)."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from nru.midteacher.data import (
    DEFAULT_DRIVER,
    DEFAULT_TARGET,
    PairedFrameDataset,
    load_pair_caches,
    read_video_frames,
)
from nru.midteacher.losses import MidTeacherLoss, PerceptualLoss, face_weight_map
from nru.midteacher.model import MidTeacherUNet, count_parameters
from nru.midteacher.train import _deep_merge, DEFAULT_CONFIG, run_training

ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / DEFAULT_DRIVER
TARGET = ROOT / DEFAULT_TARGET
HAVE_PAIR = DRIVER.exists() and TARGET.exists()


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def test_model_forward_shape_and_parameter_budget() -> None:
    model = MidTeacherUNet()
    params = count_parameters(model)
    assert 5_000_000 <= params <= 10_000_000, params

    model.eval()
    with torch.no_grad():
        output = model(torch.randn(2, 15, 64, 64))
    assert output.shape == (2, 3, 64, 64)
    assert output.min() >= 0.0 and output.max() <= 1.0
    assert torch.isfinite(output).all()


def test_model_handles_non_multiple_of_depth() -> None:
    model = MidTeacherUNet(base=8, depth=3, blocks=1)
    model.eval()
    with torch.no_grad():
        output = model(torch.randn(1, 15, 60, 68))
    assert output.shape == (1, 3, 60, 68)

    with pytest.raises(ValueError):
        model(torch.randn(1, 12, 64, 64))


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------


def test_face_weight_map_range_and_shape() -> None:
    weight = face_weight_map(48, 64, box=(0.3, 0.3, 0.7, 0.7), weight=3.0)
    assert weight.shape == (1, 48, 64)
    assert float(weight.min()) >= 1.0 - 1e-6
    assert float(weight.max()) <= 3.0 + 1e-6
    # Centre of the box is fully weighted; a corner is not.
    assert float(weight[0, 24, 32]) == pytest.approx(3.0, abs=1e-5)
    assert float(weight[0, 0, 0]) == pytest.approx(1.0, abs=1e-6)


def test_composite_loss_backward() -> None:
    features = nn.Sequential(
        nn.Conv2d(3, 4, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(4, 4, 3, padding=1),
        nn.ReLU(),
    )
    perceptual = PerceptualLoss(
        feature_extractor=features,
        layers=(1, 3),
        layer_weights=(1.0, 1.0),
        resize=None,
    )
    assert perceptual.status == "custom"
    loss = MidTeacherLoss(
        l1_weight=1.0,
        perceptual_weight=0.1,
        temporal_weight=0.5,
        flicker_weight=0.1,
        face_weight=2.0,
        perceptual={
            "feature_extractor": features,
            "layers": (1, 3),
            "layer_weights": (1.0, 1.0),
            "resize": None,
        },
    )
    pred = torch.rand(3, 3, 32, 32, requires_grad=True)
    target = torch.rand(3, 3, 32, 32)
    parts = loss(pred, target, frame_ids=[4, 5, 6])
    assert set(parts) >= {"total", "l1", "l1_unweighted", "perceptual", "temporal", "flicker"}
    assert torch.isfinite(parts["total"])
    parts["total"].backward()
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()
    assert pred.grad.abs().sum() > 0

    # Non-adjacent frame ids must not create a fake temporal pair.
    temporal, _ = MidTeacherLoss._adjacent_terms(pred, target, [0, 2, 4])
    assert float(temporal) == 0.0


def test_perceptual_disabled_has_no_backbone() -> None:
    loss = MidTeacherLoss(perceptual_weight=0.0)
    assert loss.perceptual is None
    pred = torch.rand(1, 3, 16, 16, requires_grad=True)
    parts = loss(pred, torch.rand(1, 3, 16, 16))
    parts["total"].backward()
    assert pred.grad is not None


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def pair_cache():
    if not HAVE_PAIR:
        pytest.skip("proto_1s pair not available")
    return load_pair_caches(DRIVER, TARGET, num_frames=24)


@pytest.mark.skipif(not HAVE_PAIR, reason="proto_1s pair not available")
def test_video_frame_counts() -> None:
    driver, _ = read_video_frames(DRIVER, num_frames=24)
    target, _ = read_video_frames(TARGET, num_frames=24)
    assert driver.shape == (24, 512, 512, 3)
    assert target.shape == (24, 512, 512, 3)


@pytest.mark.skipif(not HAVE_PAIR, reason="proto_1s pair not available")
def test_dataset_alignment_and_split(pair_cache) -> None:
    common = dict(
        driver_frames=pair_cache["driver"],
        target_frames=pair_cache["target"],
        fps=pair_cache["fps"],
        num_frames=24,
        input_frames=5,
        resolution=512,
        val_fraction=1.0 / 6.0,
        val_mode="tail",
    )
    train = PairedFrameDataset(split="train", **common)
    val = PairedFrameDataset(split="val", **common)
    assert len(train) == 20
    assert len(val) == 4
    assert val.indices.tolist() == [20, 21, 22, 23]

    sample = train[0]
    assert sample["input"].shape == (15, 512, 512)
    assert sample["target"].shape == (3, 512, 512)
    assert sample["frames"].tolist() == [0, 0, 0, 1, 2]
    # The middle 3 channels of the stack are the centre grey frame.
    assert torch.allclose(sample["input"][6:9], sample["centre_grey"])
    # Target frame 0 must be exactly the decoded proto frame 0.
    expected = (
        torch.from_numpy(pair_cache["target"][0]).permute(2, 0, 1).float() / 255.0
    )
    assert torch.allclose(sample["target"], expected, atol=1e-6)
    assert sample["dt"] == pytest.approx(1.0 / 24.0)

    middle = train[10]
    assert middle["frames"].tolist() == [8, 9, 10, 11, 12]


@pytest.mark.skipif(not HAVE_PAIR, reason="proto_1s pair not available")
def test_dataset_optional_frame_gap(pair_cache) -> None:
    dataset = PairedFrameDataset(
        driver_frames=pair_cache["driver"],
        target_frames=pair_cache["target"],
        fps=pair_cache["fps"],
        num_frames=24,
        input_frames=5,
        frame_gap=2,
        resolution=64,
        split="train",
        val_fraction=1.0 / 6.0,
    )
    sample = dataset[5]  # centre frame 5
    assert sample["frames"].tolist() == [1, 3, 5, 7, 9]
    assert sample["dt"] == pytest.approx(2.0 / 24.0)
    assert sample["input"].shape == (15, 64, 64)


# ---------------------------------------------------------------------------
# One-step end-to-end smoke
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAVE_PAIR, reason="proto_1s pair not available")
def test_training_one_step_smoke(tmp_path: Path) -> None:
    override = {
        "run_name": "smoke",
        "seed": 7,
        "device": "cpu",
        "data": {
            "num_frames": 6,
            "resolution": 64,
            "val_fraction": 1.0 / 3.0,
            "batch_size": 2,
            "num_workers": 0,
            "pin_memory": False,
        },
        "model": {"base": 8, "depth": 2, "blocks": 1, "bottleneck_blocks": 1},
        "loss": {"perceptual_weight": 0.0, "temporal_weight": 0.5},
        "train": {
            "max_steps": 1,
            "lr": 1e-3,
            "warmup_steps": 1,
            "log_every": 1,
            "val_every": 1,
            "save_every": 1,
            "amp": "none",
            "max_minutes": 0,
        },
        "eval": {"batch_size": 2, "rows_per_page": 2},
    }
    cfg = _deep_merge(DEFAULT_CONFIG, override)
    run_dir = tmp_path / "run"
    result = run_training(cfg, run_dir=run_dir, progress=False)

    assert (run_dir / "config.yaml").exists()
    assert (run_dir / "last.pth").exists()
    assert (run_dir / "best.pth").exists(), "step 1 validation must produce best.pth"
    assert (run_dir / "metrics.csv").exists()
    assert (run_dir / "eval" / "metrics.json").exists()
    grids = sorted((run_dir / "eval").glob("grid_*.png"))
    assert grids, "expected at least one evaluation grid"

    with (run_dir / "metrics.csv").open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows
    assert rows[0]["event"].startswith("val@0")
    assert any(row["event"] == "final_all" for row in rows)

    assert result["parameters"] > 0
    assert result["steps"] == 1
    assert result["splits"]["all"]["frames"] == 6
    assert result["splits"]["train"]["frames"] == 4
    assert result["splits"]["val"]["frames"] == 2
    assert all(
        value == value and abs(float(value)) != float("inf")
        for value in (
            result["splits"]["all"]["l1"],
            result["splits"]["all"]["psnr"],
            result["splits"]["all"]["ssim"],
        )
    )
