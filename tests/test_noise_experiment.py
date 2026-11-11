"""A4 noise experiment: label corruption and the fine-tune protocol (CPU smoke)."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from PIL import Image

from nru.models import StudentModel
from nru.motion import velocity_from_motion
from nru.noise_experiment import (
    corrupt_labels,
    default_conditions,
    main,
    preload_clips,
)

SIZE = 32
FRAMES = 10


def _write_clip(root, split: str, name: str, seed: int) -> None:
    rng = np.random.default_rng(seed)
    clip = root / split / name
    (clip / "frames").mkdir(parents=True)
    (clip / "masks").mkdir()
    base = rng.uniform(-0.3, 0.3, size=(1, 18)).astype(np.float32)
    motion = base + np.linspace(0.0, 0.2, FRAMES, dtype=np.float32)[:, None]
    motion[:, 3:15] = np.clip(np.abs(motion[:, 3:15]), 0.0, 1.0)
    velocity = velocity_from_motion(motion)
    np.savez(clip / "params.npz", motion=motion, velocity=velocity, frame=np.arange(FRAMES))
    ys, xs = np.mgrid[0:SIZE, 0:SIZE]
    for t in range(FRAMES):
        image = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
        image[..., 0] = 40 + 6 * t  # frame index is readable from the red channel
        image[..., 1] = (xs * 4).astype(np.uint8)
        image[..., 2] = (ys * 4).astype(np.uint8)
        Image.fromarray(image).save(clip / "frames" / f"{t:06d}.png")
        mask = (((xs - 16) ** 2 + (ys - 16) ** 2) < 100).astype(np.uint8) * 255
        Image.fromarray(mask, mode="L").save(clip / "masks" / f"{t:06d}.png")
    face = np.tile(np.array([[0.3, 0.3, 0.7, 0.7]], dtype=np.float32), (FRAMES, 1))
    np.savez(
        clip / "regions.npz",
        head=face, face=face,
        eye_l=np.tile(np.array([[0.35, 0.4, 0.45, 0.5]], dtype=np.float32), (FRAMES, 1)),
        eye_r=np.tile(np.array([[0.55, 0.4, 0.65, 0.5]], dtype=np.float32), (FRAMES, 1)),
        mouth=np.tile(np.array([[0.4, 0.55, 0.6, 0.65]], dtype=np.float32), (FRAMES, 1)),
    )
    (clip / "meta.json").write_text(
        json.dumps({"clip_id": f"{split}/{name}", "split": split, "fps": 24, "num_frames": FRAMES}),
        encoding="utf-8",
    )


@pytest.fixture(scope="module")
def data_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("noise_pool")
    for index in range(3):
        _write_clip(root, "train", f"clip_{index:06d}", seed=index)
    _write_clip(root, "combo_test", "combo_000000", seed=10)
    _write_clip(root, "mocap_test", "mocap_000000", seed=11)
    return root


def test_preload_and_conditions(data_root):
    clips = preload_clips(data_root, "train", SIZE, max_clips=2, workers=2)
    assert len(clips) == 2
    clip = clips[0]
    assert clip["image"].shape == (FRAMES, 3, SIZE, SIZE) and clip["image"].dtype == np.uint8
    assert clip["mask"].shape == (FRAMES, 1, SIZE, SIZE)
    assert clip["regions"].shape == (FRAMES, 5, 4)
    assert [int(v) for v in clip["image"][:, 0, 0, 0]] == [40 + 6 * t for t in range(FRAMES)]
    strided = preload_clips(data_root, "combo_test", SIZE, frame_stride=4, workers=1)
    assert strided[0]["image"].shape[0] == 3

    names = [c["name"] for c in default_conditions([0.01, 0.05], [0.02], [4.0], [1, -2])]
    assert names == ["clean", "motion_0.01", "motion_0.05", "jitter_0.02", "pixel_4", "misalign_+1", "misalign_-2"]


def test_corrupt_labels(data_root):
    clips = preload_clips(data_root, "train", SIZE, workers=2)
    total = 3 * FRAMES
    clean = corrupt_labels(clips, {"kind": "clean", "value": 0.0}, seed=1)
    assert clean["motion"].shape == (total, 18)
    assert np.array_equal(clean["source"], np.arange(total))
    assert np.array_equal(clean["motion"], np.concatenate([c["motion"] for c in clips]))

    noisy = corrupt_labels(clips, {"kind": "motion", "value": 0.05}, seed=1)
    again = corrupt_labels(clips, {"kind": "motion", "value": 0.05}, seed=1)
    assert np.array_equal(noisy["motion"], again["motion"])  # fixed per frame, seeded
    delta = noisy["motion"] - clean["motion"]
    assert 0.02 < float(delta.std()) < 0.06  # clamping can only shrink it
    assert np.array_equal(noisy["source"], clean["source"])
    # Velocity follows the noisy motion (per clip, first frame zero).
    assert np.allclose(noisy["velocity"][:FRAMES], velocity_from_motion(noisy["motion"][:FRAMES]))
    kept = corrupt_labels(clips, {"kind": "motion", "value": 0.05}, seed=1, velocity_from="clean")
    assert np.array_equal(kept["velocity"], clean["velocity"])

    jitter = corrupt_labels(clips, {"kind": "jitter", "value": 0.05}, seed=1)
    step_white = np.abs(np.diff(delta[:FRAMES], axis=0)).mean()
    step_smooth = np.abs(np.diff((jitter["motion"] - clean["motion"])[:FRAMES], axis=0)).mean()
    assert step_smooth < step_white

    pixel = corrupt_labels(clips, {"kind": "pixel", "value": 8.0}, seed=1)
    assert np.array_equal(pixel["motion"], clean["motion"])

    shifted = corrupt_labels(clips, {"kind": "misalign", "value": 2}, seed=1)
    assert np.array_equal(shifted["motion"], clean["motion"])
    expected = np.concatenate(
        [np.clip(np.arange(FRAMES) + 2, 0, FRAMES - 1) + clip * FRAMES for clip in range(3)]
    )
    assert np.array_equal(shifted["source"], expected)  # never crosses a clip boundary
    back = corrupt_labels(clips, {"kind": "misalign", "value": -1}, seed=1)
    assert back["source"][0] == 0 and back["source"][FRAMES] == FRAMES


def test_finetune_mode_end_to_end(data_root, tmp_path):
    torch.manual_seed(0)
    model = StudentModel(
        z_dim=8, warp_grid=8, channels=8, char_table=16, scene_table=24, frame_hidden=16,
        pixel_hidden=16, resolution=SIZE, dyn_basis=3, dyn_table=8, dyn_window=(0.2, 0.2, 0.8, 0.8),
    )
    checkpoint = tmp_path / "init.pth"
    config = {"train": {"amp": "bf16", "warp_smooth": 0.5, "loss": {"face_weight": 3.0, "mouth_weight": 5.0}}}
    torch.save({"model_config": model.to_config(), "model": model.state_dict(), "config": config}, checkpoint)
    out_dir = tmp_path / "a2p_noise_test"
    argv = [
        "--mode", "finetune", "--checkpoint", str(checkpoint), "--data-root", str(data_root),
        "--resolution", str(SIZE), "--device", "cpu", "--train-clips", "3", "--eval-frame-stride", "3",
        "--steps", "6", "--batch-size", "4", "--lr", "0.002", "--warmup-steps", "2",
        "--motion-sigmas", "0.1", "--pixel-sigmas", "16", "--misalign-frames", "2",
        "--out-dir", str(out_dir), "--workers", "2",
    ]
    assert main(argv) == 0
    result = json.loads((out_dir / "noise.json").read_text(encoding="utf-8"))
    assert result["mode"] == "finetune"
    assert result["model_config"]["dyn_basis"] == 3
    protocol = result["protocol"]
    assert protocol["precision"] == "fp32" and protocol["steps"] == 6
    assert protocol["loss"]["face_weight"] == 3.0 and protocol["warp_smooth"] == 0.5
    assert protocol["train_frames"] == 3 * FRAMES
    names = [row["name"] for row in result["conditions"]]
    assert names == ["clean", "motion_0.1", "pixel_16", "misalign_+2"]
    for row in result["conditions"]:
        for split in ("combo_test", "mocap_test"):
            metrics = row["eval"][split]
            assert np.isfinite(metrics["psnr"]) and np.isfinite(metrics["face_psnr"])
            assert "drop" in metrics and "face_drop" in metrics
    clean = result["conditions"][0]
    assert clean["eval"]["combo_test"]["drop"] == 0.0
    # Training happened: the clean control differs from the untouched checkpoint.
    assert clean["eval"]["combo_test"]["psnr"] != result["init"]["combo_test"]["psnr"]
    # Same seed and batch order: the conditions differ only through their labels.
    assert result["conditions"][1]["eval"]["combo_test"]["psnr"] != clean["eval"]["combo_test"]["psnr"]
    text = (out_dir / "noise.md").read_text(encoding="utf-8")
    assert "clean control" in text and "temporal misalignment" in text

    # --resume keeps finished conditions and only runs the missing one.
    assert main(argv + ["--resume", "--misalign-frames", "2", "4"]) == 0
    resumed = json.loads((out_dir / "noise.json").read_text(encoding="utf-8"))
    assert [row["name"] for row in resumed["conditions"]] == names + ["misalign_+4"]
    assert resumed["conditions"][0]["eval"] == result["conditions"][0]["eval"]
