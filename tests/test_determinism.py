"""Determinism acceptance: the same config run twice for 200 steps must match.

model-v0.md section 8 requires identical final loss and state_dict SHA256.
The test uses a small 20-frame synthetic overfit run (200 steps); the same
helper at 256x256 is exercised by ``tests/determinism_bench.py``.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import torch

from nru.train import run_training


def _config(tmp_path: Path, resolution: int) -> dict:
    return {
        "run_name": "determinism",
        "seed": 777,
        "device": "auto",
        "determinism": True,
        "data": {
            "root": str(tmp_path / "missing"),
            "split": "train",
            "val_split": "val",
            "eval_splits": [],
            "resolution": resolution,
            "load_mask": True,
            "batch_size": 4,
            "num_workers": 0,
            "synthetic_fallback": True,
            "synthetic_clips": 1,
            "synthetic_frames": 20,
            "overfit_frames": 20,
        },
        "model": {"resolution": resolution},
        "train": {
            "epochs": 1000,
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "warmup_steps": 50,
            "max_steps": 200,
            "min_steps": 0,
            "target_psnr": None,
            "log_every": 1000,
            "save_every_steps": 200,
        },
        "eval": {
            "batch_size": 4,
            "num_workers": 0,
            "num_grids": 0,
            "every_steps": 200,
            "val_max_samples": 4,
            "val_ssim_max_samples": 1,
            "max_samples": 4,
            "ssim_max_samples": 1,
        },
    }


def _state_sha(checkpoint: Path) -> str:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload["model"]
    digest = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key].detach().cpu().contiguous()
        digest.update(key.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


@pytest.mark.parametrize("resolution", [128])
def test_200_steps_twice_bitwise_identical(tmp_path, device, resolution):
    if device.type != "cuda":
        resolution = 64
    metrics_a = run_training(
        _config(tmp_path / "a", resolution),
        run_dir=tmp_path / "a" / "run",
        num_workers=0,
        progress=False,
    )
    metrics_b = run_training(
        _config(tmp_path / "b", resolution),
        run_dir=tmp_path / "b" / "run",
        num_workers=0,
        progress=False,
    )

    assert metrics_a["training"]["global_step"] == 200
    assert metrics_a["training"]["final_step_loss"] == metrics_b["training"]["final_step_loss"]
    assert metrics_a["training"]["final_step_mse"] == metrics_b["training"]["final_step_mse"]
    assert metrics_a["psnr"] == metrics_b["psnr"]
    assert metrics_a["ssim"] == metrics_b["ssim"]

    sha_a = _state_sha(tmp_path / "a" / "run" / "last.pth")
    sha_b = _state_sha(tmp_path / "b" / "run" / "last.pth")
    assert sha_a == sha_b

    best_a = tmp_path / "a" / "run" / "best.pth"
    best_b = tmp_path / "b" / "run" / "best.pth"
    if best_a.exists() and best_b.exists():
        assert _state_sha(best_a) == _state_sha(best_b)
