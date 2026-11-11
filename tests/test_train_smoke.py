"""End-to-end smoke test: train -> eval -> metrics/grids."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nru.evaluate import main as evaluate_main
from nru.train import run_training


def _smoke_config(tmp_path: Path) -> dict:
    return {
        "run_name": "smoke",
        "seed": 42,
        "device": "cpu",
        "determinism": True,
        "data": {
            "root": str(tmp_path / "does_not_exist"),
            "split": "train",
            "val_split": "val",
            "eval_splits": ["val"],
            "resolution": 64,
            "load_mask": True,
            "batch_size": 2,
            "num_workers": 0,
            "synthetic_fallback": True,
            "synthetic_clips": 2,
            "synthetic_frames": 20,
            "overfit_frames": 20,
        },
        "model": {
            "resolution": 64,
        },
        "train": {
            "epochs": 1,
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "warmup_steps": 2,
            "max_steps": 3,
            "min_steps": 0,
            "target_psnr": None,
            "log_every": 100,
            "save_every_steps": 2,
            "num_workers": 0,
        },
        "eval": {
            "batch_size": 2,
            "num_workers": 0,
            "num_grids": 2,
            "every_steps": 2,
            "val_max_samples": 4,
            "val_ssim_max_samples": 2,
            "max_samples": 4,
            "ssim_max_samples": 2,
        },
    }


def test_train_eval_pipeline(tmp_path):
    run_dir = tmp_path / "run"
    metrics = run_training(
        _smoke_config(tmp_path),
        run_dir=run_dir,
        num_workers=0,
        progress=False,
    )
    assert metrics["psnr"] > 0
    assert metrics["num_samples"] == 4
    assert metrics["training"]["final_step_loss"] is not None
    assert metrics["parameters"] > 0
    assert metrics["macs_per_pixel"] > 0

    for name in ("config.yaml", "metrics.csv", "best.pth", "last.pth"):
        assert (run_dir / name).exists(), name
    assert (run_dir / "eval" / "metrics.json").exists()
    assert (run_dir / "eval" / "grid_000.png").exists()
    payload = json.loads((run_dir / "eval" / "metrics.json").read_text(encoding="utf-8"))
    assert payload["psnr"] == pytest.approx(metrics["psnr"])
    assert payload["primary_split"] == "overfit20"

    csv_lines = (run_dir / "metrics.csv").read_text(encoding="utf-8").strip().splitlines()
    assert len(csv_lines) >= 2  # header + at least one eval row


def test_evaluate_cli(tmp_path):
    run_dir = tmp_path / "run"
    run_training(_smoke_config(tmp_path), run_dir=run_dir, num_workers=0, progress=False)
    out_dir = tmp_path / "eval_cli"
    code = evaluate_main(
        [
            "--checkpoint",
            str(run_dir / "best.pth"),
            "--out",
            str(out_dir),
            "--split",
            "train",
            "--device",
            "cpu",
            "--max-samples",
            "2",
            "--num-grids",
            "1",
            "--batch-size",
            "2",
            "--num-workers",
            "0",
        ]
    )
    assert code == 0
    result = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert result["num_samples"] == 2
    assert result["psnr"] > 0
    assert (out_dir / "grid_000.png").exists()
