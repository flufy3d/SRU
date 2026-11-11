"""NRU student training entry point.

One command::

    python -m nru.train --config configs/train_256.yaml

It trains, validates every epoch, keeps ``last.pth`` / ``best.pth``, then runs
the final evaluation on the configured validation / test splits and writes
``runs/<run>/eval/metrics.json`` plus comparison grids.

Determinism (model-v0.md section 8) is on by default: seeded RNGs,
``torch.use_deterministic_algorithms(True)``, ``CUBLAS_WORKSPACE_CONFIG``,
DataLoader generator + worker_init_fn, no cudnn benchmark.  The only op that
PyTorch cannot run deterministically in backward is ``grid_sample``; the model
uses a numerically identical custom backward (see ``nru/models/student.py``).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset, Subset
from torch.utils.tensorboard import SummaryWriter

from .data import ClipDataset, FrameDataset, SyntheticDataset, build_dataloader, discover_clips
from .evaluate import evaluate_model
from .losses import LossWeights, reconstruction_loss
from .models import StudentModel

__all__ = ["DEFAULT_CONFIG", "main", "run_training", "set_seed"]

DEFAULT_CONFIG: dict[str, Any] = {
    "run_name": "train",
    "seed": 20261111,
    "device": "auto",
    "determinism": True,
    "data": {
        "root": "data/pool",
        "split": "train",
        "val_split": "val",
        "eval_splits": ["val", "combo_test", "mocap_test"],
        "resolution": 256,
        "load_mask": True,
        "batch_size": 16,
        "num_workers": 4,
        "val_fraction": 0.05,
        "synthetic_fallback": True,
        "synthetic_clips": 8,
        "synthetic_frames": 48,
        "overfit_frames": None,
    },
    "model": {
        "input_dim": 36,
        "z_dim": 16,
        "warp_grid": 16,
        "warp_scale": 0.15,
        "channels": 16,
        "char_table": 64,
        "scene_table": 128,
        "frame_hidden": 64,
        "pixel_hidden": 32,
        "resolution": 256,
        "init_from": None,
    },
    "train": {
        "epochs": 20,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "warmup_steps": 500,
        "min_lr_ratio": 0.01,
        "amp": "none",
        "grad_clip": 0.0,
        "max_steps": None,
        "min_steps": 0,
        "target_psnr": None,
        "log_every": 20,
        "save_every_steps": None,
        "channels_last": False,
        "compile": False,
        "loss": {"mse": 1.0, "l1": 0.5, "bce": 0.1, "composite": 0.0},
    },
    "eval": {
        "batch_size": 16,
        "num_workers": 4,
        "num_grids": 8,
        "every_steps": None,
        "val_max_samples": 256,
        "val_ssim_max_samples": 32,
        "max_samples": None,
        "ssim_max_samples": 512,
    },
}


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def _deep_merge(base: dict, override: dict | None) -> dict:
    result = deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def set_seed(seed: int) -> None:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed & 0xFFFFFFFF)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_determinism(enabled: bool = True) -> dict:
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.set_float32_matmul_precision("highest")
    except Exception:
        pass
    if enabled:
        torch.use_deterministic_algorithms(True)
        return {
            "enabled": True,
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "grid_sample_backward": (
                "custom deterministic implementation (index_put_ accumulate + gathers); "
                "forward uses F.grid_sample(bilinear, border, align_corners=True)"
            ),
        }
    torch.use_deterministic_algorithms(False)
    return {"enabled": False}


def resolve_device(name: str | None) -> torch.device:
    if name is None or name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _even_indices(length: int, count: int) -> list[int]:
    count = max(1, min(int(count), int(length)))
    if count >= length:
        return list(range(length))
    picks = np.linspace(0, length - 1, count)
    return sorted({int(round(float(p))) for p in picks})


class _IndexSubset(Dataset):
    """Deterministic subset that forwards useful dataset metadata."""

    def __init__(self, base: Dataset, indices: Sequence[int]) -> None:
        self.base = base
        self.indices = [int(i) for i in indices]
        for i in self.indices:
            if not 0 <= i < len(base):
                raise IndexError(i)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int):
        return self.base[self.indices[index]]

    @property
    def has_masks(self) -> bool:
        return bool(getattr(self.base, "has_masks", False))

    @property
    def has_mask(self) -> bool:
        return self.has_masks

    def summary(self) -> dict:
        info = self.base.summary() if hasattr(self.base, "summary") else {"frames": len(self.base)}
        info["selected"] = len(self.indices)
        return info


def _dataset_summary(dataset: Dataset) -> dict:
    if hasattr(dataset, "summary"):
        return dataset.summary()  # type: ignore[no-any-return]
    return {"frames": len(dataset)}


# ---------------------------------------------------------------------------
# Dataset construction
# ---------------------------------------------------------------------------


def _split_entries(entries, fraction: float):
    n = len(entries)
    if n < 2 or fraction <= 0:
        return list(entries), list(entries)
    val_count = max(1, int(round(n * float(fraction))))
    val_count = min(val_count, n - 1)
    step = max(1, n // val_count)
    val = [entry for i, entry in enumerate(entries) if i % step == 0][:val_count]
    val_paths = {entry.path for entry in val}
    train = [entry for entry in entries if entry.path not in val_paths]
    if not train:
        return list(entries), list(entries)
    return train, val


def build_datasets(
    config: dict,
    *,
    overfit_frames: int | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    data_cfg = config["data"]
    root = Path(data_cfg["root"])
    split = data_cfg.get("split")
    val_split = data_cfg.get("val_split")
    resolution = data_cfg.get("resolution", 256)
    load_mask = bool(data_cfg.get("load_mask", True))
    synthetic_fallback = bool(data_cfg.get("synthetic_fallback", True))
    seed = int(config["seed"] if seed is None else seed)
    overfit = overfit_frames if overfit_frames is not None else data_cfg.get("overfit_frames")
    synthetic_clips = int(data_cfg.get("synthetic_clips", 8))
    synthetic_frames = int(data_cfg.get("synthetic_frames", 48))

    if overfit is not None:
        overfit = max(1, int(overfit))
        base = ClipDataset(root, split=split, resolution=resolution, load_mask=load_mask)
        if len(base) > 0:
            dataset = FrameDataset(base=base, num_frames=overfit)
            name = f"overfit{len(dataset)}"
        elif synthetic_fallback:
            n = max(20, overfit)
            synthetic = SyntheticDataset(
                split="overfit",
                resolution=resolution,
                num_clips=1,
                num_frames=n,
                seed=seed,
                load_mask=load_mask,
            )
            if len(synthetic) > overfit:
                dataset = _IndexSubset(synthetic, _even_indices(len(synthetic), overfit))
            else:
                dataset = synthetic
            name = f"overfit{len(dataset)}"
        else:
            raise SystemExit(f"no data under {root} and data.synthetic_fallback is false")
        return {
            "train": dataset,
            "val": dataset,
            "eval": {name: dataset},
            "primary": name,
            "val_name": name,
            "summaries": {name: _dataset_summary(dataset)},
        }

    base = ClipDataset(root, split=split, resolution=resolution, load_mask=load_mask)
    eval_names = list(data_cfg.get("eval_splits") or [])

    if len(base) > 0:
        val_ds = None
        val_name = "val"
        if val_split and val_split != split:
            candidate = ClipDataset(root, split=val_split, resolution=resolution, load_mask=load_mask)
            if len(candidate) > 0:
                val_ds = candidate
                val_name = str(val_split)
        if val_ds is None:
            candidate = ClipDataset(root, split="combo_test", resolution=resolution, load_mask=load_mask)
            if len(candidate) > 0:
                val_ds = candidate
                val_name = "combo_test"
                print("[data] no explicit val split; using combo_test for validation")
        if val_ds is None:
            train_entries, val_entries = _split_entries(
                base.clips, float(data_cfg.get("val_fraction", 0.05))
            )
            if len(train_entries) == len(base.clips) and len(val_entries) == len(base.clips):
                val_ds = base
                val_name = "train"
                print("[data] only one clip; validating on the training split")
            else:
                train_ds = ClipDataset(
                    root,
                    split=split,
                    resolution=resolution,
                    load_mask=load_mask,
                    entries=train_entries,
                )
                val_ds = ClipDataset(
                    root,
                    split=split,
                    resolution=resolution,
                    load_mask=load_mask,
                    entries=val_entries,
                )
                val_name = "val"
                base = train_ds
        train_ds = base  # type: ignore[assignment]

        eval_datasets: dict[str, Dataset] = {val_name: val_ds}
        for name in eval_names:
            if name in eval_datasets:
                continue
            candidate = ClipDataset(root, split=name, resolution=resolution, load_mask=load_mask)
            if len(candidate) > 0:
                eval_datasets[str(name)] = candidate
        primary = "val" if "val" in eval_datasets else val_name
        return {
            "train": train_ds,
            "val": val_ds,
            "eval": eval_datasets,
            "primary": primary,
            "val_name": val_name,
            "summaries": {name: _dataset_summary(ds) for name, ds in eval_datasets.items()}
            | {"train": _dataset_summary(train_ds)},
        }

    if not synthetic_fallback:
        raise SystemExit(f"no data under {root} (split={split!r}) and data.synthetic_fallback is false")

    print(f"[data] no real data under {root}; using SyntheticDataset")
    train_ds = SyntheticDataset(
        split="train",
        resolution=resolution,
        num_clips=synthetic_clips,
        num_frames=synthetic_frames,
        seed=seed,
        load_mask=load_mask,
    )
    val_ds = SyntheticDataset(
        split="val",
        resolution=resolution,
        num_clips=max(1, min(2, synthetic_clips)),
        num_frames=synthetic_frames,
        seed=seed,
        load_mask=load_mask,
    )
    eval_datasets = {"val": val_ds}
    for index, name in enumerate(eval_names):
        if name == "val":
            continue
        eval_datasets[str(name)] = SyntheticDataset(
            split=str(name),
            resolution=resolution,
            num_clips=max(1, min(2, synthetic_clips)),
            num_frames=synthetic_frames,
            seed=seed + 7919 * (index + 1),
            load_mask=load_mask,
        )
    return {
        "train": train_ds,
        "val": val_ds,
        "eval": eval_datasets,
        "primary": "val",
        "val_name": "val",
        "summaries": {name: _dataset_summary(ds) for name, ds in eval_datasets.items()}
        | {"train": _dataset_summary(train_ds)},
    }


# ---------------------------------------------------------------------------
# Model / checkpoint helpers
# ---------------------------------------------------------------------------


def build_model(config: dict) -> tuple[StudentModel, str | None]:
    model_cfg = dict(config.get("model") or {})
    init_from = model_cfg.pop("init_from", None)
    model_cfg.setdefault("resolution", config["data"].get("resolution", 256))
    return StudentModel.from_config(model_cfg), init_from


def load_initial_weights(model: StudentModel, path: str | Path) -> None:
    """Load 256 weights into a 512 model, resizing feature tables if needed."""
    path = Path(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and isinstance(payload.get("model"), dict):
        state = payload["model"]
    elif isinstance(payload, dict) and "frame_net" in payload and "renderer" in payload:
        # Raw StudentModel state_dict.
        state = payload
    else:
        state = payload
    if not isinstance(state, dict):
        raise RuntimeError(f"unsupported checkpoint format: {path}")

    target = model.state_dict()
    converted: dict[str, torch.Tensor] = {}
    skipped: list[tuple[str, tuple, tuple]] = []
    for key, value in state.items():
        if key not in target:
            skipped.append((key, tuple(value.shape), ()))
            continue
        if tuple(value.shape) == tuple(target[key].shape):
            converted[key] = value
            continue
        if (
            key.endswith("feature_table")
            and value.ndim == 3
            and target[key].ndim == 3
            and value.shape[0] == target[key].shape[0]
        ):
            resized = F.interpolate(
                value.unsqueeze(0).float(),
                size=tuple(target[key].shape[1:]),
                mode="bilinear",
                align_corners=True,
            )[0]
            converted[key] = resized.to(dtype=target[key].dtype)
            print(f"[init] resized {key}: {tuple(value.shape)} -> {tuple(target[key].shape)}")
        else:
            skipped.append((key, tuple(value.shape), tuple(target[key].shape)))
    missing = [k for k in target if k not in converted]
    model.load_state_dict(converted, strict=False)
    print(f"[init] loaded {path} ({len(converted)} tensors)")
    if skipped:
        print(f"[init] skipped {len(skipped)} incompatible tensors: {skipped[:5]}")
    if missing:
        print(f"[init] missing {len(missing)} tensors (fresh init): {missing[:8]}")


def _rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    return state


def _restore_rng_state(state: dict[str, Any] | None) -> None:
    if not state:
        return
    try:
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"])
        if torch.cuda.is_available() and state.get("cuda") is not None:
            torch.cuda.set_rng_state_all(state["cuda"])
    except (KeyError, TypeError, ValueError) as exc:
        print(f"[resume] could not restore RNG state: {exc}")


def _checkpoint_payload(
    model: StudentModel,
    optimizer: torch.optim.Optimizer,
    config: dict,
    *,
    epoch: int,
    global_step: int,
    best_psnr: float,
    seed: int,
) -> dict[str, Any]:
    return {
        "version": 1,
        "model_config": model.to_config(),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "best_psnr": float(best_psnr),
        "seed": int(seed),
        "config": config,
        "rng": _rng_state(),
    }


def _save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


# ---------------------------------------------------------------------------
# Optimiser schedule
# ---------------------------------------------------------------------------


def lr_at_step(
    step: int,
    *,
    base_lr: float,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float,
) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    min_lr = base_lr * float(min_lr_ratio)
    span = max(1, int(total_steps) - int(warmup_steps))
    progress = min(1.0, max(0.0, (step - warmup_steps) / span))
    return min_lr + (base_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))


def _set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = float(lr)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def _resolve_run_dir(
    base: str | Path,
    run_name: str,
    *,
    explicit: str | Path | None,
    resume: str | Path | None,
) -> Path:
    if explicit is not None:
        return Path(explicit)
    base = Path(base)
    candidate = base / run_name
    if resume is not None or not candidate.exists():
        return candidate
    try:
        non_empty = any(candidate.iterdir())
    except OSError:
        non_empty = False
    if not non_empty:
        return candidate
    index = 1
    while True:
        alternative = base / f"{run_name}_{index}"
        if not alternative.exists():
            return alternative
        index += 1


def _metrics_csv_header() -> list[str]:
    return [
        "epoch",
        "step",
        "lr",
        "train_loss",
        "train_mse",
        "train_l1",
        "train_bce",
        "val_psnr",
        "val_ssim",
        "val_mask_iou",
        "elapsed_s",
    ]


def _append_metrics_csv(path: Path, row: dict[str, Any], write_header: bool) -> None:
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_metrics_csv_header(), extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def run_training(
    config: dict,
    *,
    config_path: str | Path | None = None,
    run_dir: str | Path | None = None,
    run_base: str | Path = "runs",
    resume: str | Path | None = None,
    max_steps: int | None = None,
    seed: int | None = None,
    device: str | None = None,
    num_workers: int | None = None,
    overfit: int | None = None,
    progress: bool = True,
) -> dict[str, Any]:
    cfg = _deep_merge(DEFAULT_CONFIG, config)
    if max_steps is not None:
        cfg["train"]["max_steps"] = int(max_steps)
    if seed is not None:
        cfg["seed"] = int(seed)
    if device is not None:
        cfg["device"] = device
    if num_workers is not None:
        cfg["data"]["num_workers"] = int(num_workers)
    if overfit is not None:
        cfg["data"]["overfit_frames"] = int(overfit)

    seed = int(cfg["seed"])
    torch_device = resolve_device(cfg.get("device", "auto"))
    set_seed(seed)
    determinism = configure_determinism(bool(cfg.get("determinism", True)))

    datasets = build_datasets(cfg, overfit_frames=cfg["data"].get("overfit_frames"), seed=seed)
    train_ds: Dataset = datasets["train"]
    val_ds: Dataset = datasets["val"]

    model, init_from = build_model(cfg)
    if init_from:
        init_path = Path(init_from)
        if init_path.exists():
            load_initial_weights(model, init_path)
        else:
            print(f"[init] WARNING: init_from not found: {init_path} (training from scratch)")
    if bool(cfg["train"].get("compile", False)):
        try:
            train_model = torch.compile(model)
            print("[model] torch.compile enabled (determinism may not hold)")
        except Exception as exc:  # pragma: no cover
            print(f"[model] torch.compile unavailable: {exc}")
            train_model = model
    else:
        train_model = model
    model.to(torch_device)
    if bool(cfg["train"].get("channels_last", False)):
        model = model.to(memory_format=torch.channels_last)
        train_model = train_model.to(memory_format=torch.channels_last)

    run_name = str(cfg.get("run_name", "train"))
    actual_run_dir = _resolve_run_dir(
        run_base,
        run_name,
        explicit=run_dir,
        resume=resume if resume not in (None, "auto") else None,
    )
    actual_run_dir.mkdir(parents=True, exist_ok=True)
    (actual_run_dir / "config.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )

    batch_size = int(cfg["data"].get("batch_size", 16))
    workers = int(cfg["data"].get("num_workers", 0))
    steps_per_epoch = max(1, math.ceil(len(train_ds) / batch_size))
    requested_max = cfg["train"].get("max_steps")
    total_steps = (
        int(requested_max)
        if requested_max is not None
        else int(cfg["train"].get("epochs", 20)) * steps_per_epoch
    )
    total_steps = max(1, total_steps)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["train"].get("lr", 1e-3)),
        weight_decay=float(cfg["train"].get("weight_decay", 1e-4)),
        foreach=False,
    )

    global_step = 0
    start_epoch = 0
    best_psnr = -float("inf")
    best_path = actual_run_dir / "best.pth"
    last_path = actual_run_dir / "last.pth"

    if resume is not None:
        resume_path = Path(resume)
        if str(resume) in ("last", "auto"):
            resume_path = last_path
        elif str(resume) == "best":
            resume_path = best_path
        if not resume_path.exists():
            raise SystemExit(f"--resume checkpoint not found: {resume_path}")
        payload = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["model"])
        if "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        global_step = int(payload.get("global_step", 0))
        start_epoch = int(payload.get("epoch", -1)) + 1
        best_psnr = float(payload.get("best_psnr", -float("inf")))
        _restore_rng_state(payload.get("rng"))
        print(
            f"[resume] {resume_path} at step {global_step}, epoch {start_epoch - 1},"
            f" best_psnr={best_psnr:.3f}"
        )

    loss_weights = LossWeights(
        mse=float(cfg["train"].get("loss", {}).get("mse", 1.0)),
        l1=float(cfg["train"].get("loss", {}).get("l1", 0.5)),
        bce=float(cfg["train"].get("loss", {}).get("bce", 0.1)),
        composite=float(cfg["train"].get("loss", {}).get("composite", 0.0)),
    )

    print("=" * 78)
    print(f"NRU student training | run={actual_run_dir}")
    print(f"device={torch_device} | seed={seed} | deterministic={determinism['enabled']}")
    print(
        f"train frames={len(train_ds)} | val frames={len(val_ds)} |"
        f" steps/epoch={steps_per_epoch} | total_steps={total_steps}"
    )
    print(
        f"model: {model.count_parameters()/1e6:.3f}M params |"
        f" {model.macs_per_pixel():.1f} MACs/pixel |"
        f" {model.gmacs_per_frame(fps=60.0):.1f} GFLOP/s @60fps"
    )
    for name, summary in datasets["summaries"].items():
        print(f"data[{name}]: {summary}")
    print("=" * 78)

    writer = SummaryWriter(log_dir=str(actual_run_dir))
    writer.add_text(
        "config",
        "```yaml\n" + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True) + "```",
    )
    csv_path = actual_run_dir / "metrics.csv"
    csv_path.write_text("", encoding="utf-8")
    csv_written = False

    eval_cfg = cfg["eval"]
    eval_every = eval_cfg.get("every_steps")
    eval_every = int(eval_every) if eval_every is not None else int(steps_per_epoch)
    eval_every = max(1, eval_every)
    val_max_samples = eval_cfg.get("val_max_samples")
    amp = str(cfg["train"].get("amp", "none")).lower()
    amp_dtype = torch.bfloat16 if amp in ("bf16", "bfloat16") else None
    if amp_dtype is not None and torch_device.type != "cuda":
        print("[train] bf16 autocast requested on CPU; disabling")
        amp_dtype = None
    grad_clip = float(cfg["train"].get("grad_clip", 0.0) or 0.0)
    log_every = max(1, int(cfg["train"].get("log_every", 20)))
    save_every_steps = cfg["train"].get("save_every_steps")
    target_psnr = cfg["train"].get("target_psnr")
    min_steps = int(cfg["train"].get("min_steps", 0) or 0)
    base_lr = float(cfg["train"].get("lr", 1e-3))
    warmup_steps = int(cfg["train"].get("warmup_steps", 500))
    min_lr_ratio = float(cfg["train"].get("min_lr_ratio", 0.01))

    # Per-interval running loss accumulators.
    running = {"loss": 0.0, "mse": 0.0, "l1": 0.0, "bce": 0.0, "count": 0}
    last_parts: dict[str, float] = {}
    last_saved_step = global_step
    last_eval_step = global_step
    started = time.time()
    stop = False
    epoch = start_epoch - 1

    remaining_epochs = max(
        1, math.ceil(max(1, total_steps - global_step) / steps_per_epoch) + 1
    )
    for epoch in range(start_epoch, start_epoch + remaining_epochs):
        if global_step >= total_steps or stop:
            break
        loader = build_dataloader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=workers,
            seed=seed + epoch * 1_000_003,
            pin_memory=torch_device.type == "cuda",
        )
        model.train()
        iterator = iter(loader)
        while global_step < total_steps:
            try:
                batch = next(iterator)
            except StopIteration:
                break

            lr = lr_at_step(
                global_step,
                base_lr=base_lr,
                warmup_steps=warmup_steps,
                total_steps=total_steps,
                min_lr_ratio=min_lr_ratio,
            )
            _set_lr(optimizer, lr)

            image = batch["image"].to(torch_device, non_blocking=True)
            mask = batch["mask"].to(torch_device, non_blocking=True)
            motion = batch["motion"].to(torch_device, non_blocking=True)
            velocity = batch["velocity"].to(torch_device, non_blocking=True)
            has_mask = batch.get("has_mask")
            if has_mask is not None:
                has_mask = has_mask.to(torch_device, non_blocking=True)

            with torch.autocast(
                device_type=torch_device.type,
                dtype=amp_dtype,
                enabled=amp_dtype is not None,
            ):
                out = train_model(
                    torch.cat([motion, velocity], dim=1), resolution=image.shape[-2:]
                )
                loss, parts = reconstruction_loss(
                    out["image"],
                    image,
                    alpha=out["alpha"],
                    mask=mask,
                    has_mask=has_mask,
                    char_rgb=out["char_rgb"],
                    weights=loss_weights,
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            global_step += 1
            last_parts = dict(parts)
            running["loss"] += parts["loss"]
            running["mse"] += parts["mse"]
            running["l1"] += parts["l1"]
            running["bce"] += parts["bce"]
            running["count"] += 1

            if global_step % log_every == 0:
                writer.add_scalar("train/loss", parts["loss"], global_step)
                writer.add_scalar("train/mse", parts["mse"], global_step)
                writer.add_scalar("train/l1", parts["l1"], global_step)
                writer.add_scalar("train/bce", parts["bce"], global_step)
                writer.add_scalar("train/lr", lr, global_step)
                if progress:
                    print(
                        f"step {global_step:6d}/{total_steps} | loss {parts['loss']:.5f}"
                        f" | mse {parts['mse']:.5f} | bce {parts['bce']:.5f} | lr {lr:.2e}"
                    )

            due_eval = global_step % eval_every == 0 or global_step >= total_steps
            if due_eval:
                model.eval()
                val = evaluate_model(
                    model,
                    val_ds,
                    device=torch_device,
                    batch_size=int(eval_cfg.get("batch_size", batch_size)),
                    num_workers=int(eval_cfg.get("num_workers", 0)),
                    max_samples=val_max_samples,
                    ssim_max_samples=eval_cfg.get("val_ssim_max_samples", 32),
                    num_grids=0,
                    grid_dir=None,
                    split_name=datasets["val_name"],
                    seed=seed + global_step,
                    progress=False,
                )
                writer.add_scalar("val/psnr", val["psnr"], global_step)
                if val.get("ssim") is not None:
                    writer.add_scalar("val/ssim", val["ssim"], global_step)
                if val.get("mask_iou") is not None:
                    writer.add_scalar("val/mask_iou", val["mask_iou"], global_step)
                count = max(1, running["count"])
                row = {
                    "epoch": epoch,
                    "step": global_step,
                    "lr": f"{lr:.8g}",
                    "train_loss": f"{running['loss']/count:.8g}",
                    "train_mse": f"{running['mse']/count:.8g}",
                    "train_l1": f"{running['l1']/count:.8g}",
                    "train_bce": f"{running['bce']/count:.8g}",
                    "val_psnr": f"{val['psnr']:.6f}",
                    "val_ssim": "" if val.get("ssim") is None else f"{val['ssim']:.6f}",
                    "val_mask_iou": ""
                    if val.get("mask_iou") is None
                    else f"{val['mask_iou']:.6f}",
                    "elapsed_s": f"{time.time()-started:.3f}",
                }
                _append_metrics_csv(csv_path, row, write_header=not csv_written)
                csv_written = True
                is_best = val["psnr"] > best_psnr
                if is_best:
                    best_psnr = float(val["psnr"])
                    _save_checkpoint(
                        best_path,
                        _checkpoint_payload(
                            model,
                            optimizer,
                            cfg,
                            epoch=epoch,
                            global_step=global_step,
                            best_psnr=best_psnr,
                            seed=seed,
                        ),
                    )
                if progress:
                    iou = val.get("mask_iou")
                    iou_text = "n/a" if iou is None else f"{iou:.4f}"
                    print(
                        f"  eval @ {global_step}: PSNR {val['psnr']:.3f} dB"
                        f" | SSIM {val.get('ssim')} | IoU {iou_text}"
                        f" | best {best_psnr:.3f}"
                    )
                running = {"loss": 0.0, "mse": 0.0, "l1": 0.0, "bce": 0.0, "count": 0}
                last_eval_step = global_step

                if (
                    target_psnr is not None
                    and global_step >= min_steps
                    and val["psnr"] >= float(target_psnr)
                ):
                    print(
                        f"[early-stop] PSNR {val['psnr']:.3f} >= target"
                        f" {float(target_psnr):.3f} at step {global_step}"
                    )
                    stop = True
                model.train()
                if stop or global_step >= total_steps:
                    break

            save_due = (
                save_every_steps is not None
                and global_step - last_saved_step >= int(save_every_steps)
            )
            if save_due:
                _save_checkpoint(
                    last_path,
                    _checkpoint_payload(
                        model,
                        optimizer,
                        cfg,
                        epoch=epoch,
                        global_step=global_step,
                        best_psnr=best_psnr,
                        seed=seed,
                    ),
                )
                last_saved_step = global_step

        # End of epoch: last.pth (once per epoch by default).  When an explicit
        # save_every_steps cadence is configured, do not also write at every
        # tiny overfit "epoch".
        if not stop and global_step < total_steps and save_every_steps is None:
            _save_checkpoint(
                last_path,
                _checkpoint_payload(
                    model,
                    optimizer,
                    cfg,
                    epoch=epoch,
                    global_step=global_step,
                    best_psnr=best_psnr,
                    seed=seed,
                ),
            )
            last_saved_step = global_step
        if stop:
            break

    elapsed_train = time.time() - started

    # Always keep a last.pth, even for very short runs.
    _save_checkpoint(
        last_path,
        _checkpoint_payload(
            model,
            optimizer,
            cfg,
            epoch=epoch,
            global_step=global_step,
            best_psnr=best_psnr,
            seed=seed,
        ),
    )

    # Final evaluation uses the best validation checkpoint.
    if best_path.exists():
        payload = torch.load(best_path, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["model"])
    model.to(torch_device)
    model.eval()

    final_eval: dict[str, Any] = {}
    primary = str(datasets["primary"])
    eval_started = time.time()
    for name, dataset in datasets["eval"].items():
        name = str(name)
        if name == primary:
            grid_dir = actual_run_dir / "eval"
        else:
            grid_dir = actual_run_dir / "eval" / name
        result = evaluate_model(
            model,
            dataset,
            device=torch_device,
            batch_size=int(eval_cfg.get("batch_size", batch_size)),
            num_workers=int(eval_cfg.get("num_workers", workers)),
            max_samples=eval_cfg.get("max_samples"),
            ssim_max_samples=eval_cfg.get("ssim_max_samples"),
            num_grids=int(eval_cfg.get("num_grids", 8)),
            grid_dir=grid_dir,
            split_name=name,
            seed=seed,
            progress=progress,
        )
        final_eval[name] = result
        writer.add_scalar(f"final/{name}/psnr", result["psnr"], global_step)
        print(
            f"[final] {name}: PSNR {result['psnr']:.3f} dB"
            f" | SSIM {result.get('ssim')} | IoU {result.get('mask_iou')}"
            f" | {result['num_samples']} frames"
        )

    primary_result = final_eval.get(primary) or next(iter(final_eval.values()))
    metrics = {
        "run_name": run_name,
        "run_dir": str(actual_run_dir),
        "config": str(config_path) if config_path is not None else None,
        "checkpoint": str(best_path if best_path.exists() else last_path),
        "primary_split": primary,
        "psnr": primary_result["psnr"],
        "ssim": primary_result.get("ssim"),
        "mask_iou": primary_result.get("mask_iou"),
        "num_samples": primary_result.get("num_samples"),
        "splits": final_eval,
        "model": model.to_config(),
        "parameters": model.count_parameters(),
        "parameters_detail": model.count_parameters(detail=True),
        "macs_per_pixel": model.macs_per_pixel(),
        "macs_per_pixel_detail": model.macs_per_pixel(detail=True),
        "training": {
            "global_step": global_step,
            "epoch": epoch,
            "best_val_psnr": None if best_psnr == -float("inf") else best_psnr,
            "elapsed_train_s": round(elapsed_train, 3),
            "elapsed_eval_s": round(time.time() - eval_started, 3),
            "batch_size": batch_size,
            "resolution": cfg["data"].get("resolution"),
            "final_step_loss": last_parts.get("loss"),
            "final_step_mse": last_parts.get("mse"),
            "final_step_l1": last_parts.get("l1"),
            "final_step_bce": last_parts.get("bce"),
        },
        "determinism": determinism,
    }
    eval_dir = actual_run_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    writer.flush()
    writer.close()

    print("=" * 78)
    print(
        f"DONE | run={actual_run_dir} | PSNR({primary})={primary_result['psnr']:.3f} dB"
        f" | best_val={best_psnr:.3f} | {elapsed_train:.1f}s train"
    )
    print(f"artifacts: {eval_dir / 'metrics.json'}")
    print("=" * 78)
    return metrics


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def load_config(path: str | Path) -> dict:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise SystemExit(f"{path}: config root must be a mapping")
    return data


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the NRU student model")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument(
        "--resume",
        nargs="?",
        const="last",
        default=None,
        help="resume from checkpoint (default: <run_dir>/last.pth)",
    )
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--overfit", type=int, default=None, help="fixed-frame overfit count")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    if args.run_name:
        config["run_name"] = args.run_name
    metrics = run_training(
        config,
        config_path=args.config,
        run_dir=args.run_dir,
        resume=args.resume,
        max_steps=args.max_steps,
        seed=args.seed,
        device=args.device,
        num_workers=args.num_workers,
        overfit=args.overfit,
        progress=not args.quiet,
    )
    return 0 if metrics else 1


if __name__ == "__main__":
    raise SystemExit(main())
