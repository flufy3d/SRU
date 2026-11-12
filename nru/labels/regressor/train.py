"""Training loop for the W2 18D label regressor.

Single entry point used by ``scripts/train_label_regressor.py``:

    python scripts/train_label_regressor.py --config configs/label_regressor.yaml

The loop is deliberately small: one clip-level split, one AdamW + cosine run,
bf16 autocast, per-epoch validation on a subset of held-out clips, and
``best.pth``/``last.pth`` plus ``metrics.csv``/``history.json``.
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import time
from functools import partial
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from nru.data.dataset import discover_clips
from nru.motion import DIM_NAMES

from .dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    FaceCropDataset,
    augment_batch,
    head_mask_from_motion,
    load_clip_split,
    normalize_uint8,
    scan_clip_records,
)
from .metrics import GROUP_NAMES, group_rms, metrics_payload, per_dim_metrics
from .model import DEFAULT_DIM_WEIGHTS, RegressionLoss, build_model

__all__ = [
    "DEFAULT_CONFIG",
    "load_config",
    "set_seed",
    "build_datasets",
    "build_loaders",
    "evaluate_loader",
    "run_training",
]

DEFAULT_CONFIG: dict[str, Any] = {
    "run_name": "label_regressor",
    "seed": 20261112,
    "device": "auto",
    "data": {
        "root": "data/pool512",
        "split": "train",
        "cache_dir": "runs/label_regressor/cache",
        "cache_size": 256,
        "crop_pad": 0.30,
        "split_file": "runs/label_regressor/split.json",
        "val_fraction": 0.05,
        "batch_size": 128,
        "num_workers": 10,
        "val_num_workers": 4,
        "val_clips": 8,
        "pin_memory": False,
        "gpu_augment": True,
        "head_cam_threshold": 0.15,
        "apparent_head": True,
        "val_augment": False,
    },
    "model": {
        "backbone": "resnet18",
        "pretrained": True,
        "dropout": 0.10,
    },
    "loss": {
        "dim_weights": list(DEFAULT_DIM_WEIGHTS),
        "blink_bce": 0.1,
    },
    "train": {
        "epochs": 25,
        "lr": 0.0003,
        "weight_decay": 0.0001,
        "warmup_epochs": 2.0,
        "min_lr_ratio": 0.02,
        "amp": "bf16",
        "grad_clip": 1.0,
        "log_every": 20,
        "channels_last": False,
    },
}


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: config must be a mapping")
    merged = _deep_merge(DEFAULT_CONFIG, payload)
    merged["_config_path"] = str(path)
    return merged


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed) & 0xFFFFFFFF)
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _worker_init(worker_id: int, base_seed: int) -> None:
    seed = int(base_seed) + int(worker_id)
    random.seed(seed)
    np.random.seed(seed & 0xFFFFFFFF)
    torch.manual_seed(seed)
    # DataLoader workers only do small per-sample tensor ops; leaving the
    # default 16 intra-op threads on makes 10 workers fight over 16 cores and
    # starves the training step.
    torch.set_num_threads(1)


def resolve_device(device: str | torch.device | None) -> torch.device:
    if device is None or str(device) == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def build_datasets(config: dict[str, Any], *, limit: int | None = None) -> tuple[FaceCropDataset, FaceCropDataset, dict]:
    data = config["data"]
    root = Path(data["root"])
    entries = scan_clip_records(root, split=data["split"])
    if not entries:
        raise ValueError(f"no clips under {root}")
    split = load_clip_split(
        data["split_file"],
        entries,
        val_fraction=float(data.get("val_fraction", 0.05)),
        seed=int(config.get("seed", 0)),
    )
    common = dict(
        root=root,
        split=data["split"],
        cache_dir=data["cache_dir"],
        size=int(data.get("cache_size", 256)),
        pad=float(data.get("crop_pad", 0.30)),
        head_cam_threshold=float(data.get("head_cam_threshold", 0.15)),
        apparent_head=bool(data.get("apparent_head", True)),
        seed=int(config.get("seed", 0)),
        entries=entries,
    )
    train_set = FaceCropDataset(
        clip_ids=split["train"],
        train=True,
        augment=not bool(data.get("gpu_augment", True)),
        limit=limit,
        **common,
    )
    val_clip_ids = split["val"]
    val_clips = int(data.get("val_clips", 0) or 0)
    if val_clips > 0:
        val_clip_ids = val_clip_ids[:val_clips]
    val_set = FaceCropDataset(
        clip_ids=val_clip_ids,
        train=False,
        augment=bool(data.get("val_augment", False)),
        limit=limit,
        **common,
    )
    return train_set, val_set, split


def build_loaders(
    train_set: FaceCropDataset,
    val_set: FaceCropDataset,
    config: dict[str, Any],
) -> tuple[DataLoader, DataLoader]:
    data = config["data"]
    seed = int(config.get("seed", 0))
    generator = torch.Generator()
    generator.manual_seed(seed)
    workers = int(data.get("num_workers", 8))
    pin_memory = bool(data.get("pin_memory", False))
    train_loader = DataLoader(
        train_set,
        batch_size=int(data.get("batch_size", 128)),
        shuffle=True,
        num_workers=workers,
        pin_memory=pin_memory,
        drop_last=True,
        persistent_workers=workers > 0,
        prefetch_factor=2 if workers > 0 else None,
        worker_init_fn=partial(_worker_init, base_seed=seed) if workers > 0 else None,
        generator=generator,
    )
    val_workers = int(data.get("val_num_workers", 2))
    val_loader = DataLoader(
        val_set,
        batch_size=int(data.get("batch_size", 128)),
        shuffle=False,
        num_workers=val_workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=val_workers > 0,
        prefetch_factor=2 if val_workers > 0 else None,
        worker_init_fn=partial(_worker_init, base_seed=seed) if val_workers > 0 else None,
    )
    return train_loader, val_loader


@torch.no_grad()
def evaluate_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    amp: str = "none",
    max_batches: int | None = None,
    collect: int = 0,
) -> dict[str, Any]:
    """Run the model over a loader and return per-dim metrics.

    ``collect > 0`` also returns up to that many ``(crop, target, pred)``
    tuples for contact sheets (crops are de-normalised uint8 CHW tensors).
    """
    model.eval()
    preds: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    tiles: list[tuple[torch.Tensor, np.ndarray, np.ndarray, str, int]] = []
    total = 0
    use_amp = amp in ("bf16", "fp16") and device.type == "cuda"
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        images = batch["image"].to(device, non_blocking=True)
        images = normalize_uint8(images)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            output = model(images)
        pred = output["motion"].float().cpu().numpy()
        preds.append(pred)
        targets.append(batch["motion"].numpy())
        masks.append(batch["train_mask"].numpy())
        if collect and len(tiles) < collect:
            crops = batch["image"]
            need = min(collect - len(tiles), len(crops))
            for i in range(need):
                tiles.append(
                    (
                        crops[i].detach().cpu(),
                        batch["motion"][i].numpy().copy(),
                        pred[i].copy(),
                        str(batch["clip_id"][i]),
                        int(batch["frame"][i]),
                    )
                )
        total += len(pred)
    pred_np = np.concatenate(preds, axis=0)
    target_np = np.concatenate(targets, axis=0)
    mask_np = np.concatenate(masks, axis=0)
    dim_metrics = per_dim_metrics(pred_np, target_np, mask_np)
    payload = metrics_payload(dim_metrics)
    payload["num_frames"] = int(total)
    payload["dims"] = dim_metrics
    payload["pred"] = pred_np
    payload["target"] = target_np
    payload["mask"] = mask_np
    payload["tiles"] = tiles
    return payload


def _lr_at(step: int, total_steps: int, base_lr: float, warmup_steps: int, min_ratio: float) -> float:
    min_lr = base_lr * float(min_ratio)
    if step < warmup_steps:
        return base_lr * float(step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _format_duration(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    hours, remainder = divmod(int(seconds), 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    return f"{minutes}m{secs:02d}s"


def run_training(
    config: dict[str, Any],
    *,
    device: str | torch.device | None = None,
    epochs: int | None = None,
    max_steps: int | None = None,
    max_train_batches: int | None = None,
    limit: int | None = None,
    run_dir: str | Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train one regressor and return a summary dict."""
    set_seed(int(config.get("seed", 0)))
    torch_device = resolve_device(device or config.get("device", "auto"))
    train_set, val_set, split = build_datasets(config, limit=limit)
    train_loader, val_loader = build_loaders(train_set, val_set, config)

    model = build_model(config.get("model", {})).to(torch_device)
    if bool(config.get("train", {}).get("channels_last", False)):
        model = model.to(memory_format=torch.channels_last)

    loss_fn = RegressionLoss(
        dim_weights=config.get("loss", {}).get("dim_weights", DEFAULT_DIM_WEIGHTS),
        blink_weight=float(config.get("loss", {}).get("blink_bce", 0.1)),
    ).to(torch_device)

    train_cfg = config.get("train", {})
    total_epochs = int(epochs if epochs is not None else train_cfg.get("epochs", 25))
    config.setdefault("train", {})["epochs"] = total_epochs
    base_lr = float(train_cfg.get("lr", 3e-4))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=weight_decay)
    steps_per_epoch = len(train_loader)
    if max_steps is not None and max_train_batches is not None:
        steps_per_epoch = min(steps_per_epoch, int(max_train_batches))
    total_steps = max(1, total_epochs * steps_per_epoch)
    warmup_steps = int(round(float(train_cfg.get("warmup_epochs", 2.0)) * steps_per_epoch))
    amp = str(train_cfg.get("amp", "bf16"))
    use_amp = amp in ("bf16", "fp16") and torch_device.type == "cuda"
    gpu_augment = bool(config["data"].get("gpu_augment", True))
    aug_generator = torch.Generator(device=torch_device)
    aug_generator.manual_seed(int(config.get("seed", 0)) + 17)
    grad_clip = float(train_cfg.get("grad_clip", 1.0) or 0.0)
    log_every = max(1, int(train_cfg.get("log_every", 20)))

    run_dir = Path(run_dir or Path("runs") / str(config.get("run_name", "label_regressor")))
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "split.json").write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    csv_path = run_dir / "metrics.csv"
    csv_fields = [
        "epoch",
        "lr",
        "train_loss",
        "val_rms_head",
        "val_rms_eyes",
        "val_rms_brows",
        "val_rms_mouth",
        "val_rms_face15",
        "head_yaw",
        "head_pitch",
        "head_roll",
        "eye_blink_l",
        "eye_blink_r",
        "eye_gaze_x",
        "eye_gaze_y",
        "mouth_open",
        "mouth_smile",
        "mouth_o",
        "mouth_u",
        "seconds",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        csv.DictWriter(handle, fieldnames=csv_fields).writeheader()

    history: list[dict[str, Any]] = []
    best_score = float("inf")
    best_epoch = -1
    global_step = 0
    training_started = time.time()
    stop = False

    if verbose:
        print(
            f"[train] device={torch_device} clips train={len(train_set.clips)} "
            f"val={len(val_set.clips)} frames train={len(train_set)} val={len(val_set)} "
            f"batches/epoch={steps_per_epoch}",
            flush=True,
        )

    for epoch in range(total_epochs):
        model.train()
        epoch_started = time.time()
        running_loss = 0.0
        running_pose = 0.0
        running_expr = 0.0
        batches = 0
        for batch_index, batch in enumerate(train_loader):
            if max_train_batches is not None and batch_index >= int(max_train_batches):
                break
            lr = _lr_at(global_step, total_steps, base_lr, warmup_steps, float(train_cfg.get("min_lr_ratio", 0.02)))
            for group in optimizer.param_groups:
                group["lr"] = lr
            images = batch["image"].to(torch_device, non_blocking=True)
            images = augment_batch(images, aug_generator) if gpu_augment else normalize_uint8(images)
            if bool(train_cfg.get("channels_last", False)):
                images = images.contiguous(memory_format=torch.channels_last)
            targets = batch["motion"].to(torch_device, non_blocking=True)
            head_mask = batch["train_mask"].to(torch_device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=torch_device.type, dtype=torch.bfloat16, enabled=use_amp):
                output = model(images)
                losses = loss_fn(output, targets, head_mask)
            losses["loss"].backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            running_loss += float(losses["loss"].detach())
            running_pose += float(losses["pose"])
            running_expr += float(losses["expr"])
            batches += 1
            global_step += 1
            if verbose and batches % log_every == 0:
                elapsed = time.time() - training_started
                done_steps = epoch * steps_per_epoch + batches
                eta = elapsed / max(1, done_steps) * max(0, total_steps - done_steps)
                print(
                    f"[train] epoch {epoch + 1}/{total_epochs} step {batches}/{steps_per_epoch} "
                    f"loss={running_loss / batches:.5f} pose={running_pose / batches:.5f} "
                    f"expr={running_expr / batches:.5f} lr={lr:.2e} eta={_format_duration(eta)}",
                    flush=True,
                )
            if max_steps is not None and global_step >= int(max_steps):
                stop = True
                break
        train_loss = running_loss / max(1, batches)

        val = evaluate_loader(model, val_loader, torch_device, amp=amp)
        dims = val["dims"]
        row = {
            "epoch": epoch + 1,
            "lr": lr,
            "train_loss": train_loss,
            "val_rms_head": group_rms(dims, GROUP_NAMES["head"]),
            "val_rms_eyes": group_rms(dims, GROUP_NAMES["eyes"]),
            "val_rms_brows": group_rms(dims, GROUP_NAMES["brows"]),
            "val_rms_mouth": group_rms(dims, GROUP_NAMES["mouth"]),
            "val_rms_face15": group_rms(dims, GROUP_NAMES["face15"]),
            "head_yaw": dims["head_yaw"]["rms"],
            "head_pitch": dims["head_pitch"]["rms"],
            "head_roll": dims["head_roll"]["rms"],
            "eye_blink_l": dims["eye_blink_l"]["rms"],
            "eye_blink_r": dims["eye_blink_r"]["rms"],
            "eye_gaze_x": dims["eye_gaze_x"]["rms"],
            "eye_gaze_y": dims["eye_gaze_y"]["rms"],
            "mouth_open": dims["mouth_open"]["rms"],
            "mouth_smile": dims["mouth_smile"]["rms"],
            "mouth_o": dims["mouth_o"]["rms"],
            "mouth_u": dims["mouth_u"]["rms"],
            "seconds": round(time.time() - epoch_started, 2),
        }
        history.append(row)
        with csv_path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=csv_fields)
            writer.writerow(row)

        score = 0.5 * row["val_rms_head"] + 0.5 * row["val_rms_face15"]
        record = {
            "epoch": row["epoch"],
            "model": model.state_dict(),
            "config": config,
            "metrics": {k: v for k, v in row.items()},
            "score": score,
            "backbone": config.get("model", {}).get("backbone", "resnet18"),
            "normalization": {"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
            "dim_names": list(DIM_NAMES),
            "head_cam_threshold": float(config["data"].get("head_cam_threshold", 0.15)),
        }
        torch.save(record, run_dir / "last.pth")
        if score < best_score:
            best_score = score
            best_epoch = int(row["epoch"])
            torch.save(record, run_dir / "best.pth")
        if verbose:
            print(
                f"[eval] epoch {epoch + 1} head={row['val_rms_head']:.4f} "
                f"eyes={row['val_rms_eyes']:.4f} mouth={row['val_rms_mouth']:.4f} "
                f"face15={row['val_rms_face15']:.4f} ({row['seconds']:.1f}s)",
                flush=True,
            )
        if stop:
            break

    summary = {
        "run_dir": str(run_dir),
        "epochs": len(history),
        "best_epoch": best_epoch,
        "best_score": best_score,
        "train_seconds": round(time.time() - training_started, 1),
        "history": history,
        "split": split,
        "train_frames": len(train_set),
        "val_frames": len(val_set),
        "device": str(torch_device),
    }
    (run_dir / "history.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if verbose:
        print(
            f"[train] done best_epoch={best_epoch} best_score={best_score:.5f} "
            f"time={_format_duration(time.time() - training_started)}",
            flush=True,
        )
    return summary
