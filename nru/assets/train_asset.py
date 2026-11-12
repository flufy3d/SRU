"""W5 character-asset training on a frozen W4 base.

The experiment asks one question: given the shared base from A2+ and the
per-character asset (feature tables + expression basis), can we switch the
rendered identity from the grey mannequin to 溟月 by updating **only** the
asset?  The data are H3 free-performance frames plus W1 18D labels; the base is
frozen and its content hash is asserted before every save.

Usage::

    .venv/Scripts/python.exe scripts/train_asset.py \
        --config configs/asset_mingyue.yaml

    # quick trend check
    .venv/Scripts/python.exe scripts/train_asset.py \
        --run-dir tmp/b5_asset/trial500 --max-steps 500

See ``docs/results/b5_asset.md`` for the experiment report.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.func import functional_call
from torch.utils.data import Dataset

from ..data import ClipDataset, build_dataloader
from ..evaluate import evaluate_model
from ..losses import LossWeights, reconstruction_loss
from ..models.student import StudentModel
from .asset import Asset, load_asset_model, save_asset
from .split import split_state_dict, state_sha256

__all__ = [
    "DEFAULT_CONFIG",
    "FROZEN_PREFIXES",
    "FrameSubset",
    "freeze_base",
    "load_config",
    "main",
    "split_frame_indices",
    "temporal_metrics",
    "train_asset",
    "train_step",
]

ROOT = Path(__file__).resolve().parents[2]

# W4 ownership policy: everything under these prefixes is the shared base.
FROZEN_PREFIXES: tuple[str, ...] = (
    "frame_net.",
    "renderer.char_decoder.",
    "renderer.scene_decoder.",
    "renderer.char_film.",
    "renderer.scene_film.",
)

DEFAULT_CONFIG: dict[str, Any] = {
    "run_name": "b5_asset_mingyue",
    "seed": 20261112,
    "device": "auto",
    "base": "runs/assets/mingyue/base.pth",
    "asset": "runs/assets/mingyue",
    "out": "runs/b5_asset_mingyue",
    "data": {
        "root": "data/teacher_whale/asset_mingyue",
        "resolution": 512,
        "batch_size": 4,
        "num_workers": 2,
        "load_mask": True,
        "val_every": 8,
    },
    "train": {
        "mode": "asset",  # asset | full
        "max_steps": 2000,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "warmup_steps": 100,
        "min_lr_ratio": 0.05,
        "grad_clip": 1.0,
        "log_every": 10,
        "eval_every": 500,
        "save_every": 500,
        "best_metric": "face_psnr",
        "amp": "none",
        "channels_last": False,
        "table_pyramid": 5,
        "table_tv": 0.0,
        "loss": {
            "mse": 1.0,
            "l1": 0.5,
            "bce": 0.1,
            "composite": 0.0,
            "face_weight": 3.0,
            "eye_weight": 5.0,
            "mouth_weight": 5.0,
            "region_pad": 0.25,
            "ssim": 0.0,
            "ssim_size": 128,
        },
    },
    "eval": {
        "batch_size": 4,
        "num_workers": 0,
        "val_max_samples": None,
        "ssim_max_samples": 48,
        "num_grids": 8,
        "flicker": True,
    },
}


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _deep_merge(base: Mapping, override: Mapping | None) -> dict:
    result = {k: (dict(v) if isinstance(v, Mapping) else v) for k, v in base.items()}
    for key, value in (override or {}).items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _resolve(path: str | os.PathLike) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def resolve_device(name: str | None) -> torch.device:
    if name in (None, "", "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(str(name))


def set_seed(seed: int) -> None:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed & 0xFFFFFFFF)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def load_config(path: str | Path | None) -> dict:
    cfg = _deep_merge(DEFAULT_CONFIG, None)
    if path is not None:
        payload = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if not isinstance(payload, dict):
            raise ValueError(f"{path}: expected a YAML mapping")
        cfg = _deep_merge(cfg, payload)
    return cfg


# ---------------------------------------------------------------------------
# Freezing / parameter ownership
# ---------------------------------------------------------------------------


@dataclass
class FreezeReport:
    mode: str
    frozen_params: int
    trainable_params: int
    frozen_names: list[str]
    trainable_names: list[str]

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "frozen_params": self.frozen_params,
            "trainable_params": self.trainable_params,
            "frozen_names": list(self.frozen_names),
            "trainable_names": list(self.trainable_names),
        }


def freeze_base(model: StudentModel, mode: str = "asset") -> FreezeReport:
    """Freeze ``frame_net`` + shared decoders/FiLM; train asset tensors only.

    ``mode="full"`` unfreezes everything for the control experiment.
    """
    if mode not in ("asset", "full"):
        raise ValueError(f"mode must be 'asset' or 'full', got {mode!r}")
    frozen: list[str] = []
    trainable: list[str] = []
    for name, parameter in model.named_parameters():
        requires = mode == "full" or not name.startswith(FROZEN_PREFIXES)
        parameter.requires_grad_(requires)
        (trainable if requires else frozen).append(name)
    report = FreezeReport(
        mode=mode,
        frozen_params=sum(p.numel() for p in model.parameters() if not p.requires_grad),
        trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad),
        frozen_names=sorted(frozen),
        trainable_names=sorted(trainable),
    )
    total = report.frozen_params + report.trainable_params
    print(
        f"[freeze] mode={mode}: {report.trainable_params:,}/{total:,} trainable "
        f"({100.0 * report.trainable_params / max(1, total):.2f}%)"
    )
    if mode == "asset":
        expected = {
            "renderer.char_feature_table",
            "renderer.scene_feature_table",
            "renderer.char_dyn_basis",
        }
        unexpected = set(report.trainable_names) - expected
        if unexpected:
            print(f"[freeze] WARNING: unexpected trainable tensors: {sorted(unexpected)}")
        missing = expected - set(report.trainable_names)
        if missing:
            print(f"[freeze] WARNING: expected asset tensors are frozen: {sorted(missing)}")
    return report


def trainable_parameters(model: StudentModel) -> list[torch.nn.Parameter]:
    return [p for p in model.parameters() if p.requires_grad]


class TablePyramid(nn.Module):
    """Coarse-to-fine re-parametrisation of a ``(C, H, W)`` feature table.

    Same training-time trick as A2+: the table is the sum of bilinearly
    upsampled levels.  Adam moves every level at the same rate, so low spatial
    frequencies (colour, background layout) converge before fine detail.  The
    summed table is collapsed back into the plain model parameter before every
    evaluation/save, so the exported asset is unchanged.
    """

    def __init__(self, table: torch.Tensor, levels: int) -> None:
        super().__init__()
        channels, height, width = table.shape
        self.size = (int(height), int(width))
        params = []
        for k in range(int(levels) - 1, 0, -1):
            h, w = max(2, height >> k), max(2, width >> k)
            params.append(nn.Parameter(torch.zeros(channels, h, w, dtype=table.dtype)))
        params.append(nn.Parameter(table.detach().clone()))
        self.levels = nn.ParameterList(params)

    def forward(self) -> torch.Tensor:
        out = self.levels[-1]
        for level in list(self.levels)[:-1]:
            out = out + F.interpolate(
                level.unsqueeze(0), size=self.size, mode="bilinear", align_corners=True
            )[0]
        return out


def collapse_pyramids(model: StudentModel, pyramids: Mapping[str, TablePyramid]) -> None:
    """Copy the summed pyramid levels into the plain model tables."""
    with torch.no_grad():
        model.renderer.char_feature_table.copy_(pyramids["char"]())
        model.renderer.scene_feature_table.copy_(pyramids["scene"]())


# ---------------------------------------------------------------------------
# Dataset split
# ---------------------------------------------------------------------------


class FrameSubset(Dataset):
    """A deterministic frame-level subset of a :class:`ClipDataset`."""

    def __init__(self, base: Dataset, indices: Sequence[int]) -> None:
        self.base = base
        self.indices = [int(i) for i in indices]
        for index in self.indices:
            if not 0 <= index < len(base):
                raise IndexError(index)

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

    @property
    def has_regions(self) -> bool:
        return bool(getattr(self.base, "has_regions", False))

    @property
    def clip_ids(self) -> list[str]:
        return list(getattr(self.base, "clip_ids", []))

    def summary(self) -> dict:
        info = (
            self.base.summary()
            if hasattr(self.base, "summary")
            else {"frames": len(self.base)}
        )
        info["selected"] = len(self.indices)
        return info


def split_frame_indices(
    dataset: ClipDataset, val_every: int
) -> tuple[list[int], list[int]]:
    """Hold out every ``val_every``-th frame of each clip for validation."""
    val_every = int(val_every)
    if val_every <= 1:
        raise ValueError("data.val_every must be > 1")
    train: list[int] = []
    val: list[int] = []
    for index, (clip_index, frame_index) in enumerate(dataset.index):
        frame_id = int(dataset.clips[clip_index].frame_ids[frame_index])
        target = val if frame_id % val_every == 0 else train
        target.append(index)
    if not train or not val:
        raise ValueError(
            f"empty split: train={len(train)} val={len(val)}; lower val_every"
        )
    return sorted(train), sorted(val)


# ---------------------------------------------------------------------------
# Loss / one step
# ---------------------------------------------------------------------------


def build_loss_weights(cfg: Mapping) -> LossWeights:
    loss_cfg = dict(cfg.get("loss") or {})
    return LossWeights(
        mse=float(loss_cfg.get("mse", 1.0)),
        l1=float(loss_cfg.get("l1", 0.5)),
        bce=float(loss_cfg.get("bce", 0.1)),
        composite=float(loss_cfg.get("composite", 0.0)),
        face_weight=float(loss_cfg.get("face_weight", 1.0)),
        eye_weight=float(loss_cfg.get("eye_weight", 1.0)),
        mouth_weight=float(loss_cfg.get("mouth_weight", 1.0)),
        region_pad=float(loss_cfg.get("region_pad", 0.25)),
        ssim=float(loss_cfg.get("ssim", 0.0)),
        ssim_size=int(loss_cfg.get("ssim_size", 128)),
    )


def table_tv(table: torch.Tensor) -> torch.Tensor:
    """Mean squared first difference of a feature table (light spatial prior)."""
    dx = table[..., :, 1:] - table[..., :, :-1]
    dy = table[..., 1:, :] - table[..., :-1, :]
    return dx.pow(2).mean() + dy.pow(2).mean()


def batch_to_device(batch: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    moved = {
        "image": batch["image"].to(device, non_blocking=True),
        "mask": batch["mask"].to(device, non_blocking=True),
        "motion": batch["motion"].to(device, non_blocking=True),
        "velocity": batch["velocity"].to(device, non_blocking=True),
        "has_mask": batch.get("has_mask"),
        "regions": batch.get("regions"),
        "has_regions": batch.get("has_regions"),
    }
    if moved["has_mask"] is not None:
        moved["has_mask"] = moved["has_mask"].to(device, non_blocking=True)
    if moved["regions"] is not None:
        moved["regions"] = moved["regions"].to(device, non_blocking=True)
    if moved["has_regions"] is not None:
        moved["has_regions"] = moved["has_regions"].to(device, non_blocking=True)
    return moved


def train_step(
    model: StudentModel,
    optimizer: torch.optim.Optimizer,
    batch: Mapping[str, Any],
    weights: LossWeights,
    device: torch.device,
    *,
    grad_clip: float = 0.0,
    table_tv_weight: float = 0.0,
    functional_tables: Mapping[str, torch.Tensor] | None = None,
) -> tuple[dict[str, float], float]:
    """One forward/backward/optimizer step.  Returns ``(parts, grad_norm)``."""
    model.train()
    image = batch["image"].to(device, non_blocking=True)
    mask = batch["mask"].to(device, non_blocking=True)
    motion = batch["motion"].to(device, non_blocking=True)
    velocity = batch["velocity"].to(device, non_blocking=True)
    has_mask = batch.get("has_mask")
    if has_mask is not None:
        has_mask = has_mask.to(device, non_blocking=True)
    regions = batch.get("regions")
    has_regions = batch.get("has_regions")
    if regions is not None:
        regions = regions.to(device, non_blocking=True)
    if has_regions is not None:
        has_regions = has_regions.to(device, non_blocking=True)

    model_input = torch.cat([motion, velocity], dim=1)
    if functional_tables:
        out = functional_call(
            model,
            dict(functional_tables),
            (model_input,),
            {"resolution": image.shape[-2:]},
        )
    else:
        out = model(model_input, resolution=image.shape[-2:])
    loss, parts = reconstruction_loss(
        out["image"],
        image,
        alpha=out["alpha"],
        mask=mask,
        has_mask=has_mask,
        char_rgb=out["char_rgb"],
        weights=weights,
        regions=regions,
        has_regions=has_regions,
    )
    if table_tv_weight > 0.0:
        char_table = (
            functional_tables.get(
                "renderer.char_feature_table", model.renderer.char_feature_table
            )
            if functional_tables
            else model.renderer.char_feature_table
        )
        scene_table = (
            functional_tables.get(
                "renderer.scene_feature_table", model.renderer.scene_feature_table
            )
            if functional_tables
            else model.renderer.scene_feature_table
        )
        tv = table_tv(char_table.float()) + table_tv(scene_table.float())
        loss = loss + table_tv_weight * tv
        parts = dict(parts)
        parts["table_tv"] = float(tv.detach())

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    params = trainable_parameters(model)
    grad_norm = 0.0
    for parameter in params:
        if parameter.grad is not None:
            grad_norm += float(parameter.grad.detach().pow(2).sum())
    grad_norm = math.sqrt(grad_norm)
    if grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(params, float(grad_clip))
    optimizer.step()
    parts = dict(parts)
    parts["grad_norm"] = grad_norm
    return parts, grad_norm


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------


def _new_asset_metadata(
    model: StudentModel,
    asset: Asset,
    *,
    base_path: Path,
    data_root: Path,
    notes: str,
) -> tuple[dict[str, torch.Tensor], Asset, dict[str, torch.Tensor]]:
    base_state, asset_state, meta = split_state_dict(
        model.state_dict(), model.to_config()
    )
    current_hash = state_sha256(base_state)
    if asset.base_sha256 and current_hash != asset.base_sha256:
        raise RuntimeError(
            "base weights changed; refusing to save an asset bound to a stale base "
            f"({current_hash} != {asset.base_sha256})"
        )
    created = Asset(
        name=asset.name,
        resolution=asset.resolution,
        face_box=asset.face_box,
        motion_version=asset.motion_version,
        source=f"{base_path} + {data_root}",
        model_config=model.to_config(),
        model_config_hash=meta["model_config_hash"],
        base_sha256=asset.base_sha256,
        asset_keys=meta["asset_keys"],
        asset_shapes=meta["asset_shapes"],
        notes=notes,
    )
    return asset_state, created, base_state


def save_asset_bundle(
    out_dir: Path,
    model: StudentModel,
    asset: Asset,
    *,
    base_path: Path,
    data_root: Path,
    notes: str,
) -> tuple[Asset, dict[str, torch.Tensor]]:
    """Write a W4-format ``asset.npz``/``asset.json`` pair into ``out_dir``."""
    asset_state, created, _ = _new_asset_metadata(
        model, asset, base_path=base_path, data_root=data_root, notes=notes
    )
    save_asset(out_dir, created, asset_state)
    return created, asset_state


def _checkpoint_payload(
    *,
    mode: str,
    model: StudentModel,
    optimizer: torch.optim.Optimizer | None,
    asset: Asset,
    config: dict,
    step: int,
    metrics: dict | None,
    best: dict | None,
    base_path: Path,
    include_optimizer: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "format": "nru.asset.train",
        "format_version": "1.0.0",
        "created": _utc_now(),
        "mode": mode,
        "model_config": model.to_config(),
        "base": str(base_path),
        "base_sha256": asset.base_sha256,
        "asset_name": asset.name,
        "step": int(step),
        "metrics": metrics,
        "best": best,
        "config": config,
    }
    if mode == "asset":
        base_state, asset_state, meta = split_state_dict(
            model.state_dict(), model.to_config()
        )
        if asset.base_sha256 and state_sha256(base_state) != asset.base_sha256:
            raise RuntimeError("base changed while saving an asset checkpoint")
        payload["asset_state"] = {
            key: value.detach().cpu() for key, value in asset_state.items()
        }
        payload["asset_keys"] = meta["asset_keys"]
        payload["asset_shapes"] = meta["asset_shapes"]
    else:
        payload["model"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    if include_optimizer and optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    return payload


def _save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@torch.no_grad()
def temporal_metrics(
    model: StudentModel,
    dataset: ClipDataset,
    device: torch.device,
    *,
    batch_size: int = 4,
    num_workers: int = 0,
) -> dict[str, Any]:
    """Adjacent-frame / second-difference flicker, relative to the H3 target."""
    model.eval()
    per_clip: list[dict[str, Any]] = []
    total_pairs = 0
    sums = {
        "pred_mad": 0.0,
        "target_mad": 0.0,
        "pred_second": 0.0,
        "target_second": 0.0,
        "alpha_mad": 0.0,
    }
    for clip_index, clip in enumerate(dataset.clips):
        indices = [
            i for i, (ci, fi) in enumerate(dataset.index)
            if ci == clip_index
        ]
        if len(indices) < 2:
            continue
        loader = build_dataloader(
            FrameSubset(dataset, indices),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            seed=0,
            pin_memory=device.type == "cuda",
        )
        preds: list[torch.Tensor] = []
        alphas: list[torch.Tensor] = []
        targets: list[torch.Tensor] = []
        for batch in loader:
            image = batch["image"].to(device, dtype=torch.float32)
            motion = batch["motion"].to(device, dtype=torch.float32)
            velocity = batch["velocity"].to(device, dtype=torch.float32)
            out = model(torch.cat([motion, velocity], dim=1), resolution=image.shape[-2:])
            preds.append(out["image"].float().clamp(0.0, 1.0).cpu())
            alphas.append(out["alpha"].float().clamp(0.0, 1.0).cpu())
            targets.append(image.cpu())
        pred = torch.cat(preds, dim=0)
        alpha = torch.cat(alphas, dim=0)
        target = torch.cat(targets, dim=0)
        pred_mad = float((pred[1:] - pred[:-1]).abs().mean())
        target_mad = float((target[1:] - target[:-1]).abs().mean())
        pred_second = float((pred[2:] - 2.0 * pred[1:-1] + pred[:-2]).abs().mean()) if len(pred) > 2 else 0.0
        target_second = (
            float((target[2:] - 2.0 * target[1:-1] + target[:-2]).abs().mean())
            if len(target) > 2
            else 0.0
        )
        alpha_mad = float((alpha[1:] - alpha[:-1]).abs().mean())
        pairs = len(pred) - 1
        per_clip.append(
            {
                "clip_id": clip.clip_id,
                "frames": len(pred),
                "pred_mad": pred_mad,
                "target_mad": target_mad,
                "flicker_ratio": pred_mad / max(target_mad, 1e-8),
                "pred_second": pred_second,
                "target_second": target_second,
                "second_ratio": pred_second / max(target_second, 1e-8),
                "alpha_mad": alpha_mad,
            }
        )
        sums["pred_mad"] += pred_mad * pairs
        sums["target_mad"] += target_mad * pairs
        sums["pred_second"] += pred_second * max(1, len(pred) - 2)
        sums["target_second"] += target_second * max(1, len(pred) - 2)
        sums["alpha_mad"] += alpha_mad * pairs
        total_pairs += pairs
    if total_pairs == 0:
        return {"clips": [], "overall": None}
    overall = {
        "pred_mad": sums["pred_mad"] / total_pairs,
        "target_mad": sums["target_mad"] / total_pairs,
        "flicker_ratio": (sums["pred_mad"] / total_pairs)
        / max(sums["target_mad"] / total_pairs, 1e-8),
        "pred_second": sums["pred_second"] / total_pairs,
        "target_second": sums["target_second"] / total_pairs,
        "second_ratio": (sums["pred_second"] / total_pairs)
        / max(sums["target_second"] / total_pairs, 1e-8),
        "alpha_mad": sums["alpha_mad"] / total_pairs,
        "pairs": total_pairs,
    }
    return {"clips": per_clip, "overall": overall}


def evaluate_and_record(
    model: StudentModel,
    full_dataset: ClipDataset,
    val_dataset: Dataset,
    device: torch.device,
    cfg: dict,
    out_dir: Path,
    step: int,
    *,
    seed: int,
    tag: str = "",
) -> dict[str, Any]:
    eval_cfg = cfg["eval"]
    eval_dir = out_dir / "eval" / f"step_{step:06d}"
    eval_dir.mkdir(parents=True, exist_ok=True)
    result = evaluate_model(
        model,
        val_dataset,
        device=device,
        batch_size=int(eval_cfg.get("batch_size", 4)),
        num_workers=int(eval_cfg.get("num_workers", 0)),
        max_samples=eval_cfg.get("val_max_samples"),
        ssim_max_samples=eval_cfg.get("ssim_max_samples", 48),
        num_grids=int(eval_cfg.get("num_grids", 8)),
        grid_dir=eval_dir,
        split_name=f"val{tag}",
        seed=int(seed) + int(step),
        progress=False,
    )
    result["step"] = int(step)
    result["tag"] = tag
    if bool(eval_cfg.get("flicker", True)):
        result["flicker"] = temporal_metrics(
            model,
            full_dataset,
            device,
            batch_size=int(eval_cfg.get("batch_size", 4)),
            num_workers=int(eval_cfg.get("num_workers", 0)),
        )
    model.train()
    return result


def _score(result: Mapping[str, Any], metric: str) -> float:
    value = result.get(metric)
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return float("-inf")
    return float(value)


# ---------------------------------------------------------------------------
# Main training entry point
# ---------------------------------------------------------------------------


def _metrics_header() -> list[str]:
    return [
        "step",
        "lr",
        "loss",
        "mse",
        "l1",
        "bce",
        "mse_w",
        "l1_w",
        "weight_mean",
        "grad_norm",
        "elapsed_s",
    ]


def _append_metrics(path: Path, row: dict[str, Any], header: bool) -> None:
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_metrics_header(), extrasaction="ignore")
        if header:
            writer.writeheader()
        writer.writerow(row)


def _infinite(loader: Iterable[Mapping[str, Any]]) -> Iterable[Mapping[str, Any]]:
    while True:
        for batch in loader:
            yield batch


def train_asset(
    config: dict,
    *,
    run_dir: str | Path | None = None,
    max_steps: int | None = None,
    device: str | None = None,
    mode: str | None = None,
    batch_size: int | None = None,
    lr: float | None = None,
    eval_every: int | None = None,
    save_every: int | None = None,
    num_workers: int | None = None,
    seed: int | None = None,
    skip_initial_eval: bool = False,
    progress: bool = True,
) -> dict[str, Any]:
    cfg = _deep_merge(DEFAULT_CONFIG, config)
    train_cfg = cfg["train"]
    data_cfg = cfg["data"]
    if max_steps is not None:
        train_cfg["max_steps"] = int(max_steps)
    if device is not None:
        cfg["device"] = device
    if mode is not None:
        train_cfg["mode"] = str(mode)
    if batch_size is not None:
        data_cfg["batch_size"] = int(batch_size)
    if lr is not None:
        train_cfg["lr"] = float(lr)
    if eval_every is not None:
        train_cfg["eval_every"] = int(eval_every)
    if save_every is not None:
        train_cfg["save_every"] = int(save_every)
    if num_workers is not None:
        data_cfg["num_workers"] = int(num_workers)
    if seed is not None:
        cfg["seed"] = int(seed)

    seed = int(cfg["seed"])
    torch_device = resolve_device(cfg.get("device"))
    set_seed(seed)
    if torch_device.type == "cuda":
        torch.backends.cudnn.benchmark = False

    base_path = _resolve(cfg["base"])
    asset_path = _resolve(cfg["asset"])
    data_root = _resolve(data_cfg["root"])
    out_dir = Path(run_dir) if run_dir is not None else _resolve(cfg["out"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )

    model, asset = load_asset_model(base_path, asset_path, device=torch_device, eval=False)
    report = freeze_base(model, str(train_cfg.get("mode", "asset")))
    model.train()

    dataset = ClipDataset(
        data_root,
        resolution=int(data_cfg.get("resolution", 512)),
        load_mask=bool(data_cfg.get("load_mask", True)),
    )
    if len(dataset) == 0:
        raise SystemExit(f"no frames under {data_root}")
    train_indices, val_indices = split_frame_indices(
        dataset, int(data_cfg.get("val_every", 8))
    )
    train_ds = FrameSubset(dataset, train_indices)
    val_ds = FrameSubset(dataset, val_indices)

    print("=" * 78)
    print(f"W5 asset training | mode={train_cfg.get('mode')} | run={out_dir}")
    print(
        f"base={base_path} | asset={asset_path} | device={torch_device} | seed={seed}"
    )
    print(
        f"data={data_root} | frames={len(dataset)} | train={len(train_ds)} | val={len(val_ds)}"
    )
    print(
        f"masks={dataset.has_masks} | regions={dataset.has_regions} | "
        f"resolution={data_cfg.get('resolution')} | batch={data_cfg.get('batch_size')}"
    )
    print(
        f"trainable={report.trainable_params:,} frozen={report.frozen_params:,} "
        f"({100.0 * report.trainable_params / max(1, report.trainable_params + report.frozen_params):.2f}%)"
    )
    print("=" * 78)

    weights = build_loss_weights(train_cfg)
    pyramid_levels = int(train_cfg.get("table_pyramid", 1) or 1)
    pyramids: nn.ModuleDict | None = None
    optim_params = trainable_parameters(model)
    if pyramid_levels > 1:
        pyramids = nn.ModuleDict(
            {
                "char": TablePyramid(model.renderer.char_feature_table, pyramid_levels),
                "scene": TablePyramid(model.renderer.scene_feature_table, pyramid_levels),
            }
        ).to(torch_device)
        table_ids = {
            id(model.renderer.char_feature_table),
            id(model.renderer.scene_feature_table),
        }
        optim_params = [p for p in optim_params if id(p) not in table_ids] + list(
            pyramids.parameters()
        )
        print(
            f"[pyramid] {pyramid_levels} levels;"
            f" {sum(p.numel() for p in pyramids.parameters()):,} training params"
        )
    optimizer = torch.optim.AdamW(
        optim_params,
        lr=float(train_cfg.get("lr", 1e-3)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
        foreach=False,
    )
    loader = build_dataloader(
        train_ds,
        batch_size=int(data_cfg.get("batch_size", 4)),
        shuffle=True,
        num_workers=int(data_cfg.get("num_workers", 0)),
        seed=seed,
        pin_memory=torch_device.type == "cuda",
    )
    batches = _infinite(loader)

    total_steps = max(1, int(train_cfg.get("max_steps", 2000)))
    eval_every_steps = max(0, int(train_cfg.get("eval_every", 500) or 0))
    save_every_steps = max(0, int(train_cfg.get("save_every", 500) or 0))
    grad_clip = float(train_cfg.get("grad_clip", 0.0) or 0.0)
    table_tv_weight = float(train_cfg.get("table_tv", 0.0) or 0.0)
    best_metric = str(train_cfg.get("best_metric", "face_psnr"))
    base_lr = float(train_cfg.get("lr", 1e-3))
    warmup_steps = int(train_cfg.get("warmup_steps", 100) or 0)
    min_lr_ratio = float(train_cfg.get("min_lr_ratio", 0.05))
    log_every = max(1, int(train_cfg.get("log_every", 10)))

    metrics_path = out_dir / "metrics.csv"
    metrics_path.write_text("", encoding="utf-8")
    eval_history: list[dict[str, Any]] = []
    best: dict[str, Any] = {
        "step": -1,
        "score": float("-inf"),
        "metric": best_metric,
        "metrics": None,
    }
    started = time.time()
    best_step_dir: Path | None = None

    def record_eval(step: int, tag: str) -> dict[str, Any]:
        nonlocal best, best_step_dir
        result = evaluate_and_record(
            model,
            dataset,
            val_ds,
            torch_device,
            cfg,
            out_dir,
            step,
            seed=seed,
            tag=tag,
        )
        eval_history.append(result)
        score = _score(result, best_metric)
        if not math.isfinite(score):
            score = _score(result, "psnr")
            if not math.isfinite(score):
                score = float("-inf")
        improved = score > float(best["score"]) + 1e-6
        print(
            f"[eval] step {step:6d} | psnr {result.get('psnr'):.3f} "
            f"| ssim {result.get('ssim') if result.get('ssim') is not None else float('nan'):.4f} "
            f"| face_psnr {result.get('face_psnr') if result.get('face_psnr') is not None else float('nan'):.3f} "
            f"| iou {result.get('mask_iou') if result.get('mask_iou') is not None else float('nan'):.4f} "
            f"| flicker {(result.get('flicker') or {}).get('overall', {}).get('flicker_ratio', float('nan')):.3f}"
            f"{' | BEST' if improved else ''}"
        )
        if improved:
            best = {
                "step": int(step),
                "score": float(score),
                "metric": best_metric if result.get(best_metric) is not None else "psnr",
                "metrics": result,
            }
            best_step_dir = out_dir / "eval" / f"step_{step:06d}"
            if train_cfg.get("mode") == "asset":
                notes = (
                    f"W5 asset-only fine-tune on {data_root.name}; step {step}; "
                    f"base frozen ({report.frozen_params:,} params)"
                )
                save_asset_bundle(
                    out_dir,
                    model,
                    asset,
                    base_path=base_path,
                    data_root=data_root,
                    notes=notes,
                )
                # best.pth mirrors the W4 asset bundle (no optimizer state).
                payload = _checkpoint_payload(
                    mode="asset",
                    model=model,
                    optimizer=None,
                    asset=asset,
                    config=cfg,
                    step=step,
                    metrics=result,
                    best=best,
                    base_path=base_path,
                    include_optimizer=False,
                )
                _save_checkpoint(out_dir / "best.pth", payload)
            else:
                payload = _checkpoint_payload(
                    mode="full",
                    model=model,
                    optimizer=None,
                    asset=asset,
                    config=cfg,
                    step=step,
                    metrics=result,
                    best=best,
                    base_path=base_path,
                    include_optimizer=False,
                )
                _save_checkpoint(out_dir / "best.pth", payload)
        (out_dir / "eval").mkdir(parents=True, exist_ok=True)
        (out_dir / "eval" / "metrics.json").write_text(
            json.dumps(eval_history, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return result

    if not skip_initial_eval:
        record_eval(0, "initial")

    running = {"loss": 0.0, "mse": 0.0, "l1": 0.0, "bce": 0.0,
               "mse_w": 0.0, "l1_w": 0.0, "weight_mean": 0.0, "count": 0}
    last_parts: dict[str, float] = {}
    for step in range(1, total_steps + 1):
        lr = lr_at_step(
            step - 1,
            base_lr=base_lr,
            warmup_steps=warmup_steps,
            total_steps=total_steps,
            min_lr_ratio=min_lr_ratio,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr
        batch = next(batches)
        functional_tables = None
        if pyramids is not None:
            functional_tables = {
                "renderer.char_feature_table": pyramids["char"](),
                "renderer.scene_feature_table": pyramids["scene"](),
            }
        parts, grad_norm = train_step(
            model,
            optimizer,
            batch,
            weights,
            torch_device,
            grad_clip=grad_clip,
            table_tv_weight=table_tv_weight,
            functional_tables=functional_tables,
        )
        last_parts = parts
        running["loss"] += parts["loss"]
        running["mse"] += parts["mse"]
        running["l1"] += parts["l1"]
        running["bce"] += parts["bce"]
        running["mse_w"] += parts["mse_w"]
        running["l1_w"] += parts["l1_w"]
        running["weight_mean"] += parts.get("weight_mean", 1.0)
        running["count"] += 1
        elapsed = time.time() - started
        _append_metrics(
            metrics_path,
            {
                "step": step,
                "lr": f"{lr:.8g}",
                "loss": f"{parts['loss']:.8g}",
                "mse": f"{parts['mse']:.8g}",
                "l1": f"{parts['l1']:.8g}",
                "bce": f"{parts['bce']:.8g}",
                "mse_w": f"{parts['mse_w']:.8g}",
                "l1_w": f"{parts['l1_w']:.8g}",
                "weight_mean": f"{parts.get('weight_mean', 1.0):.8g}",
                "grad_norm": f"{grad_norm:.6g}",
                "elapsed_s": f"{elapsed:.3f}",
            },
            header=(step == 1),
        )
        if step % log_every == 0 and progress:
            count = max(1, running["count"])
            print(
                f"step {step:6d}/{total_steps} | loss {running['loss']/count:.5f}"
                f" | mse {running['mse']/count:.5f} | l1 {running['l1']/count:.4f}"
                f" | bce {running['bce']/count:.5f} | lr {lr:.2e} | {elapsed:.1f}s",
                flush=True,
            )
            running = {k: 0.0 for k in running}
        due_eval = eval_every_steps > 0 and (
            step % eval_every_steps == 0 or step == total_steps
        )
        if due_eval:
            if pyramids is not None:
                collapse_pyramids(model, pyramids)
            record_eval(step, "train")
        if save_every_steps > 0 and step % save_every_steps == 0:
            if pyramids is not None:
                collapse_pyramids(model, pyramids)
            if train_cfg.get("mode") == "asset":
                save_asset_bundle(
                    out_dir / "last",
                    model,
                    asset,
                    base_path=base_path,
                    data_root=data_root,
                    notes=f"W5 asset-only last checkpoint at step {step}",
                )
            payload = _checkpoint_payload(
                mode=str(train_cfg.get("mode")),
                model=model,
                optimizer=optimizer,
                asset=asset,
                config=cfg,
                step=step,
                metrics=last_parts,
                best=best,
                base_path=base_path,
                include_optimizer=True,
            )
            _save_checkpoint(out_dir / "last.pth", payload)

    elapsed = time.time() - started

    # Final state: always write last, and copy the best grids to eval/grid_*.
    if pyramids is not None:
        collapse_pyramids(model, pyramids)
    if train_cfg.get("mode") == "asset":
        save_asset_bundle(
            out_dir / "last",
            model,
            asset,
            base_path=base_path,
            data_root=data_root,
            notes=f"W5 asset-only last checkpoint at step {total_steps}",
        )
    payload = _checkpoint_payload(
        mode=str(train_cfg.get("mode")),
        model=model,
        optimizer=optimizer,
        asset=asset,
        config=cfg,
        step=total_steps,
        metrics=last_parts,
        best=best,
        base_path=base_path,
        include_optimizer=True,
    )
    _save_checkpoint(out_dir / "last.pth", payload)

    if best_step_dir is not None and best_step_dir.is_dir():
        for grid in sorted(best_step_dir.glob("grid_*.png")):
            shutil.copyfile(grid, out_dir / "eval" / grid.name)
        for grid in sorted(best_step_dir.glob("face_grid_*.png")):
            shutil.copyfile(grid, out_dir / "eval" / grid.name)

    # Dataset-level label audit.
    dataset_meta = {}
    dataset_json = data_root / "dataset.json"
    if dataset_json.is_file():
        dataset_meta = json.loads(dataset_json.read_text(encoding="utf-8"))

    summary = {
        "run_dir": str(out_dir),
        "mode": str(train_cfg.get("mode")),
        "created": _utc_now(),
        "elapsed_s": round(elapsed, 3),
        "steps": int(total_steps),
        "batch_size": int(data_cfg.get("batch_size", 4)),
        "lr": base_lr,
        "device": str(torch_device),
        "gpu": (
            torch.cuda.get_device_name(torch_device)
            if torch_device.type == "cuda"
            else None
        ),
        "torch": torch.__version__,
        "base": str(base_path),
        "asset_source": str(asset_path),
        "data_root": str(data_root),
        "frames": len(dataset),
        "train_frames": len(train_ds),
        "val_frames": len(val_ds),
        "has_masks": dataset.has_masks,
        "has_regions": dataset.has_regions,
        "dataset": dataset_meta,
        "freeze": report.to_dict(),
        "best": best,
        "eval_history": eval_history,
        "last_parts": last_parts,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"[done] {total_steps} steps in {elapsed:.1f}s | best {best['metric']}="
        f"{best['score']:.4f} at step {best['step']} | run={out_dir}"
    )
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/asset_mingyue.yaml"
    )
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--mode", choices=("asset", "full"))
    parser.add_argument("--device")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--eval-every", type=int)
    parser.add_argument("--save-every", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--skip-initial-eval", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config) if args.config is not None else load_config(None)
    summary = train_asset(
        cfg,
        run_dir=args.run_dir,
        max_steps=args.max_steps,
        device=args.device,
        mode=args.mode,
        batch_size=args.batch_size,
        lr=args.lr,
        eval_every=args.eval_every,
        save_every=args.save_every,
        num_workers=args.num_workers,
        seed=args.seed,
        skip_initial_eval=args.skip_initial_eval,
        progress=not args.quiet,
    )
    print(json.dumps({"run_dir": summary["run_dir"], "best": summary["best"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
