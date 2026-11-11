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
from .regions import REGION_INDEX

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
        # True = native (non bit-reproducible, faster) grid_sample backward,
        # same as NRU_FAST_GRID_SAMPLE=1; only honoured with determinism off.
        "fast_grid_sample": False,
        # Which validation metric selects best.pth: "psnr" (default) or any
        # numeric key of evaluate_model, e.g. "face_psnr" (needs regions.npz).
        "val_metric": "psnr",
        "loss": {
            "mse": 1.0,
            "l1": 0.5,
            "bce": 0.1,
            "composite": 0.0,
            # Region weighting (needs regions.npz; 1.0 = off) and SSIM term.
            "face_weight": 1.0,
            "eye_weight": 1.0,
            "mouth_weight": 1.0,
            "region_pad": 0.25,
            "ssim": 0.0,
            "ssim_size": 128,
        },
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
    model_cfg.pop("init_expand", None)
    iris_init = model_cfg.pop("iris_init", None)
    model_cfg.setdefault("resolution", config["data"].get("resolution", 256))
    model = StudentModel.from_config(model_cfg)
    if iris_init:
        if model.iris is None:
            raise ValueError("model.iris_init requires model.iris_layer: true")
        model.iris.load_init(iris_init)
        print(f"[init] iris layer loaded from {iris_init}")
    return model, init_from


def _film_expand(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """FiLM linear ``(2C, z)`` / bias ``(2C,)``: rows are [gamma(C), beta(C)]."""
    out = dst.clone()
    c_src, c_dst = src.shape[0] // 2, dst.shape[0] // 2
    c = min(c_src, c_dst)
    if dst.ndim == 2:
        if dst.shape[1] > src.shape[1]:
            out[:, src.shape[1]:] = 0.0  # new z dims: no effect at start
        z = min(src.shape[1], dst.shape[1])
        out[:c, :z] = src[:c, :z]
        out[c_dst : c_dst + c, :z] = src[c_src : c_src + c, :z]
    else:
        out[:c] = src[:c]
        out[c_dst : c_dst + c] = src[c_src : c_src + c]
    return out


def _overlap_copy(src: torch.Tensor, dst: torch.Tensor, zero_new_inputs: bool) -> torch.Tensor:
    """Copy the overlapping slice of ``src`` into (fresh-init) ``dst``.

    With ``zero_new_inputs`` the weights reading from *new* input units
    (``dim 1`` beyond the source size) are zeroed, so the widened network
    starts out computing exactly what the source network computed.
    """
    out = dst.clone()
    if zero_new_inputs and dst.ndim >= 2 and dst.shape[1] > src.shape[1]:
        out[:, src.shape[1]:] = 0.0
    index = tuple(slice(0, min(a, b)) for a, b in zip(src.shape, dst.shape))
    out[index] = src[index].to(out.dtype)
    return out


def _decoder_in_expand(
    src: torch.Tensor, dst: torch.Tensor, src_pos: int, dst_pos: int, zero_new_inputs: bool
) -> torch.Tensor:
    """First decoder conv ``(hid, C + pos, 1, 1)``: feature and position
    input channels are matched separately."""
    out = dst.clone()
    c_src, c_dst = src.shape[1] - src_pos, dst.shape[1] - dst_pos
    hid = min(src.shape[0], dst.shape[0])
    c = min(c_src, c_dst)
    if zero_new_inputs:
        out[:, c:c_dst] = 0.0
        if dst_pos and not src_pos:
            out[:, c_dst:] = 0.0
    out[:hid, :c] = src[:hid, :c]
    if src_pos and dst_pos:
        out[:hid, c_dst:] = src[:hid, c_src:]
    return out


def _warp_head_expand(src: torch.Tensor, dst: torch.Tensor, zero_new_inputs: bool) -> torch.Tensor | None:
    """Warp head ``(2*g*g, hidden)`` / bias ``(2*g*g,)`` -> another grid size."""
    g_src = int(round(math.sqrt(src.shape[0] / 2)))
    g_dst = int(round(math.sqrt(dst.shape[0] / 2)))
    if 2 * g_src * g_src != src.shape[0] or 2 * g_dst * g_dst != dst.shape[0]:
        return None
    if src.ndim == 2:
        fields = src.t().reshape(src.shape[1], 2, g_src, g_src).float()
    else:
        fields = src.reshape(1, 2, g_src, g_src).float()
    if g_src != g_dst:
        fields = F.interpolate(fields, size=(g_dst, g_dst), mode="bilinear", align_corners=True)
    if src.ndim == 2:
        resized = fields.reshape(src.shape[1], 2 * g_dst * g_dst).t()
        out = dst.clone()
        if zero_new_inputs and dst.shape[1] > src.shape[1]:
            out[:, src.shape[1]:] = 0.0
        h = min(src.shape[1], dst.shape[1])
        out[:, :h] = resized[:, :h].to(out.dtype)
        return out
    return fields.reshape(2 * g_dst * g_dst).to(dst.dtype)


def load_initial_weights(
    model: StudentModel, path: str | Path, expand: str = "preserve"
) -> dict[str, list]:
    """Initialise ``model`` from a checkpoint of a (possibly smaller) model.

    * identical shapes are copied;
    * feature tables are resized bilinearly (and, when ``channels`` differs,
      the overlapping channels are copied, the new ones keep their fresh init);
    * warp heads are re-gridded bilinearly when ``warp_grid`` differs;
    * other layers whose width differs (``channels`` / ``pixel_hidden`` /
      ``frame_hidden`` / ``z_dim`` / ``pos_enc``) get the overlapping slice.
      ``expand="preserve"`` (default) additionally zeroes the weights that read
      from new units so the widened model starts as the same function;
      ``expand="fresh"`` leaves everything outside the overlap at fresh init;
      ``expand="skip"`` skips every mismatched tensor except feature tables.

    Returns a report ``{"copied", "resized", "expanded", "skipped", "missing"}``.
    """
    if expand not in ("preserve", "fresh", "skip"):
        raise ValueError(f"init_expand must be preserve|fresh|skip, got {expand!r}")
    path = Path(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    src_config: dict = {}
    if isinstance(payload, dict) and isinstance(payload.get("model"), dict):
        state = payload["model"]
        if isinstance(payload.get("model_config"), dict):
            src_config = payload["model_config"]
    elif isinstance(payload, dict) and "frame_net" in payload and "renderer" in payload:
        # Raw StudentModel state_dict.
        state = payload
    else:
        state = payload
    if not isinstance(state, dict):
        raise RuntimeError(f"unsupported checkpoint format: {path}")
    src_pos = 2 if src_config.get("pos_enc") else 0
    dst_pos = int(getattr(model, "pos_enc", 0))
    zero_new = expand == "preserve"

    target = model.state_dict()
    converted: dict[str, torch.Tensor] = {}
    copied: list[str] = []
    resized_keys: list[str] = []
    expanded: list[str] = []
    skipped: list[tuple[str, tuple, tuple]] = []
    for key, value in state.items():
        if key not in target:
            skipped.append((key, tuple(value.shape), ()))
            continue
        dst = target[key]
        if tuple(value.shape) == tuple(dst.shape):
            converted[key] = value
            copied.append(key)
            continue
        if value.ndim != dst.ndim:
            skipped.append((key, tuple(value.shape), tuple(dst.shape)))
            continue
        if key.endswith("feature_table") and value.ndim == 3:
            resized = value.float()
            if tuple(value.shape[1:]) != tuple(dst.shape[1:]):
                resized = F.interpolate(
                    resized.unsqueeze(0),
                    size=tuple(dst.shape[1:]),
                    mode="bilinear",
                    align_corners=True,
                )[0]
            if value.shape[0] == dst.shape[0]:
                converted[key] = resized.to(dtype=dst.dtype)
            elif expand == "skip":
                skipped.append((key, tuple(value.shape), tuple(dst.shape)))
                continue
            else:
                merged = dst.clone()
                c = min(value.shape[0], dst.shape[0])
                merged[:c] = resized[:c].to(dtype=dst.dtype)
                converted[key] = merged
            resized_keys.append(key)
            print(f"[init] resized {key}: {tuple(value.shape)} -> {tuple(dst.shape)}")
            continue
        if expand == "skip":
            skipped.append((key, tuple(value.shape), tuple(dst.shape)))
            continue
        new_value: torch.Tensor | None
        if "warp_head" in key:
            new_value = _warp_head_expand(value, dst, zero_new)
        elif key.endswith(("char_film.weight", "char_film.bias", "scene_film.weight", "scene_film.bias")):
            new_value = _film_expand(value, dst)
        elif key.endswith(("char_decoder.0.weight", "scene_decoder.0.weight")):
            new_value = _decoder_in_expand(value, dst, src_pos, dst_pos, zero_new)
        else:
            new_value = _overlap_copy(value, dst, zero_new)
        if new_value is None:
            skipped.append((key, tuple(value.shape), tuple(dst.shape)))
            continue
        converted[key] = new_value
        expanded.append(key)
        print(f"[init] expanded {key}: {tuple(value.shape)} -> {tuple(dst.shape)} ({expand})")
    missing = [k for k in target if k not in converted]
    model.load_state_dict(converted, strict=False)
    print(
        f"[init] loaded {path}: {len(copied)} copied, {len(resized_keys)} tables resized,"
        f" {len(expanded)} expanded, {len(skipped)} skipped, {len(missing)} fresh"
    )
    if skipped:
        print(f"[init] skipped {len(skipped)} incompatible tensors: {skipped[:5]}")
    if missing:
        print(f"[init] missing {len(missing)} tensors (fresh init): {missing[:8]}")
    return {
        "copied": copied,
        "resized": resized_keys,
        "expanded": expanded,
        "skipped": skipped,
        "missing": missing,
    }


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
    best_score: float | None = None,
    val_metric: str = "psnr",
) -> dict[str, Any]:
    extra: dict[str, Any] = {}
    if val_metric != "psnr":
        # Only written for non-default selection so default checkpoints keep
        # the exact pre-A2+ payload layout.
        extra = {
            "val_metric": str(val_metric),
            "best_score": float(best_psnr if best_score is None else best_score),
        }
    return {
        **extra,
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
# Training-time aids (do not change the exported model)
# ---------------------------------------------------------------------------


class TablePyramid(torch.nn.Module):
    """Coarse-to-fine re-parametrisation of a ``(C, H, W)`` feature table.

    The table is the sum of bilinearly upsampled levels (H/2^k ... H).  Adam
    moves every level at the same rate, so low spatial frequencies converge
    first; that keeps the table smooth while the warps are still aligning.
    """

    def __init__(self, table: torch.Tensor, levels: int) -> None:
        super().__init__()
        channels, height, width = table.shape
        self.size = (int(height), int(width))
        params = []
        for k in range(int(levels) - 1, 0, -1):
            h, w = max(4, height >> k), max(4, width >> k)
            params.append(torch.nn.Parameter(torch.zeros(channels, h, w, dtype=table.dtype)))
        params.append(torch.nn.Parameter(table.detach().clone()))
        self.levels = torch.nn.ParameterList(params)

    def forward(self) -> torch.Tensor:
        out = self.levels[-1]
        for level in list(self.levels)[:-1]:
            out = out + F.interpolate(
                level.unsqueeze(0), size=self.size, mode="bilinear", align_corners=True
            )[0]
        return out


def warp_smoothness(warp: torch.Tensor) -> torch.Tensor:
    """Mean squared second difference of a ``(B, 2, G, G)`` warp field.

    Affine warps (translation, rotation, scale) cost nothing; folds and tears do.
    """
    dxx = warp[:, :, :, 2:] - 2.0 * warp[:, :, :, 1:-1] + warp[:, :, :, :-2]
    dyy = warp[:, :, 2:, :] - 2.0 * warp[:, :, 1:-1, :] + warp[:, :, :-2, :]
    return dxx.pow(2).mean() + dyy.pow(2).mean()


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
        # A2+ columns are appended so positional readers of the first 11
        # columns keep working.  train_mse / train_l1 stay *unweighted*.
        "train_mse_w",
        "train_l1_w",
        "train_ssim",
        "val_face_psnr",
        "val_face_ssim",
        "val_score",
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
    if bool(cfg["train"].get("fast_grid_sample", False)):
        if determinism["enabled"]:
            print("[train] fast_grid_sample ignored: determinism is on")
        else:
            os.environ["NRU_FAST_GRID_SAMPLE"] = "1"
            print("[train] NRU_FAST_GRID_SAMPLE=1 (native grid_sample backward)")

    datasets = build_datasets(cfg, overfit_frames=cfg["data"].get("overfit_frames"), seed=seed)
    train_ds: Dataset = datasets["train"]
    val_ds: Dataset = datasets["val"]

    model, init_from = build_model(cfg)
    if init_from:
        init_path = Path(init_from)
        if init_path.exists():
            load_initial_weights(
                model,
                init_path,
                expand=str((cfg.get("model") or {}).get("init_expand") or "preserve"),
            )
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

    trainable_prefix = cfg["train"].get("trainable_prefix")
    if trainable_prefix:
        prefix = str(trainable_prefix)
        for name, param in model.named_parameters():
            param.requires_grad_(name.startswith(prefix))
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in model.parameters())
        print(
            f"[train] trainable_prefix={prefix!r}: {n_train}/{n_total} params"
            f" ({100.0 * n_train / max(1, n_total):.3f}%)"
        )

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

    # Optional training-time aids for warp/table co-adaptation.  None of them
    # changes the exported model: the pyramid is a re-parametrisation of the two
    # feature tables whose sum is written back into the plain tables each step.
    pyramid_levels = int(cfg["train"].get("table_pyramid", 1) or 1)
    if trainable_prefix and pyramid_levels > 1:
        print("[train] table_pyramid disabled: trainable_prefix freezes the feature tables")
        pyramid_levels = 1
    warp_smooth = float(cfg["train"].get("warp_smooth", 0.0) or 0.0)
    warp_freeze_steps = int(cfg["train"].get("warp_freeze_steps", 0) or 0)
    pyramids = None
    optim_params = list(model.parameters())
    if pyramid_levels > 1:
        pyramids = torch.nn.ModuleDict(
            {
                "char": TablePyramid(model.renderer.char_feature_table, pyramid_levels),
                "scene": TablePyramid(model.renderer.scene_feature_table, pyramid_levels),
            }
        ).to(torch_device)
        table_ids = {id(model.renderer.char_feature_table), id(model.renderer.scene_feature_table)}
        optim_params = [q for q in model.parameters() if id(q) not in table_ids] + list(
            pyramids.parameters()
        )
        print(f"[train] table pyramid: {pyramid_levels} levels (collapsed into the tables every step)")
    warp_heads = [model.frame_net.char_warp_head, model.frame_net.scene_warp_head]
    optim_params = [p for p in optim_params if p.requires_grad]

    optimizer = torch.optim.AdamW(
        optim_params,
        lr=float(cfg["train"].get("lr", 1e-3)),
        weight_decay=float(cfg["train"].get("weight_decay", 1e-4)),
        foreach=False,
    )

    global_step = 0
    start_epoch = 0
    best_psnr = -float("inf")
    # best.pth is selected by ``best_score`` = val[val_metric]; ``best_psnr``
    # keeps the full-image val PSNR of that checkpoint.
    val_metric = str(cfg["train"].get("val_metric") or "psnr")
    best_score = -float("inf")
    warned_metric = False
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
        if str(payload.get("val_metric", "psnr")) == val_metric:
            best_score = float(payload.get("best_score", best_psnr))
        else:
            print(f"[resume] val_metric changed to {val_metric!r}; best score reset")
        _restore_rng_state(payload.get("rng"))
        print(
            f"[resume] {resume_path} at step {global_step}, epoch {start_epoch - 1},"
            f" best_psnr={best_psnr:.3f}"
        )

    loss_cfg = cfg["train"].get("loss", {}) or {}
    loss_weights = LossWeights(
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
    eye_box_weight = float(cfg["train"].get("eye_box_weight", 0.0) or 0.0)
    # Regions are only moved to the device / used when a region term is on, so
    # the default configuration runs exactly the pre-A2+ code path.
    use_regions = (
        loss_weights.region_weighted or loss_weights.ssim > 0.0 or eye_box_weight > 0.0
    )
    if (loss_weights.region_weighted or eye_box_weight > 0.0) and not bool(
        getattr(train_ds, "has_regions", False)
    ):
        print(
            "[train] WARNING: face/eye/mouth weights are set but the training split"
            " has no regions.npz; the loss is unweighted"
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
    if use_regions:
        print(
            f"loss: face x{loss_weights.face_weight:g} | eye x{loss_weights.eye_weight:g}"
            f" | mouth x{loss_weights.mouth_weight:g} | pad {loss_weights.region_pad:g}"
            f" | ssim {loss_weights.ssim:g} | best.pth by val {val_metric}"
        )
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
    running = {
        "loss": 0.0, "mse": 0.0, "l1": 0.0, "bce": 0.0,
        "mse_w": 0.0, "l1_w": 0.0, "ssim": 0.0, "eye_box": 0.0, "count": 0,
    }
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
            regions = has_regions = None
            if use_regions and batch.get("regions") is not None:
                regions = batch["regions"].to(torch_device, non_blocking=True)
                has_regions = batch.get("has_regions")
                if has_regions is not None:
                    has_regions = has_regions.to(torch_device, non_blocking=True)

            with torch.autocast(
                device_type=torch_device.type,
                dtype=amp_dtype,
                enabled=amp_dtype is not None,
            ):
                model_input = torch.cat([motion, velocity], dim=1)
                if pyramids is not None:
                    out = torch.func.functional_call(
                        train_model,
                        {
                            "renderer.char_feature_table": pyramids["char"](),
                            "renderer.scene_feature_table": pyramids["scene"](),
                        },
                        (model_input,),
                        {"resolution": image.shape[-2:]},
                    )
                else:
                    out = train_model(model_input, resolution=image.shape[-2:])
            if amp_dtype is not None:
                # The loss runs in float32 outside autocast (BCE is not
                # autocast-safe and bf16 MSE would lose precision).
                out_image = out["image"].float()
                out_alpha = out["alpha"].float()
                out_char = out["char_rgb"].float()
            else:
                out_image, out_alpha, out_char = out["image"], out["alpha"], out["char_rgb"]
            loss, parts = reconstruction_loss(
                out_image,
                image,
                alpha=out_alpha,
                mask=mask,
                has_mask=has_mask,
                char_rgb=out_char,
                weights=loss_weights,
                regions=regions,
                has_regions=has_regions,
            )
            eye_box_l1 = 0.0
            if eye_box_weight > 0.0 and regions is not None and out.get("eye_boxes") is not None:
                valid = (
                    has_regions.to(device=regions.device, dtype=torch.bool).reshape(-1)
                    if has_regions is not None
                    else torch.ones(regions.shape[0], dtype=torch.bool, device=regions.device)
                )
                if bool(valid.any()):
                    target_boxes = regions[:, [REGION_INDEX["eye_l"], REGION_INDEX["eye_r"]]].float()
                    pred_boxes = out["eye_boxes"].float()
                    box_term = F.l1_loss(pred_boxes[valid], target_boxes[valid])
                    eye_box_l1 = float(box_term.detach())
                    loss = loss + eye_box_weight * box_term
                    parts["eye_box"] = eye_box_l1
            if warp_smooth > 0.0:
                loss = loss + warp_smooth * (
                    warp_smoothness(out["char_warp"].float())
                    + warp_smoothness(out["scene_warp"].float())
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if global_step < warp_freeze_steps:
                # Let the tables settle on the mean image before the warps move.
                for head in warp_heads:
                    for q in head.parameters():
                        q.grad = None
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            if pyramids is not None:
                with torch.no_grad():
                    model.renderer.char_feature_table.copy_(pyramids["char"]())
                    model.renderer.scene_feature_table.copy_(pyramids["scene"]())

            global_step += 1
            last_parts = dict(parts)
            running["loss"] += parts["loss"]
            running["mse"] += parts["mse"]
            running["l1"] += parts["l1"]
            running["bce"] += parts["bce"]
            running["mse_w"] += parts["mse_w"]
            running["l1_w"] += parts["l1_w"]
            running["ssim"] += parts["ssim"]
            running["eye_box"] += float(parts.get("eye_box", 0.0))
            running["count"] += 1

            if global_step % log_every == 0:
                writer.add_scalar("train/loss", parts["loss"], global_step)
                writer.add_scalar("train/mse", parts["mse"], global_step)
                writer.add_scalar("train/l1", parts["l1"], global_step)
                writer.add_scalar("train/bce", parts["bce"], global_step)
                writer.add_scalar("train/lr", lr, global_step)
                if use_regions:
                    writer.add_scalar("train/mse_weighted", parts["mse_w"], global_step)
                    writer.add_scalar("train/l1_weighted", parts["l1_w"], global_step)
                    writer.add_scalar("train/weight_mean", parts["weight_mean"], global_step)
                    if loss_weights.ssim > 0.0:
                        writer.add_scalar("train/ssim", parts["ssim"], global_step)
                if eye_box_weight > 0.0:
                    writer.add_scalar("train/eye_box_l1", parts.get("eye_box", 0.0), global_step)
                if progress:
                    box_text = (
                        f" | eye_box {parts.get('eye_box', 0.0):.4f}" if eye_box_weight > 0.0 else ""
                    )
                    print(
                        f"step {global_step:6d}/{total_steps} | loss {parts['loss']:.5f}"
                        f" | mse {parts['mse']:.5f} | bce {parts['bce']:.5f}"
                        f"{box_text} | lr {lr:.2e}"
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
                for face_key in ("face_psnr", "face_psnr_p10", "face_ssim", "head_psnr", "eye_mae", "mouth_mae"):
                    if val.get(face_key) is not None:
                        writer.add_scalar(f"val/{face_key}", val[face_key], global_step)
                score = val.get(val_metric) if val_metric != "psnr" else val["psnr"]
                if not isinstance(score, (int, float)) or not math.isfinite(float(score)):
                    if not warned_metric:
                        print(
                            f"[train] WARNING: val_metric {val_metric!r} is not available on"
                            f" split {datasets['val_name']!r} (no regions.npz?); using psnr"
                        )
                        warned_metric = True
                    score = val["psnr"]
                score = float(score)
                count = max(1, running["count"])
                row = {
                    "epoch": epoch,
                    "step": global_step,
                    "lr": f"{lr:.8g}",
                    "train_loss": f"{running['loss']/count:.8g}",
                    "train_mse": f"{running['mse']/count:.8g}",
                    "train_l1": f"{running['l1']/count:.8g}",
                    "train_bce": f"{running['bce']/count:.8g}",
                    "train_eye_box": f"{running['eye_box']/count:.8g}",
                    "val_psnr": f"{val['psnr']:.6f}",
                    "val_ssim": "" if val.get("ssim") is None else f"{val['ssim']:.6f}",
                    "val_mask_iou": ""
                    if val.get("mask_iou") is None
                    else f"{val['mask_iou']:.6f}",
                    "elapsed_s": f"{time.time()-started:.3f}",
                    "train_mse_w": f"{running['mse_w']/count:.8g}",
                    "train_l1_w": f"{running['l1_w']/count:.8g}",
                    "train_ssim": f"{running['ssim']/count:.8g}" if loss_weights.ssim > 0.0 else "",
                    "val_face_psnr": ""
                    if val.get("face_psnr") is None
                    else f"{val['face_psnr']:.6f}",
                    "val_face_ssim": ""
                    if val.get("face_ssim") is None
                    else f"{val['face_ssim']:.6f}",
                    "val_score": f"{score:.6f}",
                }
                _append_metrics_csv(csv_path, row, write_header=not csv_written)
                csv_written = True
                is_best = score > best_score
                if is_best:
                    best_score = score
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
                            best_score=best_score,
                            val_metric=val_metric,
                        ),
                    )
                if progress:
                    iou = val.get("mask_iou")
                    iou_text = "n/a" if iou is None else f"{iou:.4f}"
                    print(
                        f"  eval @ {global_step}: PSNR {val['psnr']:.3f} dB"
                        f" | SSIM {val.get('ssim')} | IoU {iou_text}"
                        f" | best {best_psnr:.3f}"
                        + (
                            ""
                            if val.get("face_psnr") is None
                            else f" | face PSNR {val['face_psnr']:.3f}"
                            f" (p10 {val['face_psnr_p10']:.3f})"
                        )
                        + ("" if val_metric == "psnr" else f" | best {val_metric} {best_score:.4f}")
                    )
                running = {
                    "loss": 0.0, "mse": 0.0, "l1": 0.0, "bce": 0.0,
                    "mse_w": 0.0, "l1_w": 0.0, "ssim": 0.0, "eye_box": 0.0, "count": 0,
                }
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
                        best_score=best_score,
                        val_metric=val_metric,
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
                    best_score=best_score,
                    val_metric=val_metric,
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
            best_score=best_score,
            val_metric=val_metric,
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
            + (
                ""
                if result.get("face_psnr") is None
                else f" | face PSNR {result['face_psnr']:.3f} | face SSIM {result.get('face_ssim')}"
            )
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
        "face_psnr": primary_result.get("face_psnr"),
        "face_ssim": primary_result.get("face_ssim"),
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
            "val_metric": val_metric,
            "best_val_score": None if best_score == -float("inf") else best_score,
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
