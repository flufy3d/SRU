"""Training entry point for the conditional neural shader.

One command::

    python -m nru.train_shader --config configs/neural_shader_smoke.yaml

Phase 1 trains appearance only (no geometry/rasterizer), on synthetic buffers
by default.  Real ``.npz`` frames can be selected with ``data.kind: npz`` once
agents A/B freeze the writer; no long run is started here before the M1 gate.

Artifacts under ``runs/neural_shader/<run_name>/``:
    config.yaml, metrics.csv, metrics.json, best.pth, last.pth, events.*
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import subprocess
import sys
import time
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from .shader.data import (
    BaseFamilyShaderDataset,
    DummyShaderDataset,
    NpzShaderDataset,
    collate_shader_batch,
)
from .shader.losses import ShaderLoss, ShaderLossWeights, VGGPerceptual
from .shader.model import SHADER_VERSION, NeuralShader, ShaderModelConfig

__all__ = ["DEFAULT_CONFIG", "build_model", "check_data", "run_training", "set_seed", "main"]


DEFAULT_CONFIG: dict[str, Any] = {
    "run_name": "neural_shader_smoke",
    "seed": 20261113,
    "device": "auto",
    "determinism": False,
    "data": {
        "kind": "dummy",
        "root": None,
        "split": None,
        "val_split": None,
        "style_code": None,
        "resolution": 256,
        "batch_size": 8,
        "num_workers": 0,
        "num_clips": 4,
        "frames_per_clip": 32,
        "limit": 128,
        "val_limit": 32,
    },
    "model": {
        "resolution": 256,
        "style_dim": 128,
        "motion_dim": 18,
        "landmark_dim": 478,
        "parts": 32,
        "part_embed_dim": 16,
        "base_channels": 16,
        "context_channels": 48,
        "context_scale": 8,
        "decoder_channels": 16,
        "residual_layers": 4,
        "residual_channels": 8,
        "residual_scale": 4,
        "residual_feature_dim": 4,
        "cond_dim": 64,
        "cond_hidden": 64,
        "film_std": 0.02,
        "adapter_latent": 32,
        "adapter_film_std": 0.05,
        "texture_channels": 16,
        "texture_size": 64,
        "part_alpha_scale": 1.0,
        "return_layers": False,
        "near": 0.1,
        "far": 2.0,
        "strict_resolution": True,
        "init_from": None,
    },
    "loss": {
        "mse": 1.0,
        "l1": 0.5,
        "alpha_bce": 0.1,
        "part_bce": 0.2,
        "perceptual": 0.02,
        "temporal": 0.02,
        "body_weight": 1.0,
        "face_weight": 2.0,
        "eye_weight": 3.0,
        "mouth_weight": 3.0,
        "hair_weight": 1.5,
        "accessory_weight": 1.2,
        "perceptual_size": 128,
        "perceptual_layer_weights": [1.0, 1.0, 1.0],
        "temporal_beta": 0.01,
    },
    "train": {
        "max_steps": 300,
        "lr": 2e-3,
        "weight_decay": 1e-4,
        "warmup_steps": 20,
        "min_lr_ratio": 0.05,
        "grad_clip": 1.0,
        "log_every": 10,
        "eval_every": 100,
        "save_every": 100,
        "check_finite_grads": True,
        "amp": "none",
        # Optional freeze for per-character fitting: e.g. "adapter." trains only
        # the appearance adapter/neural texture, "cond_encoder." only style/motion.
        "freeze_prefix": None,
    },
    "eval": {
        "batch_size": 8,
        "num_workers": 0,
        "max_batches": 4,
    },
}


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any] | None) -> dict[str, Any]:
    result = deepcopy(dict(base))
    for key, value in (override or {}).items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed) & 0xFFFFFFFF)
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def configure_determinism(enabled: bool) -> dict[str, Any]:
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
    else:
        torch.use_deterministic_algorithms(False)
    return {
        "enabled": bool(enabled),
        "note": "grid_sample backward uses atomics on CUDA; keep determinism off for speed",
    }


def resolve_device(name: str | None) -> torch.device:
    if name is None or name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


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


def _to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, Mapping):
        return {key: _to_device(item, device) for key, item in value.items()}
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=True)
    return value


def _resolve_run_dir(base: Path, run_name: str) -> Path:
    candidate = Path(base) / run_name
    if not candidate.exists():
        return candidate
    try:
        empty = not any(candidate.iterdir())
    except OSError:
        empty = False
    if empty:
        return candidate
    index = 1
    while (Path(base) / f"{run_name}_{index}").exists():
        index += 1
    return Path(base) / f"{run_name}_{index}"


def _environment_info() -> dict[str, Any]:
    """Command/commit context for gate audits (best effort, never fatal)."""
    root = Path(__file__).resolve().parents[1]
    info: dict[str, Any] = {
        "command": " ".join([Path(sys.argv[0]).name, *sys.argv[1:]]),
        "torch": torch.__version__,
        "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    try:
        info["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(root), text=True, stderr=subprocess.DEVNULL
        ).strip()
        info["git_dirty"] = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=str(root), text=True, stderr=subprocess.DEVNULL
            ).strip()
        )
    except Exception:
        info["git_commit"] = None
        info["git_dirty"] = None
    return info


# ---------------------------------------------------------------------------
# Model / data
# ---------------------------------------------------------------------------


def build_model(config: Mapping[str, Any]) -> tuple[NeuralShader, str | None]:
    model_cfg = dict(config.get("model") or {})
    init_from = model_cfg.pop("init_from", None)
    model_cfg.setdefault("resolution", (config.get("data") or {}).get("resolution", 256))
    shader_config = ShaderModelConfig.from_config(model_cfg)
    model = NeuralShader(shader_config)
    if init_from:
        path = Path(str(init_from))
        if not path.exists():
            raise FileNotFoundError(f"model.init_from not found: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        state = payload.get("model", payload) if isinstance(payload, Mapping) else payload
        model.load_state_dict(state, strict=True)
        print(f"[init] loaded shader weights from {path}")
    return model, init_from


def _build_dataset(
    config: Mapping[str, Any],
    *,
    split: str,
    require_residual: bool = True,
    require_part_masks: bool = True,
    require_base_rgb: bool | None = None,
) -> Any:
    data_cfg = config["data"]
    kind = str(data_cfg.get("kind", "dummy"))
    if require_base_rgb is None:
        require_base_rgb = bool((config.get("model") or {}).get("base_rgb", False))
    if kind == "dummy":
        limit = data_cfg.get("val_limit") if split == "val" else data_cfg.get("limit")
        seed = int(config["seed"]) + (1_000_003 if split == "val" else 0)
        return DummyShaderDataset(
            resolution=data_cfg.get("resolution", 256),
            num_clips=int(data_cfg.get("num_clips", 4)),
            frames_per_clip=int(data_cfg.get("frames_per_clip", 32)),
            seed=seed,
            style_dim=int(config["model"].get("style_dim", 128)),
            motion_dim=int(config["model"].get("motion_dim", 18)),
            landmark_dim=int(config["model"].get("landmark_dim", 478)),
            residual_layers=int(config["model"].get("residual_layers", 4)),
            residual_feature_dim=int(config["model"].get("residual_feature_dim", 4)),
            limit=None if limit is None else int(limit),
        )
    if kind == "npz":
        root = data_cfg.get("root")
        if not root:
            raise ValueError("data.kind=npz requires data.root")
        return NpzShaderDataset(
            root,
            split=data_cfg.get("split") if split == "train" else data_cfg.get("val_split"),
            motion_dim=int(config["model"].get("motion_dim", 18)),
            style_dim=int(config["model"].get("style_dim", 128)),
            landmark_dim=int(config["model"].get("landmark_dim", 478)),
            limit=None if split == "val" else data_cfg.get("limit"),
        )
    if kind in ("base_family", "base"):
        root = data_cfg.get("root")
        if not root:
            raise ValueError("data.kind=base_family requires data.root")
        return BaseFamilyShaderDataset(
            root,
            split=data_cfg.get("split") if split == "train" else data_cfg.get("val_split"),
            resolution=data_cfg.get("resolution", 512),
            style_code=data_cfg.get("style_code"),
            style_dim=int(config["model"].get("style_dim", 128)),
            motion_dim=int(config["model"].get("motion_dim", 18)),
            limit=None if split == "val" else data_cfg.get("limit"),
            require_residual=bool(require_residual),
            require_part_masks=bool(require_part_masks),
            require_base_rgb=bool(require_base_rgb),
        )
    raise ValueError(f"unknown data.kind {kind!r}")


def _worker_init(worker_id: int) -> None:
    seed = torch.initial_seed() % (2**31 - 1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _forward(model: NeuralShader, frame: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    return model(
        frame["base"],
        frame["residual"],
        frame["style_code"],
        frame["motion"],
    )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_shader(
    model: NeuralShader,
    loader: DataLoader,
    criterion: ShaderLoss,
    device: torch.device,
    *,
    max_batches: int | None = None,
) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {}
    count = 0
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= int(max_batches):
            break
        batch = _to_device(batch, device)
        frame = batch
        out = _forward(model, frame)
        out_next = _forward(model, frame["next"]) if criterion.weights.temporal > 0 else None
        _, parts = criterion(out, frame["target"], out_next=out_next)
        for key, value in parts.items():
            totals[key] = totals.get(key, 0.0) + float(value)
        count += 1
    model.train()
    if count == 0:
        return {"loss": float("inf")}
    return {key: value / count for key, value in totals.items()}


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def _metrics_header() -> list[str]:
    return [
        "step",
        "phase",
        "lr",
        "loss",
        "mse",
        "l1",
        "alpha_bce",
        "part_bce",
        "perceptual",
        "temporal",
        "grad_norm",
        "elapsed_s",
    ]


def _append_csv(path: Path, row: Mapping[str, Any], header: bool) -> None:
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_metrics_header(), extrasaction="ignore")
        if header:
            writer.writeheader()
        writer.writerow(row)


def _checkpoint(model: NeuralShader, optimizer: torch.optim.Optimizer, config: Mapping[str, Any], step: int, val_loss: float) -> dict[str, Any]:
    return {
        "version": 1,
        "shader_version": SHADER_VERSION,
        "model_config": model.config.to_config(),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "global_step": int(step),
        "val_loss": float(val_loss),
        "config": deepcopy(dict(config)),
    }


def run_training(
    config: Mapping[str, Any],
    *,
    run_base: str | Path = "runs/neural_shader",
    run_dir: str | Path | None = None,
    max_steps: int | None = None,
    device: str | None = None,
    seed: int | None = None,
    progress: bool = True,
) -> dict[str, Any]:
    cfg = _deep_merge(DEFAULT_CONFIG, config)
    if max_steps is not None:
        cfg["train"]["max_steps"] = int(max_steps)
    if device is not None:
        cfg["device"] = str(device)
    if seed is not None:
        cfg["seed"] = int(seed)

    seed = int(cfg["seed"])
    torch_device = resolve_device(cfg.get("device", "auto"))
    set_seed(seed)
    determinism = configure_determinism(bool(cfg.get("determinism", False)))

    model, _ = build_model(cfg)
    model.to(torch_device)
    data_resolution = cfg["data"].get("resolution", model.resolution)
    if isinstance(data_resolution, int):
        data_resolution = (int(data_resolution), int(data_resolution))
    if tuple(int(v) for v in data_resolution) != tuple(model.resolution):
        raise ValueError(
            f"data.resolution {data_resolution} must match model.resolution {model.resolution}"
        )

    train_dataset = _build_dataset(cfg, split="train")
    val_dataset = _build_dataset(cfg, split="val")

    batch_size = int(cfg["data"].get("batch_size", 8))
    workers = int(cfg["data"].get("num_workers", 0))
    generator = torch.Generator().manual_seed(seed + 12345)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        collate_fn=collate_shader_batch,
        pin_memory=torch_device.type == "cuda",
        generator=generator,
        worker_init_fn=_worker_init if workers > 0 else None,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=int(cfg["eval"].get("batch_size", batch_size)),
        shuffle=False,
        num_workers=int(cfg["eval"].get("num_workers", 0)),
        collate_fn=collate_shader_batch,
        pin_memory=torch_device.type == "cuda",
        drop_last=False,
    )

    loss_weights = ShaderLossWeights.from_config(cfg.get("loss"))
    perceptual = None
    if loss_weights.perceptual > 0.0:
        try:
            perceptual = VGGPerceptual(
                weights="imagenet",
                layer_weights=loss_weights.perceptual_layer_weights,
                size=loss_weights.perceptual_size,
            ).to(torch_device)
            print(f"[loss] VGG16 perceptual loss @ {loss_weights.perceptual_size}px")
        except Exception as exc:  # network/cache failure is a documented failure case
            print(f"[loss] WARNING: VGG weights unavailable ({exc}); perceptual term disabled")
            loss_weights = replace(loss_weights, perceptual=0.0)
    criterion = ShaderLoss(loss_weights, perceptual=perceptual).to(torch_device)

    freeze_prefix = cfg["train"].get("freeze_prefix")
    if freeze_prefix:
        prefixes = [str(freeze_prefix)] if isinstance(freeze_prefix, str) else [str(v) for v in freeze_prefix]
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(any(name.startswith(prefix) for prefix in prefixes))
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        if trainable == 0:
            raise ValueError(f"freeze_prefix {prefixes!r} matched no parameters")
        print(
            f"[train] freeze_prefix={prefixes!r}: {trainable}/{total} params trainable"
            f" ({100.0 * trainable / max(1, total):.2f}%)"
        )

    base_lr = float(cfg["train"].get("lr", 2e-3))
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=base_lr,
        weight_decay=float(cfg["train"].get("weight_decay", 1e-4)),
        foreach=False,
    )

    requested = int(cfg["train"].get("max_steps", 300))
    total_steps = max(1, requested)
    warmup = int(cfg["train"].get("warmup_steps", 20))
    min_lr_ratio = float(cfg["train"].get("min_lr_ratio", 0.05))
    grad_clip = float(cfg["train"].get("grad_clip", 1.0) or 0.0)
    log_every = max(1, int(cfg["train"].get("log_every", 10)))
    eval_every = max(1, int(cfg["train"].get("eval_every", 100)))
    save_every = max(1, int(cfg["train"].get("save_every", 100)))
    check_finite = bool(cfg["train"].get("check_finite_grads", True))

    out_dir = Path(run_dir) if run_dir is not None else _resolve_run_dir(Path(run_base), str(cfg["run_name"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    csv_path = out_dir / "metrics.csv"
    csv_path.write_text("", encoding="utf-8")
    header_written = False
    writer = SummaryWriter(log_dir=str(out_dir))

    params = model.count_parameters(detail=True)
    macs_512 = model.estimate_macs((512, 512), detail=True)
    gmacs_512 = float(macs_512["total"]) / 1e9
    gmacs_512_quarter = float(model.estimate_macs((512, 512), part_alpha_scale=0.25)) / 1e9

    print("=" * 78)
    print(f"NRU neural shader training | run={out_dir}")
    print(f"device={torch_device} | seed={seed} | deterministic={determinism['enabled']}")
    print(
        f"params total={params['total']/1e6:.3f}M | backbone={params['backbone']/1e6:.3f}M"
        f" | adapter={params['adapter']/1e6:.3f}M"
    )
    print(
        f"MACs@512={gmacs_512:.3f} GMAC | part_alpha 1/4={gmacs_512_quarter:.3f} GMAC"
        f" | train frames={len(train_dataset)} | val frames={len(val_dataset)}"
    )
    print(
        f"loss: mse={loss_weights.mse:g} l1={loss_weights.l1:g}"
        f" alpha_bce={loss_weights.alpha_bce:g} part_bce={loss_weights.part_bce:g}"
        f" perceptual={loss_weights.perceptual:g} temporal={loss_weights.temporal:g}"
    )
    print("=" * 78)

    history: list[dict[str, Any]] = []
    best_val = float("inf")
    best_step = 0
    global_step = 0
    started = time.time()
    nonfinite_grads = 0
    last_parts: dict[str, float] = {}
    running: dict[str, float] = {}
    running_count = 0

    while global_step < total_steps:
        model.train()
        for batch in train_loader:
            if global_step >= total_steps:
                break
            lr = lr_at_step(
                global_step,
                base_lr=base_lr,
                warmup_steps=warmup,
                total_steps=total_steps,
                min_lr_ratio=min_lr_ratio,
            )
            _set_lr(optimizer, lr)
            batch = _to_device(batch, torch_device)

            out = _forward(model, batch)
            out_next = None
            if loss_weights.temporal > 0.0:
                out_next = _forward(model, batch["next"])
            loss, parts = criterion(out, batch["target"], out_next=out_next)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {global_step}: {parts}")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            grad_sq = 0.0
            if check_finite:
                bad: list[str] = []
                for name, parameter in model.named_parameters():
                    if parameter.grad is None:
                        continue
                    if not torch.isfinite(parameter.grad).all():
                        bad.append(name)
                        continue
                    grad_sq += float(parameter.grad.detach().pow(2).sum())
                if bad:
                    nonfinite_grads += len(bad)
                    raise FloatingPointError(f"non-finite gradients in {bad[:5]}")
            grad_norm = math.sqrt(max(grad_sq, 0.0))
            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            global_step += 1
            last_parts = dict(parts)
            for key in ("loss", "mse", "l1", "alpha_bce", "part_bce", "perceptual", "temporal"):
                running[key] = running.get(key, 0.0) + float(parts.get(key, 0.0))
            running_count += 1

            if global_step % log_every == 0 or global_step == total_steps:
                row = {
                    "step": global_step,
                    "phase": "train",
                    "lr": f"{lr:.8g}",
                    "loss": f"{parts['loss']:.8g}",
                    "mse": f"{parts['mse']:.8g}",
                    "l1": f"{parts['l1']:.8g}",
                    "alpha_bce": f"{parts['alpha_bce']:.8g}",
                    "part_bce": f"{parts['part_bce']:.8g}",
                    "perceptual": f"{parts['perceptual']:.8g}",
                    "temporal": f"{parts['temporal']:.8g}",
                    "grad_norm": f"{grad_norm:.8g}",
                    "elapsed_s": f"{time.time() - started:.3f}",
                }
                history.append(row)
                _append_csv(csv_path, row, header=not header_written)
                header_written = True
                for key in ("loss", "mse", "l1", "alpha_bce", "part_bce", "perceptual", "temporal"):
                    writer.add_scalar(f"train/{key}", float(parts.get(key, 0.0)), global_step)
                writer.add_scalar("train/lr", lr, global_step)
                writer.add_scalar("train/grad_norm", grad_norm, global_step)
                if progress:
                    print(
                        f"step {global_step:5d}/{total_steps} | loss {parts['loss']:.5f}"
                        f" | mse {parts['mse']:.5f} | alpha {parts['alpha_bce']:.4f}"
                        f" | part {parts['part_bce']:.4f} | perc {parts['perceptual']:.4f}"
                        f" | temp {parts['temporal']:.4f} | grad {grad_norm:.3f}"
                        f" | lr {lr:.2e}"
                    )
                running = {}
                running_count = 0

            if global_step % eval_every == 0 or global_step == total_steps:
                val = evaluate_shader(
                    model,
                    val_loader,
                    criterion,
                    torch_device,
                    max_batches=int(cfg["eval"].get("max_batches", 4)),
                )
                val_loss = float(val.get("loss", float("inf")))
                writer.add_scalar("val/loss", val_loss, global_step)
                for key in ("mse", "l1", "alpha_bce", "part_bce", "perceptual", "temporal"):
                    if key in val:
                        writer.add_scalar(f"val/{key}", float(val[key]), global_step)
                row = {
                    "step": global_step,
                    "phase": "val",
                    "lr": f"{lr:.8g}",
                    "loss": f"{val_loss:.8g}",
                    "mse": f"{val.get('mse', 0.0):.8g}",
                    "l1": f"{val.get('l1', 0.0):.8g}",
                    "alpha_bce": f"{val.get('alpha_bce', 0.0):.8g}",
                    "part_bce": f"{val.get('part_bce', 0.0):.8g}",
                    "perceptual": f"{val.get('perceptual', 0.0):.8g}",
                    "temporal": f"{val.get('temporal', 0.0):.8g}",
                    "grad_norm": "",
                    "elapsed_s": f"{time.time() - started:.3f}",
                }
                history.append(row)
                _append_csv(csv_path, row, header=not header_written)
                header_written = True
                if val_loss < best_val:
                    best_val = val_loss
                    best_step = global_step
                    torch.save(
                        _checkpoint(model, optimizer, cfg, global_step, val_loss),
                        out_dir / "best.pth",
                    )
                if progress:
                    print(
                        f"  val @ {global_step}: loss {val_loss:.5f} | mse {val.get('mse', 0):.5f}"
                        f" | alpha {val.get('alpha_bce', 0):.4f} | best {best_val:.5f}"
                    )
                model.train()

            if global_step % save_every == 0:
                torch.save(
                    _checkpoint(model, optimizer, cfg, global_step, best_val),
                    out_dir / "last.pth",
                )

        if global_step < total_steps and len(train_loader) == 0:
            raise RuntimeError("empty training loader")

    elapsed = time.time() - started
    # Always refresh last.pth at the final step (short runs may not land on a
    # save_every multiple), and make sure a best checkpoint exists.
    torch.save(_checkpoint(model, optimizer, cfg, global_step, best_val), out_dir / "last.pth")
    if not (out_dir / "best.pth").exists():
        torch.save(_checkpoint(model, optimizer, cfg, global_step, best_val), out_dir / "best.pth")

    train_rows = [row for row in history if row["phase"] == "train" and row.get("loss") not in (None, "")]
    train_losses = [float(row["loss"]) for row in train_rows]
    window = max(1, min(5, len(train_losses) // 5 or 1))
    first_loss = float(np.mean(train_losses[:window])) if train_losses else None
    last_loss = float(np.mean(train_losses[-window:])) if train_losses else None
    min_loss = float(min(train_losses)) if train_losses else None
    smoke_ok = bool(
        first_loss is not None
        and last_loss is not None
        and math.isfinite(first_loss)
        and math.isfinite(last_loss)
        and last_loss < first_loss
    )

    metrics = {
        "run_name": str(cfg["run_name"]),
        "shader_version": SHADER_VERSION,
        "run_dir": str(out_dir),
        "config": dict(cfg),
        "environment": _environment_info(),
        "device": str(torch_device),
        "determinism": determinism,
        "parameters": params,
        "macs_512_detail": macs_512,
        "gmacs_512": gmacs_512,
        "gmacs_512_part_alpha_quarter": gmacs_512_quarter,
        "global_step": global_step,
        "elapsed_s": elapsed,
        "training_loss": last_parts,
        "smoke": {
            "first_window_loss": first_loss,
            "last_window_loss": last_loss,
            "min_loss": min_loss,
            "decreased": smoke_ok,
            "window": window,
            "nonfinite_grads": nonfinite_grads,
        },
        "best_val_loss": None if not math.isfinite(best_val) else best_val,
        "best_step": best_step,
        "history": history,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    writer.flush()
    writer.close()

    print("=" * 78)
    print(
        f"DONE | {out_dir} | steps={global_step} | first {first_loss:.5f}"
        f" -> last {last_loss:.5f} | min {min_loss:.5f} | smoke_ok={smoke_ok}"
    )
    print(f"artifacts: {out_dir / 'metrics.json'}")
    print("=" * 78)
    return metrics


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise SystemExit(f"{path}: config root must be a mapping")
    return payload


def check_data(config: Mapping[str, Any]) -> int:
    """Validate the configured shader dataset without training.

    Prints clip/frame counts, buffer/part-mask shapes, style-code state and
    per-clip residual presence.  Missing residual LDI is reported as a clear
    list and a non-zero exit code (no traceback), so the main agent can run
    this before B's files land.
    """
    cfg = _deep_merge(DEFAULT_CONFIG, config)
    model_cfg = dict(cfg.get("model") or {})
    model_cfg.pop("init_from", None)
    model_cfg.pop("checkpoint", None)
    try:
        model_config = ShaderModelConfig.from_config(model_cfg)
    except Exception as exc:
        print(f"[check-data] invalid model config: {type(exc).__name__}: {exc}")
        return 2

    data_cfg = cfg.get("data") or {}
    print("=" * 78)
    print(
        f"shader data check | kind={data_cfg.get('kind')} | root={data_cfg.get('root')}"
        f" | resolution={model_config.full_resolution}"
    )
    print("=" * 78)

    kind = str(data_cfg.get("kind", "dummy"))
    if kind in ("base_family", "base"):
        root = Path(str(data_cfg.get("root") or ""))
        if not root.is_dir():
            print(f"\nMISSING dataset root: {root}")
            print(
                "Action: A/B must produce the Base Family v2 base buffers,"
                " per-frame residual LDI and part masks under this root before"
                " --check-data or training can pass."
            )
            print("\nDATA CHECK: FAILED")
            return 2

    problems: list[str] = []
    warnings: list[str] = []
    missing_residual: set[str] = set()
    missing_part_masks: set[str] = set()
    datasets: dict[str, Any] = {}

    for split in ("train", "val"):
        print(f"\n[{split}]")
        try:
            dataset = _build_dataset(
                cfg,
                split=split,
                require_residual=False,
                require_part_masks=False,
                require_base_rgb=False,
            )
        except Exception as exc:
            message = f"{split}: {type(exc).__name__}: {exc}"
            print(f"  ERROR: {message}")
            problems.append(message)
            continue
        datasets[split] = dataset
        clips = list(getattr(dataset.dataset, "clips", []))
        print(
            f"  frames={len(dataset)} | clips={len(dataset.clip_ids)}"
            f" | clip_ids={dataset.clip_ids}"
        )
        print(f"  frame_counts={dataset.clip_frame_counts}")
        for clip in clips:
            residual_path = clip.path / "residual.npz"
            part_npy = clip.path / "part_masks.npy"
            part_npz = clip.path / "part_masks.npz"
            residual_ok = residual_path.is_file()
            part_ok = part_npy.is_file() or part_npz.is_file()
            base_rgb_ok = str(clip.path / "control.npz") not in set(
                getattr(dataset, "missing_base_rgb", [])
            )
            masks = 0 if clip.mask_files is None else len(clip.mask_files)
            print(
                f"  - {clip.clip_id}: frames={len(clip.frame_files)} masks={masks}"
                f" residual={'yes' if residual_ok else 'MISSING'}"
                f" part_masks={'yes' if part_ok else 'MISSING'}"
                f" base_rgb={'yes' if base_rgb_ok else 'MISSING'}"
            )
            if not residual_ok:
                missing_residual.add(str(residual_path))
            if not part_ok:
                missing_part_masks.add(str(part_npy))
        for path, errors in getattr(dataset, "residual_schema_errors", {}).items():
            print(f"  residual schema ERROR {path}: " + "; ".join(errors))
            problems.append(f"{split}: residual schema {path}: {'; '.join(errors)}")

        print(
            f"  style_code: shape={tuple(dataset.style_code.shape)}"
            f" norm={float(dataset.style_code.norm()):.4g}"
            f" all_zero={dataset.style_is_zero}"
        )
        if dataset.style_is_zero:
            warnings.append(
                f"{split}: style_code is all zeros ({data_cfg.get('style_code')});"
                " per-character style conditioning is inactive"
            )
        print(
            f"  base_rgb: {'present' if getattr(dataset, 'has_base_rgb', False) else 'MISSING'}"
            f" (model.base_rgb={model_config.base_rgb})"
        )
        for path in getattr(dataset, "missing_base_rgb", []):
            print(f"    missing control.npz['rgb']: {path}")
        if getattr(dataset, "base_rgb_errors", {}):
            for path, errors in dataset.base_rgb_errors.items():
                print(f"  base RGB schema ERROR {path}: " + "; ".join(errors))
                problems.append(f"{split}: base RGB schema {path}: {'; '.join(errors)}")
        if model_config.base_rgb and not getattr(dataset, "has_base_rgb", False):
            problems.append(
                f"{split}: model.base_rgb=true but control.npz['rgb'] is missing/invalid;"
                " expected (T,3,512,512) uint8/float16"
            )
        elif not model_config.base_rgb and not getattr(dataset, "has_base_rgb", False):
            warnings.append(
                f"{split}: base RGB absent; geometry-only fallback is used"
                " (model.base_rgb=false)"
            )

        try:
            sample = dataset[0]
        except Exception as exc:
            message = f"{split}[0]: {type(exc).__name__}: {exc}"
            print(f"  ERROR reading sample 0: {message}")
            problems.append(message)
            continue

        print("  base buffers:")
        for key in ("rgb", "depth", "normal", "uv", "part", "alpha", "visibility", "landmark"):
            value = sample["base"].get(key)
            if value is None:
                print(f"    {key}: MISSING")
                problems.append(f"{split}: base.{key} missing")
            else:
                print(f"    {key}: shape={tuple(value.shape)} dtype={value.dtype}")
        part_masks = sample["target"]["part_masks"]
        print(
            f"  target: rgb={tuple(sample['target']['rgb'].shape)}"
            f" alpha={tuple(sample['target']['alpha'].shape)}"
            f" part_masks={tuple(part_masks.shape)}"
            f" part_masks_range=({float(part_masks.min()):.3g},{float(part_masks.max()):.3g})"
            f" part_max={int(sample['target']['part'].max())}"
        )
        print(
            f"  style={tuple(sample['style_code'].shape)}"
            f" motion={tuple(sample['motion'].shape)}"
            f" control7={tuple(sample['control7'].shape)}"
        )

        depth = sample["base"].get("depth")
        if depth is not None and tuple(depth.shape[-2:]) != model_config.full_resolution:
            problems.append(
                f"{split}: base depth {tuple(depth.shape[-2:])} != model resolution"
                f" {model_config.full_resolution}"
            )
        landmark = sample["base"].get("landmark")
        if landmark is None:
            problems.append(f"{split}: base.landmark missing")
        elif int(landmark.shape[0]) != model_config.landmark_dim:
            problems.append(
                f"{split}: landmark K={int(landmark.shape[0])} != model.landmark_dim="
                f"{model_config.landmark_dim}; set model.landmark_dim or fix A's buffer"
            )
        part_masks = sample["target"]["part_masks"]
        if tuple(part_masks.shape[0:1]) != (32,):
            problems.append(f"{split}: part_masks first dim {tuple(part_masks.shape)} != 32")
        if tuple(part_masks.shape[-2:]) != model_config.full_resolution:
            problems.append(
                f"{split}: part_masks {tuple(part_masks.shape[-2:])} != model resolution"
            )
        if int(sample["target"]["part"].max()) >= 32:
            problems.append(f"{split}: target part id >= 32")
        if int(sample["motion"].numel()) != model_config.motion_dim:
            problems.append(f"{split}: motion dim != {model_config.motion_dim}")

        residual = sample.get("residual") or {}
        if residual:
            print("  residual:")
            for key, value in residual.items():
                print(f"    {key}: shape={tuple(value.shape)} dtype={value.dtype}")
            layers = residual.get("alpha")
            if layers is not None and int(layers.shape[0]) != model_config.residual_layers:
                problems.append(
                    f"{split}: residual K={int(layers.shape[0])} != "
                    f"model.residual_layers={model_config.residual_layers}"
                )
        else:
            print("  residual: absent")

    if missing_residual:
        print("\nMISSING residual LDI (K=4) files:")
        for path in sorted(missing_residual):
            print(f"  - {path}")
        print(
            "Action: wait for agent B's per-frame residual.npz, then rerun"
            " --check-data and the 1-2 step real smoke. Training is refused"
            " while these files are absent."
        )
        problems.append(f"missing {len(missing_residual)} residual.npz files")
    if missing_part_masks:
        print("\nMISSING part masks:")
        for path in sorted(missing_part_masks):
            print(f"  - {path}")
        problems.append(f"missing {len(missing_part_masks)} part mask files")

    if "train" in datasets and "val" in datasets:
        overlap = set(datasets["train"].clip_ids) & set(datasets["val"].clip_ids)
        if overlap:
            problems.append(f"clip-level leakage train/val: {sorted(overlap)}")
        else:
            print("\nclip-level split: no train/val overlap")

    if warnings:
        print("\nWARNINGS:")
        for warning in warnings:
            print(f"  - {warning}")
    if model_config.landmark_dim != 478:
        print(
            f"\nWARNING: model.landmark_dim={model_config.landmark_dim} differs from"
            " base_family_v1.md section 4 (K=478 MediaPipe-compatible); A's v2 control maps"
            " currently provide 26 named landmarks. Reconcile before freezing M2."
        )
    if problems or missing_residual or missing_part_masks:
        print("\nDATA CHECK: FAILED")
        for problem in problems:
            print(f"  - {problem}")
        # Guard: missing required data always wins over an empty problem list.
        return 2
    print("\nDATA CHECK: PASS")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the NRU conditional neural shader")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--check-data", action="store_true", help="validate dataset and exit")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    if args.run_name:
        config["run_name"] = str(args.run_name)
    if args.check_data:
        return check_data(config)
    metrics = run_training(
        config,
        run_dir=args.run_dir,
        max_steps=args.max_steps,
        seed=args.seed,
        device=args.device,
        progress=not args.quiet,
    )
    return 0 if metrics else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
