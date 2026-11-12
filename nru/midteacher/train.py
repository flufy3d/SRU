"""B4.5 middle-teacher training entry point.

Usage::

    python -m nru.midteacher.train --config configs/midteacher_overfit.yaml
    python -m nru.midteacher.train --config ... --max-steps 1 --run-dir tmp/smoke

Writes under the run directory:

    best.pth          best validation PSNR
    last.pth          latest step
    metrics.csv       train/val metrics over time
    config.yaml       merged config actually used
    eval/metrics.json final metrics for all/train/val frames
    eval/grid_*.png   grey | target | prediction | |error| grids
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import random
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Sampler

from ..metrics import psnr, ssim, temporal_flicker
from .data import PairedFrameDataset, make_pair_datasets
from .losses import MidTeacherLoss
from .model import MidTeacherUNet, count_parameters

__all__ = ["DEFAULT_CONFIG", "ConsecutiveBatchSampler", "load_config", "main", "run_training"]

DEFAULT_CONFIG: dict[str, Any] = {
    "run_name": "midteacher",
    "seed": 20261112,
    "device": "auto",
    "determinism": True,
    "data": {
        "driver": "data/teacher/b2/drivers/clip_000000_b1_closeup_1s.mp4",
        "target": "data/teacher/b2/proto_1s/proto_0.mp4",
        "num_frames": 24,
        "input_frames": 5,
        "frame_gap": 1,
        "resolution": 512,
        "val_fraction": 0.1666667,
        "val_mode": "tail",
        "batch_size": 4,
        "num_workers": 0,
        "pin_memory": True,
        "clip_id": "clip_000000",
    },
    "model": {
        "in_channels": 15,
        "out_channels": 3,
        "base": 48,
        "depth": 3,
        "blocks": 2,
        "bottleneck_blocks": 1,
        "max_level": 3,
        "init_from": None,
    },
    "loss": {
        "l1_weight": 1.0,
        "perceptual_weight": 0.05,
        "temporal_weight": 0.5,
        "flicker_weight": 0.0,
        "face_weight": 2.0,
        "face_box": [0.27, 0.30, 0.72, 0.72],
        "face_feather": 0.08,
        "perceptual": {
            "layers": [3, 8, 15],
            "layer_weights": [1.0, 1.0, 1.0],
            "resize": 256,
            "pretrained": True,
        },
    },
    "train": {
        "max_steps": 500,
        "lr": 2.5e-4,
        "min_lr_ratio": 0.1,
        "weight_decay": 1e-4,
        "warmup_steps": 20,
        "grad_clip": 1.0,
        "amp": "bf16",
        "log_every": 10,
        "val_every": 50,
        "save_every": 100,
        "max_minutes": 25.0,
        "overwrite": False,
        "val_metric": "psnr",
    },
    "eval": {
        "batch_size": 4,
        "rows_per_page": 6,
    },
}

METRICS_HEADER = [
    "event",
    "step",
    "elapsed_s",
    "lr",
    "train_loss",
    "train_l1",
    "train_perceptual",
    "train_temporal",
    "val_l1",
    "val_psnr",
    "val_ssim",
    "val_flicker_ratio",
    "best_val_psnr",
]


# ---------------------------------------------------------------------------
# General helpers
# ---------------------------------------------------------------------------


def _deep_merge(base: dict, override: dict | None) -> dict:
    result = deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: config must be a mapping")
    return payload


def set_seed(seed: int) -> None:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed & 0xFFFFFFFF)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str | None) -> torch.device:
    if name is None or name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(str(name))


def configure_determinism(enabled: bool = True) -> None:
    """Reproducible conv kernels for the overfit proof.

    The B4.5 model has no ``grid_sample``; every op used here has a
    deterministic CUDA implementation, so strict mode is safe and makes the
    reported numbers reproducible run to run.
    """
    torch.backends.cudnn.benchmark = not bool(enabled)
    torch.backends.cudnn.deterministic = bool(enabled)
    torch.backends.cuda.matmul.allow_tf32 = not bool(enabled)
    torch.backends.cudnn.allow_tf32 = not bool(enabled)
    torch.use_deterministic_algorithms(bool(enabled), warn_only=True)


@contextlib.contextmanager
def _autocast(device: torch.device, amp: str) -> Iterator[None]:
    amp = str(amp or "none").lower()
    if device.type == "cuda" and amp in ("bf16", "bfloat16"):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            yield
    elif device.type == "cuda" and amp in ("fp16", "float16"):
        with torch.autocast("cuda", dtype=torch.float16):
            yield
    elif amp not in ("none", "off", "false", "fp32"):
        raise ValueError(f"unsupported amp mode {amp!r}")
    else:
        yield


def _resolve_run_dir(base: str | Path, name: str, overwrite: bool) -> Path:
    base_path = Path(base)
    candidate = base_path / name
    if not candidate.exists() or not any(candidate.iterdir()) or overwrite:
        candidate.mkdir(parents=True, exist_ok=True)
        return candidate
    index = 1
    while True:
        alternative = base_path / f"{name}_{index}"
        if not alternative.exists():
            alternative.mkdir(parents=True, exist_ok=True)
            return alternative
        index += 1


def _collate(samples: Sequence[dict]) -> dict[str, Any]:
    stacked = {
        key: torch.stack([sample[key] for sample in samples])
        for key in ("input", "target", "centre_grey")
    }
    stacked["frame"] = [int(sample["frame"]) for sample in samples]
    stacked["frames"] = torch.stack([sample["frames"] for sample in samples])
    stacked["clip_id"] = [str(sample["clip_id"]) for sample in samples]
    return stacked


class ConsecutiveBatchSampler(Sampler[list[int]]):
    """Yield batches of consecutive frame indices (for the temporal loss).

    Windows never straddle a split boundary because dataset indices are
    positions inside the split.  Shuffling the window order keeps the overfit
    run from seeing the same frame order every epoch.
    """

    def __init__(
        self,
        num_samples: int,
        batch_size: int,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = True,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.num_samples = int(num_samples)
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0

    def __iter__(self) -> Iterator[list[int]]:
        end = self.num_samples
        if self.drop_last:
            end -= self.num_samples % self.batch_size
        starts = list(range(0, max(end, 0), self.batch_size))
        if self.shuffle:
            random.Random(self.seed + self.epoch).shuffle(starts)
            self.epoch += 1
        for start in starts:
            stop = min(start + self.batch_size, self.num_samples)
            if stop - start <= 0:
                continue
            if self.drop_last and stop - start < self.batch_size:
                continue
            yield list(range(start, stop))

    def __len__(self) -> int:
        if self.drop_last:
            return self.num_samples // self.batch_size
        return int(math.ceil(self.num_samples / self.batch_size))


def _lr_at(step: int, max_steps: int, base_lr: float, min_ratio: float, warmup: int) -> float:
    if step <= 0:
        return 0.0
    if warmup > 0 and step <= warmup:
        return base_lr * step / float(warmup)
    progress = max(
        0.0, min(1.0, (step - warmup) / max(1, max_steps - warmup))
    )
    min_lr = base_lr * float(min_ratio)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# Metric / grid helpers
# ---------------------------------------------------------------------------


def _metrics_from_tensors(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    compute_ssim: bool = True,
) -> dict[str, float]:
    pred_np = pred.detach().float().cpu().numpy()
    target_np = target.detach().float().cpu().numpy()
    l1 = float(np.abs(pred_np - target_np).mean())
    out: dict[str, float] = {
        "l1": l1,
        "mse": float(((pred_np - target_np) ** 2).mean()),
        "psnr": float(np.mean(psnr(pred_np, target_np))),
        "frames": int(pred_np.shape[0]),
    }
    out["ssim"] = float(np.mean(ssim(pred_np, target_np))) if compute_ssim else float("nan")
    if pred_np.shape[0] >= 2:
        flicker_pred = temporal_flicker(pred_np)
        flicker_target = temporal_flicker(target_np)
        out.update(
            flicker_pred=flicker_pred,
            flicker_target=flicker_target,
            flicker_ratio=(flicker_pred / flicker_target) if flicker_target > 1e-9 else 0.0,
            temporal_consistency=float(
                np.abs(np.diff(pred_np, axis=0) - np.diff(target_np, axis=0)).mean()
            ),
        )
    return out


def _grey_leakage(pred: torch.Tensor, target: torch.Tensor, grey: torch.Tensor) -> dict[str, float]:
    """Chroma / near-neutral statistics used to rule out grey-model leakage.

    The grey driver is almost achromatic (mean chroma ~0.006); a prediction
    that copies it would have near-zero chroma.  The target whale girl is
    strongly chromatic, so pred chroma close to target chroma is evidence that
    appearance was translated rather than copied.
    """

    def chroma(image: torch.Tensor) -> torch.Tensor:
        return image.max(dim=1).values - image.min(dim=1).values

    pred_chroma = chroma(pred.detach().float())
    target_chroma = chroma(target.detach().float())
    grey_chroma = chroma(grey.detach().float())
    return {
        "pred_chroma": float(pred_chroma.mean()),
        "target_chroma": float(target_chroma.mean()),
        "grey_chroma": float(grey_chroma.mean()),
        "pred_near_neutral_fraction": float((pred_chroma < 0.03).float().mean()),
        "target_near_neutral_fraction": float((target_chroma < 0.03).float().mean()),
        "grey_near_neutral_fraction": float((grey_chroma < 0.03).float().mean()),
    }


@torch.no_grad()
def collect_predictions(
    model: MidTeacherUNet,
    dataset: PairedFrameDataset,
    device: torch.device,
    *,
    amp: str = "none",
    batch_size: int = 4,
) -> dict[str, Any]:
    model.eval()
    preds: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    greys: list[torch.Tensor] = []
    frames: list[int] = []
    for start in range(0, len(dataset), int(batch_size)):
        samples = [dataset[index] for index in range(start, min(start + batch_size, len(dataset)))]
        batch = _collate(samples)
        inputs = batch["input"].to(device, non_blocking=True)
        with _autocast(device, amp):
            output = model(inputs)
        preds.append(output.detach().float().cpu())
        targets.append(batch["target"])
        greys.append(batch["centre_grey"])
        frames.extend(batch["frame"])
    model.train()
    return {
        "pred": torch.cat(preds, dim=0),
        "target": torch.cat(targets, dim=0),
        "grey": torch.cat(greys, dim=0),
        "frames": torch.as_tensor(frames, dtype=torch.long),
    }


def _tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    array = tensor.detach().float().clamp(0.0, 1.0).mul(255.0).round().byte()
    array = array.permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(array, mode="RGB")


def _error_to_pil(pred: torch.Tensor, target: torch.Tensor, amplify: float = 4.0) -> Image.Image:
    error = (pred - target).abs().mean(dim=0, keepdim=True).mul(amplify).clamp(0.0, 1.0)
    error = error.repeat(3, 1, 1)
    return _tensor_to_pil(error)


def _label_tile(image: Image.Image, text: str) -> Image.Image:
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, min(image.width, 8 * len(text) + 10), 16], fill=(0, 0, 0))
    draw.text((4, 3), text, fill=(255, 255, 255))
    return image


def save_grid_pages(
    rows: Sequence[tuple[Image.Image, Image.Image, Image.Image, Image.Image]],
    frames: Sequence[int],
    prefix: str | Path,
    *,
    title: str = "",
    rows_per_page: int = 6,
) -> list[Path]:
    """Save ``grey | target | pred | |err|`` rows, paginated."""
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return []
    tile_w, tile_h = rows[0][0].size
    rows_per_page = max(1, int(rows_per_page))
    pages = int(math.ceil(len(rows) / rows_per_page))
    paths: list[Path] = []
    for page in range(pages):
        chunk = rows[page * rows_per_page : (page + 1) * rows_per_page]
        chunk_frames = frames[page * rows_per_page : (page + 1) * rows_per_page]
        header = 20 if title else 0
        canvas = Image.new("RGB", (tile_w * 4, tile_h * len(chunk) + header), (24, 24, 24))
        draw = ImageDraw.Draw(canvas)
        if title:
            draw.text((4, 4), title, fill=(230, 230, 230))
        for row_index, (items, frame) in enumerate(zip(chunk, chunk_frames)):
            y = header + row_index * tile_h
            for column, item in enumerate(items):
                canvas.paste(item, (column * tile_w, y))
            draw.rectangle([0, y, 44, y + 14], fill=(0, 0, 0))
            draw.text((3, y + 1), f"f{int(frame):03d}", fill=(255, 255, 255))
        if pages == 1:
            path = prefix.with_suffix(".png")
        else:
            path = prefix.with_name(f"{prefix.name}_{page:02d}.png")
        canvas.save(path)
        paths.append(path)
    return paths


def _make_grid_rows(data: dict[str, Any]) -> list[tuple[Image.Image, Image.Image, Image.Image, Image.Image]]:
    rows = []
    for index in range(data["pred"].shape[0]):
        grey = _label_tile(_tensor_to_pil(data["grey"][index]), "grey")
        target = _label_tile(_tensor_to_pil(data["target"][index]), "target")
        pred = _label_tile(_tensor_to_pil(data["pred"][index]), "pred")
        error = _label_tile(_error_to_pil(data["pred"][index], data["target"][index]), "|err| x4")
        rows.append((grey, target, pred, error))
    return rows


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------


def _checkpoint_payload(
    model: MidTeacherUNet,
    optimizer: torch.optim.Optimizer,
    cfg: dict,
    *,
    step: int,
    best_score: float,
    val_metrics: dict[str, float] | None,
    loss: MidTeacherLoss,
) -> dict[str, Any]:
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "model_config": model.to_config(),
        "loss_config": cfg["loss"],
        "data_config": cfg["data"],
        "config": cfg,
        "step": int(step),
        "best_score": float(best_score),
        "val": dict(val_metrics or {}),
        "perceptual": loss.status_dict(),
        "parameters": count_parameters(model),
    }


def _save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def _write_csv_row(
    path: Path, row: dict[str, Any], header: list[str], write_header: bool
) -> None:
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(row)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def run_training(
    config: dict,
    *,
    config_path: str | Path | None = None,
    run_dir: str | Path | None = None,
    run_base: str | Path = "runs",
    max_steps: int | None = None,
    device: str | None = None,
    progress: bool = True,
) -> dict[str, Any]:
    cfg = _deep_merge(DEFAULT_CONFIG, config)
    if max_steps is not None:
        cfg["train"]["max_steps"] = int(max_steps)
    if device is not None:
        cfg["device"] = str(device)

    seed = int(cfg["seed"])
    torch_device = resolve_device(cfg.get("device"))
    set_seed(seed)
    configure_determinism(bool(cfg.get("determinism", True)))
    if torch_device.type == "cuda":
        torch.backends.cudnn.benchmark = False

    actual_run_dir = (
        Path(run_dir)
        if run_dir is not None
        else _resolve_run_dir(run_base, str(cfg["run_name"]), bool(cfg["train"].get("overwrite", False)))
    )
    actual_run_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = actual_run_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    with (actual_run_dir / "config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(cfg, handle, sort_keys=False, allow_unicode=True)

    data_cfg = cfg["data"]
    train_ds, val_ds, cache = make_pair_datasets(
        driver=data_cfg["driver"],
        target=data_cfg["target"],
        num_frames=data_cfg.get("num_frames"),
        input_frames=int(data_cfg.get("input_frames", 5)),
        frame_gap=int(data_cfg.get("frame_gap", 1)),
        resolution=data_cfg.get("resolution", 512),
        val_fraction=float(data_cfg.get("val_fraction", 1.0 / 6.0)),
        val_mode=str(data_cfg.get("val_mode", "tail")),
        clip_id=str(data_cfg.get("clip_id", "clip_000000")),
    )
    all_ds = PairedFrameDataset(
        driver=data_cfg["driver"],
        target=data_cfg["target"],
        num_frames=data_cfg.get("num_frames"),
        input_frames=int(data_cfg.get("input_frames", 5)),
        frame_gap=int(data_cfg.get("frame_gap", 1)),
        resolution=data_cfg.get("resolution", 512),
        split="all",
        driver_frames=cache["driver"],
        target_frames=cache["target"],
        fps=cache["fps"],
        clip_id=str(data_cfg.get("clip_id", "clip_000000")),
    )

    model_cfg = {k: v for k, v in cfg["model"].items() if k != "init_from"}
    model = MidTeacherUNet(**model_cfg).to(torch_device)
    init_from = cfg["model"].get("init_from")
    if init_from:
        payload = torch.load(init_from, map_location="cpu", weights_only=False)
        state = payload.get("model", payload) if isinstance(payload, dict) else payload
        model.load_state_dict(state, strict=True)
        if progress:
            print(f"[midteacher] init_from {init_from}")

    loss = MidTeacherLoss(**cfg["loss"]).to(torch_device)
    parameters = count_parameters(model)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["train"]["lr"]),
        weight_decay=float(cfg["train"].get("weight_decay", 0.0)),
    )
    use_fp16_scaler = (
        torch_device.type == "cuda"
        and str(cfg["train"].get("amp", "none")).lower() in ("fp16", "float16")
    )
    scaler = torch.amp.GradScaler("cuda") if use_fp16_scaler else None

    batch_size = int(data_cfg.get("batch_size", 4))
    sampler = ConsecutiveBatchSampler(
        len(train_ds), batch_size, shuffle=True, seed=seed, drop_last=True
    )
    train_loader = DataLoader(
        train_ds,
        batch_sampler=sampler,
        num_workers=int(data_cfg.get("num_workers", 0)),
        pin_memory=bool(data_cfg.get("pin_memory", True)) and torch_device.type == "cuda",
    )

    if progress:
        print(
            f"[midteacher] device={torch_device} params={parameters/1e6:.2f}M "
            f"base={model.base} depth={model.depth} resolution={data_cfg.get('resolution')}"
        )
        print(f"[midteacher] train frames={len(train_ds)} val frames={len(val_ds)} run={actual_run_dir}")
        if loss.perceptual is not None:
            print(
                f"[midteacher] perceptual={loss.perceptual.status}"
                + (f" ({loss.perceptual.error})" if loss.perceptual.error else "")
            )
        else:
            print("[midteacher] perceptual disabled (weight=0)")

    max_steps = int(cfg["train"]["max_steps"])
    max_minutes = float(cfg["train"].get("max_minutes") or 0.0)
    log_every = max(1, int(cfg["train"].get("log_every", 10)))
    val_every = max(0, int(cfg["train"].get("val_every", 50)))
    save_every = max(0, int(cfg["train"].get("save_every", 100)))
    val_metric = str(cfg["train"].get("val_metric", "psnr"))
    best_score = -float("inf")
    best_step = 0
    best_val: dict[str, float] | None = None
    global_step = 0
    elapsed = 0.0
    csv_path = actual_run_dir / "metrics.csv"
    if csv_path.exists():
        csv_path.unlink()
    csv_written = False

    def do_validation(step: int, lr: float, train_sums: dict[str, float], train_count: int, event: str) -> None:
        nonlocal best_score, best_step, best_val, csv_written
        data = collect_predictions(
            model, val_ds, torch_device, amp=cfg["train"].get("amp", "none"), batch_size=4
        )
        val_metrics = _metrics_from_tensors(data["pred"], data["target"], compute_ssim=True)
        score = float(val_metrics.get(val_metric, val_metrics["psnr"]))
        if score > best_score:
            best_score = score
            best_val = dict(val_metrics)
            # Never make the random step-0 model the deliverable: best.pth is
            # only written after at least one optimisation step.
            if step > 0:
                best_step = step
                _save_checkpoint(
                    actual_run_dir / "best.pth",
                    _checkpoint_payload(
                        model, optimizer, cfg, step=step, best_score=best_score,
                        val_metrics=val_metrics, loss=loss,
                    ),
                )
        count = max(train_count, 1)
        row = {
            "event": event,
            "step": step,
            "elapsed_s": f"{elapsed:.3f}",
            "lr": f"{lr:.8g}",
            "train_loss": f"{train_sums['total']/count:.6f}" if train_count else "",
            "train_l1": f"{train_sums['l1']/count:.6f}" if train_count else "",
            "train_perceptual": f"{train_sums['perceptual']/count:.6f}" if train_count else "",
            "train_temporal": f"{train_sums['temporal']/count:.6f}" if train_count else "",
            "val_l1": f"{val_metrics['l1']:.6f}",
            "val_psnr": f"{val_metrics['psnr']:.4f}",
            "val_ssim": f"{val_metrics['ssim']:.6f}",
            "val_flicker_ratio": f"{val_metrics.get('flicker_ratio', 0.0):.4f}",
            "best_val_psnr": f"{best_score:.4f}",
        }
        _write_csv_row(csv_path, row, METRICS_HEADER, not csv_written)
        csv_written = True
        if progress:
            print(
                f"[midteacher] {event} step {step} | val L1 {val_metrics['l1']:.4f}"
                f" | PSNR {val_metrics['psnr']:.2f} | SSIM {val_metrics['ssim']:.4f}"
                f" | flicker {val_metrics.get('flicker_ratio', 0.0):.2f}x | best {best_score:.2f}"
            )

    started = time.time()
    do_validation(0, 0.0, {"total": 0.0, "l1": 0.0, "perceptual": 0.0, "temporal": 0.0}, 0, "val@0")

    running = {"total": 0.0, "l1": 0.0, "perceptual": 0.0, "temporal": 0.0}
    running_count = 0
    model.train()
    iterator = iter(train_loader)
    stopped_early = False
    for step in range(1, max_steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)

        lr = _lr_at(
            step,
            max_steps,
            float(cfg["train"]["lr"]),
            float(cfg["train"].get("min_lr_ratio", 0.1)),
            int(cfg["train"].get("warmup_steps", 0)),
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        inputs = batch["input"].to(torch_device, non_blocking=True)
        targets = batch["target"].to(torch_device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with _autocast(torch_device, cfg["train"].get("amp", "none")):
            outputs = model(inputs)
            parts = loss(outputs, targets, frame_ids=batch["frame"])
            total = parts["total"]
        if scaler is not None:
            scaler.scale(total).backward()
            if float(cfg["train"].get("grad_clip", 0.0)) > 0.0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float(cfg["train"]["grad_clip"])
                )
            scaler.step(optimizer)
            scaler.update()
        else:
            total.backward()
            if float(cfg["train"].get("grad_clip", 0.0)) > 0.0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float(cfg["train"]["grad_clip"])
                )
            optimizer.step()
        global_step = step
        for key in running:
            running[key] += float(parts[key].detach().float().cpu())
        running_count += 1
        elapsed = time.time() - started

        if progress and step % log_every == 0:
            count = max(running_count, 1)
            print(
                f"[midteacher] step {step}/{max_steps} | loss {running['total']/count:.4f}"
                f" | l1 {running['l1']/count:.4f} | perc {running['perceptual']/count:.4f}"
                f" | temp {running['temporal']/count:.4f} | lr {lr:.2e} | {elapsed:.1f}s"
            )
        if step % log_every == 0:
            row = {
                "event": "train",
                "step": step,
                "elapsed_s": f"{elapsed:.3f}",
                "lr": f"{lr:.8g}",
                "train_loss": f"{running['total']/max(running_count,1):.6f}",
                "train_l1": f"{running['l1']/max(running_count,1):.6f}",
                "train_perceptual": f"{running['perceptual']/max(running_count,1):.6f}",
                "train_temporal": f"{running['temporal']/max(running_count,1):.6f}",
                "best_val_psnr": f"{best_score:.4f}",
            }
            _write_csv_row(csv_path, row, METRICS_HEADER, not csv_written)
            csv_written = True
            running = {"total": 0.0, "l1": 0.0, "perceptual": 0.0, "temporal": 0.0}
            running_count = 0

        if val_every > 0 and step % val_every == 0:
            do_validation(step, lr, running, running_count, f"val@{step}")

        if save_every > 0 and step % save_every == 0:
            _save_checkpoint(
                actual_run_dir / "last.pth",
                _checkpoint_payload(
                    model, optimizer, cfg, step=step, best_score=best_score,
                    val_metrics=best_val, loss=loss,
                ),
            )

        if max_minutes > 0 and elapsed > max_minutes * 60.0:
            stopped_early = True
            if progress:
                print(f"[midteacher] max_minutes reached at step {step}; stopping")
            break

    elapsed = time.time() - started
    _save_checkpoint(
        actual_run_dir / "last.pth",
        _checkpoint_payload(
            model, optimizer, cfg, step=global_step, best_score=best_score,
            val_metrics=best_val, loss=loss,
        ),
    )

    # Final evaluation with the best checkpoint on every aligned frame.
    best_path = actual_run_dir / "best.pth"
    used_best = best_path.exists()
    if used_best:
        payload = torch.load(best_path, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["model"])
    else:
        best_path = actual_run_dir / "last.pth"

    data_all = collect_predictions(
        model, all_ds, torch_device, amp=cfg["train"].get("amp", "none"),
        batch_size=int(cfg["eval"].get("batch_size", 4)),
    )
    data_train = collect_predictions(
        model, train_ds, torch_device, amp=cfg["train"].get("amp", "none"),
        batch_size=int(cfg["eval"].get("batch_size", 4)),
    )
    data_val = collect_predictions(
        model, val_ds, torch_device, amp=cfg["train"].get("amp", "none"),
        batch_size=int(cfg["eval"].get("batch_size", 4)),
    )
    metrics_all = _metrics_from_tensors(data_all["pred"], data_all["target"], compute_ssim=True)
    metrics_train = _metrics_from_tensors(data_train["pred"], data_train["target"], compute_ssim=True)
    metrics_val = _metrics_from_tensors(data_val["pred"], data_val["target"], compute_ssim=True)
    for metrics, data in (
        (metrics_all, data_all),
        (metrics_train, data_train),
        (metrics_val, data_val),
    ):
        metrics["grey_leakage"] = _grey_leakage(data["pred"], data["target"], data["grey"])

    rows_per_page = int(cfg["eval"].get("rows_per_page", 6))
    grid_dir = eval_dir
    grid_paths: list[str] = []
    for name, data in (("all", data_all), ("train", data_train), ("val", data_val)):
        rows = _make_grid_rows(data)
        paths = save_grid_pages(
            rows,
            [int(v) for v in data["frames"].tolist()],
            grid_dir / f"grid_{name}",
            title=f"B4.5 mid-teacher {name}: grey | target | pred | |err| x4",
            rows_per_page=rows_per_page,
        )
        grid_paths.extend(str(path) for path in paths)

    final_metrics = {
        "run": actual_run_dir.name,
        "checkpoint": str(best_path),
        "checkpoint_kind": "best" if used_best else "last",
        "parameters": parameters,
        "steps": global_step,
        "stopped_early": stopped_early,
        "elapsed_s": elapsed,
        "device": str(torch_device),
        "perceptual": None if loss.perceptual is None else loss.perceptual.status_dict(),
        "model": model.to_config(),
        "data": {
            "driver": data_cfg["driver"],
            "target": data_cfg["target"],
            "num_frames": cache["num_frames"],
            "fps": cache["fps"],
            "resolution": list(all_ds.resolution),
            "input_frames": train_ds.input_frames,
            "input_channels": train_ds.input_channels,
            "frame_gap": train_ds.frame_gap,
            "train_frames": [int(v) for v in train_ds.indices.tolist()],
            "val_frames": [int(v) for v in val_ds.indices.tolist()],
        },
        "best": {
            "step": best_step if used_best else global_step,
            "score": best_score,
            "metric": val_metric,
            "val": best_val,
        },
        "splits": {"all": metrics_all, "train": metrics_train, "val": metrics_val},
        "grids": grid_paths,
    }
    final_row = {
        "event": "final_all",
        "step": global_step,
        "elapsed_s": f"{elapsed:.3f}",
        "lr": "0",
        "val_l1": f"{metrics_all['l1']:.6f}",
        "val_psnr": f"{metrics_all['psnr']:.4f}",
        "val_ssim": f"{metrics_all['ssim']:.6f}",
        "val_flicker_ratio": f"{metrics_all.get('flicker_ratio', 0.0):.4f}",
        "best_val_psnr": f"{best_score:.4f}",
    }
    _write_csv_row(csv_path, final_row, METRICS_HEADER, not csv_written)
    csv_written = True
    with (eval_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(final_metrics, handle, indent=2, ensure_ascii=False)

    if progress:
        print(
            f"[midteacher] final all frames | L1 {metrics_all['l1']:.4f}"
            f" | PSNR {metrics_all['psnr']:.2f} | SSIM {metrics_all['ssim']:.4f}"
            f" | flicker {metrics_all.get('flicker_ratio', 0.0):.2f}x"
        )
        print(f"[midteacher] grids: {grid_paths}")
        print(f"[midteacher] run dir: {actual_run_dir}")
    return final_metrics


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the B4.5 middle teacher")
    parser.add_argument("--config", required=True, help="YAML config path")
    parser.add_argument("--run-dir", default=None, help="exact output directory")
    parser.add_argument("--run-base", default="runs", help="parent directory for run_name")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    config = load_config(args.config)
    result = run_training(
        config,
        config_path=args.config,
        run_dir=args.run_dir,
        run_base=args.run_base,
        max_steps=args.max_steps,
        device=args.device,
        progress=not args.quiet,
    )
    print(json.dumps({k: result[k] for k in ("parameters", "steps", "elapsed_s")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
