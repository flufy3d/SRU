"""Evaluation for the NRU student model.

Standalone CLI (model-v0.md section 7)::

    python -m nru.evaluate --checkpoint runs/<run>/best.pth --split combo_test

The training entry point reuses :func:`evaluate_model` for its automatic
validation / final evaluation pass.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import Dataset, Subset

from .data import ClipDataset, SyntheticDataset, build_dataloader
from .metrics import mask_iou, psnr, ssim
from .models import StudentModel

__all__ = ["evaluate_model", "load_checkpoint_model", "main"]


def _to_u8(array: np.ndarray) -> np.ndarray:
    return np.clip(array * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)


def _error_heatmap(error: np.ndarray) -> np.ndarray:
    """(H,W) absolute error -> RGB uint8 using a fixed perceptual ramp."""
    scaled = np.clip(error / 0.10, 0.0, 1.0)
    try:
        import matplotlib

        cmap = matplotlib.colormaps["inferno"]
        rgb = (cmap(scaled)[..., :3] * 255.0 + 0.5).astype(np.uint8)
    except Exception:  # pragma: no cover - matplotlib is a dependency, but stay robust
        rgb = np.repeat((scaled * 255.0).astype(np.uint8)[..., None], 3, axis=-1)
    return rgb


def _compose_grid(
    target: np.ndarray,
    pred: np.ndarray,
    alpha: np.ndarray | None,
    label: str,
) -> Image.Image:
    """target | pred | alpha | error, with a small label strip."""
    height, width = target.shape[1:]
    target_u8 = _to_u8(np.transpose(target, (1, 2, 0)))
    pred_u8 = _to_u8(np.transpose(pred, (1, 2, 0)))
    error = np.abs(pred - target).mean(axis=0)
    error_u8 = _error_heatmap(error)
    if alpha is not None:
        a = _to_u8(alpha[0] if alpha.ndim == 3 else alpha)
        alpha_u8 = np.repeat(a[..., None], 3, axis=-1)
    else:
        alpha_u8 = np.zeros((height, width, 3), dtype=np.uint8)
    panels = [target_u8, pred_u8, alpha_u8, error_u8]
    labels = ["target", "pred", "alpha", "error"]
    bar = 18
    canvas = Image.new("RGB", (width * 4, height + bar), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    for i, panel in enumerate(panels):
        canvas.paste(Image.fromarray(panel, mode="RGB"), (i * width, bar))
        draw.text((i * width + 4, 3), f"{label} {labels[i]}", fill=(230, 230, 230))
    return canvas


def _subset(dataset: Dataset, max_samples: int | None) -> Dataset:
    if max_samples is None or int(max_samples) <= 0 or len(dataset) <= int(max_samples):
        return dataset
    count = int(max_samples)
    picks = np.linspace(0, len(dataset) - 1, count)
    indices = sorted({int(round(float(p))) for p in picks})
    return Subset(dataset, indices)


@torch.no_grad()
def evaluate_model(
    model: StudentModel,
    dataset: Dataset,
    *,
    device: torch.device | str = "cuda",
    batch_size: int = 16,
    num_workers: int = 0,
    max_samples: int | None = None,
    ssim_max_samples: int | None = 512,
    num_grids: int = 8,
    grid_dir: str | Path | None = None,
    split_name: str = "eval",
    seed: int = 0,
    progress: bool = False,
) -> dict[str, Any]:
    """Run PSNR / SSIM / mask IoU and save target|pred|alpha|error grids."""
    device = torch.device(device)
    model.eval()
    dataset = _subset(dataset, max_samples)
    loader = build_dataloader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        seed=seed,
        pin_memory=device.type == "cuda",
    )

    psnr_values: list[float] = []
    ssim_values: list[float] = []
    iou_values: list[float] = []
    grid_paths: list[str] = []
    grid_count = 0
    count = 0
    ssim_limit = len(dataset) if ssim_max_samples is None else int(ssim_max_samples)
    started = time.time()

    iterator = loader
    if progress:
        try:
            from tqdm import tqdm

            iterator = tqdm(loader, desc=f"eval {split_name}", leave=False)
        except Exception:
            pass

    for batch in iterator:
        image = batch["image"].to(device=device, dtype=torch.float32, non_blocking=True)
        mask = batch["mask"].to(device=device, dtype=torch.float32, non_blocking=True)
        motion = batch["motion"].to(device=device, dtype=torch.float32, non_blocking=True)
        velocity = batch["velocity"].to(device=device, dtype=torch.float32, non_blocking=True)
        out = model(torch.cat([motion, velocity], dim=1), resolution=image.shape[-2:])
        pred = out["image"].float().clamp(0.0, 1.0)
        alpha = out["alpha"].float().clamp(0.0, 1.0)

        pred_np = pred.cpu().numpy()
        target_np = image.cpu().numpy()
        alpha_np = alpha.cpu().numpy()
        mask_np = mask.cpu().numpy()

        psnr_values.extend(float(v) for v in psnr(pred_np, target_np))
        if count < ssim_limit:
            ssim_values.extend(float(v) for v in ssim(pred_np, target_np))

        has_mask = batch.get("has_mask")
        if has_mask is None:
            valid = np.ones(len(pred_np), dtype=bool)
        else:
            valid = has_mask.cpu().numpy().astype(bool)
        if valid.any():
            ious = mask_iou(alpha_np[valid], mask_np[valid])
            iou_values.extend(float(v) for v in ious)

        if grid_dir is not None and grid_count < num_grids:
            grid_dir_path = Path(grid_dir)
            grid_dir_path.mkdir(parents=True, exist_ok=True)
            take = min(num_grids - grid_count, len(pred_np))
            for i in range(take):
                clip_id = str(batch["clip_id"][i])
                frame = int(batch["frame"][i])
                label = f"{clip_id} f{frame}"
                grid = _compose_grid(
                    target_np[i], pred_np[i], alpha_np[i], label=label
                )
                grid_path = grid_dir_path / f"grid_{grid_count:03d}.png"
                grid.save(grid_path)
                grid_paths.append(str(grid_path))
                grid_count += 1

        count += len(pred_np)

    elapsed = time.time() - started
    result: dict[str, Any] = {
        "split": split_name,
        "num_samples": int(count),
        "resolution": list(dataset[0]["image"].shape[-2:]) if len(dataset) else None,
        "psnr": float(np.mean(psnr_values)) if psnr_values else float("nan"),
        "ssim": float(np.mean(ssim_values)) if ssim_values else None,
        "ssim_num_samples": len(ssim_values),
        "mask_iou": float(np.mean(iou_values)) if iou_values else None,
        "num_masked": len(iou_values),
        "elapsed_s": round(elapsed, 3),
        "grids": grid_paths,
    }
    return result


# ---------------------------------------------------------------------------
# Checkpoint / CLI
# ---------------------------------------------------------------------------


def _deep_merge(base: dict, override: dict) -> dict:
    result = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _default_config() -> dict:
    return {
        "run_name": "eval",
        "seed": 0,
        "data": {
            "root": "data/pool",
            "split": "combo_test",
            "resolution": 256,
            "load_mask": True,
            "batch_size": 16,
            "num_workers": 0,
            "synthetic_clips": 2,
            "synthetic_frames": 32,
        },
        "model": {},
        "eval": {
            "max_samples": None,
            "ssim_max_samples": 512,
            "num_grids": 8,
        },
    }


def load_checkpoint_model(
    checkpoint: str | Path,
    *,
    device: torch.device | str = "cpu",
    model_config: dict | None = None,
) -> tuple[StudentModel, dict, dict]:
    """Load a training checkpoint (or a raw state_dict) into a StudentModel."""
    payload = torch.load(Path(checkpoint), map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and "model" in payload and isinstance(payload["model"], dict):
        state = payload["model"]
        stored_model_config = payload.get("model_config") or {}
        config = payload.get("config") or {}
    else:
        state = payload
        stored_model_config = {}
        config = {}
    cfg = dict(model_config or stored_model_config or config.get("model") or {})
    model = StudentModel.from_config(cfg)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"checkpoint does not match model: missing={missing[:8]} unexpected={unexpected[:8]}"
        )
    model.to(device)
    model.eval()
    return model, config, payload


def _build_dataset(config: dict, args) -> tuple[Dataset, str]:
    data_cfg = config.get("data", {})
    root = Path(args.data_root or data_cfg.get("root", "data/pool"))
    split = args.split if args.split is not None else data_cfg.get("split", "combo_test")
    resolution = args.resolution or data_cfg.get("resolution", 256)
    load_mask = bool(data_cfg.get("load_mask", True))
    synthetic = bool(args.synthetic)

    if not synthetic:
        dataset = ClipDataset(root, split=split, resolution=resolution, load_mask=load_mask)
        if len(dataset) > 0:
            return dataset, str(split)
        if not data_cfg.get("synthetic_fallback", True):
            raise SystemExit(f"no clips found under {root} for split={split!r}")
        print(f"[evaluate] no real data under {root} split={split!r}; using SyntheticDataset")

    dataset = SyntheticDataset(
        split=str(split),
        resolution=resolution,
        num_clips=int(data_cfg.get("synthetic_clips", 2)),
        num_frames=int(data_cfg.get("synthetic_frames", 32)),
        seed=int(config.get("seed", 0)),
        load_mask=load_mask,
    )
    return dataset, f"synthetic/{split}"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate an NRU student checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=None, help="optional YAML config")
    parser.add_argument("--split", type=str, default=None)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--resolution", type=int, default=None)
    parser.add_argument("--out", type=Path, default=None, help="output directory (default: <checkpoint_dir>/eval_<split>)")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--num-grids", type=int, default=None)
    parser.add_argument("--synthetic", action="store_true", help="force SyntheticDataset")
    args = parser.parse_args(argv)

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    model, ckpt_config, _ = load_checkpoint_model(args.checkpoint, device=device)
    config = _default_config()
    if args.config is not None:
        import yaml

        config = _deep_merge(config, yaml.safe_load(args.config.read_text(encoding="utf-8")) or {})
    elif ckpt_config:
        config = _deep_merge(config, ckpt_config)

    dataset, split_name = _build_dataset(config, args)
    data_cfg = config.get("data", {})
    eval_cfg = config.get("eval", {})
    batch_size = args.batch_size or int(data_cfg.get("batch_size", 16))
    num_workers = args.num_workers if args.num_workers is not None else int(data_cfg.get("num_workers", 0))
    max_samples = args.max_samples if args.max_samples is not None else eval_cfg.get("max_samples")
    num_grids = args.num_grids if args.num_grids is not None else int(eval_cfg.get("num_grids", 8))

    out_dir = args.out
    if out_dir is None:
        out_dir = Path(args.checkpoint).parent / f"eval_{split_name.replace('/', '_')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    result = evaluate_model(
        model,
        dataset,
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
        max_samples=max_samples,
        ssim_max_samples=eval_cfg.get("ssim_max_samples", 512),
        num_grids=num_grids,
        grid_dir=out_dir,
        split_name=split_name,
        seed=int(config.get("seed", 0)),
        progress=True,
    )
    result["checkpoint"] = str(args.checkpoint)
    result["model"] = model.to_config()
    result["parameters"] = model.count_parameters()
    result["macs_per_pixel"] = model.macs_per_pixel()
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
