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
from .regions import REGION_INDEX, box_to_pixels, crop_resize

__all__ = ["evaluate_model", "load_checkpoint_model", "main", "FACE_SSIM_SIZE"]

# Face crops are resampled to this square size before SSIM.
FACE_SSIM_SIZE = 128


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


def _compose_face_grid(
    target: np.ndarray,
    pred: np.ndarray,
    box_px: tuple[int, int, int, int],
    label: str,
    min_side: int = 256,
) -> Image.Image:
    """Face crop: target | pred | error, upscaled so the short side >= min_side."""
    y0, y1, x0, x1 = box_px
    t = np.transpose(target[:, y0:y1, x0:x1], (1, 2, 0))
    q = np.transpose(pred[:, y0:y1, x0:x1], (1, 2, 0))
    error_u8 = _error_heatmap(np.abs(q - t).mean(axis=2))
    height, width = t.shape[:2]
    scale = max(1.0, float(min_side) / float(max(1, min(height, width))))
    out_w = max(1, int(round(width * scale)))
    out_h = max(1, int(round(height * scale)))
    panels = [
        Image.fromarray(_to_u8(t), mode="RGB").resize((out_w, out_h), Image.Resampling.BICUBIC),
        Image.fromarray(_to_u8(q), mode="RGB").resize((out_w, out_h), Image.Resampling.BICUBIC),
        Image.fromarray(error_u8, mode="RGB").resize((out_w, out_h), Image.Resampling.NEAREST),
    ]
    labels = ["target", "pred", "error (0..0.10)"]
    bar = 18
    canvas = Image.new("RGB", (out_w * 3, out_h + bar), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    for i, panel in enumerate(panels):
        canvas.paste(panel, (i * out_w, bar))
        text = f"{label} face {labels[i]}" if i == 0 else labels[i]
        draw.text((i * out_w + 4, 3), text, fill=(230, 230, 230))
    return canvas


def _crop_psnr(pred: np.ndarray, target: np.ndarray, box_px: tuple[int, int, int, int]) -> float:
    y0, y1, x0, x1 = box_px
    diff = pred[:, y0:y1, x0:x1].astype(np.float64) - target[:, y0:y1, x0:x1].astype(np.float64)
    mse = max(float(np.mean(diff * diff)), 1e-12)
    return float(10.0 * np.log10(1.0 / mse))


def _boxes_mae(
    pred: np.ndarray, target: np.ndarray, boxes: Sequence[Sequence[float]]
) -> float | None:
    """Mean |pred - target| over the union of the given normalised boxes."""
    height, width = pred.shape[-2:]
    union = np.zeros((height, width), dtype=bool)
    for box in boxes:
        px = box_to_pixels(box, height, width)
        if px is not None:
            union[px[0] : px[1], px[2] : px[3]] = True
    if not union.any():
        return None
    return float(np.abs(pred[:, union].astype(np.float64) - target[:, union].astype(np.float64)).mean())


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
    """Run PSNR / SSIM / mask IoU and save target|pred|alpha|error grids.

    When samples carry face regions (``regions`` / ``has_regions`` from
    ``regions.npz``) the result also has ``face_psnr`` / ``face_psnr_p10`` /
    ``face_ssim`` / ``head_psnr`` / ``eye_mae`` / ``mouth_mae`` and face-crop
    grids (``face_grid_XXX.png``); otherwise those keys are ``None``.
    """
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
    face_psnr_values: list[float] = []
    head_psnr_values: list[float] = []
    face_ssim_values: list[float] = []
    eye_mae_values: list[float] = []
    mouth_mae_values: list[float] = []
    face_grid_paths: list[str] = []
    face_grid_count = 0
    region_frames = 0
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

        has_regions = batch.get("has_regions")
        regions = batch.get("regions")
        if has_regions is not None and regions is not None and bool(has_regions.any()):
            regions_np = regions.cpu().numpy().astype(np.float32)
            region_valid = has_regions.cpu().numpy().astype(bool)
            height, width = pred_np.shape[-2:]
            ssim_rows: list[int] = []
            for i in np.nonzero(region_valid)[0]:
                boxes = regions_np[i]
                region_frames += 1
                face_px = box_to_pixels(boxes[REGION_INDEX["face"]], height, width)
                if face_px is not None:
                    face_psnr_values.append(_crop_psnr(pred_np[i], target_np[i], face_px))
                    if count + int(i) < ssim_limit:
                        ssim_rows.append(int(i))
                    if grid_dir is not None and face_grid_count < num_grids:
                        face_dir = Path(grid_dir)
                        face_dir.mkdir(parents=True, exist_ok=True)
                        label = f"{batch['clip_id'][i]} f{int(batch['frame'][i])}"
                        face_path = face_dir / f"face_grid_{face_grid_count:03d}.png"
                        _compose_face_grid(target_np[i], pred_np[i], face_px, label).save(face_path)
                        face_grid_paths.append(str(face_path))
                        face_grid_count += 1
                head_px = box_to_pixels(boxes[REGION_INDEX["head"]], height, width)
                if head_px is not None:
                    head_psnr_values.append(_crop_psnr(pred_np[i], target_np[i], head_px))
                eye = _boxes_mae(
                    pred_np[i], target_np[i],
                    [boxes[REGION_INDEX["eye_l"]], boxes[REGION_INDEX["eye_r"]]],
                )
                if eye is not None:
                    eye_mae_values.append(eye)
                mouth = _boxes_mae(pred_np[i], target_np[i], [boxes[REGION_INDEX["mouth"]]])
                if mouth is not None:
                    mouth_mae_values.append(mouth)
            if ssim_rows:
                rows = torch.as_tensor(ssim_rows, device=device)
                face_boxes = regions.to(device=device, dtype=torch.float32)[rows][:, REGION_INDEX["face"]]
                pred_crop = crop_resize(pred[rows], face_boxes, FACE_SSIM_SIZE).clamp(0.0, 1.0)
                target_crop = crop_resize(image[rows], face_boxes, FACE_SSIM_SIZE).clamp(0.0, 1.0)
                face_ssim_values.extend(
                    float(v) for v in ssim(pred_crop.cpu().numpy(), target_crop.cpu().numpy())
                )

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
        # Face-region metrics (None when the split has no regions.npz).
        "psnr_p10": float(np.percentile(psnr_values, 10)) if psnr_values else None,
        "num_region_frames": int(region_frames),
        "face_psnr": float(np.mean(face_psnr_values)) if face_psnr_values else None,
        "face_psnr_p10": float(np.percentile(face_psnr_values, 10)) if face_psnr_values else None,
        "face_psnr_min": float(np.min(face_psnr_values)) if face_psnr_values else None,
        "face_ssim": float(np.mean(face_ssim_values)) if face_ssim_values else None,
        "face_ssim_num_samples": len(face_ssim_values),
        "head_psnr": float(np.mean(head_psnr_values)) if head_psnr_values else None,
        "eye_mae": float(np.mean(eye_mae_values)) if eye_mae_values else None,
        "mouth_mae": float(np.mean(mouth_mae_values)) if mouth_mae_values else None,
        "face_grids": face_grid_paths,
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
