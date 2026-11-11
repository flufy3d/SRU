"""Evaluation metrics for NRU (PSNR / SSIM / mask IoU / flicker)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np


def _to_numpy(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def _channel_axis(shape: tuple[int, ...]) -> int | None:
    """Return the channel axis for a single image or a batch of images."""
    if len(shape) == 2:
        return None
    if len(shape) == 3:
        if shape[0] in (1, 3, 4) and shape[0] < shape[-1]:
            return 0
        if shape[-1] in (1, 3, 4):
            return -1
        return None
    # Batch + image.
    if shape[1] in (1, 3, 4) and shape[1] < shape[-1]:
        return 1
    if shape[-1] in (1, 3, 4):
        return -1
    return None


def psnr(pred, target, max_val: float = 1.0) -> np.ndarray:
    """Per-image PSNR. Accepts (N,C,H,W), (N,H,W,C) or grayscale."""
    pred = _to_numpy(pred).astype(np.float64)
    target = _to_numpy(target).astype(np.float64)
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch {pred.shape} vs {target.shape}")
    single = pred.ndim <= 3
    if single:
        pred, target = pred[None], target[None]
    # One PSNR per image: average squared error over channels and pixels.
    axes = tuple(range(1, pred.ndim))
    mse = np.mean((pred - target) ** 2, axis=axes)
    mse = np.maximum(mse, 1e-12)
    out = 10.0 * np.log10((max_val ** 2) / mse)
    return out[0] if single else out


def ssim(pred, target, max_val: float = 1.0) -> np.ndarray:
    """Per-image SSIM using scikit-image; expects HWC or CHW."""
    from skimage.metrics import structural_similarity as sk_ssim

    pred = _to_numpy(pred).astype(np.float64)
    target = _to_numpy(target).astype(np.float64)
    single = pred.ndim == 3
    if single:
        pred = pred[None]
        target = target[None]
    values = []
    for p, t in zip(pred, target):
        if p.shape[0] in (1, 3, 4) and p.shape[0] < p.shape[-1]:
            p = np.moveaxis(p, 0, -1)
            t = np.moveaxis(t, 0, -1)
        if p.shape[-1] == 1:
            p = p[..., 0]
            t = t[..., 0]
        values.append(sk_ssim(p, t, data_range=max_val, channel_axis=-1 if p.ndim == 3 else None))
    return np.asarray(values, dtype=np.float64)


def mask_iou(pred_mask, gt_mask, threshold: float = 0.5) -> np.ndarray:
    pred = _to_numpy(pred_mask) > threshold
    gt = _to_numpy(gt_mask) > threshold
    if pred.ndim > 2:
        pred = pred.reshape(pred.shape[0], -1)
        gt = gt.reshape(gt.shape[0], -1)
    else:
        pred = pred.reshape(1, -1)
        gt = gt.reshape(1, -1)
    inter = np.logical_and(pred, gt).sum(axis=1)
    union = np.logical_or(pred, gt).sum(axis=1)
    return inter / np.maximum(union, 1)


def temporal_flicker(frames: np.ndarray, masks: np.ndarray | None = None) -> float:
    """Mean absolute difference between consecutive predictions.

    Lower is smoother. If masks are given, only pixels inside the union mask
    are counted, which avoids penalising static background.
    """
    frames = _to_numpy(frames).astype(np.float64)
    if len(frames) < 2:
        return 0.0
    if frames.ndim == 4 and frames.shape[1] in (1, 3):
        frames = np.moveaxis(frames, 1, -1)
    diffs = np.abs(frames[1:] - frames[:-1])
    if masks is not None:
        masks = _to_numpy(masks).astype(np.float64)
        if masks.ndim == 4 and masks.shape[1] == 1:
            masks = masks[:, 0]
        w = np.maximum(masks[1:], masks[:-1])[..., None]
        denom = max(w.sum() * diffs.shape[-1], 1e-9)
        return float((diffs * w).sum() / denom)
    return float(diffs.mean())


def evaluate_arrays(pred, target, alpha=None, mask=None) -> dict:
    pred = _to_numpy(pred)
    target = _to_numpy(target)
    out = {
        "psnr": float(np.mean(psnr(pred, target))),
        "ssim": float(np.mean(ssim(pred, target))),
        "num_frames": int(pred.shape[0]) if pred.ndim == 4 else 1,
    }
    if alpha is not None and mask is not None:
        out["mask_iou"] = float(np.mean(mask_iou(alpha, mask)))
    return out


def _load_gray_dir(directory: Path, files: list[Path]) -> np.ndarray:
    from PIL import Image

    by_stem = {p.stem: p for p in sorted(directory.glob("*.png"))}
    values = []
    for f in files:
        path = by_stem.get(f.stem)
        if path is None:
            raise SystemExit(f"missing mask/alpha for {f.name}")
        values.append(np.asarray(Image.open(path).convert("L"), dtype=np.float32)[None] / 255.0)
    return np.stack(values)


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NRU metrics")
    parser.add_argument("--pred", type=Path, required=True, help="directory of predicted PNGs")
    parser.add_argument("--target", type=Path, required=True, help="directory of target PNGs")
    parser.add_argument("--alpha", type=Path, default=None, help="predicted alpha PNGs")
    parser.add_argument("--mask", type=Path, default=None, help="ground-truth mask PNGs")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    from PIL import Image

    pred_files = sorted(args.pred.glob("*.png"))
    target_files = sorted(args.target.glob("*.png"))
    if len(pred_files) != len(target_files) or not pred_files:
        raise SystemExit(f"file count mismatch: {len(pred_files)} vs {len(target_files)}")
    preds = np.stack([np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0 for p in pred_files])
    targets = np.stack([np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0 for p in target_files])
    alpha = _load_gray_dir(args.alpha, target_files) if args.alpha else None
    mask = _load_gray_dir(args.mask, target_files) if args.mask else None
    result = evaluate_arrays(preds, targets, alpha=alpha, mask=mask)
    print(json.dumps(result, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
