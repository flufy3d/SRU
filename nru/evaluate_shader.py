"""Appearance metrics for the Base Family v2 shader / M2 comparison.

Pure NumPy; reuses :mod:`nru.metrics` for PSNR/SSIM and
:mod:`nru.evaluate_geometry` for flicker/part metrics.  The goal is a
side-face-aware, face-crop-aware evaluation, not a single PSNR number.

Accepted array layouts are ``(T,3,H,W)`` or ``(T,H,W,3)`` for RGB, and
``(T,1,H,W)`` or ``(T,H,W)`` for masks.  ``regions`` is ``(T,5,4)`` in the
``nru.regions`` order (head, face, eye_l, eye_r, mouth), normalized xyxy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .evaluate_geometry import flicker_ratio, part_iou
from .metrics import mask_iou, psnr, ssim

__all__ = [
    "image_metrics",
    "face_psnr",
    "side_face_bucket",
    "summarize_sequence",
]


def _np(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64)


def _to_tchw(rgb: np.ndarray) -> np.ndarray:
    rgb = _np(rgb)
    if rgb.ndim == 3:
        rgb = rgb[None]
    if rgb.ndim != 4:
        raise ValueError(f"RGB must be (T,3,H,W) or (T,H,W,3), got {rgb.shape}")
    if rgb.shape[1] in (1, 3, 4) and rgb.shape[1] < rgb.shape[-1]:
        return rgb
    if rgb.shape[-1] in (1, 3, 4):
        return np.moveaxis(rgb, -1, 1)
    raise ValueError(f"cannot infer RGB channel axis from {rgb.shape}")


def _to_mask(mask: np.ndarray | None, shape: tuple[int, int, int]) -> np.ndarray | None:
    if mask is None:
        return None
    mask = _np(mask)
    if mask.ndim == 2:
        mask = mask[None, None]
    elif mask.ndim == 3:
        mask = mask[:, None] if mask.shape[0] == shape[0] else mask[None]
    if mask.ndim != 4:
        raise ValueError(f"mask must be (T,1,H,W) or (T,H,W), got {mask.shape}")
    if mask.shape[0] == 1 and shape[0] > 1:
        mask = np.broadcast_to(mask, (shape[0], 1, mask.shape[2], mask.shape[3]))
    if mask.shape[0] != shape[0]:
        raise ValueError(f"mask has {mask.shape[0]} frames, RGB has {shape[0]}")
    return mask


def image_metrics(
    pred,
    target,
    *,
    mask=None,
    pred_alpha=None,
    max_ssim_frames: int | None = None,
) -> dict:
    """PSNR / SSIM / mask IoU, plus character-only PSNR when a mask is given."""
    p = _to_tchw(pred)
    t = _to_tchw(target)
    if p.shape != t.shape:
        raise ValueError(f"shape mismatch {p.shape} vs {t.shape}")
    m = _to_mask(mask, p.shape)
    ps = psnr(p, t)
    ss_limit = len(p) if max_ssim_frames is None else min(len(p), int(max_ssim_frames))
    ss = ssim(p[:ss_limit], t[:ss_limit])
    out = {
        "frames": int(len(p)),
        "psnr": float(np.mean(ps)),
        "psnr_p10": float(np.percentile(ps, 10)),
        "ssim": float(np.mean(ss)) if len(ss) else float("nan"),
        "ssim_frames": int(len(ss)),
    }
    if pred_alpha is not None and m is not None:
        pa = _to_mask(pred_alpha, p.shape)
        out["mask_iou"] = float(np.mean(mask_iou(pa, m)))
    if m is not None:
        # Character-only PSNR: error over mask>0.5, averaged over covered pixels.
        mse = ((p - t) ** 2).mean(axis=1, keepdims=True)
        covered = m > 0.5
        if covered.any():
            out["char_psnr"] = float(
                10.0 * np.log10(1.0 / max(float(mse[covered].mean()), 1e-12))
            )
        else:
            out["char_psnr"] = float("nan")
    return out


def _crop_box(regions: np.ndarray, index: int, pad: float = 0.25) -> tuple[int, int, int, int]:
    box = np.asarray(regions[index], dtype=np.float64).reshape(-1)[:4]
    x0, y0, x1, y1 = box
    w = max(x1 - x0, 1e-6)
    h = max(y1 - y0, 1e-6)
    x0 -= pad * w
    x1 += pad * w
    y0 -= pad * h
    y1 += pad * h
    return x0, y0, x1, y1


def face_psnr(
    pred,
    target,
    regions,
    *,
    pad: float = 0.25,
    min_px: int = 8,
) -> dict:
    """Face-crop PSNR/SSIM using the ``face`` box (index 1)."""
    p = _to_tchw(pred)
    t = _to_tchw(target)
    reg = _np(regions)
    if reg.ndim == 2:
        reg = reg[None]
    if reg.shape[0] != len(p):
        raise ValueError(f"regions {reg.shape} vs frames {len(p)}")
    height, width = p.shape[-2:]
    ps, ss, used = [], [], 0
    for i in range(len(p)):
        x0, y0, x1, y1 = _crop_box(reg, i, pad)
        x0 = int(np.clip(np.floor(x0 * width), 0, width - 1))
        x1 = int(np.clip(np.ceil(x1 * width), x0 + 1, width))
        y0 = int(np.clip(np.floor(y0 * height), 0, height - 1))
        y1 = int(np.clip(np.ceil(y1 * height), y0 + 1, height))
        if (x1 - x0) < min_px or (y1 - y0) < min_px:
            continue
        ps.append(float(psnr(p[i : i + 1, :, y0:y1, x0:x1], t[i : i + 1, :, y0:y1, x0:x1])[0]))
        ss.append(float(ssim(p[i : i + 1, :, y0:y1, x0:x1], t[i : i + 1, :, y0:y1, x0:x1])[0]))
        used += 1
    return {
        "face_frames": used,
        "face_psnr": float(np.mean(ps)) if ps else float("nan"),
        "face_psnr_p10": float(np.percentile(ps, 10)) if ps else float("nan"),
        "face_ssim": float(np.mean(ss)) if ss else float("nan"),
    }


def side_face_bucket(control7, *, threshold: float = 0.5) -> np.ndarray:
    c = _np(control7)
    if c.ndim != 2 or c.shape[1] < 3:
        raise ValueError("control7 must be (T,>=3)")
    return np.abs(c[:, 0]) >= float(threshold)


def _bucket_metrics(
    p: np.ndarray,
    t: np.ndarray,
    indices: np.ndarray,
    *,
    max_ssim_frames: int | None = None,
) -> dict:
    if indices.sum() == 0:
        return {"frames": 0, "psnr": float("nan"), "ssim": float("nan")}
    return image_metrics(
        p[indices],
        t[indices],
        max_ssim_frames=max_ssim_frames,
    )


def summarize_sequence(
    pred,
    target,
    *,
    mask=None,
    pred_alpha=None,
    regions=None,
    control7=None,
    part_pred=None,
    part_target=None,
    side_threshold: float = 0.5,
    max_ssim_frames: int | None = 128,
) -> dict:
    """Full M2-style summary: all / front / side, face crop, parts, flicker."""
    p = _to_tchw(pred)
    t = _to_tchw(target)
    out = {
        "all": image_metrics(
            p,
            t,
            mask=mask,
            pred_alpha=pred_alpha,
            max_ssim_frames=max_ssim_frames,
        )
    }
    if regions is not None:
        out.update(face_psnr(p, t, regions))
    if control7 is not None:
        side = side_face_bucket(control7, threshold=side_threshold)
        out["side_frames"] = int(side.sum())
        out["front_frames"] = int((~side).sum())
        out["side"] = _bucket_metrics(p, t, side, max_ssim_frames=max_ssim_frames)
        out["front"] = _bucket_metrics(p, t, ~side, max_ssim_frames=max_ssim_frames)
    if part_pred is not None and part_target is not None:
        mean, per = part_iou(part_pred, part_target)
        out["part_iou_mean"] = mean
        out["part_iou"] = {str(k): v for k, v in per.items()}
    if mask is not None:
        m = _to_mask(mask, p.shape)
        out["flicker"] = flicker_ratio(p[:, :1] * m, t[:, :1] * m)
    return out


def _load(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Appearance metrics for Base Family v2")
    parser.add_argument("--pred", type=Path, required=True, help="npz with pred/target/mask/regions/control7")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--side-threshold", type=float, default=0.5)
    args = parser.parse_args(argv)
    data = _load(args.pred)
    if "pred" not in data or "target" not in data:
        raise SystemExit("npz must contain 'pred' and 'target'")
    result = summarize_sequence(
        data["pred"],
        data["target"],
        mask=data.get("mask"),
        pred_alpha=data.get("pred_alpha"),
        regions=data.get("regions"),
        control7=data.get("control7"),
        part_pred=data.get("part_pred"),
        part_target=data.get("part_target"),
        side_threshold=args.side_threshold,
    )
    text = json.dumps(result, indent=2, ensure_ascii=False)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
