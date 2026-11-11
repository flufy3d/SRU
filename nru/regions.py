"""Face-region helpers shared by the dataset, losses, evaluation and tools.

``regions.npz`` (optional, one per clip) stores float32 ``(T, 4)`` arrays named
``head``, ``face``, ``eye_l``, ``eye_r`` and ``mouth``.  Each row is a box
``[x0, y0, x1, y1]`` in normalised image coordinates (0..1, x right, y down,
top-left origin).  Boxes may slightly exceed ``[0, 1]`` on disk and are clamped
on load.  Everything here uses the fixed order ``REGION_NAMES``.

A pixel ``(i, j)`` belongs to a box when its centre ``((j + .5) / W,
(i + .5) / H)`` lies inside it, so an all-zero box (clip without regions, or a
region that is not visible) selects no pixel at all.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

__all__ = [
    "REGION_NAMES",
    "REGION_INDEX",
    "NUM_REGIONS",
    "load_regions_file",
    "parse_box",
    "pad_boxes",
    "box_mask",
    "box_to_pixels",
    "box_is_valid",
    "region_weight_map",
    "crop_resize",
    "ssim_torch",
]

REGION_NAMES: tuple[str, ...] = ("head", "face", "eye_l", "eye_r", "mouth")
REGION_INDEX: dict[str, int] = {name: i for i, name in enumerate(REGION_NAMES)}
NUM_REGIONS = len(REGION_NAMES)

# A box narrower than this (normalised units) is treated as "not present".
_MIN_BOX = 1e-6


# ---------------------------------------------------------------------------
# Files / parsing
# ---------------------------------------------------------------------------


def load_regions_file(path: str | Path, num_frames: int | None = None) -> np.ndarray:
    """Read ``regions.npz`` -> float32 ``(T, 5, 4)`` clamped to ``[0, 1]``.

    Missing region names are filled with zero boxes.  Raises ``ValueError`` on a
    malformed file (wrong shape, non-finite values, wrong frame count).
    """
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        arrays: dict[str, np.ndarray] = {}
        for name in REGION_NAMES:
            if name in data:
                arrays[name] = np.asarray(data[name], dtype=np.float32)
    if not arrays:
        raise ValueError(f"{path}: none of {REGION_NAMES} present")
    length = None
    for name, array in arrays.items():
        if array.ndim != 2 or array.shape[1] != 4:
            raise ValueError(f"{path}: '{name}' must be (T,4), got {array.shape}")
        if length is None:
            length = len(array)
        elif len(array) != length:
            raise ValueError(f"{path}: region arrays have different lengths")
        if not np.isfinite(array).all():
            raise ValueError(f"{path}: '{name}' contains NaN/Inf")
    assert length is not None
    if num_frames is not None and length != int(num_frames):
        raise ValueError(f"{path}: {length} region rows != {num_frames} frames")
    out = np.zeros((length, NUM_REGIONS, 4), dtype=np.float32)
    for name, array in arrays.items():
        out[:, REGION_INDEX[name]] = array
    np.clip(out, 0.0, 1.0, out=out)
    return out


def parse_box(text: str | Sequence[float]) -> np.ndarray:
    """``"x0,y0,x1,y1"`` (normalised) -> float32 ``(4,)`` clamped to ``[0, 1]``."""
    if isinstance(text, str):
        parts = [p for p in text.replace(";", ",").split(",") if p.strip()]
    else:
        parts = list(text)
    if len(parts) != 4:
        raise ValueError(f"expected x0,y0,x1,y1, got {text!r}")
    box = np.clip(np.asarray([float(p) for p in parts], dtype=np.float32), 0.0, 1.0)
    if not (box[2] > box[0] and box[3] > box[1]):
        raise ValueError(f"empty box {text!r}")
    return box


def box_is_valid(box: Sequence[float]) -> bool:
    return bool(box[2] - box[0] > _MIN_BOX and box[3] - box[1] > _MIN_BOX)


def box_to_pixels(box: Sequence[float], height: int, width: int) -> tuple[int, int, int, int] | None:
    """Normalised box -> integer pixel slice ``(y0, y1, x0, x1)`` (end exclusive).

    Uses the same pixel-centre rule as :func:`box_mask`.  Returns ``None`` when
    the box is empty / selects no pixel.
    """
    x0, y0, x1, y1 = (float(np.clip(v, 0.0, 1.0)) for v in box)
    if not (x1 - x0 > _MIN_BOX and y1 - y0 > _MIN_BOX):
        return None
    px0 = int(np.ceil(x0 * width - 0.5))
    px1 = int(np.floor(x1 * width - 0.5)) + 1
    py0 = int(np.ceil(y0 * height - 0.5))
    py1 = int(np.floor(y1 * height - 0.5)) + 1
    px0, px1 = max(0, px0), min(width, px1)
    py0, py1 = max(0, py0), min(height, py1)
    if px1 <= px0 or py1 <= py0:
        return None
    return py0, py1, px0, px1


# ---------------------------------------------------------------------------
# Torch helpers
# ---------------------------------------------------------------------------


def pad_boxes(boxes: torch.Tensor, pad: float) -> torch.Tensor:
    """Grow ``(..., 4)`` boxes by ``pad`` x box size on every side (clamped).

    Empty boxes stay empty.
    """
    if pad == 0.0:
        return boxes
    w = (boxes[..., 2] - boxes[..., 0]).clamp_min(0.0)
    h = (boxes[..., 3] - boxes[..., 1]).clamp_min(0.0)
    padded = torch.stack(
        [
            boxes[..., 0] - pad * w,
            boxes[..., 1] - pad * h,
            boxes[..., 2] + pad * w,
            boxes[..., 3] + pad * h,
        ],
        dim=-1,
    ).clamp(0.0, 1.0)
    return padded


def box_mask(boxes: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """``(B, 4)`` normalised boxes -> bool ``(B, H, W)`` pixel-centre masks."""
    boxes = boxes.float()
    xs = (torch.arange(width, device=boxes.device, dtype=torch.float32) + 0.5) / float(width)
    ys = (torch.arange(height, device=boxes.device, dtype=torch.float32) + 0.5) / float(height)
    nonempty = ((boxes[:, 2] - boxes[:, 0]) > _MIN_BOX) & ((boxes[:, 3] - boxes[:, 1]) > _MIN_BOX)
    in_x = (xs[None] >= boxes[:, 0:1]) & (xs[None] <= boxes[:, 2:3])
    in_y = (ys[None] >= boxes[:, 1:2]) & (ys[None] <= boxes[:, 3:4])
    return in_y[:, :, None] & in_x[:, None, :] & nonempty[:, None, None]


def region_weight_map(
    regions: torch.Tensor,
    has_regions: torch.Tensor | None,
    height: int,
    width: int,
    *,
    face_weight: float = 1.0,
    eye_weight: float = 1.0,
    mouth_weight: float = 1.0,
    region_pad: float = 0.25,
) -> torch.Tensor:
    """Per-pixel loss weights ``(B, 1, H, W)``.

    ``w = max(1, face_weight in face box, eye_weight in padded eye boxes,
    mouth_weight in padded mouth box)``.  A weight below 1 lowers the region
    instead (``w`` is the max over the *applicable* weights, 1 elsewhere).
    Samples with ``has_regions == False`` get ``w = 1`` everywhere.
    """
    if regions.ndim != 3 or regions.shape[1:] != (NUM_REGIONS, 4):
        raise ValueError(f"regions must be (B,{NUM_REGIONS},4), got {tuple(regions.shape)}")
    regions = regions.float().clamp(0.0, 1.0)
    batch = regions.shape[0]
    face = box_mask(regions[:, REGION_INDEX["face"]], height, width)
    eye_l = box_mask(pad_boxes(regions[:, REGION_INDEX["eye_l"]], region_pad), height, width)
    eye_r = box_mask(pad_boxes(regions[:, REGION_INDEX["eye_r"]], region_pad), height, width)
    mouth = box_mask(pad_boxes(regions[:, REGION_INDEX["mouth"]], region_pad), height, width)

    neg = torch.full((batch, height, width), -float("inf"), device=regions.device)
    candidates = torch.stack(
        [
            torch.where(face, torch.full_like(neg, float(face_weight)), neg),
            torch.where(eye_l | eye_r, torch.full_like(neg, float(eye_weight)), neg),
            torch.where(mouth, torch.full_like(neg, float(mouth_weight)), neg),
        ],
        dim=0,
    ).amax(dim=0)
    weight = torch.where(torch.isfinite(candidates), candidates, torch.ones_like(candidates))
    if has_regions is not None:
        valid = has_regions.to(device=weight.device, dtype=torch.bool).reshape(batch, 1, 1)
        weight = torch.where(valid, weight, torch.ones_like(weight))
    return weight[:, None]


def _resample_matrix(lo: torch.Tensor, hi: torch.Tensor, in_size: int, out_size: int, antialias: bool) -> torch.Tensor:
    """Row-normalised 1-D resampling matrices ``(B, out_size, in_size)``.

    ``lo`` / ``hi`` are the box edges in *pixel* units (pixel ``i`` covers
    ``[i, i + 1)``).  Tent filter; widened when minifying (``antialias``).
    """
    device = lo.device
    span = (hi - lo).clamp_min(1e-3)
    step = span / float(out_size)
    centres = lo[:, None] + (torch.arange(out_size, device=device, dtype=torch.float32)[None] + 0.5) * step[:, None]
    pixels = torch.arange(in_size, device=device, dtype=torch.float32) + 0.5
    support = step.clamp_min(1.0) if antialias else torch.ones_like(step)
    dist = (centres[:, :, None] - pixels[None, None, :]).abs() / support[:, None, None]
    weight = (1.0 - dist).clamp_min(0.0)
    # Border replicate: a sample centre outside the image snaps to the edge pixel.
    total = weight.sum(dim=-1, keepdim=True)
    nearest = (centres - 0.5).round().clamp(0, in_size - 1).long()
    fallback = F.one_hot(nearest, in_size).to(weight.dtype)
    weight = torch.where(total > 1e-6, weight / total.clamp_min(1e-6), fallback)
    return weight


def crop_resize(
    images: torch.Tensor,
    boxes: torch.Tensor,
    size: int | Sequence[int] = 128,
    antialias: bool = True,
) -> torch.Tensor:
    """Crop one normalised box per sample and resample it to ``size``.

    ``images`` ``(B, C, H, W)``, ``boxes`` ``(B, 4)`` -> ``(B, C, h, w)``.
    Separable bilinear (tent) resampling implemented with two matmuls, so the
    backward pass is deterministic on CUDA (unlike ``F.grid_sample``) and it is
    differentiable w.r.t. ``images``.
    """
    if isinstance(size, int):
        out_h = out_w = int(size)
    else:
        out_h, out_w = int(size[0]), int(size[1])
    _, _, height, width = images.shape
    boxes = boxes.to(device=images.device, dtype=torch.float32).clamp(0.0, 1.0)
    wx = _resample_matrix(boxes[:, 0] * width, boxes[:, 2] * width, width, out_w, antialias)
    wy = _resample_matrix(boxes[:, 1] * height, boxes[:, 3] * height, height, out_h, antialias)
    wx = wx.to(images.dtype)
    wy = wy.to(images.dtype)
    rows = torch.matmul(wy[:, None], images)  # (B,C,h,W)
    return torch.matmul(rows, wx[:, None].transpose(-1, -2))  # (B,C,h,w)


def _gaussian_window(size: int, sigma: float, device, dtype) -> torch.Tensor:
    coords = torch.arange(size, device=device, dtype=dtype) - (size - 1) / 2.0
    g = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    return g / g.sum()


def ssim_torch(
    pred: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
    max_val: float = 1.0,
) -> torch.Tensor:
    """Per-sample mean SSIM ``(B,)`` with a gaussian window (valid padding).

    Pure torch (separable conv2d), differentiable and deterministic.
    """
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch {tuple(pred.shape)} vs {tuple(target.shape)}")
    pred = pred.float()
    target = target.float()
    batch, channels, height, width = pred.shape
    window_size = int(min(window_size, height, width))
    g = _gaussian_window(window_size, sigma, pred.device, pred.dtype)
    kernel_x = g.view(1, 1, 1, window_size).expand(channels, 1, 1, window_size).contiguous()
    kernel_y = g.view(1, 1, window_size, 1).expand(channels, 1, window_size, 1).contiguous()

    def blur(x: torch.Tensor) -> torch.Tensor:
        x = F.conv2d(x, kernel_x, groups=channels)
        return F.conv2d(x, kernel_y, groups=channels)

    c1 = (0.01 * max_val) ** 2
    c2 = (0.03 * max_val) ** 2
    mu_p = blur(pred)
    mu_t = blur(target)
    var_p = blur(pred * pred) - mu_p * mu_p
    var_t = blur(target * target) - mu_t * mu_t
    cov = blur(pred * target) - mu_p * mu_t
    ssim_map = ((2.0 * mu_p * mu_t + c1) * (2.0 * cov + c2)) / (
        (mu_p * mu_p + mu_t * mu_t + c1) * (var_p + var_t + c2)
    )
    return ssim_map.reshape(batch, -1).mean(dim=1)
