"""Colour and morphology helpers for automatic part segmentation.

All colour thresholds are expressed in CIE Lab (D65).  The H3 footage has a
strong underwater blue cast, so the rules rely on the *relative* position of
parts in Lab (skin is warm/neutral, navy is dark and blue, cream is light and
neutral) rather than on absolute RGB values.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage import color as skcolor
from skimage import morphology as skmorph


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """``uint8/float`` RGB in [0,1] -> float32 Lab."""
    rgb = np.asarray(rgb, dtype=np.float32)
    if rgb.max() > 1.5:
        rgb = rgb / 255.0
    return skcolor.rgb2lab(rgb).astype(np.float32)


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _band(x: np.ndarray, low: float, high: float, soft: float = 1.0) -> np.ndarray:
    """Soft membership of ``low <= x <= high`` with ``soft`` ramp width."""
    return smoothstep(low - soft, low + soft, x) * (
        1.0 - smoothstep(high - soft, high + soft, x)
    )


def skin_score(lab: np.ndarray) -> np.ndarray:
    """Warm/neutral skin under blue ambient light."""
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    return _band(L, 34.0, 88.0, 4.0) * _band(a, 0.8, 22.0, 0.9) * _band(
        b, -16.5, 22.0, 1.4
    )


def cream_score(lab: np.ndarray) -> np.ndarray:
    """White/cream cloth and headband ruffle (light, low chroma, blue-ish)."""
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    return _band(L, 38.0, 96.0, 4.0) * _band(a, -6.0, 4.0, 1.1) * _band(
        b, -25.0, -2.0, 2.0
    )


def navy_score(lab: np.ndarray) -> np.ndarray:
    """Dark navy hair / navy cloth.  Warm-red bias separates it from cyan
    ambient shadows on white cloth (which have ``a < 0``)."""
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    dark = 1.0 - smoothstep(32.0, 50.0, L)
    blue = (1.0 - smoothstep(-16.0, -10.0, b)) * (
        1.0 - smoothstep(-6.0, 0.0, b)
    )
    warm = smoothstep(-2.0, 1.5, a)
    return np.clip(dark * blue * warm, 0.0, 1.0)


def hair_highlight_score(lab: np.ndarray) -> np.ndarray:
    """Cyan/blue specular streaks inside dark hair."""
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    return _band(L, 38.0, 72.0, 4.0) * _band(a, -8.0, 4.0, 1.0) * _band(
        b, -40.0, -18.0, 2.0
    )


def tan_score(lab: np.ndarray) -> np.ndarray:
    """Gold/tan headband trim and small accessories."""
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    return _band(L, 32.0, 80.0, 4.0) * _band(a, 2.0, 18.0, 1.5) * _band(
        b, 2.0, 30.0, 2.0
    )


def clean_mask(
    mask: np.ndarray,
    *,
    min_pixels: int = 0,
    closing: int = 1,
    opening: int = 0,
    fill: bool = False,
    keep_largest: bool = False,
) -> np.ndarray:
    """Small deterministic boolean cleanup."""
    out = np.asarray(mask, dtype=bool).copy()
    if opening > 0:
        out = ndi.binary_opening(out, iterations=int(opening))
    if closing > 0:
        out = ndi.binary_closing(out, iterations=int(closing))
    if fill:
        out = ndi.binary_fill_holes(out)
    if keep_largest and out.any():
        labels, count = ndi.label(out)
        if count > 1:
            sizes = ndi.sum(out, labels, range(1, count + 1))
            out = labels == (1 + int(np.argmax(sizes)))
    if min_pixels > 0 and out.any():
        labels, count = ndi.label(out)
        sizes = ndi.sum(out, labels, range(1, count + 1))
        keep = np.zeros_like(out)
        for index, size in enumerate(sizes, start=1):
            if size >= min_pixels:
                keep |= labels == index
        out = keep
    return out


def convex_hull_full(mask: np.ndarray) -> np.ndarray:
    """Convex hull returned at the original image size."""
    if not mask.any():
        return mask.copy()
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    r0, r1 = np.where(rows)[0][[0, -1]]
    c0, c1 = np.where(cols)[0][[0, -1]]
    hull = skmorph.convex_hull_image(mask[r0 : r1 + 1, c0 : c1 + 1])
    out = np.zeros_like(mask, dtype=bool)
    out[r0 : r1 + 1, c0 : c1 + 1] = hull
    return out


def soft_dilate(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    return ndi.binary_dilation(mask, iterations=int(iterations))


def soft_erode(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    return ndi.binary_erosion(mask, iterations=int(iterations))


def boundary(mask: np.ndarray, width: int = 1) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    if width <= 0:
        return np.zeros_like(mask)
    inner = ndi.binary_erosion(mask, iterations=int(width))
    outer = ndi.binary_dilation(mask, iterations=int(width))
    return outer & ~inner


def bbox_of(mask: np.ndarray, pad: int = 0) -> tuple[int, int, int, int] | None:
    """Return ``(x0, y0, x1, y1)`` inclusive-exclusive, or ``None``."""
    if not mask.any():
        return None
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    y0, y1 = np.where(rows)[0][[0, -1]]
    x0, x1 = np.where(cols)[0][[0, -1]]
    h, w = mask.shape
    return (
        max(0, int(x0) - pad),
        max(0, int(y0) - pad),
        min(w, int(x1) + 1 + pad),
        min(h, int(y1) + 1 + pad),
    )


def area_fraction(mask: np.ndarray) -> float:
    return float(np.asarray(mask, dtype=bool).mean())


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(a, b).sum() / union)


def dice(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    denom = a.sum() + b.sum()
    if denom == 0:
        return 1.0
    return float(2.0 * np.logical_and(a, b).sum() / denom)
