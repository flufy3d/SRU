"""Block-floating-point INT8 activations for the pixel decoder.

The decoder is the dominant pure-INT8 error source when every activation uses
one scale per channel: the face/edge pixels and the background differ by more
than an order of magnitude, so a static per-channel grid is either coarse in
the background or clips the face.

This module defines a pure-INT8 alternative:

* every activation value is an ``int8`` mantissa;
* one scale is shared by a **channel group** inside an **8x8 spatial tile**;
* the scale is chosen from a stored quarter-octave table (so a 256-entry LUT
  bank can implement SiLU/sigmoid for every scale);
* the convolution is still ``int8 x int8 -> int32`` per group, then the group
  accumulators are combined in ``int64``/``float64``.  No INT16 activation,
  table or weight exists.

The public functions are shared by the exporter, the NumPy reference and the
PyTorch integer simulation so all three use exactly the same grids.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from .reference_int import INT8_MAX, INT8_MIN, round_away

__all__ = [
    "BLOCK_GROUPS",
    "BLOCK_TILE",
    "BLOCK_EXPONENTS",
    "BLOCK_STEP",
    "group_size",
    "group_base_from_channel_max",
    "scale_table",
    "block_quantize",
    "block_quantize_torch",
    "expand_scale",
    "build_silu_bank",
    "build_sigmoid_bank",
]

BLOCK_GROUPS = 8
BLOCK_TILE = 8
BLOCK_EXPONENTS = 32
BLOCK_STEP = 0.25  # quarter octave: 2**(-e/4), <= 1.19x the exact scale


def group_size(channels: int, groups: int) -> int:
    if groups <= 0 or channels % groups:
        raise ValueError(f"channels {channels} is not divisible by groups {groups}")
    return channels // groups


def group_base_from_channel_max(
    channel_max: Sequence[float], channels: int, groups: int
) -> np.ndarray:
    """Per-group base scale from per-channel max-abs calibration statistics.

    ``base[g] = max(channel_max in g) / 127``.  It is an upper bound for every
    tile in the group, so the exponent table never clips a calibrated value.
    """
    values = np.asarray(channel_max, dtype=np.float64).reshape(-1)
    if values.size != channels:
        raise ValueError(f"channel_max has {values.size} values, expected {channels}")
    per = group_size(channels, groups)
    base = values.reshape(groups, per).max(axis=1) / float(INT8_MAX)
    return np.maximum(base, 1e-8)


def scale_table(
    base: Sequence[float], exponents: int = BLOCK_EXPONENTS, step: float = BLOCK_STEP
) -> np.ndarray:
    """``(G, E)`` float64 scale table ``base[g] * 2**(-e*step)``."""
    values = np.asarray(base, dtype=np.float64).reshape(-1)
    exps = np.arange(int(exponents), dtype=np.float64)
    return values[:, None] * np.exp2(-exps[None, :] * float(step))


def _tile_max_abs(x: np.ndarray, groups: int, tile: int) -> np.ndarray:
    """``(B, G, ty, tx)`` max-abs per channel group and spatial tile."""
    batch, channels, height, width = x.shape
    per = group_size(channels, groups)
    pad_h = (-height) % tile
    pad_w = (-width) % tile
    if pad_h or pad_w:
        x = np.pad(x, ((0, 0), (0, 0), (0, pad_h), (0, pad_w)))
    hp, wp = x.shape[-2:]
    t = np.abs(x).reshape(batch, groups, per, hp // tile, tile, wp // tile, tile)
    t = t.transpose(0, 1, 3, 5, 2, 4, 6).reshape(
        batch, groups, hp // tile, wp // tile, per * tile * tile
    )
    return t.max(axis=-1)


def _select_exponents(max_abs: np.ndarray, table: np.ndarray) -> np.ndarray:
    """First exponent whose scale covers ``max_abs``; last one if none does."""
    qmax = float(INT8_MAX)
    # (B, G, ty, tx, E).  ``fit`` is True for e=0..e_max (largest scale to
    # smallest); we want the *smallest* scale that still covers the tile, i.e.
    # the last True, not the first.
    fit = max_abs[..., None] <= (table[None, :, None, None, :] * qmax)
    count = fit.sum(axis=-1)
    return np.where(count > 0, count - 1, table.shape[1] - 1).astype(np.int64)


def block_quantize(
    x: np.ndarray,
    table: np.ndarray,
    groups: int,
    tile: int,
    *,
    qmin: int = INT8_MIN,
    qmax: int = INT8_MAX,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize ``(B,C,H,W)`` float64 to group/tile INT8.

    Returns ``(q, e)`` where ``q`` is int64 in ``[qmin, qmax]`` and ``e`` is the
    int64 exponent (``B,G,ty,tx``).  The scale of a value is
    ``table[g, e]``; callers can use :func:`expand_scale` to broadcast it.
    """
    table = np.asarray(table, dtype=np.float64)
    batch, channels, height, width = x.shape
    per = group_size(channels, groups)
    max_abs = _tile_max_abs(x, groups, tile)
    e = _select_exponents(max_abs, table)
    table_b = np.broadcast_to(
        table[None, :, None, None, :], e.shape + (table.shape[1],)
    )
    scale = np.take_along_axis(table_b, e[..., None], axis=-1)[..., 0]
    scale_px = expand_scale(scale, tile, height, width, per, channels)
    q = np.clip(round_away(x / scale_px), qmin, qmax).astype(np.int64)
    return q, e


def expand_scale(
    scale: np.ndarray,
    tile: int,
    height: int,
    width: int,
    per: int,
    channels: int,
) -> np.ndarray:
    """Broadcast ``(B,G,ty,tx)`` scales to ``(B,C,H,W)`` float64."""
    scale = np.asarray(scale, dtype=np.float64)
    out = np.repeat(scale, per, axis=1)
    out = np.repeat(out, tile, axis=2)
    out = np.repeat(out, tile, axis=3)
    return out[:, :channels, :height, :width]


def build_silu_bank(
    table: np.ndarray, *, qmax: int = INT8_MAX
) -> np.ndarray:
    """``(G,E,256)`` INT8 SiLU bank indexed by ``q + 127``.

    The output uses the same scale as the input (``|SiLU(x)| <= |x|`` for the
    range used here), so the next layer can reuse the exponent.
    """
    table = np.asarray(table, dtype=np.float64)
    q = np.arange(INT8_MIN, INT8_MAX + 1, dtype=np.int64)
    bank = np.zeros((table.shape[0], table.shape[1], 256), dtype=np.int8)
    for g in range(table.shape[0]):
        for e in range(table.shape[1]):
            s = float(table[g, e])
            x = q.astype(np.float64) * s
            y = x / (1.0 + np.exp(-x))
            values = np.clip(round_away(y / s), -qmax, qmax).astype(np.int8)
            bank[g, e, :255] = values
            bank[g, e, 255] = values[-1]
    return bank


def build_sigmoid_bank(table: np.ndarray) -> np.ndarray:
    """``(C,E,256)`` uint8 sigmoid bank indexed by ``q + 127``."""
    table = np.asarray(table, dtype=np.float64)
    q = np.arange(INT8_MIN, INT8_MAX + 1, dtype=np.int64)
    bank = np.zeros((table.shape[0], table.shape[1], 256), dtype=np.uint8)
    for c in range(table.shape[0]):
        for e in range(table.shape[1]):
            s = float(table[c, e])
            x = q.astype(np.float64) * s
            y = 1.0 / (1.0 + np.exp(-x))
            values = np.clip(round_away(y * 255.0), 0, 255).astype(np.uint8)
            bank[c, e, :255] = values
            bank[c, e, 255] = values[-1]
    return bank


# ---------------------------------------------------------------------------
# Torch mirror (used by the QAT fake forward and the integer simulation)
# ---------------------------------------------------------------------------


def _tile_max_abs_torch(x, groups: int, tile: int):
    import torch
    import torch.nn.functional as F

    batch, channels, height, width = x.shape
    per = group_size(channels, groups)
    pad_h = (-height) % tile
    pad_w = (-width) % tile
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h))
    hp, wp = x.shape[-2:]
    t = x.abs().reshape(batch, groups, per, hp // tile, tile, wp // tile, tile)
    t = t.permute(0, 1, 3, 5, 2, 4, 6).reshape(
        batch, groups, hp // tile, wp // tile, per * tile * tile
    )
    return t.max(dim=-1).values


def block_quantize_torch(
    x,
    table,
    groups: int,
    tile: int,
    *,
    qmin: int = INT8_MIN,
    qmax: int = INT8_MAX,
):
    """Torch mirror of :func:`block_quantize` (float64, exact)."""
    import torch

    table = torch.as_tensor(table, dtype=torch.float64, device=x.device)
    batch, channels, height, width = x.shape
    max_abs = _tile_max_abs_torch(x.to(torch.float64), groups, tile)
    fit = max_abs[..., None] <= table[None, :, None, None, :] * float(qmax)
    count = fit.sum(dim=-1)
    e = torch.where(count > 0, count - 1, torch.full_like(count, table.shape[1] - 1))
    g_idx = torch.arange(groups, device=x.device)[None, :, None, None].expand_as(e)
    scale = table[g_idx, e]
    per = group_size(channels, groups)
    scale = scale.repeat_interleave(per, dim=1)
    scale = scale.repeat_interleave(tile, dim=2).repeat_interleave(tile, dim=3)
    scale = scale[:, :channels, :height, :width]
    q = torch.clamp(
        torch.sign(x.to(torch.float64) / scale)
        * torch.floor(torch.abs(x.to(torch.float64) / scale) + 0.5),
        qmin,
        qmax,
    ).to(torch.int64)
    return q, e
