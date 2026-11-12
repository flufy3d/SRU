"""Pure-NumPy INT8 reference implementation of the A3 quantized student.

Everything after the float input is integer arithmetic:

* weights   : symmetric INT8, per-output-channel scale ``s_w[o]``
* activation: symmetric INT8, per-tensor scale ``s_x``
* bias      : INT32, ``bias_q = round_away(bias / (s_x * s_w))``
* accumulate: INT32 (INT64 is used for the multiply+shift that cannot fit,
              and for coordinate bookkeeping; the MAC itself is INT32)
* requantize: ``y_q = clamp(round_away(acc * M / 2**S), -127, 127)``
* rounding  : half away from zero, implemented in this module and reused by
              ``nru.quantize`` / ``nru.quantized_torch``

The public entry point is :class:`Int8Reference`.  ``nru/quantized_torch.py``
implements exactly the same integer program with PyTorch tensors, and
``tests/test_int_reference.py`` asserts ``max_abs_diff == 0`` on every
intermediate tensor.

Layouts
-------
* motion / velocity: ``(B, 18)`` float32 in, quantized immediately.
* feature tables: ``(C, Ht, Wt)`` INT8.
* pixel tensors: ``(B, C, H, W)`` integer.
* optional per-frame expression layer (``dyn_basis``): INT8 coefficients
  ``(B, K)`` blend the INT8 basis ``(K, C, D, D)`` into an INT8 ``(B, C, D, D)``
  table once per frame; it is fetched bilinearly at window-local Q12
  coordinates, multiplied by a Q12 border taper and added to the character
  features before FiLM.
* final image: ``(B, 3, H, W)`` uint8 / float32 in ``[0, 1]``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

__all__ = [
    "Int8Reference",
    "load_int8",
    "round_away",
    "round_away_div",
    "round_away_shift",
    "make_multiplier",
    "quantize_symmetric",
    "base_grid_q12",
    "upsample_coords_q12",
]

# Fixed-point conventions -----------------------------------------------------
COORD_BITS = 16
COORD_ONE = 1 << COORD_BITS          # 4096 == 1.0 in normalised grid space
BILINEAR_BITS = 16                   # Q16 interpolation weights (INT16/int32)
SIGMOID_LEVELS = 255                 # alpha / RGB are 8-bit unsigned
DYN_TAPER_GAIN = 10                  # border taper slope of the dyn window
INT8_MIN = -127
INT8_MAX = 127


# ---------------------------------------------------------------------------
# Rounding helpers (shared by quantize.py)
# ---------------------------------------------------------------------------


def round_away(x) -> np.ndarray:
    """Round half away from zero (NumPy's ``round`` is half-to-even)."""
    arr = np.asarray(x, dtype=np.float64)
    magnitude = np.floor(np.abs(arr) + 0.5)
    return np.where(arr < 0.0, -magnitude, magnitude)


def round_away_div(num, den: int) -> np.ndarray:
    """Integer ``round(num / den)`` with ties away from zero (``den > 0``)."""
    if den <= 0:
        raise ValueError(f"denominator must be positive, got {den}")
    arr = np.asarray(num, dtype=np.int64)
    sign = np.where(arr < 0, -1, 1)
    magnitude = (np.abs(arr) + (den // 2)) // den
    return (sign * magnitude).astype(np.int64)


def round_away_shift(num, shift) -> np.ndarray:
    """Arithmetic ``round_away(num / 2**shift)`` for int64 values.

    ``shift`` may be a scalar or an array broadcastable to ``num``.
    """
    arr = np.asarray(num, dtype=np.int64)
    sh = np.asarray(shift, dtype=np.int64)
    if sh.ndim == 0 and int(sh) == 0:
        return arr.copy()
    sh_safe = np.maximum(sh, 1)
    half = np.left_shift(np.int64(1), sh_safe - 1)
    magnitude = np.right_shift(np.abs(arr) + half, sh_safe)
    out = np.where(arr < 0, -magnitude, magnitude)
    return np.where(sh == 0, arr, out).astype(np.int64)


def make_multiplier(scale: float, max_m: int = (1 << 31) - 1, max_shift: int = 62) -> tuple[int, int]:
    """Return ``(M, S)`` with ``M / 2**S ~= scale`` and ``M < 2**31``.

    ``S`` is the largest shift for which the rounded multiplier still fits in a
    signed 32-bit integer, exactly as frozen in ``docs/spec/a3-quantization.md``.
    """
    scale = float(scale)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"scale must be finite and positive, got {scale!r}")
    if scale >= max_m:
        raise ValueError(f"scale {scale} cannot be represented as M/2**S with M < 2**31")

    shift = int(math.floor(math.log2(max_m / scale)))
    shift = max(0, min(shift, max_shift))
    multiplier = int(round_away(scale * float(2**shift)))

    while multiplier > max_m and shift > 0:
        shift -= 1
        multiplier = int(round_away(scale * float(2**shift)))
    while shift < max_shift:
        candidate = int(round_away(scale * float(2 ** (shift + 1))))
        if candidate > max_m:
            break
        shift += 1
        multiplier = candidate

    if multiplier <= 0:
        multiplier = 1
    return multiplier, shift


def quantize_symmetric(values, scale: float, qmin: int = INT8_MIN, qmax: int = INT8_MAX) -> np.ndarray:
    """``clamp(round_away(values / scale))`` as int64."""
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"scale must be finite and positive, got {scale!r}")
    q = round_away(np.asarray(values, dtype=np.float64) / float(scale))
    return np.clip(q, qmin, qmax).astype(np.int64)


# ---------------------------------------------------------------------------
# Fixed-point geometry
# ---------------------------------------------------------------------------


def _linspace_q12(size: int) -> np.ndarray:
    """``linspace(-1, 1, size)`` in Q12, rounded half away from zero."""
    if size <= 1:
        return np.zeros(max(size, 0), dtype=np.int64)
    index = np.arange(size, dtype=np.int64)
    numerator = (2 * index - (size - 1)) * COORD_ONE
    return round_away_div(numerator, size - 1)


def base_grid_q12(height: int, width: int) -> np.ndarray:
    """``(H, W, 2)`` normalised base grid in Q12 (x, y), align_corners=True."""
    xs = _linspace_q12(width)
    ys = _linspace_q12(height)
    gx = np.broadcast_to(xs[None, :], (height, width))
    gy = np.broadcast_to(ys[:, None], (height, width))
    return np.stack([gx, gy], axis=-1).astype(np.int64)


def upsample_coords_q12(out_size: int, in_size: int) -> np.ndarray:
    """Source coordinates for ``F.interpolate(..., align_corners=True)``, Q12.

    Out pixel ``j`` maps to source coordinate ``j * (in_size - 1) / (out_size - 1)``.
    """
    if out_size <= 1 or in_size <= 1:
        return np.zeros(max(out_size, 0), dtype=np.int64)
    index = np.arange(out_size, dtype=np.int64)
    numerator = index * (in_size - 1) * COORD_ONE
    return round_away_div(numerator, out_size - 1)


# ---------------------------------------------------------------------------
# Parameter loading
# ---------------------------------------------------------------------------


def load_int8(path: str | Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load ``int8.npz`` and return ``(params, model_config)``."""
    with np.load(Path(path), allow_pickle=False) as archive:
        params = {name: archive[name] for name in archive.files}
    config_json = params.pop("config_json", None)
    if config_json is None:
        raise ValueError(f"{path}: missing config_json")
    config = json.loads(str(np.asarray(config_json).item()))
    return params, config


# ---------------------------------------------------------------------------
# Reference model
# ---------------------------------------------------------------------------


class Int8Reference:
    """Layer-by-layer NumPy implementation of the quantized student."""

    def __init__(
        self,
        params: Mapping[str, np.ndarray],
        config: Mapping[str, Any],
        *,
        check_overflow: bool = False,
    ):
        self.p = {str(k): np.asarray(v) for k, v in params.items()}
        if "coord_bits" not in self.p:
            raise ValueError(
                "legacy int8.npz without coord_bits (exported with Q12); re-export"
                " with the current nru.quantize before evaluating"
            )
        stored_bits = int(np.asarray(self.p["coord_bits"]).reshape(()))
        if stored_bits != COORD_BITS:
            raise ValueError(
                f"int8.npz was exported with coord_bits={stored_bits}, but this "
                f"build uses COORD_BITS={COORD_BITS}; re-export or pin the build"
            )
        self.config = dict(config)
        self.check_overflow = bool(check_overflow)
        self.channels = int(self.config.get("channels", 16))
        self.z_dim = int(self.config.get("z_dim", 16))
        self.warp_grid = int(self.config.get("warp_grid", 16))
        self.warp_scale = float(self.config.get("warp_scale", 0.15))
        self._base_cache: dict[tuple[int, int], np.ndarray] = {}
        self._coord_cache: dict[tuple[int, int], np.ndarray] = {}
        self.dyn_basis = int(self.config.get("dyn_basis", 0) or 0)
        self.dyn_dynamic = bool(int(np.asarray(self.p.get("char.dyn.dynamic", 0)).reshape(())))
        self._dyn_basis_cache: np.ndarray | None = None
        self._dyn_basis_shape: tuple[int, ...] = ()

    # -- small accessors -------------------------------------------------
    def _scalar(self, key: str) -> float:
        return float(np.asarray(self.p[key]).reshape(()))

    def _int(self, key: str) -> int:
        return int(np.asarray(self.p[key]).reshape(()))

    # -- arithmetic ------------------------------------------------------
    def _check_acc(self, acc: np.ndarray, name: str) -> None:
        """Confirm the INT64 reference accumulator would fit INT32."""
        if not self.check_overflow:
            return
        bound = int(np.abs(acc).max(initial=0))
        if bound >= 1 << 31:
            raise OverflowError(f"{name}: accumulator reaches {bound}, exceeds INT32")

    def _requant(
        self,
        acc: np.ndarray,
        multiplier: np.ndarray,
        shift: np.ndarray,
        qmax: int = INT8_MAX,
    ) -> np.ndarray:
        """Per-output-channel fixed-point requantization to the layer grid."""
        m = np.asarray(multiplier, dtype=np.int64)
        s = np.asarray(shift, dtype=np.int64)
        if acc.ndim == 4:
            m = m.reshape(1, -1, 1, 1)
            s = s.reshape(1, -1, 1, 1)
        product = acc.astype(np.int64) * m
        out = round_away_shift(product, s)
        return np.clip(out, -qmax, qmax).astype(np.int64)

    def _linear(self, x_q: np.ndarray, key: str) -> np.ndarray:
        weight = np.asarray(self.p[f"{key}.wq"], dtype=np.int64)
        bias = np.asarray(self.p[f"{key}.bq"], dtype=np.int64)
        acc = x_q.astype(np.int64) @ weight.T + bias
        self._check_acc(acc, key)
        qmax = int(np.asarray(self.p.get(f"{key}.qmax", INT8_MAX)).reshape(()))
        return self._requant(acc, self.p[f"{key}.M"], self.p[f"{key}.S"], qmax)

    def _conv1x1(self, feat_q: np.ndarray, key: str) -> np.ndarray:
        weight = np.asarray(self.p[f"{key}.wq"], dtype=np.int64)
        bias = np.asarray(self.p[f"{key}.bq"], dtype=np.int64)
        batch, channels, height, width = feat_q.shape
        flat = np.transpose(feat_q, (0, 2, 3, 1)).reshape(-1, channels)
        acc = flat.astype(np.int64) @ weight.T + bias
        self._check_acc(acc, key)
        acc = acc.reshape(batch, height, width, weight.shape[0])
        acc = np.transpose(acc, (0, 3, 1, 2))
        qmax = int(np.asarray(self.p.get(f"{key}.qmax", INT8_MAX)).reshape(()))
        return self._requant(acc, self.p[f"{key}.M"], self.p[f"{key}.S"], qmax)

    def _lookup(self, x_q: np.ndarray, lut_key: str) -> np.ndarray:
        """LUT; 256 entries (INT8) or 65536 entries (INT16), optional per channel."""
        lut = np.asarray(self.p[lut_key], dtype=np.int64)
        if lut.ndim == 1 and lut.size > 256:
            index = np.clip(x_q, -32767, 32767) + 32767
            return lut[index]
        index = np.clip(x_q, INT8_MIN, INT8_MAX) + 127
        if lut.ndim == 1:
            return lut[index]
        channel = np.arange(lut.shape[0]).reshape((1, -1) + (1,) * (x_q.ndim - 2))
        return lut[channel, index]

    def _silu(self, x_q: np.ndarray, lut_key: str) -> np.ndarray:
        return self._lookup(x_q, lut_key)

    def _sigmoid(self, x_q: np.ndarray, lut_key: str) -> np.ndarray:
        return self._lookup(x_q, lut_key)

    # -- bilinear sampling ----------------------------------------------
    def _base_grid(self, height: int, width: int) -> np.ndarray:
        key = (height, width)
        grid = self._base_cache.get(key)
        if grid is None:
            grid = base_grid_q12(height, width)
            self._base_cache[key] = grid
        return grid

    def _upsample_coords(self, out_size: int, in_size: int) -> np.ndarray:
        key = (out_size, in_size)
        coords = self._coord_cache.get(key)
        if coords is None:
            coords = upsample_coords_q12(out_size, in_size)
            self._coord_cache[key] = coords
        return coords

    @staticmethod
    def _source_index(gx: np.ndarray, gy: np.ndarray, table_h: int, table_w: int):
        """Normalised Q12 grid -> source index / corner weights (border clamp)."""
        gx = np.clip(gx, -COORD_ONE, COORD_ONE)
        gy = np.clip(gy, -COORD_ONE, COORD_ONE)
        # align_corners=True: ix = (gx + 1) * (Wt - 1) / 2, kept in Q12.
        ix = np.right_shift((gx + COORD_ONE) * (table_w - 1), 1)
        iy = np.right_shift((gy + COORD_ONE) * (table_h - 1), 1)
        return Int8Reference._pixel_index(ix, iy, table_h, table_w)

    @staticmethod
    def _pixel_index(ix: np.ndarray, iy: np.ndarray, table_h: int, table_w: int):
        """Q12 source pixel coordinates -> corners / fx / fy (border clamp)."""
        ix = np.clip(ix, 0, (table_w - 1) * COORD_ONE)
        iy = np.clip(iy, 0, (table_h - 1) * COORD_ONE)
        x0 = np.right_shift(ix, COORD_BITS)
        y0 = np.right_shift(iy, COORD_BITS)
        x0 = np.clip(x0, 0, table_w - 1)
        y0 = np.clip(y0, 0, table_h - 1)
        fx = ix - (x0 * COORD_ONE)
        fy = iy - (y0 * COORD_ONE)
        x1 = np.minimum(x0 + 1, table_w - 1)
        y1 = np.minimum(y0 + 1, table_h - 1)
        return x0, x1, y0, y1, fx, fy

    @staticmethod
    def _interpolate_corners(v00, v01, v10, v11, fx, fy) -> np.ndarray:
        fx = fx[:, None]
        fy = fy[:, None]
        wx0 = COORD_ONE - fx
        wy0 = COORD_ONE - fy
        h0 = round_away_shift(v00 * wx0 + v01 * fx, BILINEAR_BITS)
        h1 = round_away_shift(v10 * wx0 + v11 * fx, BILINEAR_BITS)
        return round_away_shift(h0 * wy0 + h1 * fy, BILINEAR_BITS)

    def _gather_shared(self, table: np.ndarray, y0, x0) -> np.ndarray:
        channels = table.shape[0]
        shape = (x0.shape[0], channels) + x0.shape[1:]
        out = np.empty(shape, dtype=np.int64)
        for channel in range(channels):
            out[:, channel] = table[channel][y0, x0]
        return out

    def _gather_batch(self, values: np.ndarray, y0, x0) -> np.ndarray:
        batch, channels = values.shape[0], values.shape[1]
        shape = (batch, channels) + x0.shape[1:]
        out = np.empty(shape, dtype=np.int64)
        batch_index = np.arange(batch)[:, None, None]
        for channel in range(channels):
            out[:, channel] = values[:, channel][batch_index, y0, x0]
        return out

    def _sample_table(self, table_q: np.ndarray, gx, gy) -> np.ndarray:
        table_h, table_w = table_q.shape[1], table_q.shape[2]
        x0, x1, y0, y1, fx, fy = self._source_index(gx, gy, table_h, table_w)
        table = table_q.astype(np.int64)
        v00 = self._gather_shared(table, y0, x0)
        v01 = self._gather_shared(table, y0, x1)
        v10 = self._gather_shared(table, y1, x0)
        v11 = self._gather_shared(table, y1, x1)
        return self._interpolate_corners(v00, v01, v10, v11, fx, fy)

    def _upsample_warp(self, warp_q: np.ndarray, height: int, width: int) -> np.ndarray:
        grid = warp_q.shape[-1]
        ux = self._upsample_coords(width, grid).astype(np.int64)[None, None, :]
        uy = self._upsample_coords(height, grid).astype(np.int64)[None, :, None]
        batch = warp_q.shape[0]
        gx = np.broadcast_to(ux, (batch, height, width))
        gy = np.broadcast_to(uy, (batch, height, width))
        x0, x1, y0, y1, fx, fy = self._pixel_index(gx, gy, grid, grid)
        values = warp_q.astype(np.int64)
        v00 = self._gather_batch(values, y0, x0)
        v01 = self._gather_batch(values, y0, x1)
        v10 = self._gather_batch(values, y1, x0)
        v11 = self._gather_batch(values, y1, x1)
        return self._interpolate_corners(v00, v01, v10, v11, fx, fy)

    # -- per-frame expression layer (dyn) -------------------------------
    def _dyn_blend(self, dyn_q: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """Blend the INT8 basis with INT8 coefficients -> INT8 ``(B, C, D, D)``.

        ``acc[b, c, y, x] = sum_k dyn_q[b, k] * basis_q[k, c, y, x]`` (INT32,
        ``K`` MACs per texel), requantized per channel ``c``.

        With ``char.dyn.dynamic`` the requantize scale is derived per frame and
        channel from ``max|acc|``; the max is returned so the aligned add can
        use the same per-frame scale.
        """
        basis = self._dyn_basis_cache
        if basis is None:
            basis = np.asarray(self.p["char.dyn.basis.q"], dtype=np.int64)
            self._dyn_basis_shape = basis.shape
            basis = np.ascontiguousarray(basis.reshape(basis.shape[0], -1))
            self._dyn_basis_cache = basis
        _, channels, size_h, size_w = self._dyn_basis_shape
        acc = dyn_q.astype(np.int64) @ basis
        self._check_acc(acc, "char.dyn.blend")
        acc = acc.reshape(dyn_q.shape[0], channels, size_h, size_w)
        if self.dyn_dynamic:
            acc_max = np.abs(acc).max(axis=(2, 3))
            self._check_acc(acc_max, "char.dyn.blend.max")
            shift = self._int("char.dyn.blend_shift")
            qmax = int(np.asarray(self.p.get("char.dyn.blend_qmax", INT8_MAX)).reshape(()))
            safe = np.maximum(acc_max, 1)
            numerator = np.full_like(safe, qmax * (1 << shift))
            # Positive numerator/denominator: (n + d//2)//d == round-half-up.
            multiplier = (numerator + safe // 2) // safe
            multiplier = np.where(acc_max > 0, multiplier, 0)
            out = round_away_shift(acc * multiplier[:, :, None, None], shift)
            return np.clip(out, -qmax, qmax).astype(np.int64), acc_max
        return self._requant(acc, self.p["char.dyn.blend_M"], self.p["char.dyn.blend_S"]), None

    def _dyn_local(self, gx: np.ndarray, gy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Q12 character grid -> Q12 window-local coordinates ``(g - c) / half``."""
        center = np.asarray(self.p["char.dyn.center_q12"], dtype=np.int64)
        inv_m = np.asarray(self.p["char.dyn.inv_half_m"], dtype=np.int64)
        inv_s = np.asarray(self.p["char.dyn.inv_half_s"], dtype=np.int64)
        lx = round_away_shift((gx - center[0]) * inv_m[0], int(inv_s[0]))
        ly = round_away_shift((gy - center[1]) * inv_m[1], int(inv_s[1]))
        return lx, ly

    @staticmethod
    def _dyn_taper(lx: np.ndarray, ly: np.ndarray) -> np.ndarray:
        """Q12 border taper ``clamp((1 - |l|) * 10, 0, 1)`` (x times y)."""
        tx = np.clip((COORD_ONE - np.abs(lx)) * DYN_TAPER_GAIN, 0, COORD_ONE)
        ty = np.clip((COORD_ONE - np.abs(ly)) * DYN_TAPER_GAIN, 0, COORD_ONE)
        return round_away_shift(tx * ty, COORD_BITS)

    def _sample_batch_table(self, table_q: np.ndarray, gx, gy) -> np.ndarray:
        """Bilinear fetch from a per-frame ``(B, C, Ht, Wt)`` INT8 table.

        Coordinates are clamped to the table; the caller multiplies by the
        taper, which is exactly zero wherever ``|local| >= 1``, so the result
        equals ``grid_sample(padding_mode="zeros")`` times the taper.
        """
        table_h, table_w = table_q.shape[2], table_q.shape[3]
        x0, x1, y0, y1, fx, fy = self._source_index(gx, gy, table_h, table_w)
        values = table_q.astype(np.int64)
        v00 = self._gather_batch(values, y0, x0)
        v01 = self._gather_batch(values, y0, x1)
        v10 = self._gather_batch(values, y1, x0)
        v11 = self._gather_batch(values, y1, x1)
        return self._interpolate_corners(v00, v01, v10, v11, fx, fy)

    def _dyn_add(
        self,
        feat_q: np.ndarray,
        dyn_feat_q: np.ndarray,
        taper: np.ndarray,
        acc_max: np.ndarray | None = None,
    ) -> np.ndarray:
        """``feat + dyn_feat * taper`` with scale alignment -> INT8.

        ``dyn_feat_q * taper`` is INT8 x Q12 (INT32).  Both terms are brought to
        the output scale with per-channel multipliers sharing one shift.  With a
        dynamic table scale the dyn term's multiplier depends on the per-frame
        ``max|acc|`` returned by :meth:`_dyn_blend`.
        """
        m1 = np.asarray(self.p["char.dyn.add_M1"], dtype=np.int64).reshape(1, -1, 1, 1)
        tapered = dyn_feat_q.astype(np.int64) * taper[:, None]
        self._check_acc(tapered, "char.dyn.taper")
        feat_qmax = int(np.asarray(self.p.get("char.feat_sum.qmax", INT8_MAX)).reshape(()))
        if self.dyn_dynamic:
            if acc_max is None:
                raise RuntimeError("dynamic dyn table requires the blend max")
            base = np.asarray(self.p["char.dyn.add_M2"], dtype=np.int64).reshape(
                1, -1, 1, 1
            )
            norm_shift = self._int("char.dyn.add_norm_shift")
            m2 = round_away_shift(
                acc_max[:, :, None, None] * base, norm_shift
            )
            shift = self._int("char.dyn.add_S")
            # The aligned add is a requantize combine (not a MAC); its
            # intermediate is INT64, like the acc*M product above.
            acc = feat_q.astype(np.int64) * m1 + tapered * m2
            out = round_away_shift(acc, shift)
            return np.clip(out, -feat_qmax, feat_qmax).astype(np.int64)
        m2 = np.asarray(self.p["char.dyn.add_M2"], dtype=np.int64).reshape(1, -1, 1, 1)
        shift = np.asarray(self.p["char.dyn.add_S"], dtype=np.int64).reshape(1, -1, 1, 1)
        acc = feat_q.astype(np.int64) * m1 + tapered * m2
        out = round_away_shift(acc, shift)
        return np.clip(out, INT8_MIN, INT8_MAX).astype(np.int64)

    # -- FiLM ------------------------------------------------------------
    def _film(self, feat_q: np.ndarray, z_q: np.ndarray, prefix: str) -> np.ndarray:
        channels = self.channels
        gamma_beta = self._linear(z_q, f"{prefix}.film")
        gamma_q = gamma_beta[:, :channels]
        beta_q = gamma_beta[:, channels:]
        gain = self._lookup(gamma_q, f"{prefix}.film.gamma_lut")
        beta_m = np.asarray(self.p[f"{prefix}.film.beta_m"], dtype=np.int64)
        beta_s = np.asarray(self.p[f"{prefix}.film.beta_s"], dtype=np.int64)
        if beta_m.ndim:
            beta_m = beta_m.reshape(1, -1)
            beta_s = beta_s.reshape(1, -1)
        beta = round_away_shift(beta_q.astype(np.int64) * beta_m, beta_s)
        acc = feat_q.astype(np.int64) * gain[:, :, None, None] + beta[:, :, None, None]
        self._check_acc(acc, f"{prefix}.film")
        act_qmax = int(
            np.asarray(self.p.get(f"{prefix}.film.act_qmax", INT8_MAX)).reshape(())
        )
        return self._requant(
            acc,
            self.p[f"{prefix}.film.act_M"],
            self.p[f"{prefix}.film.act_S"],
            act_qmax,
        )

    # -- forward ---------------------------------------------------------
    def forward(
        self,
        motion: np.ndarray,
        velocity: np.ndarray,
        resolution: Sequence[int] | None = None,
        collect: bool = False,
    ) -> dict[str, Any]:
        motion = np.asarray(motion, dtype=np.float32)
        velocity = np.asarray(velocity, dtype=np.float32)
        expected_input = int(self.config.get("input_dim", 36))
        if motion.ndim != 2 or motion.shape[1] * 2 != expected_input:
            raise ValueError(
                f"expected motion (B,{expected_input // 2}), got {motion.shape}"
            )
        if velocity.shape != motion.shape:
            raise ValueError(f"velocity shape {velocity.shape} != motion {motion.shape}")
        if resolution is None:
            resolution = self.config.get("resolution", (256, 256))
        if isinstance(resolution, (int, np.integer)):
            height = width = int(resolution)
        else:
            height, width = int(resolution[0]), int(resolution[1])
        batch = motion.shape[0]
        layers: dict[str, np.ndarray] = {}

        # --- FrameNet ---------------------------------------------------
        input_scale = np.asarray(self.p["frame.input_scale"], dtype=np.float64)
        input_qmax = int(np.asarray(self.p.get("frame.input_qmax", INT8_MAX)).reshape(()))
        x = np.concatenate([motion, velocity], axis=1)
        if input_scale.ndim == 0:
            x_q = quantize_symmetric(
                x,
                float(input_scale),
                qmin=-input_qmax,
                qmax=input_qmax,
            )
        else:
            if input_scale.shape != (x.shape[1],):
                raise ValueError(
                    f"frame.input_scale has shape {input_scale.shape}, expected ({x.shape[1]},)"
                )
            x_q = np.clip(
                round_away(x / input_scale[None, :]), -input_qmax, input_qmax
            ).astype(np.int64)
        if collect:
            layers["frame.input_q"] = x_q.copy()

        h = self._linear(x_q, "frame.trunk0")
        if collect:
            layers["frame.trunk0.q"] = h.copy()
        h = self._silu(h, "frame.silu0.lut")
        if collect:
            layers["frame.silu0.q"] = h.copy()
        h = self._linear(h, "frame.trunk2")
        if collect:
            layers["frame.trunk2.q"] = h.copy()
        h = self._silu(h, "frame.silu1.lut")
        if collect:
            layers["frame.silu1.q"] = h.copy()

        z_q = self._linear(h, "frame.z")
        char_warp_q = self._linear(h, "frame.char_warp")
        scene_warp_q = self._linear(h, "frame.scene_warp")
        warp_shape = (batch, 2, self.warp_grid, self.warp_grid)
        char_warp_q = char_warp_q.reshape(warp_shape)
        scene_warp_q = scene_warp_q.reshape(warp_shape)
        if collect:
            layers["frame.z.q"] = z_q.copy()
            layers["frame.char_warp.q"] = char_warp_q.copy()
            layers["frame.scene_warp.q"] = scene_warp_q.copy()
        dyn_table_q = None
        dyn_max = None
        if self.dyn_basis:
            dyn_q = self._linear(h, "frame.dyn")
            dyn_table_q, dyn_max = self._dyn_blend(dyn_q)
            if collect:
                layers["frame.dyn.q"] = dyn_q.copy()
                layers["char.dyn_table.q"] = dyn_table_q.copy()
                if dyn_max is not None:
                    layers["char.dyn_table.max.q"] = dyn_max.copy()

        base = self._base_grid(height, width)

        def render(name: str, warp_q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            table_q = np.asarray(self.p[f"{name}.table.q"], dtype=np.int64)
            up_q = self._upsample_warp(warp_q, height, width)
            warp_m = np.asarray(self.p[f"warp.{name}.m"], dtype=np.int64)
            warp_s = np.asarray(self.p[f"warp.{name}.s"], dtype=np.int64)
            if warp_m.ndim:
                warp_m = warp_m.reshape(1, -1, 1, 1)
                warp_s = warp_s.reshape(1, -1, 1, 1)
            offset_q12 = round_away_shift(up_q * warp_m, warp_s)
            gx = base[None, :, :, 0] + offset_q12[:, 0]
            gy = base[None, :, :, 1] + offset_q12[:, 1]
            feat_q = self._sample_table(table_q, gx, gy)
            if collect:
                layers[f"{name}.warp_up.q"] = up_q.copy()
                layers[f"{name}.offset_q12.q"] = offset_q12.copy()
                layers[f"{name}.grid_q12.q"] = np.stack([gx, gy], axis=-1).copy()
                layers[f"{name}.feat.q"] = feat_q.copy()
            if name == "char" and dyn_table_q is not None:
                lx, ly = self._dyn_local(gx, gy)
                taper = self._dyn_taper(lx, ly)
                dyn_feat_q = self._sample_batch_table(dyn_table_q, lx, ly)
                feat_q = self._dyn_add(feat_q, dyn_feat_q, taper, dyn_max)
                if collect:
                    layers["char.dyn_local_q12.q"] = np.stack([lx, ly], axis=-1).copy()
                    layers["char.dyn_taper.q"] = taper.copy()
                    layers["char.dyn_feat.q"] = dyn_feat_q.copy()
                    layers["char.feat_sum.q"] = feat_q.copy()
            film_q = self._film(feat_q, z_q, name)
            if collect:
                layers[f"{name}.film.q"] = film_q.copy()

            h0 = self._conv1x1(film_q, f"{name}.conv0")
            if collect:
                layers[f"{name}.conv0.q"] = h0.copy()
            h0 = self._silu(h0, f"{name}.silu0.lut")
            if collect:
                layers[f"{name}.silu0.q"] = h0.copy()
            h1 = self._conv1x1(h0, f"{name}.conv2")
            if collect:
                layers[f"{name}.conv2.q"] = h1.copy()
            h1 = self._silu(h1, f"{name}.silu1.lut")
            if collect:
                layers[f"{name}.silu1.q"] = h1.copy()
            logits = self._conv1x1(h1, f"{name}.conv4")
            if collect:
                layers[f"{name}.conv4.q"] = logits.copy()
            probs = self._sigmoid(logits, f"{name}.sigmoid.lut")
            if collect:
                layers[f"{name}.sigmoid.q"] = probs.copy()
            return logits, probs

        _, char_probs = render("char", char_warp_q)
        _, scene_probs = render("scene", scene_warp_q)

        char_rgb_q = char_probs[:, :3]
        alpha_q = char_probs[:, 3:4]
        alpha = alpha_q.astype(np.int64)
        image_q = round_away_div(
            alpha * char_rgb_q.astype(np.int64)
            + (SIGMOID_LEVELS - alpha) * scene_probs.astype(np.int64),
            SIGMOID_LEVELS,
        )
        image_q = np.clip(image_q, 0, 255).astype(np.uint8)
        if collect:
            layers["char_rgb.q"] = char_rgb_q.copy()
            layers["scene_rgb.q"] = scene_probs.copy()
            layers["alpha.q"] = alpha_q.copy()
            layers["image.q"] = image_q.copy()

        result: dict[str, Any] = {
            "image_q": image_q,
            "alpha_q": alpha_q.astype(np.uint8),
            "image": image_q.astype(np.float32) / 255.0,
            "alpha": alpha_q.astype(np.float32) / 255.0,
            "char_rgb": char_probs[:, :3].astype(np.float32) / 255.0,
            "scene_rgb": scene_probs.astype(np.float32) / 255.0,
        }
        if collect:
            result["layers"] = layers
        return result
