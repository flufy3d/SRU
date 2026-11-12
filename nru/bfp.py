"""Shared-exponent INT8 integer program for the student ("bfp" format).

Why this exists
---------------
The per-tensor / per-channel INT8 program in :mod:`nru.reference_int` rounds
to an 8-bit grid at *every* stage (upsampled warp, sampled feature, feature
sum, FiLM, pre-activation, post-activation).  On the true-512 student that
costs 3.4 dB.  Measured on the train hold-out, three of those stages carry
almost the whole loss and none of them is a multiplier operand:

* the upsampled warp was rounded back to the INT8 node grid at every pixel
  (the character warp spans +-98 px, so the displacement field became a
  0.77 px staircase);
* FiLM gain/beta were INT8 activations;
* pre-activations were rounded to INT8 before the SiLU/sigmoid LUT.

This module keeps what the hardware cares about -- INT8 weights, INT8 feature
tables, INT8 x INT8 multiplies, INT32 accumulators -- and removes the
avoidable roundings:

* **Coordinates** stay fixed point.  Warp nodes are converted to Q16 offsets
  once per frame and upsampled in Q16 (no staircase).
* **FiLM is folded into the first decoder layer once per frame**
  (``W' = W*diag(gain)``, ``b' = b + W@beta``), re-quantized per frame to INT8
  rows.  The per-pixel FiLM multiply and its rounding disappear.
* **Activations are INT8 mantissas with a shared power-of-two exponent per
  channel group and pixel** (the RGBE idea).  A layer is ``G`` INT8 x INT8
  group accumulators combined by left shifts -- no extra multipliers, no
  floating point, no spatial tile buffer.  Post-SiLU mantissas are unsigned.
* **Pre-activations are never stored**: the INT32 accumulator is scaled to a
  fixed-point value that indexes the SiLU / sigmoid LUT directly.
* **Weights of the two static decoder layers share exponents the same way**:
  one static power-of-two exponent per (output channel, input group), so a
  group of small weights is not rounded on the grid of the row's largest one.
  The static exponent is added to the activation exponent of the same group
  accumulator -- still one shift per group, still INT8 mantissas.

``frame_bits`` selects the precision of the *per-frame* path (FrameNet
activations and the conv0 master weights): 8 keeps every FrameNet activation a
single byte; 16 uses 16-bit activations there.  FrameNet is 0.014 % of the
frame's multiply-accumulates, and an INT8 x INT16 product is two INT8 x INT8
products on the same multiplier, so 16 changes no per-pixel resource.  It is
nevertheless *not* single-byte INT8 and is reported as such.

Everything after the float->integer input conversion is integer arithmetic
(int64 containers; ``check_overflow`` asserts the INT32 accumulator contract).
:mod:`nru.bfp_torch` implements the same program independently in PyTorch and
``tests/test_bfp.py`` asserts ``max_abs_diff == 0`` on every intermediate.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .reference_int import (
    COORD_BITS,
    COORD_ONE,
    DYN_TAPER_GAIN,
    INT8_MAX,
    SIGMOID_LEVELS,
    base_grid_q12,
    make_multiplier,
    round_away,
    round_away_div,
    round_away_shift,
    upsample_coords_q12,
)

__all__ = [
    "BFP_FORMAT",
    "BfpReference",
    "bfp_thresholds",
    "build_params",
    "collect_stats",
    "default_cfg",
    "derive_scales",
    "export_bfp",
    "is_bfp",
    "main",
]

BFP_FORMAT = "bfp8-v1"

# Fixed-point conventions (all powers of two; see the module docstring).
FR = 8           # fractional bits of the conv0 input F (unit u_in[c] * 2**-FR)
PB = 10          # decoder pre/post activation unit 2**-PB
GB = 12          # FiLM gain unit 2**-GB
BB = 8           # FiLM beta unit u_in[c] * 2**-BB
PBF = 12         # FrameNet pre/post activation unit 2**-PBF
ACT_LIMIT = 8    # SiLU / sigmoid LUTs cover [-8, 8)
IN_SHIFT = 24    # shift of the char feature-sum alignment
EB = 8           # extra fractional bits while the folded conv0 bias is added
DYN_BLEND_SHIFT = 23
GAIN_BOUND = 16.0  # |1 + gamma| assumed below this when sizing the row shift

LIM = ACT_LIMIT << PB            # decoder LUT half range (index units)
LIMF = ACT_LIMIT << PBF          # FrameNet LUT half range
SILU_MIN = 0.2784645427610738    # -min(SiLU)
LO = int(math.ceil(SILU_MIN * (1 << PB) - 0.5))     # 285: U = H + LO >= 0
LOF = int(math.ceil(SILU_MIN * (1 << PBF) - 0.5))   # 1141


def default_cfg(**overrides) -> dict[str, Any]:
    cfg = {
        "format": BFP_FORMAT,
        "frame_bits": 16,     # 8: single-byte FrameNet activations; 16: wide per-frame path
        "g_in": 8,            # exponent groups of the conv0 input (C channels)
        "g_hid": 16,          # exponent groups of the hidden activations
        "jmax_in": FR + 2,    # conv0 input: up to 4x the calibrated range unclipped
        "jmax_hid": 8,        # hidden: up to (255 << 8) / 2**PB = 63.75 above -LO
        "kw": 2,              # weight block exponent range of conv2/conv4 (0: plain rows)
        "fr": FR, "pb": PB, "gb": GB, "bb": BB, "pbf": PBF,
    }
    cfg.update(overrides)
    if cfg["frame_bits"] not in (8, 16):
        raise ValueError(f"frame_bits must be 8 or 16, got {cfg['frame_bits']!r}")
    return cfg


def is_bfp(params: Mapping[str, Any]) -> bool:
    return "bfp_json" in params


# ---------------------------------------------------------------------------
# small integer helpers
# ---------------------------------------------------------------------------


def bfp_thresholds(qmax: int, jmax: int) -> np.ndarray:
    """``THR[j]``: largest magnitude whose ``round_away(m / 2**j)`` is <= qmax.

    The exponent of a group is the number of thresholds its max exceeds, i.e.
    the smallest right shift that fits the mantissa (capped at ``jmax``).
    """
    thr = [qmax] + [(2 * qmax + 1) * (1 << (j - 1)) - 1 for j in range(1, jmax)]
    return np.asarray(thr, dtype=np.int64)


def _mult(scale, max_m: int = (1 << 31) - 1) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised :func:`make_multiplier` -> ``(M, S)`` int64 arrays."""
    arr = np.asarray(scale, dtype=np.float64)
    flat = arr.reshape(-1)
    m = np.zeros(flat.shape, dtype=np.int64)
    s = np.zeros(flat.shape, dtype=np.int64)
    for i, value in enumerate(flat):
        m[i], s[i] = make_multiplier(float(value), max_m=max_m)
    return m.reshape(arr.shape), s.reshape(arr.shape)


def mulshift(x, m, s) -> np.ndarray:
    """``round_away(x * m / 2**s)`` on int64 (the spec's requantize)."""
    return round_away_shift(np.asarray(x, dtype=np.int64) * np.asarray(m, dtype=np.int64), s)


def div_round(num, den) -> np.ndarray:
    """Element-wise integer ``round_away(num / den)`` for ``den > 0``."""
    num = np.asarray(num, dtype=np.int64)
    den = np.asarray(den, dtype=np.int64)
    mag = (np.abs(num) + den // 2) // den
    return np.where(num < 0, -mag, mag).astype(np.int64)


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def build_luts() -> dict[str, np.ndarray]:
    xf = (np.arange(2 * LIMF, dtype=np.float64) - LIMF) / float(1 << PBF)
    xd = (np.arange(2 * LIM, dtype=np.float64) - LIM) / float(1 << PB)
    return {
        "f.silu.lut": round_away(_silu(xf) * float(1 << PBF)).astype(np.int16),
        "silu.lut": round_away(_silu(xd) * float(1 << PB)).astype(np.int16),
        "sigmoid.lut": np.clip(
            round_away(255.0 / (1.0 + np.exp(-xd))), 0, 255
        ).astype(np.uint8),
    }


def _rowmax(weight: np.ndarray, qmax: int = INT8_MAX) -> np.ndarray:
    absmax = np.abs(weight).max(axis=1)
    return np.where(absmax > 1e-12, absmax / float(qmax), 1.0 / float(qmax)).astype(np.float64)


def _q(weight: np.ndarray, scale: np.ndarray, qmax: int = INT8_MAX) -> np.ndarray:
    return np.clip(round_away(weight / scale[:, None]), -qmax, qmax).astype(np.int64)


def weight_exponents(weight: np.ndarray, groups: int, kmax: int) -> np.ndarray:
    """``(O, G)`` static exponents: ``W[o, c in g] ~= Wq * ws[o] * 2**-k[o, g]``.

    ``k`` is the largest shift (<= ``kmax``) that keeps the block inside INT8
    on the row scale ``ws[o] = rowmax / 127``.
    """
    out_ch, in_ch = weight.shape
    per = in_ch // groups
    rmax = np.maximum(np.abs(weight).max(axis=1, keepdims=True), 1e-30)
    gmax = np.maximum(np.abs(weight).reshape(out_ch, groups, per).max(axis=2), 1e-30)
    return np.clip(np.floor(np.log2(rmax / gmax)), 0, int(kmax)).astype(np.int64)


def _as_hw(value) -> tuple[int, int]:
    if isinstance(value, (int, np.integer)):
        return int(value), int(value)
    return int(value[0]), int(value[1])


def _dyn_geometry(config: Mapping[str, Any]) -> dict[str, Any]:
    window = [float(v) for v in config.get("dyn_window", (0.0, 0.0, 1.0, 1.0))]
    x0, y0, x1, y1 = window
    return {
        "basis": int(config.get("dyn_basis", 0) or 0),
        "table": int(config.get("dyn_table", 128)),
        "center": (x0 + x1 - 1.0, y0 + y1 - 1.0),
        "half": (x1 - x0, y1 - y0),
    }


# ---------------------------------------------------------------------------
# calibration statistics (float model)
# ---------------------------------------------------------------------------


def collect_stats(
    model,
    bank,
    calib,
    *,
    resolution: int | Sequence[int] | None = None,
    device=None,
    batch_size: int = 4,
) -> dict[str, np.ndarray]:
    """Ranges the integer program needs from the float model.

    ``bank``  ``(N, 36)`` motion+velocity vectors: FrameNet statistics only
    (no rendering, so it can be large).  ``calib`` ``(M, 36)``: rendered once
    to bound the character feature sum.  The pixel decoder needs no
    calibration at all -- its exponents are chosen per pixel at run time.
    """
    import torch
    import torch.nn.functional as F

    from .quantize import float_dyn_intermediates

    if device is None:
        device = next(model.parameters()).device
    model = model.eval()
    if resolution is None:
        resolution = model.resolution
    bank = torch.as_tensor(bank, dtype=torch.float32, device=device)
    calib = torch.as_tensor(calib, dtype=torch.float32, device=device)
    fn = model.frame_net
    stats: dict[str, np.ndarray] = {}

    def upd(name: str, lo, hi):
        lo = lo.detach().double().cpu().numpy()
        hi = hi.detach().double().cpu().numpy()
        if f"{name}.lo" in stats:
            lo = np.minimum(lo, stats[f"{name}.lo"])
            hi = np.maximum(hi, stats[f"{name}.hi"])
        stats[f"{name}.lo"], stats[f"{name}.hi"] = lo, hi

    with torch.no_grad():
        for start in range(0, bank.shape[0], 4096):
            x = bank[start : start + 4096]
            upd("frame.in", x.amin(0), x.amax(0))
            h = F.silu(fn.trunk[0](x))
            upd("frame.h0", h.amin(0), h.amax(0))
            h = F.silu(fn.trunk[2](h))
            upd("frame.h1", h.amin(0), h.amax(0))
            for key, head in (
                ("frame.z", fn.z_head),
                ("frame.cw", fn.char_warp_head),
                ("frame.sw", fn.scene_warp_head),
            ):
                v = head(h)
                upd(key, v.amin(0), v.amax(0))
            if getattr(fn, "dyn_basis", 0):
                v = fn.dyn_head(h)
                upd("frame.dyn", v.amin(0), v.amax(0))
        channels = int(model.channels)
        featmax = torch.zeros(channels, device=device)
        for start in range(0, calib.shape[0], batch_size):
            x = calib[start : start + batch_size]
            out = model(x, resolution=resolution)
            if getattr(model, "dyn_basis", 0):
                feat = float_dyn_intermediates(model, out, resolution)["feat_sum"]
                featmax = torch.maximum(featmax, feat.abs().amax(dim=(0, 2, 3)))
    stats["char.in.absmax"] = featmax.double().cpu().numpy()
    return stats


def _absmax(stats: Mapping[str, np.ndarray], name: str) -> np.ndarray:
    return np.maximum(np.abs(stats[f"{name}.lo"]), np.abs(stats[f"{name}.hi"])).astype(np.float64)


# ---------------------------------------------------------------------------
# scales (frozen once; QAT trains against exactly these)
# ---------------------------------------------------------------------------

_FRAME_LAYERS = (
    ("f.t0", "frame_net.trunk.0"),
    ("f.t2", "frame_net.trunk.2"),
    ("f.z", "frame_net.z_head"),
    ("f.dyn", "frame_net.dyn_head"),
    ("f.cw", "frame_net.char_warp_head"),
    ("f.sw", "frame_net.scene_warp_head"),
)


def _state64(state: Mapping[str, Any]) -> dict[str, np.ndarray]:
    out = {}
    for name, value in state.items():
        arr = value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
        out[name] = arr.astype(np.float64)
    return out


def derive_scales(
    state: Mapping[str, Any],
    stats: Mapping[str, np.ndarray],
    cfg: Mapping[str, Any],
    config: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    """Every scale of the program, from the float weights and ``stats``."""
    st = _state64(state)
    fb = int(cfg["frame_bits"])
    qf = INT8_MAX if fb == 8 else 32767
    dyn = _dyn_geometry(config)
    sc: dict[str, np.ndarray] = {}
    eps = 1e-9

    sc["f.in"] = np.maximum(_absmax(stats, "frame.in"), eps) / float(qf)
    if fb == 16:
        u0 = np.full(st["frame_net.trunk.0.weight"].shape[0], 2.0**-PBF)
        u1 = np.full(st["frame_net.trunk.2.weight"].shape[0], 2.0**-PBF)
    else:
        off = LOF * 2.0**-PBF
        u0 = np.maximum(stats["frame.h0.hi"] + off, 1e-6) / 255.0
        u1 = np.maximum(stats["frame.h1.hi"] + off, 1e-6) / 255.0
    sc["f.h0.u"], sc["f.h1.u"] = u0, u1
    sc["f.t0.ws"] = _rowmax(st["frame_net.trunk.0.weight"] * sc["f.in"][None, :])
    sc["f.t2.ws"] = _rowmax(st["frame_net.trunk.2.weight"] * u0[None, :])
    for key, mod in (("f.z", "z_head"), ("f.cw", "char_warp_head"), ("f.sw", "scene_warp_head")):
        sc[f"{key}.ws"] = _rowmax(st[f"frame_net.{mod}.weight"] * u1[None, :])
    sc["f.z.u"] = np.maximum(_absmax(stats, "frame.z"), eps) / float(qf)
    if fb == 8:
        for key, name in (("f.cw", "frame.cw"), ("f.sw", "frame.sw")):
            lo, hi = stats[f"{name}.lo"], stats[f"{name}.hi"]
            sc[f"{key}.u"] = np.maximum(hi - lo, 1e-9) / 255.0
            sc[f"{key}.lo"] = lo.astype(np.float64)

    for name in ("char", "scene"):
        table = st[f"renderer.{name}_feature_table"]
        absmax = np.abs(table).max(axis=(1, 2))
        sc[f"{name}.tab"] = np.where(absmax > 1e-12, absmax / 127.0, 1.0 / 127.0)
    sc["scene.in"] = sc["scene.tab"].copy()
    if dyn["basis"]:
        sc["f.dyn.ws"] = _rowmax(st["frame_net.dyn_head.weight"] * u1[None, :])
        sc["f.dyn.u"] = np.maximum(_absmax(stats, "frame.dyn"), eps) / 127.0
        basis = st["renderer.char_dyn_basis"] * sc["f.dyn.u"][:, None, None, None]
        absmax = np.abs(basis).max(axis=(0, 2, 3))
        sc["dyn.basis"] = np.where(absmax > 1e-12, absmax / 127.0, 1.0 / 127.0)
        feat = np.maximum(np.asarray(stats["char.in.absmax"], dtype=np.float64), sc["char.tab"] * 127.0)
        sc["char.in"] = feat / 127.0
    else:
        sc["char.in"] = sc["char.tab"].copy()

    qm = INT8_MAX if fb == 8 else 32767
    for name in ("char", "scene"):
        film = st[f"renderer.{name}_film.weight"]
        sc[f"{name}.film.ws"] = _rowmax(film * sc["f.z.u"][None, :])
        w0 = st[f"renderer.{name}_decoder.0.weight"]
        w0 = w0.reshape(w0.shape[0], -1)
        sc[f"{name}.c0.wm"] = _rowmax(w0 * sc[f"{name}.in"][None, :], qm)
        for idx in (2, 4):
            w = st[f"renderer.{name}_decoder.{idx}.weight"]
            w = w.reshape(w.shape[0], -1)
            sc[f"{name}.c{idx}.ws"] = _rowmax(w)
            # Frozen with the scales: QAT trains against these block exponents.
            sc[f"{name}.c{idx}.wk"] = weight_exponents(
                w, int(cfg["g_hid"]), int(cfg["kw"])
            ).astype(np.float64)
    return sc


# ---------------------------------------------------------------------------
# parameter construction
# ---------------------------------------------------------------------------


def _fold(weight, bias, unit, offset, ws, *, in_max: int, name: str):
    """INT8 weights for inputs ``x_c = unit[c]*q_c + offset`` and INT32 bias.

    The offset term uses the *quantized* weights, so the integer program is
    self-consistent: ``acc = Wq @ q + bq`` in units of ``ws[o]``.  ``in_max``
    is the largest input code; the worst-case accumulator must fit INT32.
    """
    wq = _q(weight * unit[None, :], ws)
    bq = round_away(bias / ws + offset * (wq / unit[None, :]).sum(axis=1))
    bound = np.abs(wq).sum(axis=1) * int(in_max) + np.abs(bq)
    if float(bound.max(initial=0.0)) >= float(1 << 31):
        raise OverflowError(
            f"{name}: worst-case accumulator {float(bound.max()):.3g} exceeds INT32"
        )
    return wq, bq.astype(np.int64)


def build_params(
    state: Mapping[str, Any],
    sc: Mapping[str, np.ndarray],
    cfg: Mapping[str, Any],
    config: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    """Quantize the weights on the frozen scales ``sc`` -> ``int8.npz`` arrays."""
    if int(config.get("pos_enc", 0) or 0):
        raise NotImplementedError("bfp export does not support pos_enc")
    if config.get("iris_layer"):
        raise NotImplementedError("bfp export does not support the iris layer")
    st = _state64(state)
    fb = int(cfg["frame_bits"])
    qf = INT8_MAX if fb == 8 else 32767
    qm = INT8_MAX if fb == 8 else 32767
    channels = int(config.get("channels", 16))
    warp_scale = float(config.get("warp_scale", 0.15))
    dyn = _dyn_geometry(config)
    p: dict[str, np.ndarray] = {}

    # -- FrameNet -----------------------------------------------------------
    p["f.in.scale"] = np.asarray(sc["f.in"], dtype=np.float64)
    off = 0.0 if fb == 16 else -LOF * 2.0**-PBF
    u0, u1 = np.asarray(sc["f.h0.u"]), np.asarray(sc["f.h1.u"])
    act_max = 255 if fb == 8 else 32768       # largest FrameNet activation code
    wq, bq = _fold(
        st["frame_net.trunk.0.weight"], st["frame_net.trunk.0.bias"], sc["f.in"], 0.0, sc["f.t0.ws"],
        in_max=qf, name="f.t0",
    )
    p["f.t0.wq"], p["f.t0.bq"] = wq.astype(np.int8), bq
    p["f.t0.M"], p["f.t0.S"] = _mult(sc["f.t0.ws"] * float(1 << PBF))
    wq, bq = _fold(
        st["frame_net.trunk.2.weight"], st["frame_net.trunk.2.bias"], u0, off, sc["f.t2.ws"],
        in_max=act_max, name="f.t2",
    )
    p["f.t2.wq"], p["f.t2.bq"] = wq.astype(np.int8), bq
    p["f.t2.M"], p["f.t2.S"] = _mult(sc["f.t2.ws"] * float(1 << PBF))
    if fb == 8:
        for key, unit in (("f.h0", u0), ("f.h1", u1)):
            p[f"{key}.M"], p[f"{key}.S"] = _mult(2.0**-PBF / unit)
    heads = [("f.z", "z_head"), ("f.cw", "char_warp_head"), ("f.sw", "scene_warp_head")]
    if dyn["basis"]:
        heads.append(("f.dyn", "dyn_head"))
    for key, mod in heads:
        wq, bq = _fold(
            st[f"frame_net.{mod}.weight"], st[f"frame_net.{mod}.bias"], u1, off, sc[f"{key}.ws"],
            in_max=act_max, name=key,
        )
        p[f"{key}.wq"], p[f"{key}.bq"] = wq.astype(np.int8), bq
    p["f.z.M"], p["f.z.S"] = _mult(sc["f.z.ws"] / sc["f.z.u"])
    if dyn["basis"]:
        p["f.dyn.M"], p["f.dyn.S"] = _mult(sc["f.dyn.ws"] / sc["f.dyn.u"])
    for key in ("f.cw", "f.sw"):
        if fb == 16:
            # accumulator -> Q16 normalised offset, no intermediate code
            p[f"{key}.M"], p[f"{key}.S"] = _mult(sc[f"{key}.ws"] * warp_scale * float(COORD_ONE))
        else:
            unit = np.asarray(sc[f"{key}.u"])
            p[f"{key}.M"], p[f"{key}.S"] = _mult(sc[f"{key}.ws"] / unit)
            p[f"{key}.zp"] = round_away(-np.asarray(sc[f"{key}.lo"]) / unit).astype(np.int64)
            p[f"{key}.Mo"], p[f"{key}.So"] = _mult(unit * warp_scale * float(COORD_ONE))

    # -- tables ---------------------------------------------------------------
    for name in ("char", "scene"):
        table = st[f"renderer.{name}_feature_table"]
        p[f"{name}.table.q"] = np.clip(
            round_away(table / np.asarray(sc[f"{name}.tab"])[:, None, None]), -127, 127
        ).astype(np.int8)
    if dyn["basis"]:
        basis = st["renderer.char_dyn_basis"] * np.asarray(sc["f.dyn.u"])[:, None, None, None]
        np.divide(basis, np.asarray(sc["dyn.basis"])[None, :, None, None], out=basis)
        p["dyn.basis.q"] = np.clip(round_away(basis), -127, 127).astype(np.int8)
        del basis
        p["dyn.center"] = np.asarray(
            [int(round_away(v * COORD_ONE)) for v in dyn["center"]], dtype=np.int64
        )
        inv = [make_multiplier(1.0 / v) for v in dyn["half"]]
        p["dyn.inv_m"] = np.asarray([m for m, _ in inv], dtype=np.int64)
        p["dyn.inv_s"] = np.asarray([s for _, s in inv], dtype=np.int64)
        gain = float(1 << (IN_SHIFT - (16 - FR)))
        p["char.in.M1"] = round_away(np.asarray(sc["char.tab"]) / sc["char.in"] * gain).astype(np.int64)
        p["char.in.K2"], p["char.in.K2s"] = _mult(
            np.asarray(sc["dyn.basis"]) / (127.0 * np.asarray(sc["char.in"])) * gain,
            max_m=(1 << 24) - 1,
        )

    # -- FiLM generator + per-frame folded conv0 --------------------------------
    for name in ("char", "scene"):
        u_in = np.asarray(sc[f"{name}.in"], dtype=np.float64)
        film_w = st[f"renderer.{name}_film.weight"]
        film_b = st[f"renderer.{name}_film.bias"]
        wsf = np.asarray(sc[f"{name}.film.ws"])
        wq, bq = _fold(
            film_w, film_b, np.asarray(sc["f.z.u"]), 0.0, wsf, in_max=qf, name=f"{name}.film"
        )
        p[f"{name}.film.wq"], p[f"{name}.film.bq"] = wq.astype(np.int8), bq
        p[f"{name}.film.Mg"], p[f"{name}.film.Sg"] = _mult(wsf[:channels] * float(1 << GB))
        p[f"{name}.film.Mb"], p[f"{name}.film.Sb"] = _mult(wsf[channels:] * float(1 << BB) / u_in)

        w0 = st[f"renderer.{name}_decoder.0.weight"]
        w0 = w0.reshape(w0.shape[0], -1)
        b0 = st[f"renderer.{name}_decoder.0.bias"]
        wm = np.asarray(sc[f"{name}.c0.wm"])
        p[f"{name}.c0.wm"] = _q(w0 * u_in[None, :], wm, qm).astype(np.int16 if fb == 16 else np.int8)
        # conv0 rows are re-quantized per frame to |Wq| <= 127: worst case
        # C * 127 * 127 << jmax_in (the bias is added after the row scaling).
        if w0.shape[1] * 127 * 127 * (1 << int(cfg["jmax_in"])) >= 1 << 31:
            raise OverflowError(f"{name}.c0: worst-case accumulator exceeds INT32; lower jmax_in")
        p[f"{name}.c0.bm"] = round_away(b0 / (wm * 2.0**-BB)).astype(np.int64)
        # Row shift: keep the per-frame row multiplier below 2**31 for
        # |gain| <= GAIN_BOUND.
        top = wm * float(qm) * GAIN_BOUND / 127.0 * 2.0 ** (PB - FR)
        sr = np.clip(np.floor(np.log2(float((1 << 31) - 1) / top)), EB, 40).astype(np.int64)
        p[f"{name}.c0.SR"] = sr
        p[f"{name}.c0.KR"], p[f"{name}.c0.KRs"] = _mult(
            wm * np.exp2((PB - FR - GB) + sr.astype(np.float64)) / 127.0, max_m=(1 << 24) - 1
        )
        # bias -> unit 2**-(PB+EB); it is added before the last EB-bit rounding
        p[f"{name}.c0.KB"], p[f"{name}.c0.KBs"] = _mult(
            wm * float(1 << (PB - BB + EB)), max_m=(1 << 24) - 1
        )
        for idx in (2, 4):
            w = st[f"renderer.{name}_decoder.{idx}.weight"]
            w = w.reshape(w.shape[0], -1)
            b = st[f"renderer.{name}_decoder.{idx}.bias"]
            ws = np.asarray(sc[f"{name}.c{idx}.ws"])
            kw = int(cfg["kw"])
            g_hid = int(cfg["g_hid"])
            per = w.shape[1] // g_hid
            wk = np.asarray(sc[f"{name}.c{idx}.wk"]).astype(np.int64).reshape(w.shape[0], g_hid)
            if wk.min() < 0 or wk.max() > kw:
                raise ValueError(f"{name}.c{idx}: weight exponents outside 0..{kw}")
            kc = np.repeat(wk, per, axis=1)                      # per input channel
            wq = np.clip(round_away(w / (ws[:, None] * np.exp2(-kc))), -127, 127).astype(np.int64)
            weff = wq << (kw - kc)                               # common unit ws * 2**-kw
            unit = ws * 2.0 ** (-kw - PB)
            bias = round_away(b / unit) - LO * weff.sum(axis=1)
            bound = np.abs(weff).sum(axis=1) * (255 << int(cfg["jmax_hid"])) + np.abs(bias)
            if float(bound.max(initial=0)) >= float(1 << 31):
                raise OverflowError(
                    f"{name}.c{idx}: worst-case accumulator {float(bound.max()):.3g} exceeds INT32; "
                    "lower jmax_hid or kw"
                )
            p[f"{name}.c{idx}.wq"] = wq.astype(np.int8)
            p[f"{name}.c{idx}.wk"] = wk.astype(np.int8)
            p[f"{name}.c{idx}.bq"] = bias.astype(np.int64)
            p[f"{name}.c{idx}.M"], p[f"{name}.c{idx}.S"] = _mult(ws * 2.0**-kw)

    p.update(build_luts())
    p["coord_bits"] = np.asarray(COORD_BITS, dtype=np.int32)
    return p


# ---------------------------------------------------------------------------
# NumPy reference
# ---------------------------------------------------------------------------


def _source_index(gx: np.ndarray, gy: np.ndarray, table_h: int, table_w: int):
    """Q16 normalised grid -> corner indices and Q8 fractions (border clamp)."""
    gx = np.clip(gx, -COORD_ONE, COORD_ONE)
    gy = np.clip(gy, -COORD_ONE, COORD_ONE)
    ix = np.right_shift((gx + COORD_ONE) * (table_w - 1), 1)
    iy = np.right_shift((gy + COORD_ONE) * (table_h - 1), 1)
    x0 = np.clip(np.right_shift(ix, COORD_BITS), 0, table_w - 1)
    y0 = np.clip(np.right_shift(iy, COORD_BITS), 0, table_h - 1)
    fx = ix - x0 * COORD_ONE
    fy = iy - y0 * COORD_ONE
    x1 = np.minimum(x0 + 1, table_w - 1)
    y1 = np.minimum(y0 + 1, table_h - 1)
    # 8-bit interpolation fractions (0..256): INT8 x 9 bit x 9 bit < 2**26.
    fx8 = np.right_shift(fx + (1 << (COORD_BITS - 9)), COORD_BITS - 8)
    fy8 = np.right_shift(fy + (1 << (COORD_BITS - 9)), COORD_BITS - 8)
    return x0, x1, y0, y1, fx8, fy8


def _lerp(v00, v01, v10, v11, fx8, fy8):
    h0 = v00 * (256 - fx8) + v01 * fx8
    h1 = v10 * (256 - fx8) + v11 * fx8
    return h0 * (256 - fy8) + h1 * fy8


class BfpReference:
    """Layer-by-layer NumPy implementation of the bfp integer program."""

    def __init__(
        self,
        params: Mapping[str, np.ndarray],
        config: Mapping[str, Any],
        *,
        check_overflow: bool = False,
    ) -> None:
        self.p = {str(k): np.asarray(v) for k, v in params.items()}
        if not is_bfp(self.p):
            raise ValueError("not a bfp export (missing bfp_json)")
        self.cfg = json.loads(str(self.p["bfp_json"].item()))
        if self.cfg.get("format") != BFP_FORMAT:
            raise ValueError(f"unsupported bfp format {self.cfg.get('format')!r}")
        if int(self.p["coord_bits"].reshape(())) != COORD_BITS:
            raise ValueError("bfp export was written with a different COORD_BITS")
        self.config = dict(config)
        self.check_overflow = bool(check_overflow)
        self.channels = int(self.config.get("channels", 16))
        self.warp_grid = int(self.config.get("warp_grid", 16))
        self.frame_bits = int(self.cfg["frame_bits"])
        self.dyn_basis = int(self.config.get("dyn_basis", 0) or 0)
        self.thr_in = bfp_thresholds(127, int(self.cfg["jmax_in"]))
        self.thr_hid = bfp_thresholds(255, int(self.cfg["jmax_hid"]))
        self._basis: np.ndarray | None = None

    # -- helpers ----------------------------------------------------------
    def _i(self, key: str) -> np.ndarray:
        return np.asarray(self.p[key], dtype=np.int64)

    def _acc32(self, acc: np.ndarray, name: str) -> None:
        if self.check_overflow and int(np.abs(acc).max(initial=0)) >= 1 << 31:
            raise OverflowError(f"{name}: accumulator exceeds INT32")

    def _linear(self, x: np.ndarray, key: str) -> np.ndarray:
        acc = x.astype(np.int64) @ self._i(f"{key}.wq").T + self._i(f"{key}.bq")
        self._acc32(acc, key)
        return acc

    def _frame_act(self, v: np.ndarray, key: str) -> np.ndarray:
        lut = self._i("f.silu.lut")
        h = lut[np.clip(v, -LIMF, LIMF - 1) + LIMF]
        h = np.where(v >= LIMF, v, h)          # SiLU(x) = x beyond the table
        h = np.where(v < -LIMF, 0, h)
        if self.frame_bits == 16:
            return np.clip(h, -32768, 32767).astype(np.int64)
        q = mulshift(h + LOF, self._i(f"{key}.M"), self._i(f"{key}.S"))
        return np.clip(q, 0, 255).astype(np.int64)

    def _warp_nodes(self, a: np.ndarray, key: str) -> np.ndarray:
        acc = self._linear(a, key)
        if self.frame_bits == 16:
            off = mulshift(acc, self._i(f"{key}.M"), self._i(f"{key}.S"))
        else:
            zp = self._i(f"{key}.zp")
            q = np.clip(mulshift(acc, self._i(f"{key}.M"), self._i(f"{key}.S")) + zp, 0, 255)
            off = mulshift(q - zp, self._i(f"{key}.Mo"), self._i(f"{key}.So"))
        g = self.warp_grid
        return off.reshape(a.shape[0], 2, g, g)

    def _upsample(self, off: np.ndarray, height: int, width: int) -> np.ndarray:
        """Q16 node offsets -> Q16 per-pixel offsets (align_corners bilinear)."""
        g = off.shape[-1]
        ux = upsample_coords_q12(width, g).astype(np.int64)
        uy = upsample_coords_q12(height, g).astype(np.int64)
        x0 = np.clip(np.right_shift(ux, COORD_BITS), 0, g - 1)
        y0 = np.clip(np.right_shift(uy, COORD_BITS), 0, g - 1)
        fx = (ux - x0 * COORD_ONE)[None, None, None, :]
        fy = (uy - y0 * COORD_ONE)[None, None, :, None]
        x1 = np.minimum(x0 + 1, g - 1)
        y1 = np.minimum(y0 + 1, g - 1)
        rows0, rows1 = off[:, :, y0, :], off[:, :, y1, :]
        v00, v01 = rows0[:, :, :, x0], rows0[:, :, :, x1]
        v10, v11 = rows1[:, :, :, x0], rows1[:, :, :, x1]
        h0 = round_away_shift(v00 * (COORD_ONE - fx) + v01 * fx, COORD_BITS)
        h1 = round_away_shift(v10 * (COORD_ONE - fx) + v11 * fx, COORD_BITS)
        return round_away_shift(h0 * (COORD_ONE - fy) + h1 * fy, COORD_BITS)

    def _sample_shared(self, table: np.ndarray, gx, gy) -> np.ndarray:
        """Bilinear fetch of a ``(C, Ht, Wt)`` INT8 table -> ``(B, C, H, W)``
        in units of ``table LSB * 2**-16`` (not rounded)."""
        x0, x1, y0, y1, fx8, fy8 = _source_index(gx, gy, table.shape[1], table.shape[2])
        t = table.astype(np.int64)
        out = _lerp(t[:, y0, x0], t[:, y0, x1], t[:, y1, x0], t[:, y1, x1], fx8[None], fy8[None])
        return np.ascontiguousarray(out.transpose(1, 0, 2, 3))

    def _sample_batch(self, table: np.ndarray, gx, gy) -> np.ndarray:
        """Bilinear fetch of a per-frame ``(B, C, Ht, Wt)`` INT8 table."""
        x0, x1, y0, y1, fx8, fy8 = _source_index(gx, gy, table.shape[2], table.shape[3])
        b = np.arange(table.shape[0])[:, None, None]
        t = table.astype(np.int64).transpose(0, 2, 3, 1)      # (B, Ht, Wt, C)
        out = _lerp(
            t[b, y0, x0], t[b, y0, x1], t[b, y1, x0], t[b, y1, x1], fx8[..., None], fy8[..., None]
        )
        return np.ascontiguousarray(out.transpose(0, 3, 1, 2))

    def _dyn_table(self, dq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """INT8 coefficients x INT8 basis -> per-frame INT8 table + max|acc|."""
        if self._basis is None:
            basis = self._i("dyn.basis.q")
            self._basis_shape = basis.shape
            self._basis = np.ascontiguousarray(basis.reshape(basis.shape[0], -1))
        _, c, d, _ = self._basis_shape
        acc = (dq.astype(np.int64) @ self._basis).reshape(dq.shape[0], c, d, d)
        self._acc32(acc, "dyn.blend")
        amax = np.abs(acc).max(axis=(2, 3))
        safe = np.maximum(amax, 1)
        mult = (127 * (1 << DYN_BLEND_SHIFT) + safe // 2) // safe
        mult = np.where(amax > 0, mult, 0)
        table = round_away_shift(acc * mult[:, :, None, None], DYN_BLEND_SHIFT)
        return np.clip(table, -127, 127).astype(np.int64), amax

    @staticmethod
    def quantize(f: np.ndarray, groups: int, thr: np.ndarray, qmin: int, qmax: int):
        """Shared-exponent mantissas: ``f ~= q << j`` with one ``j`` per group."""
        batch, channels, height, width = f.shape
        per = channels // groups
        mag = np.abs(f).reshape(batch, groups, per, height, width).max(axis=2)
        j = np.zeros(mag.shape, dtype=np.int64)
        for t in thr:
            j += mag > t
        q = round_away_shift(f, np.repeat(j, per, axis=1))
        return np.clip(q, qmin, qmax).astype(np.int64), j

    def _group_mac(
        self, q: np.ndarray, j: np.ndarray, weight: np.ndarray, name: str, wshift: np.ndarray | None = None
    ) -> np.ndarray:
        """``G`` INT8 x INT8 group accumulators, combined by left shifts.

        ``weight`` is ``(O, C)`` or per-frame ``(B, O, C)``.  ``wshift`` ``(O, G)``
        is the static weight-block shift added to the activation exponent.
        """
        batch, channels, height, width = q.shape
        groups = j.shape[1]
        per = channels // groups
        out_ch = weight.shape[-2]
        qf = q.reshape(batch, channels, height * width)
        jf = j.reshape(batch, groups, height * width)
        acc = np.zeros((batch, out_ch, height * width), dtype=np.int64)
        for b in range(batch):
            w = weight[b] if weight.ndim == 3 else weight
            for g in range(groups):
                cs = slice(g * per, (g + 1) * per)
                part = w[:, cs].astype(np.int64) @ qf[b, cs]
                shift = jf[b, g][None, :]
                if wshift is not None:
                    shift = shift + wshift[:, g][:, None]
                acc[b] += np.left_shift(part, shift)
        self._acc32(acc, name)
        return acc.reshape(batch, out_ch, height, width)

    def _silu_fix(self, v: np.ndarray) -> np.ndarray:
        lut = self._i("silu.lut")
        h = lut[np.clip(v, -LIM, LIM - 1) + LIM]
        h = np.where(v >= LIM, v, h)
        return np.where(v < -LIM, 0, h)

    # -- forward ------------------------------------------------------------
    def forward(
        self,
        motion: np.ndarray,
        velocity: np.ndarray,
        resolution: Sequence[int] | None = None,
        collect: bool = False,
    ) -> dict[str, Any]:
        p = self.p
        motion = np.asarray(motion, dtype=np.float32)
        velocity = np.asarray(velocity, dtype=np.float32)
        if resolution is None:
            resolution = self.config.get("resolution", (256, 256))
        height, width = _as_hw(resolution)
        batch = motion.shape[0]
        c = self.channels
        layers: dict[str, np.ndarray] = {}

        def keep(name, value):
            if collect:
                layers[name] = np.array(value, copy=True)

        # ---- FrameNet (once per frame) -----------------------------------
        qf = 127 if self.frame_bits == 8 else 32767
        x = np.concatenate([motion, velocity], axis=1).astype(np.float64)
        xq = np.clip(round_away(x / np.asarray(p["f.in.scale"], dtype=np.float64)[None, :]), -qf, qf)
        xq = xq.astype(np.int64)
        keep("frame.in.q", xq)
        v = mulshift(self._linear(xq, "f.t0"), self._i("f.t0.M"), self._i("f.t0.S"))
        a = self._frame_act(v, "f.h0")
        keep("frame.pre0", v)
        keep("frame.h0.q", a)
        v = mulshift(self._linear(a, "f.t2"), self._i("f.t2.M"), self._i("f.t2.S"))
        a = self._frame_act(v, "f.h1")
        keep("frame.pre1", v)
        keep("frame.h1.q", a)
        zq = np.clip(mulshift(self._linear(a, "f.z"), self._i("f.z.M"), self._i("f.z.S")), -qf, qf)
        keep("frame.z.q", zq)
        off_c = self._warp_nodes(a, "f.cw")
        off_s = self._warp_nodes(a, "f.sw")
        keep("frame.cw.off", off_c)
        keep("frame.sw.off", off_s)
        dyn_table = dyn_max = None
        if self.dyn_basis:
            dq = np.clip(
                mulshift(self._linear(a, "f.dyn"), self._i("f.dyn.M"), self._i("f.dyn.S")), -127, 127
            )
            dyn_table, dyn_max = self._dyn_table(dq)
            keep("frame.dyn.q", dq)
            keep("dyn.table.q", dyn_table)
            keep("dyn.max", dyn_max)

        base = base_grid_q12(height, width)

        def branch(name: str, off: np.ndarray) -> np.ndarray:
            up = self._upsample(off, height, width)
            gx = base[None, :, :, 0] + up[:, 0]
            gy = base[None, :, :, 1] + up[:, 1]
            keep(f"{name}.grid", np.stack([gx, gy], axis=1))
            s = self._sample_shared(self._i(f"{name}.table.q"), gx, gy)
            keep(f"{name}.sample", s)
            if name == "char" and dyn_table is not None:
                cen, im, ish = self._i("dyn.center"), self._i("dyn.inv_m"), self._i("dyn.inv_s")
                lx = round_away_shift((gx - cen[0]) * im[0], int(ish[0]))
                ly = round_away_shift((gy - cen[1]) * im[1], int(ish[1]))
                tx = np.clip((COORD_ONE - np.abs(lx)) * DYN_TAPER_GAIN, 0, COORD_ONE)
                ty = np.clip((COORD_ONE - np.abs(ly)) * DYN_TAPER_GAIN, 0, COORD_ONE)
                taper = round_away_shift(tx * ty, COORD_BITS)
                d = self._sample_batch(dyn_table, lx, ly)
                dt = round_away_shift(d * taper[:, None], COORD_BITS)
                m2 = mulshift(dyn_max, self._i("char.in.K2"), self._i("char.in.K2s"))
                f = round_away_shift(
                    s * self._i("char.in.M1")[None, :, None, None] + dt * m2[:, :, None, None],
                    IN_SHIFT,
                )
                keep("char.dyn.taper", taper)
                keep("char.dyn.sample", d)
            else:
                f = round_away_shift(s, 16 - FR)
            keep(f"{name}.in.f", f)
            q, j = self.quantize(f, int(self.cfg["g_in"]), self.thr_in, -127, 127)
            keep(f"{name}.in.q", q)
            keep(f"{name}.in.j", j)

            # FiLM folded into conv0, once per frame.
            facc = self._linear(zq, f"{name}.film")
            gain = mulshift(facc[:, :c], self._i(f"{name}.film.Mg"), self._i(f"{name}.film.Sg")) + (1 << GB)
            beta = mulshift(facc[:, c:], self._i(f"{name}.film.Mb"), self._i(f"{name}.film.Sb"))
            wm = self._i(f"{name}.c0.wm")
            prod = wm[None, :, :] * gain[:, None, :]
            pmax = np.abs(prod).max(axis=2)
            w0 = np.clip(div_round(prod * 127, np.maximum(pmax, 1)[:, :, None]), -127, 127)
            mr = mulshift(pmax, self._i(f"{name}.c0.KR"), self._i(f"{name}.c0.KRs"))
            bias = self._i(f"{name}.c0.bm")[None, :] + beta @ wm.T
            tb = mulshift(bias, self._i(f"{name}.c0.KB"), self._i(f"{name}.c0.KBs"))
            sr = self._i(f"{name}.c0.SR")[None, :, None, None]
            keep(f"{name}.film.gain", gain)
            keep(f"{name}.film.beta", beta)
            keep(f"{name}.c0.wq", w0)
            keep(f"{name}.c0.mr", mr)
            keep(f"{name}.c0.tb", tb)

            acc = self._group_mac(q, j, w0, f"{name}.c0")
            v = round_away_shift(acc * mr[:, :, None, None], sr - EB)
            v = round_away_shift(v + tb[:, :, None, None], EB)
            keep(f"{name}.pre0", v)
            for idx, tag in ((2, "h0"), (4, "h1")):
                u = self._silu_fix(v) + LO
                q, j = self.quantize(u, int(self.cfg["g_hid"]), self.thr_hid, 0, 255)
                keep(f"{name}.{tag}.q", q)
                keep(f"{name}.{tag}.j", j)
                wshift = int(self.cfg["kw"]) - self._i(f"{name}.c{idx}.wk")
                acc = self._group_mac(
                    q, j, self._i(f"{name}.c{idx}.wq"), f"{name}.c{idx}", wshift
                )
                acc = acc + self._i(f"{name}.c{idx}.bq")[None, :, None, None]
                self._acc32(acc, f"{name}.c{idx}+bias")
                v = mulshift(
                    acc,
                    self._i(f"{name}.c{idx}.M")[None, :, None, None],
                    self._i(f"{name}.c{idx}.S")[None, :, None, None],
                )
                keep(f"{name}.pre1" if idx == 2 else f"{name}.logit", v)
            prob = self._i("sigmoid.lut")[np.clip(v, -LIM, LIM - 1) + LIM]
            keep(f"{name}.prob", prob)
            return prob

        char = branch("char", off_c)
        scene = branch("scene", off_s)
        alpha = char[:, 3:4]
        image_q = round_away_div(
            alpha * char[:, :3] + (SIGMOID_LEVELS - alpha) * scene, SIGMOID_LEVELS
        )
        image_q = np.clip(image_q, 0, 255).astype(np.uint8)
        keep("image.q", image_q)
        result: dict[str, Any] = {
            "image_q": image_q,
            "alpha_q": alpha.astype(np.uint8),
            "image": image_q.astype(np.float32) / 255.0,
            "alpha": alpha.astype(np.float32) / 255.0,
            "char_rgb": char[:, :3].astype(np.float32) / 255.0,
            "scene_rgb": scene.astype(np.float32) / 255.0,
        }
        if collect:
            result["layers"] = layers
        return result


# ---------------------------------------------------------------------------
# cost inventory
# ---------------------------------------------------------------------------


def cost_summary(config: Mapping[str, Any], cfg: Mapping[str, Any], params, *, resolution, fps: float):
    c = int(config.get("channels", 16))
    z = int(config.get("z_dim", 16))
    fh = int(config.get("frame_hidden", 64))
    ph = int(config.get("pixel_hidden", 32))
    in_dim = int(config.get("input_dim", 36))
    warp_dim = 2 * int(config.get("warp_grid", 16)) ** 2
    dyn = _dyn_geometry(config)
    k, d = dyn["basis"], dyn["table"]
    height, width = _as_hw(resolution)
    fb = int(cfg["frame_bits"])
    limbs = 1 if fb == 8 else 2      # INT8 x INT16 == two INT8 x INT8 passes

    frame_mlp = in_dim * fh + fh * fh + fh * z + 2 * fh * warp_dim + (fh * k if k else 0)
    film_fold = 2 * (2 * c * z + 2 * ph * c + ph * c)   # film linear, W*gain + normalise, W@beta
    dyn_blend = k * c * d * d
    frame_int8_macs = frame_mlp * limbs + film_fold * limbs + dyn_blend

    char_mlp = c * ph + ph * ph + ph * 4
    scene_mlp = c * ph + ph * ph + ph * 3
    sampling = 4 * c * 2
    dyn_px = (4 * c + 3) + 3 * c if k else 0
    warp_up = 4 * 2 * 2
    compose = 3 * 2
    px = char_mlp + scene_mlp + sampling + dyn_px + warp_up + compose
    g_in, g_hid = int(cfg["g_in"]), int(cfg["g_hid"])
    shift_combine = (g_in * ph + g_hid * ph + g_hid * 4) + (g_in * ph + g_hid * ph + g_hid * 3)
    requant = 2 * ph * 2 + 4 + 3
    luts = 2 * ph * 2 + 4 + 3
    exp_bits = max(1, math.ceil(math.log2(max(int(cfg["jmax_in"]), int(cfg["jmax_hid"])) + 1)))

    per_frame = px * height * width + frame_int8_macs
    dsp = math.ceil(per_frame * float(fps) / (250e6 * 2.0 * 0.7))
    weight_bytes = sum(int(np.asarray(v).size) for name, v in params.items() if name.endswith(".wq"))
    # static weight-block exponents (2 bits each for kw <= 3), rounded up to bytes
    wexp_bits = max(1, math.ceil(math.log2(int(cfg["kw"]) + 1))) if int(cfg["kw"]) else 0
    weight_exp_bytes = math.ceil(
        sum(int(np.asarray(v).size) for name, v in params.items() if name.endswith(".wk")) * wexp_bits / 8
    )
    master_bytes = sum(int(np.asarray(v).nbytes) for name, v in params.items() if name.endswith(".c0.wm"))
    table_bytes = sum(int(np.asarray(params[f"{n}.table.q"]).size) for n in ("char", "scene"))
    basis_bytes = int(np.asarray(params["dyn.basis.q"]).size) if k else 0
    lut_bytes = sum(int(np.asarray(v).nbytes) for name, v in params.items() if name.endswith(".lut"))
    return {
        "resolution": [height, width],
        "fps": float(fps),
        "renderer_macs_per_pixel": int(px),
        "renderer_macs_per_pixel_detail": {
            "char_mlp": char_mlp, "scene_mlp": scene_mlp, "feature_sampling": sampling,
            "dyn_sampling_add": dyn_px, "warp_upsample": warp_up, "compose": compose,
            "film": 0,
        },
        "per_pixel_extra": {
            "shift_combines": int(shift_combine),
            "requantize_multiplies": int(requant),
            "lut_lookups": int(luts),
            "note": "shift combines use no multiplier; requantize is the spec's acc*M>>S, "
                    "one per activation, present in every INT8 pipeline and not counted "
                    "as a MAC by the per-tensor inventory either",
        },
        "frame_macs_int8": int(frame_int8_macs),
        "frame_macs_detail": {
            "frame_net": int(frame_mlp), "limbs": limbs, "film_fold": int(film_fold),
            "dyn_blend": int(dyn_blend),
        },
        "macs_per_frame": int(per_frame),
        "gmacs_per_second": round(per_frame * float(fps) / 1e9, 4),
        "frame_path_share": float(frame_mlp * limbs + film_fold * limbs) / float(per_frame),
        "fpga_estimate": {
            "assumption": f"{height}x{width} @ {float(fps):g} fps, 250 MHz, 2 INT8 MAC/DSP/cycle, 70% utilisation",
            "dsp": int(dsp),
        },
        "weight_bytes": int(weight_bytes),
        "weight_exponent_bytes": int(weight_exp_bytes),
        "conv0_master_bytes": int(master_bytes),
        "feature_table_bytes": int(table_bytes),
        "dyn_basis_bytes": int(basis_bytes),
        "lut_bytes": int(lut_bytes),
        "total_parameter_bytes": int(
            weight_bytes + weight_exp_bytes + master_bytes + table_bytes + basis_bytes + lut_bytes
        ),
        "bits": {
            "weights": 8,
            "weight_exponent_bits_per_block": wexp_bits,
            "weight_block": f"conv2/conv4: one exponent per (output, {ph // g_hid} inputs)",
            "feature_tables": 8,
            "pixel_activation_mantissa": 8,
            "pixel_exponent_bits_per_group": exp_bits,
            "pixel_bits_per_activation": {
                "conv0_in": round(8 + exp_bits * g_in / c, 2),
                "hidden": round(8 + exp_bits * g_hid / ph, 2),
            },
            "frame_activations": fb,
            "conv0_master_weights": fb,
            "accumulators": 32,
            "coordinates": f"Q{COORD_BITS}",
        },
    }


# ---------------------------------------------------------------------------
# export
# ---------------------------------------------------------------------------


def export_bfp(
    model,
    stats: Mapping[str, np.ndarray] | None,
    out_dir: str | Path,
    *,
    cfg: Mapping[str, Any] | None = None,
    scales: Mapping[str, Any] | None = None,
    resolution: Sequence[int] | None = None,
    fps: float = 60.0,
    checkpoint: str | Path | None = None,
) -> dict[str, Any]:
    """Write ``int8.npz`` + ``int8.json`` for the bfp program.

    ``scales`` (from a QAT checkpoint) overrides the freshly derived ones so
    the export uses exactly the grids the weights were trained on.
    """
    cfg = default_cfg(**dict(cfg or {}))
    config = model.to_config()
    state = model.state_dict()
    if scales is None:
        if stats is None:
            raise ValueError("export_bfp needs calibration stats or frozen scales")
        scales = derive_scales(state, stats, cfg, config)
    scales = {k: np.asarray(v, dtype=np.float64) for k, v in scales.items()}
    params = build_params(state, scales, cfg, config)
    if resolution is None:
        resolution = config.get("resolution", (512, 512))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays = dict(params)
    arrays["config_json"] = np.asarray(json.dumps(config))
    arrays["bfp_json"] = np.asarray(json.dumps(cfg))
    np.savez_compressed(out_dir / "int8.npz", **arrays)
    summary = cost_summary(config, cfg, params, resolution=resolution, fps=fps)
    manifest = {
        "format": BFP_FORMAT,
        "checkpoint": str(checkpoint) if checkpoint else None,
        "model": config,
        "bfp": cfg,
        "summary": summary,
        "scales": {k: [float(x) for x in np.asarray(v).reshape(-1)] for k, v in scales.items()},
        "integer_program": {
            "weights": "symmetric INT8, per output channel; conv2/conv4 add one static "
                       "power-of-two exponent per (output channel, input group)",
            "feature_tables": "INT8, per channel",
            "pixel_activations": "INT8 mantissa (conv0 input signed, post-SiLU unsigned) with one "
                                 "power-of-two exponent per channel group and pixel",
            "mac": "INT8 x INT8 group accumulators, left-shift combine, INT32",
            "nonlinearity": f"{2 * LIM}-entry SiLU / sigmoid LUT indexed by the scaled accumulator",
            "film": "folded into conv0 once per frame (INT8 rows, INT32 bias)",
            "coordinates": f"Q{COORD_BITS}; warp nodes upsampled in fixed point",
            "frame_path": f"{cfg['frame_bits']}-bit activations (FrameNet, FiLM generator input)",
        },
    }
    (out_dir / "int8.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _load_calibration(args, model, device):
    """FrameNet bank + rendered calibration inputs from train clips only."""
    from .data import ClipDataset
    from .train import _split_entries

    dataset = ClipDataset(args.data_root, split=args.split, resolution=args.resolution, load_mask=False)
    entries = dataset.clips
    if float(args.val_fraction) > 0.0:
        entries, _val = _split_entries(dataset.clips, float(args.val_fraction))
    motion = np.concatenate([clip.motion for clip in entries], axis=0)
    velocity = np.concatenate([clip.velocity for clip in entries], axis=0)
    x = np.concatenate([motion, velocity], axis=1).astype(np.float32)

    def pick(count):
        if count <= 0 or count >= len(x):
            return x
        return x[np.linspace(0, len(x) - 1, count).round().astype(int)]

    return pick(int(args.bank)), pick(int(args.calib_frames))


def main(argv: Sequence[str] | None = None) -> int:
    import torch

    from .evaluate import load_checkpoint_model

    parser = argparse.ArgumentParser(description="Export the shared-exponent INT8 program (bfp).")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--data-root", default="data/pool512")
    parser.add_argument("--split", default="train")
    parser.add_argument("--val-fraction", type=float, default=0.05,
                        help="hold these train clips out of calibration (same split as training)")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--bank", type=int, default=20000, help="motion vectors for FrameNet ranges")
    parser.add_argument("--calib-frames", type=int, default=64, help="rendered calibration frames")
    parser.add_argument("--frame-bits", type=int, default=16, choices=(8, 16))
    parser.add_argument("--g-in", type=int, default=8)
    parser.add_argument("--g-hid", type=int, default=16)
    parser.add_argument("--fps", type=float, default=60.0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    model, _config, payload = load_checkpoint_model(args.checkpoint, device=device)
    model.eval()
    cfg = default_cfg(frame_bits=args.frame_bits, g_in=args.g_in, g_hid=args.g_hid)
    scales = None
    stats = None
    meta = payload.get("bfp") if isinstance(payload, dict) else None
    if meta:
        cfg, scales = meta["cfg"], meta["scales"]
        print("[bfp] QAT checkpoint: exporting on its frozen scales")
    else:
        bank, calib = _load_calibration(args, model, device)
        stats = collect_stats(model, bank, calib, resolution=args.resolution, device=device)
    manifest = export_bfp(
        model, stats, args.out, cfg=cfg, scales=scales,
        resolution=(args.resolution, args.resolution), fps=args.fps, checkpoint=args.checkpoint,
    )
    s = manifest["summary"]
    print(
        f"[bfp] wrote {args.out}: {s['renderer_macs_per_pixel']} MAC/pixel, "
        f"{s['gmacs_per_second']} GMAC/s, DSP~{s['fpga_estimate']['dsp']}, "
        f"{s['total_parameter_bytes']} parameter bytes"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
