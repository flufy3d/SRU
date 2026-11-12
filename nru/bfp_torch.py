"""PyTorch integer simulation of the bfp program (see :mod:`nru.bfp`).

Written independently of :class:`nru.bfp.BfpReference` so the two cross-check
each other: the reference computes every layer as ``G`` group accumulators
combined by left shifts (the hardware shape) and finds exponents with a
threshold loop; this module shifts the mantissas first, runs one exact float64
convolution, and finds exponents with ``bucketize``.  Integer arithmetic makes
both forms equal; ``tests/test_bfp.py`` asserts ``max_abs_diff == 0`` on every
collected tensor.

float64 holds every accumulator exactly (``|acc| < 2**31 << 2**53``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .bfp import (
    BFP_FORMAT,
    DYN_BLEND_SHIFT,
    EB,
    FR,
    GB,
    IN_SHIFT,
    LIM,
    LIMF,
    LO,
    LOF,
    bfp_thresholds,
    is_bfp,
)
from .reference_int import (
    COORD_BITS,
    COORD_ONE,
    DYN_TAPER_GAIN,
    SIGMOID_LEVELS,
    base_grid_q12,
    load_int8,
    upsample_coords_q12,
)

__all__ = ["BfpTorchModel"]


def _rshift(x: torch.Tensor, shift) -> torch.Tensor:
    """``round_away(x / 2**shift)`` for int64 tensors (shift scalar or tensor)."""
    s = torch.as_tensor(shift, dtype=torch.int64, device=x.device)
    safe = s.clamp(min=1)
    half = torch.ones_like(safe) << (safe - 1)
    mag = (x.abs() + half) >> safe
    out = torch.where(x < 0, -mag, mag)
    return torch.where(s == 0, x, out)


def _mulshift(x: torch.Tensor, m: torch.Tensor, s) -> torch.Tensor:
    return _rshift(x.to(torch.int64) * m, s)


def _div_round(num: torch.Tensor, den: torch.Tensor) -> torch.Tensor:
    mag = torch.div(num.abs() + torch.div(den, 2, rounding_mode="floor"), den, rounding_mode="floor")
    return torch.where(num < 0, -mag, mag)


class BfpTorchModel:
    """Batched integer simulation; ``forward`` mirrors ``BfpReference.forward``."""

    def __init__(
        self,
        int8: str | Path | Mapping[str, np.ndarray],
        config: Mapping[str, Any] | None = None,
        *,
        device: str | torch.device = "cpu",
    ) -> None:
        if isinstance(int8, (str, Path)):
            params, stored = load_int8(int8)
            config = config or stored
        else:
            params = dict(int8)
        if config is None:
            raise ValueError("config is required when params are passed directly")
        if not is_bfp(params):
            raise ValueError("not a bfp export (missing bfp_json)")
        self.cfg = json.loads(str(np.asarray(params["bfp_json"]).item()))
        if self.cfg.get("format") != BFP_FORMAT:
            raise ValueError(f"unsupported bfp format {self.cfg.get('format')!r}")
        if int(np.asarray(params["coord_bits"]).reshape(())) != COORD_BITS:
            raise ValueError("bfp export was written with a different COORD_BITS")
        self.config = dict(config)
        self.device = torch.device(device)
        self.channels = int(self.config.get("channels", 16))
        self.warp_grid = int(self.config.get("warp_grid", 16))
        self.frame_bits = int(self.cfg["frame_bits"])
        self.dyn_basis = int(self.config.get("dyn_basis", 0) or 0)
        self.i: dict[str, torch.Tensor] = {}      # integer parameters
        self.w: dict[str, torch.Tensor] = {}      # weights as exact float64
        for name, value in params.items():
            arr = np.asarray(value)
            if arr.dtype.kind in "US" or name == "f.in.scale":
                continue
            self.i[name] = torch.as_tensor(arr.astype(np.int64), device=self.device)
            if name.endswith(".wq") or name.endswith(".wm") or name == "dyn.basis.q":
                self.w[name] = self.i[name].to(torch.float64)
        self.in_scale = torch.as_tensor(
            np.asarray(params["f.in.scale"], dtype=np.float64), device=self.device
        )
        # conv2/conv4: fold the static weight-block exponents into exact
        # integer weights on the common unit ws * 2**-kw.
        kw = int(self.cfg["kw"])
        for name in ("char", "scene"):
            for idx in (2, 4):
                wq = self.i[f"{name}.c{idx}.wq"]
                wk = self.i[f"{name}.c{idx}.wk"]
                per = wq.shape[1] // wk.shape[1]
                self.w[f"{name}.c{idx}.weff"] = (
                    wq << (kw - wk.repeat_interleave(per, dim=1))
                ).to(torch.float64)
        self.thr_in = torch.as_tensor(bfp_thresholds(127, int(self.cfg["jmax_in"])), device=self.device)
        self.thr_hid = torch.as_tensor(bfp_thresholds(255, int(self.cfg["jmax_hid"])), device=self.device)
        self._grid: dict[tuple[int, int], torch.Tensor] = {}
        self._up: dict[tuple[int, int], torch.Tensor] = {}

    # -- FrameNet -----------------------------------------------------------
    def _linear(self, x: torch.Tensor, key: str) -> torch.Tensor:
        acc = torch.round(x.to(torch.float64) @ self.w[f"{key}.wq"].t()).to(torch.int64)
        return acc + self.i[f"{key}.bq"]

    def _frame_act(self, v: torch.Tensor, key: str) -> torch.Tensor:
        h = self.i["f.silu.lut"][v.clamp(-LIMF, LIMF - 1) + LIMF]
        h = torch.where(v >= LIMF, v, h)
        h = torch.where(v < -LIMF, torch.zeros_like(h), h)
        if self.frame_bits == 16:
            return h.clamp(-32768, 32767)
        return _mulshift(h + LOF, self.i[f"{key}.M"], self.i[f"{key}.S"]).clamp(0, 255)

    def _warp_nodes(self, a: torch.Tensor, key: str) -> torch.Tensor:
        acc = self._linear(a, key)
        if self.frame_bits == 16:
            off = _mulshift(acc, self.i[f"{key}.M"], self.i[f"{key}.S"])
        else:
            zp = self.i[f"{key}.zp"]
            q = (_mulshift(acc, self.i[f"{key}.M"], self.i[f"{key}.S"]) + zp).clamp(0, 255)
            off = _mulshift(q - zp, self.i[f"{key}.Mo"], self.i[f"{key}.So"])
        g = self.warp_grid
        return off.reshape(a.shape[0], 2, g, g)

    def _upsample(self, off: torch.Tensor, height: int, width: int) -> torch.Tensor:
        g = off.shape[-1]

        def axis(size: int):
            key = (size, g)
            if key not in self._up:
                self._up[key] = torch.as_tensor(
                    upsample_coords_q12(size, g).astype(np.int64), device=self.device
                )
            u = self._up[key]
            i0 = (u >> COORD_BITS).clamp(0, g - 1)
            return i0, (i0 + 1).clamp(max=g - 1), u - i0 * COORD_ONE

        x0, x1, fx = axis(width)
        y0, y1, fy = axis(height)
        fx = fx.view(1, 1, 1, -1)
        fy = fy.view(1, 1, -1, 1)
        top, bottom = off[:, :, y0, :], off[:, :, y1, :]
        h0 = _rshift(top[..., x0] * (COORD_ONE - fx) + top[..., x1] * fx, COORD_BITS)
        h1 = _rshift(bottom[..., x0] * (COORD_ONE - fx) + bottom[..., x1] * fx, COORD_BITS)
        return _rshift(h0 * (COORD_ONE - fy) + h1 * fy, COORD_BITS)

    # -- sampling -----------------------------------------------------------
    @staticmethod
    def _index(gx: torch.Tensor, gy: torch.Tensor, table_h: int, table_w: int):
        gx = gx.clamp(-COORD_ONE, COORD_ONE)
        gy = gy.clamp(-COORD_ONE, COORD_ONE)
        ix = ((gx + COORD_ONE) * (table_w - 1)) >> 1
        iy = ((gy + COORD_ONE) * (table_h - 1)) >> 1
        x0 = (ix >> COORD_BITS).clamp(0, table_w - 1)
        y0 = (iy >> COORD_BITS).clamp(0, table_h - 1)
        fx8 = (ix - x0 * COORD_ONE + (1 << (COORD_BITS - 9))) >> (COORD_BITS - 8)
        fy8 = (iy - y0 * COORD_ONE + (1 << (COORD_BITS - 9))) >> (COORD_BITS - 8)
        return x0, (x0 + 1).clamp(max=table_w - 1), y0, (y0 + 1).clamp(max=table_h - 1), fx8, fy8

    def _sample_shared(self, table: torch.Tensor, gx, gy) -> torch.Tensor:
        x0, x1, y0, y1, fx8, fy8 = self._index(gx, gy, table.shape[1], table.shape[2])
        fx8, fy8 = fx8[None], fy8[None]
        top = table[:, y0, x0] * (256 - fx8) + table[:, y0, x1] * fx8
        bottom = table[:, y1, x0] * (256 - fx8) + table[:, y1, x1] * fx8
        return (top * (256 - fy8) + bottom * fy8).permute(1, 0, 2, 3).contiguous()

    def _sample_batch(self, table: torch.Tensor, gx, gy) -> torch.Tensor:
        x0, x1, y0, y1, fx8, fy8 = self._index(gx, gy, table.shape[2], table.shape[3])
        b = torch.arange(table.shape[0], device=table.device).view(-1, 1, 1)
        t = table.permute(0, 2, 3, 1)
        fx8, fy8 = fx8[..., None], fy8[..., None]
        top = t[b, y0, x0] * (256 - fx8) + t[b, y0, x1] * fx8
        bottom = t[b, y1, x0] * (256 - fx8) + t[b, y1, x1] * fx8
        return (top * (256 - fy8) + bottom * fy8).permute(0, 3, 1, 2).contiguous()

    def _dyn_table(self, dq: torch.Tensor):
        basis = self.w["dyn.basis.q"]
        k, c, d, _ = basis.shape
        acc = torch.round(dq.to(torch.float64) @ basis.reshape(k, -1)).to(torch.int64)
        acc = acc.reshape(dq.shape[0], c, d, d)
        amax = acc.abs().amax(dim=(2, 3))
        safe = amax.clamp(min=1)
        mult = torch.div(
            127 * (1 << DYN_BLEND_SHIFT) + torch.div(safe, 2, rounding_mode="floor"),
            safe,
            rounding_mode="floor",
        )
        mult = torch.where(amax > 0, mult, torch.zeros_like(mult))
        table = _rshift(acc * mult[:, :, None, None], DYN_BLEND_SHIFT).clamp(-127, 127)
        return table, amax

    # -- shared-exponent quantizer / MAC --------------------------------------
    @staticmethod
    def quantize(f: torch.Tensor, groups: int, thr: torch.Tensor, qmin: int, qmax: int):
        batch, channels, height, width = f.shape
        per = channels // groups
        mag = f.abs().view(batch, groups, per, height, width).amax(dim=2)
        j = torch.bucketize(mag, thr)                 # thresholds strictly below mag
        q = _rshift(f, j.repeat_interleave(per, dim=1)).clamp(qmin, qmax)
        return q, j

    @staticmethod
    def _mac(q: torch.Tensor, j: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Exact ``sum_c W[o,c] * (q[c] << j[group(c)])`` via one float64 product."""
        per = q.shape[1] // j.shape[1]
        x = (q << j.repeat_interleave(per, dim=1)).to(torch.float64)
        if weight.dim() == 3:
            acc = torch.einsum("boc,bchw->bohw", weight, x)
        else:
            acc = F.conv2d(x, weight[:, :, None, None])
        return torch.round(acc).to(torch.int64)

    def _silu_fix(self, v: torch.Tensor) -> torch.Tensor:
        h = self.i["silu.lut"][v.clamp(-LIM, LIM - 1) + LIM]
        h = torch.where(v >= LIM, v, h)
        return torch.where(v < -LIM, torch.zeros_like(h), h)

    # -- forward --------------------------------------------------------------
    @torch.no_grad()
    def forward(
        self,
        motion: torch.Tensor,
        velocity: torch.Tensor,
        resolution: Sequence[int] | None = None,
        collect: bool = False,
    ) -> dict[str, Any]:
        i = self.i
        if resolution is None:
            resolution = self.config.get("resolution", (256, 256))
        if isinstance(resolution, (int, np.integer)):
            height = width = int(resolution)
        else:
            height, width = int(resolution[0]), int(resolution[1])
        c = self.channels
        layers: dict[str, torch.Tensor] = {}

        def keep(name, value):
            if collect:
                layers[name] = value.clone()

        qf = 127 if self.frame_bits == 8 else 32767
        x = torch.cat([motion, velocity], dim=1).to(device=self.device, dtype=torch.float64)
        x = x / self.in_scale[None, :]
        xq = (torch.sign(x) * torch.floor(x.abs() + 0.5)).clamp(-qf, qf).to(torch.int64)
        keep("frame.in.q", xq)
        v = _mulshift(self._linear(xq, "f.t0"), i["f.t0.M"], i["f.t0.S"])
        a = self._frame_act(v, "f.h0")
        keep("frame.pre0", v)
        keep("frame.h0.q", a)
        v = _mulshift(self._linear(a, "f.t2"), i["f.t2.M"], i["f.t2.S"])
        a = self._frame_act(v, "f.h1")
        keep("frame.pre1", v)
        keep("frame.h1.q", a)
        zq = _mulshift(self._linear(a, "f.z"), i["f.z.M"], i["f.z.S"]).clamp(-qf, qf)
        keep("frame.z.q", zq)
        off_c = self._warp_nodes(a, "f.cw")
        off_s = self._warp_nodes(a, "f.sw")
        keep("frame.cw.off", off_c)
        keep("frame.sw.off", off_s)
        dyn_table = dyn_max = None
        if self.dyn_basis:
            dq = _mulshift(self._linear(a, "f.dyn"), i["f.dyn.M"], i["f.dyn.S"]).clamp(-127, 127)
            dyn_table, dyn_max = self._dyn_table(dq)
            keep("frame.dyn.q", dq)
            keep("dyn.table.q", dyn_table)
            keep("dyn.max", dyn_max)

        key = (height, width)
        if key not in self._grid:
            self._grid[key] = torch.as_tensor(base_grid_q12(height, width), device=self.device)
        base = self._grid[key]

        def branch(name: str, off: torch.Tensor) -> torch.Tensor:
            up = self._upsample(off, height, width)
            gx = base[None, :, :, 0] + up[:, 0]
            gy = base[None, :, :, 1] + up[:, 1]
            keep(f"{name}.grid", torch.stack([gx, gy], dim=1))
            s = self._sample_shared(i[f"{name}.table.q"], gx, gy)
            keep(f"{name}.sample", s)
            if name == "char" and dyn_table is not None:
                cen, im, ish = i["dyn.center"], i["dyn.inv_m"], i["dyn.inv_s"]
                lx = _rshift((gx - cen[0]) * im[0], int(ish[0]))
                ly = _rshift((gy - cen[1]) * im[1], int(ish[1]))
                tx = ((COORD_ONE - lx.abs()) * DYN_TAPER_GAIN).clamp(0, COORD_ONE)
                ty = ((COORD_ONE - ly.abs()) * DYN_TAPER_GAIN).clamp(0, COORD_ONE)
                taper = _rshift(tx * ty, COORD_BITS)
                d = self._sample_batch(dyn_table, lx, ly)
                dt = _rshift(d * taper[:, None], COORD_BITS)
                m2 = _mulshift(dyn_max, i["char.in.K2"], i["char.in.K2s"])
                f = _rshift(
                    s * i["char.in.M1"][None, :, None, None] + dt * m2[:, :, None, None], IN_SHIFT
                )
                keep("char.dyn.taper", taper)
                keep("char.dyn.sample", d)
            else:
                f = _rshift(s, 16 - FR)
            keep(f"{name}.in.f", f)
            q, j = self.quantize(f, int(self.cfg["g_in"]), self.thr_in, -127, 127)
            keep(f"{name}.in.q", q)
            keep(f"{name}.in.j", j)

            facc = self._linear(zq, f"{name}.film")
            gain = _mulshift(facc[:, :c], i[f"{name}.film.Mg"], i[f"{name}.film.Sg"]) + (1 << GB)
            beta = _mulshift(facc[:, c:], i[f"{name}.film.Mb"], i[f"{name}.film.Sb"])
            wm = i[f"{name}.c0.wm"]
            prod = wm[None] * gain[:, None, :]
            pmax = prod.abs().amax(dim=2)
            w0 = _div_round(prod * 127, pmax.clamp(min=1)[:, :, None]).clamp(-127, 127)
            mr = _mulshift(pmax, i[f"{name}.c0.KR"], i[f"{name}.c0.KRs"])
            bias = i[f"{name}.c0.bm"][None] + torch.round(
                beta.to(torch.float64) @ self.w[f"{name}.c0.wm"].t()
            ).to(torch.int64)
            tb = _mulshift(bias, i[f"{name}.c0.KB"], i[f"{name}.c0.KBs"])
            sr = i[f"{name}.c0.SR"].view(1, -1, 1, 1)
            keep(f"{name}.film.gain", gain)
            keep(f"{name}.film.beta", beta)
            keep(f"{name}.c0.wq", w0)
            keep(f"{name}.c0.mr", mr)
            keep(f"{name}.c0.tb", tb)

            acc = self._mac(q, j, w0.to(torch.float64))
            v = _rshift(acc * mr[:, :, None, None], sr - EB)
            v = _rshift(v + tb[:, :, None, None], EB)
            keep(f"{name}.pre0", v)
            for idx, tag in ((2, "h0"), (4, "h1")):
                u = self._silu_fix(v) + LO
                q, j = self.quantize(u, int(self.cfg["g_hid"]), self.thr_hid, 0, 255)
                keep(f"{name}.{tag}.q", q)
                keep(f"{name}.{tag}.j", j)
                acc = self._mac(q, j, self.w[f"{name}.c{idx}.weff"])
                acc = acc + i[f"{name}.c{idx}.bq"].view(1, -1, 1, 1)
                v = _mulshift(
                    acc, i[f"{name}.c{idx}.M"].view(1, -1, 1, 1), i[f"{name}.c{idx}.S"].view(1, -1, 1, 1)
                )
                keep(f"{name}.pre1" if idx == 2 else f"{name}.logit", v)
            prob = i["sigmoid.lut"][v.clamp(-LIM, LIM - 1) + LIM]
            keep(f"{name}.prob", prob)
            return prob

        char = branch("char", off_c)
        scene = branch("scene", off_s)
        alpha = char[:, 3:4]
        num = alpha * char[:, :3] + (SIGMOID_LEVELS - alpha) * scene
        half = SIGMOID_LEVELS // 2
        image_q = torch.div(num + half, SIGMOID_LEVELS, rounding_mode="floor").clamp(0, 255)
        image_q = image_q.to(torch.uint8)
        keep("image.q", image_q)
        result: dict[str, Any] = {
            "image_q": image_q,
            "alpha_q": alpha.to(torch.uint8),
            "image": image_q.to(torch.float32) / 255.0,
            "alpha": alpha.to(torch.float32) / 255.0,
            "char_rgb": char[:, :3].to(torch.float32) / 255.0,
            "scene_rgb": scene.to(torch.float32) / 255.0,
        }
        if collect:
            result["layers"] = layers
        return result
