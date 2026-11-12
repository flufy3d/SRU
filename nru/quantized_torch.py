"""PyTorch integer simulation of the A3 quantized student.

Every tensor that represents an activation or a weight is held as an integer
tensor (``int64`` internally; ``float32`` is only used as the matmul carrier and
is converted back with an explicit ``round`` after each accumulate).  The
program is identical to :class:`nru.reference_int.Int8Reference`; the test
suite asserts ``max_abs_diff == 0`` on every intermediate tensor and the final
image.

Why float32 matmul is still exact
---------------------------------
All inputs are integers in ``[-127, 127]`` and a dot product over ``n`` inputs is
bounded by ``n * 127 * 127`` (``n <= 1040`` stays below ``2**24``; wider layers
use a float64 carrier).  Every
partial sum is therefore exactly representable in float32, and the result is
converted back to an integer with ``round``.  The requantization multiply
(``acc * M``) *is* done in int64 because it can exceed 2**24.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .reference_int import (
    BILINEAR_BITS,
    COORD_BITS,
    COORD_ONE,
    DYN_TAPER_GAIN,
    INT8_MAX,
    INT8_MIN,
    base_grid_q12,
    load_int8,
    upsample_coords_q12,
)

__all__ = ["QuantizedTorchModel"]


class QuantizedTorchModel:
    """Integer PyTorch mirror of ``nru.reference_int.Int8Reference``."""

    def __init__(
        self,
        int8: str | Path | Mapping[str, np.ndarray],
        config: Mapping[str, Any] | None = None,
        *,
        device: torch.device | str = "cpu",
    ):
        if isinstance(int8, (str, Path)):
            params, stored_config = load_int8(int8)
        else:
            params = {str(k): np.asarray(v) for k, v in int8.items()}
            config_json = params.pop("config_json", None)
            stored_config = (
                json.loads(str(np.asarray(config_json).item()))
                if config_json is not None
                else {}
            )
        self.p = params
        if "coord_bits" not in params:
            raise ValueError(
                "legacy int8.npz without coord_bits (exported with Q12); re-export"
                " with the current nru.quantize before evaluating"
            )
        stored_bits = int(np.asarray(params["coord_bits"]).reshape(()))
        if stored_bits != COORD_BITS:
            raise ValueError(
                f"int8.npz was exported with coord_bits={stored_bits}, but this "
                f"build uses COORD_BITS={COORD_BITS}; re-export or pin the build"
            )
        self.config = dict(config or stored_config)
        if not self.config:
            raise ValueError("int8 config missing")
        self.device = torch.device(device)
        if self.device.type == "cuda":
            # Keep float32 matmul exact; integer dot products stay below 2**24.
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        self.channels = int(self.config.get("channels", 16))
        self.z_dim = int(self.config.get("z_dim", 16))
        self.warp_grid = int(self.config.get("warp_grid", 16))

        self.q: dict[str, torch.Tensor] = {}
        self.wf: dict[str, torch.Tensor] = {}
        self.bi: dict[str, torch.Tensor] = {}
        for key, value in self.p.items():
            array = np.asarray(value)
            if key.endswith(".wq"):
                self.wf[key[: -len(".wq")]] = torch.from_numpy(
                    np.ascontiguousarray(array.astype(np.float32))
                ).to(self.device)
                continue
            if array.dtype == np.int8 or array.dtype == np.uint8 or np.issubdtype(array.dtype, np.integer):
                tensor = torch.from_numpy(np.ascontiguousarray(array.astype(np.int64)))
            else:
                tensor = torch.from_numpy(np.ascontiguousarray(array.astype(np.float32)))
            self.q[key] = tensor.to(self.device)
            if key.endswith(".bq"):
                self.bi[key[: -len(".bq")]] = self.q[key]

        self._base_cache: dict[tuple[int, int], torch.Tensor] = {}
        self._coord_cache: dict[tuple[int, int], torch.Tensor] = {}
        self.dyn_basis = int(self.config.get("dyn_basis", 0) or 0)
        self.dyn_dynamic = bool(
            int(np.asarray(self.p.get("char.dyn.dynamic", 0)).reshape(()))
        )
        self._dyn_basis_f: torch.Tensor | None = None
        self._dyn_basis_shape: tuple[int, ...] = ()

    # -- small accessors -------------------------------------------------
    def _scalar(self, key: str) -> float:
        return float(self.q[key].reshape(()).item())

    def _int(self, key: str) -> int:
        return int(self.q[key].reshape(()).item())

    # -- integer primitives ---------------------------------------------
    @staticmethod
    def _round_away_shift(num: torch.Tensor, shift) -> torch.Tensor:
        if isinstance(shift, int):
            if shift == 0:
                return num
            half = 1 << (shift - 1)
            magnitude = torch.bitwise_right_shift(num.abs() + half, shift)
            return torch.where(num < 0, -magnitude, magnitude)
        sh = shift.to(torch.int64, non_blocking=True)
        sh_safe = sh.clamp(min=1)
        half = torch.bitwise_left_shift(torch.ones_like(sh_safe), sh_safe - 1)
        magnitude = torch.bitwise_right_shift(num.abs() + half, sh_safe)
        out = torch.where(num < 0, -magnitude, magnitude)
        return torch.where(sh == 0, num, out)

    def _requant(
        self,
        acc: torch.Tensor,
        multiplier: torch.Tensor,
        shift: torch.Tensor,
        qmax: int = INT8_MAX,
    ) -> torch.Tensor:
        if acc.dim() == 4:
            multiplier = multiplier.reshape(1, -1, 1, 1)
            shift = shift.reshape(1, -1, 1, 1)
        product = acc.to(torch.int64) * multiplier.to(torch.int64)
        out = self._round_away_shift(product, shift)
        return out.clamp(-qmax, qmax)

    def _matmul(self, x_q: torch.Tensor, key: str) -> torch.Tensor:
        weight = self.wf[key]
        # float32 is an exact carrier while every partial sum stays below 2**24;
        # wider layers fall back to float64 (exact below 2**53).
        carrier = torch.float32 if weight.shape[1] * 127 * 127 < (1 << 24) else torch.float64
        acc_float = torch.matmul(x_q.to(carrier), weight.to(carrier).t())
        return torch.round(acc_float).to(torch.int64) + self.bi[key]

    def _linear(self, x_q: torch.Tensor, key: str) -> torch.Tensor:
        qmax = int(self.q.get(f"{key}.qmax", torch.tensor(INT8_MAX)).reshape(()).item())
        return self._requant(
            self._matmul(x_q, key), self.q[f"{key}.M"], self.q[f"{key}.S"], qmax
        )

    def _conv1x1(self, feat_q: torch.Tensor, key: str) -> torch.Tensor:
        batch, channels, height, width = feat_q.shape
        flat = feat_q.permute(0, 2, 3, 1).reshape(-1, channels)
        acc = self._matmul(flat, key)
        acc = acc.reshape(batch, height, width, -1).permute(0, 3, 1, 2)
        qmax = int(self.q.get(f"{key}.qmax", torch.tensor(INT8_MAX)).reshape(()).item())
        return self._requant(acc, self.q[f"{key}.M"], self.q[f"{key}.S"], qmax)

    def _lookup(self, x_q: torch.Tensor, key: str) -> torch.Tensor:
        lut = self.q[key]
        if lut.dim() == 1 and lut.numel() > 256:
            index = x_q.clamp(-32767, 32767) + 32767
            return lut[index]
        index = x_q.clamp(INT8_MIN, INT8_MAX) + 127
        if lut.dim() == 1:
            return lut[index]
        channel = torch.arange(lut.shape[0], device=lut.device).reshape(
            (1, -1) + (1,) * (x_q.dim() - 2)
        )
        return lut[channel, index]

    def _silu(self, x_q: torch.Tensor, key: str) -> torch.Tensor:
        return self._lookup(x_q, key)

    def _sigmoid(self, x_q: torch.Tensor, key: str) -> torch.Tensor:
        return self._lookup(x_q, key)

    # -- geometry --------------------------------------------------------
    def _base_grid(self, height: int, width: int) -> torch.Tensor:
        key = (height, width)
        grid = self._base_cache.get(key)
        if grid is None:
            grid = torch.from_numpy(base_grid_q12(height, width)).to(self.device)
            self._base_cache[key] = grid
        return grid

    def _upsample_coords(self, out_size: int, in_size: int) -> torch.Tensor:
        key = (out_size, in_size)
        coords = self._coord_cache.get(key)
        if coords is None:
            coords = torch.from_numpy(upsample_coords_q12(out_size, in_size)).to(self.device)
            self._coord_cache[key] = coords
        return coords

    @staticmethod
    def _source_index(gx: torch.Tensor, gy: torch.Tensor, table_h: int, table_w: int):
        gx = gx.clamp(-COORD_ONE, COORD_ONE)
        gy = gy.clamp(-COORD_ONE, COORD_ONE)
        ix = torch.bitwise_right_shift((gx + COORD_ONE) * (table_w - 1), 1)
        iy = torch.bitwise_right_shift((gy + COORD_ONE) * (table_h - 1), 1)
        return QuantizedTorchModel._pixel_index(ix, iy, table_h, table_w)

    @staticmethod
    def _pixel_index(ix: torch.Tensor, iy: torch.Tensor, table_h: int, table_w: int):
        ix = ix.clamp(0, (table_w - 1) * COORD_ONE)
        iy = iy.clamp(0, (table_h - 1) * COORD_ONE)
        x0 = torch.bitwise_right_shift(ix, COORD_BITS).clamp(0, table_w - 1)
        y0 = torch.bitwise_right_shift(iy, COORD_BITS).clamp(0, table_h - 1)
        fx = ix - x0 * COORD_ONE
        fy = iy - y0 * COORD_ONE
        x1 = (x0 + 1).clamp(max=table_w - 1)
        y1 = (y0 + 1).clamp(max=table_h - 1)
        return x0, x1, y0, y1, fx, fy

    @staticmethod
    def _interpolate_corners(v00, v01, v10, v11, fx, fy) -> torch.Tensor:
        fx = fx[:, None]
        fy = fy[:, None]
        wx0 = COORD_ONE - fx
        wy0 = COORD_ONE - fy
        h0 = QuantizedTorchModel._round_away_shift(v00 * wx0 + v01 * fx, BILINEAR_BITS)
        h1 = QuantizedTorchModel._round_away_shift(v10 * wx0 + v11 * fx, BILINEAR_BITS)
        return QuantizedTorchModel._round_away_shift(h0 * wy0 + h1 * fy, BILINEAR_BITS)

    @staticmethod
    def _gather_shared(table: torch.Tensor, y0, x0) -> torch.Tensor:
        channels = table.shape[0]
        height, width = x0.shape[1], x0.shape[2]
        flat = table.reshape(channels, -1)
        pos = (y0 * table.shape[2] + x0).reshape(-1)
        values = flat[:, pos]
        return values.reshape(channels, x0.shape[0], height, width).permute(1, 0, 2, 3)

    @staticmethod
    def _gather_batch(values: torch.Tensor, y0, x0) -> torch.Tensor:
        batch, channels = values.shape[0], values.shape[1]
        table_w = values.shape[3]
        height, width = x0.shape[1], x0.shape[2]
        flat = values.reshape(batch, channels, -1)
        pos = (y0 * table_w + x0).reshape(batch, 1, -1).expand(batch, channels, -1)
        gathered = flat.gather(2, pos)
        return gathered.reshape(batch, channels, height, width)

    def _sample_table(self, table_q: torch.Tensor, gx, gy) -> torch.Tensor:
        table_h, table_w = table_q.shape[1], table_q.shape[2]
        x0, x1, y0, y1, fx, fy = self._source_index(gx, gy, table_h, table_w)
        table = table_q.to(torch.int64)
        v00 = self._gather_shared(table, y0, x0)
        v01 = self._gather_shared(table, y0, x1)
        v10 = self._gather_shared(table, y1, x0)
        v11 = self._gather_shared(table, y1, x1)
        return self._interpolate_corners(v00, v01, v10, v11, fx, fy)

    def _upsample_warp(self, warp_q: torch.Tensor, height: int, width: int) -> torch.Tensor:
        grid = warp_q.shape[-1]
        batch = warp_q.shape[0]
        ux = self._upsample_coords(width, grid)[None, None, :]
        uy = self._upsample_coords(height, grid)[None, :, None]
        gx = ux.expand(batch, height, width)
        gy = uy.expand(batch, height, width)
        x0, x1, y0, y1, fx, fy = self._pixel_index(gx, gy, grid, grid)
        values = warp_q.to(torch.int64)
        v00 = self._gather_batch(values, y0, x0)
        v01 = self._gather_batch(values, y0, x1)
        v10 = self._gather_batch(values, y1, x0)
        v11 = self._gather_batch(values, y1, x1)
        return self._interpolate_corners(v00, v01, v10, v11, fx, fy)

    # -- per-frame expression layer (dyn) -------------------------------
    def _dyn_blend(self, dyn_q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        basis = self._dyn_basis_f
        if basis is None:
            raw = self.q["char.dyn.basis.q"]
            self._dyn_basis_shape = tuple(raw.shape)
            # K * 127 * 127 stays far below 2**24 for any sane K; guard anyway.
            carrier = torch.float32 if raw.shape[0] * 127 * 127 < (1 << 24) else torch.float64
            basis = raw.reshape(raw.shape[0], -1).to(carrier)
            self._dyn_basis_f = basis
            del self.q["char.dyn.basis.q"]  # keep one copy on the device
        _, channels, size_h, size_w = self._dyn_basis_shape
        acc = torch.round(torch.matmul(dyn_q.to(basis.dtype), basis)).to(torch.int64)
        acc = acc.reshape(dyn_q.shape[0], channels, size_h, size_w)
        if self.dyn_dynamic:
            acc_max = acc.abs().amax(dim=(2, 3))
            shift = self._int("char.dyn.blend_shift")
            qmax = int(
                self.q.get("char.dyn.blend_qmax", torch.tensor(INT8_MAX)).reshape(()).item()
            )
            safe = acc_max.clamp(min=1)
            numerator = torch.full_like(safe, qmax << shift)
            multiplier = torch.div(
                numerator + safe // 2, safe, rounding_mode="floor"
            )
            multiplier = torch.where(acc_max > 0, multiplier, torch.zeros_like(multiplier))
            out = self._round_away_shift(acc * multiplier[:, :, None, None], shift)
            return out.clamp(-qmax, qmax), acc_max
        return (
            self._requant(acc, self.q["char.dyn.blend_M"], self.q["char.dyn.blend_S"]),
            None,
        )

    def _dyn_local(self, gx: torch.Tensor, gy: torch.Tensor):
        center = self.q["char.dyn.center_q12"]
        inv_m = self.q["char.dyn.inv_half_m"]
        inv_s = self.q["char.dyn.inv_half_s"]
        lx = self._round_away_shift((gx - center[0]) * inv_m[0], int(inv_s[0]))
        ly = self._round_away_shift((gy - center[1]) * inv_m[1], int(inv_s[1]))
        return lx, ly

    @staticmethod
    def _dyn_taper(lx: torch.Tensor, ly: torch.Tensor) -> torch.Tensor:
        tx = ((COORD_ONE - lx.abs()) * DYN_TAPER_GAIN).clamp(0, COORD_ONE)
        ty = ((COORD_ONE - ly.abs()) * DYN_TAPER_GAIN).clamp(0, COORD_ONE)
        return QuantizedTorchModel._round_away_shift(tx * ty, COORD_BITS)

    def _sample_batch_table(self, table_q: torch.Tensor, gx, gy) -> torch.Tensor:
        table_h, table_w = table_q.shape[2], table_q.shape[3]
        x0, x1, y0, y1, fx, fy = self._source_index(gx, gy, table_h, table_w)
        values = table_q.to(torch.int64)
        v00 = self._gather_batch(values, y0, x0)
        v01 = self._gather_batch(values, y0, x1)
        v10 = self._gather_batch(values, y1, x0)
        v11 = self._gather_batch(values, y1, x1)
        return self._interpolate_corners(v00, v01, v10, v11, fx, fy)

    def _dyn_add(
        self,
        feat_q: torch.Tensor,
        dyn_feat_q: torch.Tensor,
        taper: torch.Tensor,
        acc_max: torch.Tensor | None = None,
    ) -> torch.Tensor:
        m1 = self.q["char.dyn.add_M1"].reshape(1, -1, 1, 1)
        feat_qmax = int(
            self.q.get("char.feat_sum.qmax", torch.tensor(INT8_MAX)).reshape(()).item()
        )
        tapered = dyn_feat_q.to(torch.int64) * taper[:, None]
        if self.dyn_dynamic:
            if acc_max is None:
                raise RuntimeError("dynamic dyn table requires the blend max")
            base = self.q["char.dyn.add_M2"].reshape(1, -1, 1, 1)
            norm_shift = self._int("char.dyn.add_norm_shift")
            m2 = self._round_away_shift(acc_max[:, :, None, None] * base, norm_shift)
            shift = self._int("char.dyn.add_S")
            acc = feat_q.to(torch.int64) * m1 + tapered * m2
            return self._round_away_shift(acc, shift).clamp(-feat_qmax, feat_qmax)
        m2 = self.q["char.dyn.add_M2"].reshape(1, -1, 1, 1)
        shift = self.q["char.dyn.add_S"].reshape(1, -1, 1, 1)
        acc = feat_q.to(torch.int64) * m1 + tapered * m2
        return self._round_away_shift(acc, shift).clamp(INT8_MIN, INT8_MAX)

    # -- FiLM ------------------------------------------------------------
    def _film(self, feat_q: torch.Tensor, z_q: torch.Tensor, prefix: str) -> torch.Tensor:
        channels = self.channels
        gamma_beta = self._linear(z_q, f"{prefix}.film")
        gamma_q = gamma_beta[:, :channels]
        beta_q = gamma_beta[:, channels:]
        gain = self._lookup(gamma_q, f"{prefix}.film.gamma_lut")
        beta_m = self.q[f"{prefix}.film.beta_m"]
        beta_s = self.q[f"{prefix}.film.beta_s"]
        if beta_m.dim():
            beta_m = beta_m.reshape(1, -1)
            beta_s = beta_s.reshape(1, -1)
        beta = self._round_away_shift(beta_q * beta_m, beta_s)
        acc = feat_q.to(torch.int64) * gain[:, :, None, None] + beta[:, :, None, None]
        act_qmax = int(
            self.q.get(
                f"{prefix}.film.act_qmax", torch.tensor(INT8_MAX)
            ).reshape(()).item()
        )
        return self._requant(
            acc,
            self.q[f"{prefix}.film.act_M"],
            self.q[f"{prefix}.film.act_S"],
            act_qmax,
        )

    # -- forward ---------------------------------------------------------
    @torch.no_grad()
    def forward(
        self,
        motion: torch.Tensor | np.ndarray,
        velocity: torch.Tensor | np.ndarray,
        resolution: Sequence[int] | int | None = None,
        collect: bool = False,
    ) -> dict[str, Any]:
        if not isinstance(motion, torch.Tensor):
            motion = torch.from_numpy(np.asarray(motion, dtype=np.float32))
        if not isinstance(velocity, torch.Tensor):
            velocity = torch.from_numpy(np.asarray(velocity, dtype=np.float32))
        motion = motion.to(device=self.device, dtype=torch.float32)
        velocity = velocity.to(device=self.device, dtype=torch.float32)
        if motion.ndim != 2 or motion.shape != velocity.shape:
            raise ValueError(f"bad motion/velocity shapes {motion.shape} / {velocity.shape}")
        if resolution is None:
            resolution = self.config.get("resolution", (256, 256))
        if isinstance(resolution, (int, np.integer)):
            height = width = int(resolution)
        else:
            height, width = int(resolution[0]), int(resolution[1])
        batch = motion.shape[0]
        layers: dict[str, torch.Tensor] = {}

        # Quantize the float input in float64 so the result matches NumPy.
        input_scale = self.q["frame.input_scale"].to(torch.float64)
        input_qmax = int(
            self.q.get("frame.input_qmax", torch.tensor(INT8_MAX)).reshape(()).item()
        )
        x = torch.cat([motion, velocity], dim=1).to(torch.float64)
        x_q = torch.clamp(
            torch.sign(x / input_scale) * torch.floor(torch.abs(x / input_scale) + 0.5),
            -input_qmax,
            input_qmax,
        ).to(torch.int64)
        if collect:
            layers["frame.input_q"] = x_q.clone()

        h = self._linear(x_q, "frame.trunk0")
        if collect:
            layers["frame.trunk0.q"] = h.clone()
        h = self._silu(h, "frame.silu0.lut")
        if collect:
            layers["frame.silu0.q"] = h.clone()
        h = self._linear(h, "frame.trunk2")
        if collect:
            layers["frame.trunk2.q"] = h.clone()
        h = self._silu(h, "frame.silu1.lut")
        if collect:
            layers["frame.silu1.q"] = h.clone()

        z_q = self._linear(h, "frame.z")
        char_warp_q = self._linear(h, "frame.char_warp").reshape(
            batch, 2, self.warp_grid, self.warp_grid
        )
        scene_warp_q = self._linear(h, "frame.scene_warp").reshape(
            batch, 2, self.warp_grid, self.warp_grid
        )
        if collect:
            layers["frame.z.q"] = z_q.clone()
            layers["frame.char_warp.q"] = char_warp_q.clone()
            layers["frame.scene_warp.q"] = scene_warp_q.clone()
        dyn_table_q = None
        dyn_max = None
        if self.dyn_basis:
            dyn_q = self._linear(h, "frame.dyn")
            dyn_table_q, dyn_max = self._dyn_blend(dyn_q)
            if collect:
                layers["frame.dyn.q"] = dyn_q.clone()
                layers["char.dyn_table.q"] = dyn_table_q.clone()
                if dyn_max is not None:
                    layers["char.dyn_table.max.q"] = dyn_max.clone()

        base = self._base_grid(height, width)

        def render(name: str, warp_q: torch.Tensor):
            table_q = self.q[f"{name}.table.q"].to(torch.int64)
            up_q = self._upsample_warp(warp_q, height, width)
            warp_m = self.q[f"warp.{name}.m"]
            warp_s = self.q[f"warp.{name}.s"]
            if warp_m.dim():
                warp_m = warp_m.reshape(1, -1, 1, 1)
                warp_s = warp_s.reshape(1, -1, 1, 1)
            offset_q12 = self._round_away_shift(up_q * warp_m, warp_s)
            gx = base[None, :, :, 0] + offset_q12[:, 0]
            gy = base[None, :, :, 1] + offset_q12[:, 1]
            feat_q = self._sample_table(table_q, gx, gy)
            if collect:
                layers[f"{name}.warp_up.q"] = up_q.clone()
                layers[f"{name}.offset_q12.q"] = offset_q12.clone()
                layers[f"{name}.grid_q12.q"] = torch.stack([gx, gy], dim=-1).clone()
                layers[f"{name}.feat.q"] = feat_q.clone()
            if name == "char" and dyn_table_q is not None:
                lx, ly = self._dyn_local(gx, gy)
                taper = self._dyn_taper(lx, ly)
                dyn_feat_q = self._sample_batch_table(dyn_table_q, lx, ly)
                feat_q = self._dyn_add(feat_q, dyn_feat_q, taper, dyn_max)
                if collect:
                    layers["char.dyn_local_q12.q"] = torch.stack([lx, ly], dim=-1).clone()
                    layers["char.dyn_taper.q"] = taper.clone()
                    layers["char.dyn_feat.q"] = dyn_feat_q.clone()
                    layers["char.feat_sum.q"] = feat_q.clone()
            film_q = self._film(feat_q, z_q, name)
            if collect:
                layers[f"{name}.film.q"] = film_q.clone()

            h0 = self._conv1x1(film_q, f"{name}.conv0")
            if collect:
                layers[f"{name}.conv0.q"] = h0.clone()
            h0 = self._silu(h0, f"{name}.silu0.lut")
            if collect:
                layers[f"{name}.silu0.q"] = h0.clone()
            h1 = self._conv1x1(h0, f"{name}.conv2")
            if collect:
                layers[f"{name}.conv2.q"] = h1.clone()
            h1 = self._silu(h1, f"{name}.silu1.lut")
            if collect:
                layers[f"{name}.silu1.q"] = h1.clone()
            logits = self._conv1x1(h1, f"{name}.conv4")
            if collect:
                layers[f"{name}.conv4.q"] = logits.clone()
            probs = self._sigmoid(logits, f"{name}.sigmoid.lut")
            if collect:
                layers[f"{name}.sigmoid.q"] = probs.clone()
            return probs

        char_probs = render("char", char_warp_q)
        scene_probs = render("scene", scene_warp_q)

        char_rgb_q = char_probs[:, :3]
        alpha_q = char_probs[:, 3:4]
        numerator = alpha_q * char_rgb_q + (255 - alpha_q) * scene_probs
        image_q = torch.div(numerator + 127, 255, rounding_mode="floor").clamp(0, 255)
        if collect:
            layers["char_rgb.q"] = char_rgb_q.clone()
            layers["scene_rgb.q"] = scene_probs.clone()
            layers["alpha.q"] = alpha_q.clone()
            layers["image.q"] = image_q.clone()

        result: dict[str, Any] = {
            "image_q": image_q,
            "alpha_q": alpha_q,
            "image": image_q.to(torch.float32) / 255.0,
            "alpha": alpha_q.to(torch.float32) / 255.0,
            "char_rgb": char_probs[:, :3].to(torch.float32) / 255.0,
            "scene_rgb": scene_probs.to(torch.float32) / 255.0,
        }
        if collect:
            result["layers"] = layers
        return result
