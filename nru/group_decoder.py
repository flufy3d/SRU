"""Group/tile block-floating-point decoder reference implementations.

The exporter writes ``decoder_block_json`` plus ``<act>.block.base/table``
arrays.  The classes here are drop-in replacements for
:class:`nru.reference_int.Int8Reference` and
:class:`nru.quantized_torch.QuantizedTorchModel`; they override only the pixel
decoder methods (``_film`` / ``_conv1x1`` / ``_silu`` / ``_sigmoid``) and keep
the FrameNet, tables, dyn layer and composition from the base classes.

Every stored activation is int8.  A 1x1 conv is computed as ``G`` int8 x int8
-> int32 group accumulators; the group accumulators are combined with the
group/tile scales (int64/float64), then requantized to the output group/tile
int8 grid.  No INT16 activation, table or weight is used.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .block_quant import block_quantize, block_quantize_torch
from .quantized_torch import QuantizedTorchModel
from .reference_int import INT8_MAX, INT8_MIN, Int8Reference, load_int8, round_away

__all__ = ["Int8GroupReference", "QuantizedGroupTorchModel", "load_block_config"]


def load_block_config(params: Mapping[str, np.ndarray]) -> dict[str, Any]:
    raw = params.get("decoder_block_json")
    if raw is None:
        raise ValueError("int8.npz has no decoder_block_json")
    return json.loads(str(np.asarray(raw).item()))


def _vec(value, size: int) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size == 1:
        return np.full(size, float(arr[0]), dtype=np.float64)
    if arr.size != size:
        raise ValueError(f"expected {size} scales, got {arr.size}")
    return arr


class _GroupCommon:
    block: dict[str, Any]

    def _parse_block(self, params: Mapping[str, np.ndarray]) -> None:
        self.block = load_block_config(params)
        self.block_tile = int(self.block["tile"])
        self.block_step = float(self.block["step"])
        self.block_exponents = int(self.block["exponents"])
        self.block_acts: dict[str, Any] = self.block["acts"]
        self.block_conv: dict[str, Any] = self.block["conv"]
        self.block_silu: dict[str, Any] = self.block["silu"]
        self.block_sigmoid: dict[str, Any] = self.block["sigmoid"]

    def _table(self, params: Mapping[str, np.ndarray], name: str) -> np.ndarray:
        return np.asarray(params[f"{name}.block.table"], dtype=np.float64)

    def _base(self, params: Mapping[str, np.ndarray], name: str) -> np.ndarray:
        return np.asarray(params[f"{name}.block.base"], dtype=np.float64)


class Int8GroupReference(_GroupCommon, Int8Reference):
    """NumPy reference with the group/tile decoder."""

    def __init__(self, params: Mapping[str, np.ndarray], config: Mapping[str, Any], **kwargs):
        super().__init__(params, config, **kwargs)
        self._parse_block(self.p)
        self._e: dict[str, np.ndarray] = {}

    # -- FiLM: build the real pre-quant output, then block-quantize ----------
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
        beta = self._requant_shift(beta_q, beta_m, beta_s)
        acc = feat_q.astype(np.int64) * gain[:, :, None, None] + beta[:, :, None, None]
        self._check_acc(acc, f"{prefix}.film")
        if prefix == "char" and self.dyn_basis:
            feat_scale = _vec(self.p["char.feat_sum.scale"], channels)
        else:
            feat_scale = _vec(self.p[f"{prefix}.table.scale"], channels)
        gain_scale = _vec(self.p[f"{prefix}.film.gain_scale"], channels)
        real = acc.astype(np.float64) * (
            feat_scale[None, :, None, None] * gain_scale[None, :, None, None]
        )
        name = f"{prefix}.film.act"
        cfg = self.block_acts[name]
        q, e = block_quantize(real, self._table(self.p, name), int(cfg["groups"]), self.block_tile)
        self._e[name] = e
        return q

    @staticmethod
    def _requant_shift(values: np.ndarray, multiplier: np.ndarray, shift: np.ndarray) -> np.ndarray:
        product = values.astype(np.int64) * np.asarray(multiplier, dtype=np.int64)
        sh = np.asarray(shift, dtype=np.int64)
        if sh.ndim == 0:
            return np.where(
                sh == 0,
                product,
                np.where(
                    product < 0,
                    -np.right_shift(np.abs(product) + (np.left_shift(1, np.maximum(sh, 1)) >> 1), np.maximum(sh, 1)),
                    np.right_shift(np.abs(product) + (np.left_shift(1, np.maximum(sh, 1)) >> 1), np.maximum(sh, 1)),
                ),
            )
        half = np.left_shift(np.int64(1), np.maximum(sh, 1) - 1)
        mag = np.right_shift(np.abs(product) + np.reshape(half, (1, -1)), np.maximum(sh, 1).reshape(1, -1))
        out = np.where(product < 0, -mag, mag)
        return np.where(np.reshape(sh, (1, -1)) == 0, product, out)

    # -- group conv ---------------------------------------------------------
    def _conv1x1(self, feat_q: np.ndarray, key: str) -> np.ndarray:
        cfg = self.block_conv[key]
        in_name = cfg["in"]
        out_name = cfg["out"]
        g_in = int(cfg["groups_in"])
        g_out = int(cfg["groups_out"])
        channels_in = feat_q.shape[1]
        per_in = channels_in // g_in
        e_in = self._e[in_name]
        base_in = self._base(self.p, cfg.get("in_scale", in_name))
        tile = self.block_tile
        base_s = base_in[None, :, None, None] * np.exp2(
            -np.asarray(e_in, dtype=np.float64) * self.block_step
        )
        # expand (B,Gi,ty,tx) -> (B,Gi,H,W)
        s_in = np.repeat(np.repeat(base_s, tile, axis=2), tile, axis=3)

        weight = np.asarray(self.p[f"{key}.wq"], dtype=np.int64)
        w_scale = np.asarray(self.p[f"{key}.ws"], dtype=np.float64).reshape(-1)
        bias = np.asarray(self.p[f"{key}.bq"], dtype=np.int64).reshape(-1).astype(np.float64)
        batch, _, height, width = feat_q.shape
        out_channels = weight.shape[0]
        y = np.zeros((batch, out_channels, height, width), dtype=np.float64)
        for g in range(g_in):
            x_g = feat_q[:, g * per_in : (g + 1) * per_in]
            w_g = weight[:, g * per_in : (g + 1) * per_in].T  # (Cin_g, O)
            flat = x_g.transpose(0, 2, 3, 1).reshape(-1, per_in)
            acc = flat @ w_g
            acc = acc.reshape(batch, height, width, out_channels).transpose(0, 3, 1, 2)
            y += acc.astype(np.float64) * (
                s_in[:, g : g + 1, :, :] * w_scale[None, :, None, None]
            )
        y += bias[None, :, None, None] * w_scale[None, :, None, None]
        if getattr(self, "debug_y", False):
            if not hasattr(self, "_y"):
                self._y = {}
            self._y[key] = y.copy()
        q, e = block_quantize(
            y, self._table(self.p, out_name), int(g_out), tile
        )
        self._e[out_name] = e
        return q

    # -- LUT banks ----------------------------------------------------------
    def _silu(self, x_q: np.ndarray, lut_key: str) -> np.ndarray:
        if lut_key not in self.block_silu:
            return super()._silu(x_q, lut_key)
        cfg = self.block_silu[lut_key]
        in_name = cfg["in"]
        out_name = cfg["out"]
        e = self._e[in_name]
        bank = np.asarray(self.p[lut_key], dtype=np.int64)
        batch, channels, height, width = x_q.shape
        groups, _, _ = bank.shape
        per = channels // groups
        tile = self.block_tile
        e_px = np.repeat(np.repeat(e, tile, axis=2), tile, axis=3)
        out = np.empty_like(x_q)
        idx = np.clip(x_q, INT8_MIN, INT8_MAX) + 127
        for g in range(groups):
            eg = e_px[:, g, :, :]
            og = bank[g][eg[:, None, :, :], idx[:, g * per : (g + 1) * per, :, :]]
            out[:, g * per : (g + 1) * per] = og
        self._e[out_name] = e
        return out

    def _sigmoid(self, x_q: np.ndarray, lut_key: str) -> np.ndarray:
        if lut_key not in self.block_sigmoid:
            return super()._sigmoid(x_q, lut_key)
        cfg = self.block_sigmoid[lut_key]
        in_name = cfg["in"]
        e = self._e[in_name]
        bank = np.asarray(self.p[lut_key], dtype=np.int64)
        batch, channels, height, width = x_q.shape
        tile = self.block_tile
        e_px = np.repeat(np.repeat(e, tile, axis=2), tile, axis=3)
        out = np.empty((batch, channels, height, width), dtype=np.int64)
        idx = np.clip(x_q, INT8_MIN, INT8_MAX) + 127
        for c in range(channels):
            out[:, c] = bank[c][e_px[:, c], idx[:, c]]
        return out


class QuantizedGroupTorchModel(_GroupCommon, QuantizedTorchModel):
    """PyTorch integer simulation with the same group/tile decoder."""

    def __init__(self, int8, config=None, *, device="cpu"):
        if isinstance(int8, (str, Path)):
            params, stored_config = load_int8(int8)
            raw_block = params.pop("decoder_block_json", None)
            if raw_block is None:
                raise ValueError(f"{int8}: no decoder_block_json")
            super().__init__(params, config or stored_config, device=device)
            self.block = json.loads(str(np.asarray(raw_block).item()))
            self.block_tile = int(self.block["tile"])
            self.block_step = float(self.block["step"])
            self.block_exponents = int(self.block["exponents"])
            self.block_acts = self.block["acts"]
            self.block_conv = self.block["conv"]
            self.block_silu = self.block["silu"]
            self.block_sigmoid = self.block["sigmoid"]
        else:
            super().__init__(int8, config, device=device)
            self._parse_block(self.p)
        self._e: dict[str, torch.Tensor] = {}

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
        if prefix == "char" and self.dyn_basis:
            feat_scale = _vec(self.p["char.feat_sum.scale"], channels)
        else:
            feat_scale = _vec(self.p[f"{prefix}.table.scale"], channels)
        gain_scale = _vec(self.p[f"{prefix}.film.gain_scale"], channels)
        real = acc.to(torch.float64) * torch.as_tensor(
            feat_scale[None, :, None, None] * gain_scale[None, :, None, None],
            dtype=torch.float64,
            device=acc.device,
        )
        name = f"{prefix}.film.act"
        cfg = self.block_acts[name]
        q, e = block_quantize_torch(
            real, self._table(self.p, name), int(cfg["groups"]), self.block_tile
        )
        self._e[name] = e
        return q

    def _conv1x1(self, feat_q: torch.Tensor, key: str) -> torch.Tensor:
        cfg = self.block_conv[key]
        in_name = cfg["in"]
        out_name = cfg["out"]
        g_in = int(cfg["groups_in"])
        g_out = int(cfg["groups_out"])
        channels_in = feat_q.shape[1]
        per_in = channels_in // g_in
        e_in = self._e[in_name]
        base_in = torch.as_tensor(
            self._base(self.p, cfg.get("in_scale", in_name)),
            dtype=torch.float64,
            device=feat_q.device,
        )
        tile = self.block_tile
        base_s = base_in[None, :, None, None] * torch.exp2(
            -e_in.to(torch.float64) * self.block_step
        )
        s_in = base_s.repeat_interleave(tile, dim=2).repeat_interleave(tile, dim=3)

        weight = self.wf[key].to(torch.int64)
        w_scale = self.q[f"{key}.ws"].to(torch.float64).reshape(-1)
        bias = self.bi[key].to(torch.int64).reshape(-1).to(torch.float64)
        batch, _, height, width = feat_q.shape
        out_channels = weight.shape[0]
        y = torch.zeros(
            (batch, out_channels, height, width), dtype=torch.float64, device=feat_q.device
        )
        for g in range(g_in):
            x_g = feat_q[:, g * per_in : (g + 1) * per_in]
            w_g = weight[:, g * per_in : (g + 1) * per_in].t().to(torch.float64)
            flat = x_g.permute(0, 2, 3, 1).reshape(-1, per_in).to(torch.float64)
            acc = torch.round(torch.matmul(flat, w_g)).to(torch.int64)
            acc = acc.reshape(batch, height, width, out_channels)
            acc = acc.permute(0, 3, 1, 2)
            y += acc.to(torch.float64) * (
                s_in[:, g : g + 1, :, :] * w_scale[None, :, None, None]
            )
        y += bias[None, :, None, None] * w_scale[None, :, None, None]
        q, e = block_quantize_torch(
            y, self._table(self.p, out_name), int(g_out), tile
        )
        self._e[out_name] = e
        return q

    def _silu(self, x_q: torch.Tensor, lut_key: str) -> torch.Tensor:
        if lut_key not in self.block_silu:
            return super()._silu(x_q, lut_key)
        cfg = self.block_silu[lut_key]
        in_name = cfg["in"]
        out_name = cfg["out"]
        e = self._e[in_name]
        bank = self.q[lut_key].to(torch.int64)
        batch, channels, height, width = x_q.shape
        groups, _, _ = bank.shape
        per = channels // groups
        tile = self.block_tile
        e_px = e.repeat_interleave(tile, dim=2).repeat_interleave(tile, dim=3)
        out = torch.empty_like(x_q)
        idx = x_q.clamp(INT8_MIN, INT8_MAX) + 127
        for g in range(groups):
            eg = e_px[:, g, :, :]
            out[:, g * per : (g + 1) * per] = bank[g][
                eg[:, None, :, :], idx[:, g * per : (g + 1) * per, :, :]
            ]
        self._e[out_name] = e
        return out

    def _sigmoid(self, x_q: torch.Tensor, lut_key: str) -> torch.Tensor:
        if lut_key not in self.block_sigmoid:
            return super()._sigmoid(x_q, lut_key)
        cfg = self.block_sigmoid[lut_key]
        in_name = cfg["in"]
        e = self._e[in_name]
        bank = self.q[lut_key].to(torch.int64)
        batch, channels, height, width = x_q.shape
        tile = self.block_tile
        e_px = e.repeat_interleave(tile, dim=2).repeat_interleave(tile, dim=3)
        out = torch.empty((batch, channels, height, width), dtype=torch.int64, device=x_q.device)
        idx = x_q.clamp(INT8_MIN, INT8_MAX) + 127
        for c in range(channels):
            out[:, c] = bank[c][e_px[:, c], idx[:, c]]
        return out
