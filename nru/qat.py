"""Quantization-aware training (QAT) for the A3 INT8 student.

This is the stage-2 rewrite.  The old implementation had three defects that
made its export unusable (~18 dB):

1. biases were fake-quantized with ``clamp(-127, 127)`` (the INT8 activation
   range) instead of the INT32 bias range, so training saw a bias that the
   exporter never produced;
2. weight scales were re-derived from the live float weights on every forward
   and again at freeze/export time, so the trained model was never evaluated on
   the grid it was exported with;
3. activation scales came from the float calibration but the export
   re-calibrated the snapped model, so training and deployment saw different
   grids.  The dyn table and ``char.feat_sum`` were not fake-quantized at all.

The rewrite fake-quantizes *the integer program itself*:
weights per output channel, biases on the INT32 grid, activations on the
calibrated per-tensor/per-channel grids, SiLU/sigmoid as their LUT
approximations, the feature tables per channel, the per-frame dyn table with
its (optional) dynamic per-frame scale, and the final 8-bit composition.  All
rounding is round-half-away-from-zero, the same function as
``nru.reference_int``.  Every scale is frozen before training and reused by the
exporter, so the checkpoint the optimizer sees is the checkpoint that is
exported.

CLI::

    python -m nru.qat --checkpoint runs/<run>/best.pth \
        --out runs/<run>_qat/qat_model.pth --export-out runs/<run>_qat/int8 \
        --data-root data/pool512 --resolution 512 --steps 2000 \
        --act-per-channel char scene feat --table-per-channel char scene \
        --dyn-table-dynamic --device cuda
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import ClipDataset, build_dataloader
from .evaluate import load_checkpoint_model
from .losses import LossWeights, reconstruction_loss
from .metrics import psnr
from .quantize import (
    DYN_ADD_NORM_SHIFT,
    DYN_ADD_SHIFT,
    DYN_BLEND_SHIFT,
    _activation_pairs,
    _dyn_geometry,
    _iter_calibration_batches,
    _layer_specs,
    calibrate,
    export_int8,
    float_dyn_intermediates,
    per_channel_act_names,
)
from .reference_int import COORD_ONE, INT8_MAX, INT8_MIN

__all__ = [
    "QatModel",
    "prepare_qat",
    "freeze_qat",
    "run_qat",
    "export_qat_checkpoint",
    "main",
]

# Bias clamp: an INT32 value, not the INT8 activation range (old QAT bug).
INT32_MAX = (1 << 31) - 1


# ---------------------------------------------------------------------------
# Rounding / fake-quant primitives
# ---------------------------------------------------------------------------


def _round_away(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.floor(torch.abs(x) + 0.5)


def _ste(x: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return x + (q - x).detach()


def _fq(x: torch.Tensor, scale, qmax: int = INT8_MAX) -> torch.Tensor:
    """Symmetric fake-quant with round-half-away and an STE."""
    s = torch.as_tensor(scale, dtype=x.dtype, device=x.device)
    q = _round_away(x / s).clamp(-qmax, qmax) * s
    return _ste(x, q)


def _fq_axis1(x: torch.Tensor, scale, qmax: int = INT8_MAX) -> torch.Tensor:
    """Fake-quant whose scale may be per channel (axis 1)."""
    s = torch.as_tensor(scale, dtype=x.dtype, device=x.device)
    if s.numel() > 1:
        if x.dim() == 2:
            s = s.reshape(1, -1)
        elif x.dim() == 3:
            s = s.reshape(-1, 1, 1)
        else:
            s = s.reshape(1, -1, *([1] * (x.dim() - 2)))
    return _fq(x, s, qmax)


def _fq_per_frame(
    x: torch.Tensor, scale: torch.Tensor, qmax: int = INT8_MAX
) -> torch.Tensor:
    """Fake-quant with a (B, C, 1, 1) scale on a (B, C, H, W) tensor."""
    s = torch.as_tensor(scale, dtype=x.dtype, device=x.device)
    if s.dim() == 2:
        s = s[:, :, None, None]
    return _fq(x, s, qmax)


def _fq_out_channel(weight: torch.Tensor, scale) -> torch.Tensor:
    """Per-output-channel weight fake-quant (scale shape ``(out,)``)."""
    s = torch.as_tensor(scale, dtype=weight.dtype, device=weight.device).reshape(
        (-1,) + (1,) * (weight.dim() - 1)
    )
    return _fq(weight, s)


def _fq_bias(bias: torch.Tensor, grid) -> torch.Tensor:
    """Round a bias to its INT32 grid without the INT8 clamp."""
    s = torch.as_tensor(grid, dtype=bias.dtype, device=bias.device)
    if s.numel() > 1:
        s = s.reshape(-1)
    q = _round_away(bias / s).clamp(-(INT32_MAX + 1), INT32_MAX) * s
    return _ste(bias, q)


def _channel_scale(value) -> np.ndarray | float:
    arr = np.asarray(value, dtype=np.float64)
    return float(arr.reshape(())) if arr.ndim == 0 else arr.reshape(-1)


# ---------------------------------------------------------------------------
# Frozen QAT scales
# ---------------------------------------------------------------------------


def _frozen_layer_scales(
    model: nn.Module,
    config: Mapping[str, Any],
    calibration: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, np.ndarray]]:
    """Derive the exact weight grids the exporter will use.

    Per-channel input scales are folded into the weights (as
    ``quantize_model_weights`` does), so the frozen ``w_scale`` is the scale of
    the folded weight; otherwise it is the scale of the raw weight.
    """
    state = {name: tensor.detach().cpu().numpy().astype(np.float64) for name, tensor in model.state_dict().items()}
    channel = calibration.get("channel_scales") or {}
    scales = calibration["scales"]
    in_scales: dict[str, Any] = {}
    out_scales: dict[str, Any] = {}
    weight_scales: dict[str, np.ndarray] = {}
    for spec in _layer_specs(config):
        s_in = _channel_scale(channel.get(spec.in_scale_key, scales[spec.in_scale_key]))
        s_out = _channel_scale(channel.get(spec.out_scale_key, scales[spec.out_scale_key]))
        weight = np.asarray(state[spec.weight_key], dtype=np.float64).reshape(
            spec.out_ch, spec.in_ch
        )
        if np.ndim(s_in) > 0:
            if np.asarray(s_in).shape != (spec.in_ch,):
                raise ValueError(f"{spec.name}: per-channel input scale has the wrong shape")
            weight_eff = weight * np.asarray(s_in)[None, :]
        else:
            weight_eff = weight
        absmax = np.abs(weight_eff).max(axis=1)
        w_scale = np.where(
            absmax > 1e-12,
            absmax / float(INT8_MAX),
            1.0 / float(INT8_MAX),
        )
        in_scales[spec.name] = s_in
        out_scales[spec.name] = s_out
        weight_scales[spec.name] = w_scale.astype(np.float64)
    return in_scales, out_scales, weight_scales


def _frozen_table_scales(
    model: nn.Module, table_per_channel: Sequence[str]
) -> dict[str, np.ndarray]:
    tables = {}
    for name in ("char", "scene"):
        table = getattr(model.renderer, f"{name}_feature_table").detach().cpu().numpy().astype(np.float64)
        if name in set(table_per_channel):
            absmax = np.abs(table).max(axis=(1, 2))
            scale = np.where(
                absmax > 1e-12, absmax / float(INT8_MAX), 1.0 / float(INT8_MAX)
            )
        else:
            stat = float(np.abs(table).max())
            scale = np.asarray(
                stat / float(INT8_MAX) if stat > 1e-12 else 1.0 / float(INT8_MAX)
            )
        tables[name] = scale.astype(np.float64)
    return tables


def _frozen_dyn_scales(
    model: nn.Module, calibration: Mapping[str, Any]
) -> dict[str, Any]:
    channel = calibration.get("channel_scales") or {}
    config = model.to_config()
    dyn = _dyn_geometry(config)
    if not dyn["basis"]:
        return {}
    s_dyn = np.asarray(channel["frame.dyn.out"], dtype=np.float64).reshape(-1)
    s_table = np.asarray(channel["char.dyn_table"], dtype=np.float64).reshape(-1)
    basis = model.renderer.char_dyn_basis.detach().cpu().numpy().astype(np.float64)
    basis_eff = basis * s_dyn[:, None, None, None]
    absmax = np.abs(basis_eff).max(axis=(0, 2, 3))
    s_basis = np.where(
        absmax > 1e-12, absmax / float(INT8_MAX), 1.0 / float(INT8_MAX)
    )
    return {
        "coef": s_dyn,
        "table_ref": s_table,
        "basis": s_basis.astype(np.float64),
    }


# ---------------------------------------------------------------------------
# Integer-aware fake-quant model
# ---------------------------------------------------------------------------


class QatModel(nn.Module):
    """Runs the float parameters through the integer program with STE."""

    def __init__(
        self,
        model: nn.Module,
        calibration: Mapping[str, Any],
        *,
        act_per_channel: Sequence[str] | None = None,
        table_per_channel: Sequence[str] | None = None,
        dyn_table_dynamic: bool = False,
        warp_heads_int16: bool = False,
        decoder_int16: bool = False,
        renderer_int16: bool = False,
        frame_int16: bool = False,
        scale_overrides: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.config = model.to_config()
        self.calibration = calibration
        self.act_per_channel = list(act_per_channel or ())
        self.table_per_channel = list(table_per_channel or ())
        self.dyn_table_dynamic = bool(dyn_table_dynamic)
        self.warp_heads_int16 = bool(warp_heads_int16) or bool(renderer_int16)
        self.decoder_int16 = bool(decoder_int16) or bool(renderer_int16)
        self.renderer_int16 = bool(renderer_int16)
        self.frame_int16 = bool(frame_int16) or bool(renderer_int16)
        self.dyn = _dyn_geometry(self.config)
        self.table_qmax = 32767 if self.renderer_int16 else INT8_MAX
        self.dyn_blend_qmax = 32767 if self.renderer_int16 else INT8_MAX
        self.dyn_blend_shift = 15 if self.renderer_int16 else 23

        self._layer_modules = dict(model.named_modules())
        self._specs = {spec.name: spec for spec in _layer_specs(self.config)}
        overrides = dict(scale_overrides or {})
        acts = calibration.get("acts") or {}
        channel = calibration.get("channel_scales") or {}
        act_scale: dict[str, Any] = {}
        for key, value in calibration["scales"].items():
            act_scale[key] = _channel_scale(channel.get(key, value))

        # Effective activation grids, including every INT16 opt-in.  This map
        # is the single source of truth for the layer in/out scales, so the
        # fake forward and the exporter cannot drift apart.
        int16_keys: set[str] = set()
        channels = int(self.config.get("channels", 16))
        act_channels: dict[str, int] = {}
        for spec in self._specs.values():
            act_channels[spec.out_scale_key] = spec.out_ch
            act_channels.setdefault(spec.in_scale_key, spec.in_ch)
        act_channels.setdefault("char.feat_sum", channels)
        if self.decoder_int16:
            for branch in ("char", "scene"):
                for key in ("conv0.out", "conv2.in", "conv2.out", "conv4.in", "conv4.out"):
                    name = f"{branch}.{key}"
                    stat = float(
                        acts.get(name, {}).get(
                            "max_abs", float(calibration["scales"][name]) * float(INT8_MAX)
                        )
                    )
                    # Per-tensor INT16 scale: keep it a float, so the fake
                    # forward and the exporter both treat it as an unscaled
                    # (unfolded) activation grid.
                    act_scale[name] = max(stat, 1e-6) / 32767.0
                    int16_keys.add(name)
        if self.frame_int16:
            for key in (
                "frame.input",
                "frame.trunk0.out",
                "frame.trunk2.in",
                "frame.trunk2.out",
                "frame.heads.in",
                "frame.z.out",
                "frame.char_warp.out",
                "frame.scene_warp.out",
                "frame.dyn.out",
            ):
                stat = float(
                    acts.get(key, {}).get(
                        "max_abs", float(calibration["scales"][key]) * float(INT8_MAX)
                    )
                )
                act_scale[key] = max(stat, 1e-6) / 32767.0
                int16_keys.add(key)
        if self.renderer_int16:
            for name in ("char", "scene"):
                key = f"{name}.film.act"
                stat = float(acts.get(key, {}).get("max_abs", 0.0))
                if stat <= 0.0:
                    raise KeyError(f"renderer_int16 needs {key} max_abs")
                act_scale[key] = np.full(channels, stat / 32767.0)
                int16_keys.add(key)
            key = "char.feat_sum"
            stat = float(acts.get(key, {}).get("max_abs", 0.0))
            if stat <= 0.0:
                raise KeyError("renderer_int16 needs char.feat_sum max_abs")
            act_scale[key] = np.full(channels, stat / 32767.0)
            int16_keys.add(key)

        state = {
            name: tensor.detach().cpu().numpy().astype(np.float64)
            for name, tensor in model.state_dict().items()
        }
        self.in_scale: dict[str, Any] = {}
        self.out_scale: dict[str, Any] = {}
        self.in_qmax: dict[str, int] = {}
        self.qmax: dict[str, int] = {}
        self.weight_scale: dict[str, np.ndarray] = {}
        for spec in self._specs.values():
            s_in = act_scale[spec.in_scale_key]
            s_out = act_scale[spec.out_scale_key]
            weight = state[spec.weight_key].reshape(spec.out_ch, spec.in_ch)
            if np.ndim(s_in) > 0:
                weight_eff = weight * np.asarray(s_in)[None, :]
            else:
                weight_eff = weight
            absmax = np.abs(weight_eff).max(axis=1)
            self.in_scale[spec.name] = s_in
            self.out_scale[spec.name] = s_out
            self.weight_scale[spec.name] = np.where(
                absmax > 1e-12, absmax / float(INT8_MAX), 1.0 / float(INT8_MAX)
            )
            self.in_qmax[spec.name] = (
                32767 if spec.in_scale_key in int16_keys else INT8_MAX
            )
            self.qmax[spec.name] = (
                32767 if spec.out_scale_key in int16_keys else INT8_MAX
            )
        for name, values in (overrides.get("weight_scales") or {}).items():
            if name not in self._specs:
                raise KeyError(f"weight scale override for unknown layer {name!r}")
            arr = np.asarray(values, dtype=np.float64).reshape(-1)
            if arr.shape != (self._specs[name].out_ch,):
                raise ValueError(f"{name}: weight scale override has the wrong shape")
            self.weight_scale[name] = arr
        self.input_scale = act_scale["frame.input"]

        self.table_scale = _frozen_table_scales(model, self.table_per_channel)
        for name, value in (overrides.get("table_scales") or {}).items():
            arr = np.asarray(value, dtype=np.float64)
            self.table_scale[name] = float(arr.reshape(())) if arr.ndim == 0 else arr.reshape(-1)
        if self.renderer_int16:
            for name in ("char", "scene"):
                table = getattr(model.renderer, f"{name}_feature_table").detach()
                absmax = table.abs().amax(dim=(1, 2)).cpu().numpy().astype(np.float64)
                self.table_scale[name] = np.where(
                    absmax > 1e-12, absmax / 32767.0, 1.0 / 32767.0
                )

        self.film_scales = {}
        for name in ("char", "scene"):
            self.film_scales[name] = {
                "film": act_scale[f"{name}.film.out"],
                "gain": act_scale[f"{name}.film.gain"],
                "act": act_scale[f"{name}.film.act"],
            }
        self.film_act_qmax = {
            name: (32767 if f"{name}.film.act" in int16_keys else INT8_MAX)
            for name in ("char", "scene")
        }
        self.feat_sum_scale = act_scale.get("char.feat_sum", 0.0)

        dyn_scales = _frozen_dyn_scales(model, calibration) if self.dyn["basis"] else {}
        if self.frame_int16 and self.dyn["basis"]:
            s_dyn = np.full(
                self.dyn["basis"],
                max(float(acts["frame.dyn.out"]["max_abs"]), 1e-6) / 32767.0,
            )
            basis = model.renderer.char_dyn_basis.detach().cpu().numpy().astype(np.float64)
            basis_eff = basis * s_dyn[:, None, None, None]
            absmax = np.abs(basis_eff).max(axis=(0, 2, 3))
            dyn_scales = {
                "coef": s_dyn,
                "basis": np.where(
                    absmax > 1e-12, absmax / float(INT8_MAX), 1.0 / float(INT8_MAX)
                ),
                "table_ref": dyn_scales.get("table_ref", np.zeros(channels)),
            }
        if overrides.get("dyn_coef_scale") is not None:
            dyn_scales["coef"] = np.asarray(
                overrides["dyn_coef_scale"], dtype=np.float64
            ).reshape(-1)
        if overrides.get("dyn_basis_scale") is not None:
            dyn_scales["basis"] = np.asarray(
                overrides["dyn_basis_scale"], dtype=np.float64
            ).reshape(-1)
        self.register_buffer(
            "_dyn_coef_scale",
            torch.as_tensor(dyn_scales.get("coef", []), dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "_dyn_basis_scale",
            torch.as_tensor(dyn_scales.get("basis", []), dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "_dyn_table_ref",
            torch.as_tensor(dyn_scales.get("table_ref", []), dtype=torch.float32),
            persistent=False,
        )

    # -- helpers ---------------------------------------------------------
    def _scale(self, layer: str, direction: str):
        return self.in_scale[layer] if direction == "in" else self.out_scale[layer]

    def _matmul(self, x: torch.Tensor, name: str) -> torch.Tensor:
        """Fake-quantized linear / 1x1 conv, exactly as exported."""
        spec = self._specs[name]
        module = self._layer_modules[spec.weight_key[: -len(".weight")]]
        s_in = self._scale(name, "in")
        s_out = self._scale(name, "out")
        w_scale = self.weight_scale[name]
        weight = module.weight
        if np.ndim(s_in) > 0:
            s_in_t = torch.as_tensor(s_in, dtype=weight.dtype, device=weight.device)
            w_in = s_in_t.reshape((1, -1) + (1,) * (weight.dim() - 2))
            weight_eff = weight * w_in
            weight_q = _fq_out_channel(weight_eff, w_scale) / w_in
            bias_q = (
                _fq_bias(module.bias, w_scale) if module.bias is not None else None
            )
        else:
            weight_q = _fq_out_channel(weight, w_scale)
            bias_q = (
                _fq_bias(module.bias, float(s_in) * np.asarray(w_scale))
                if module.bias is not None
                else None
            )
        x_q = _fq_axis1(x, s_in, self.in_qmax[name])
        if spec.kind == "linear":
            y = F.linear(x_q, weight_q, bias_q)
        else:
            y = F.conv2d(
                x_q,
                weight_q.reshape(spec.out_ch, spec.in_ch, 1, 1),
                bias_q,
                stride=module.stride,
                padding=module.padding,
                dilation=module.dilation,
                groups=module.groups,
            )
        return _fq_axis1(y, s_out, self.qmax[name])

    def _table_q(self, name: str) -> torch.Tensor:
        table = getattr(self.model.renderer, f"{name}_feature_table")
        return _fq_axis1(table, self.table_scale[name], self.table_qmax)

    # -- forward ---------------------------------------------------------
    def forward(
        self,
        motion_input: torch.Tensor,
        resolution: int | Sequence[int] | None = None,
        *,
        collect: bool = False,
    ) -> dict[str, Any]:
        model = self.model
        renderer = model.renderer
        cfg = self.config
        if isinstance(resolution, (int, np.integer)):
            height = width = int(resolution)
        elif resolution is None:
            height, width = cfg.get("resolution", (512, 512))
        else:
            height, width = int(resolution[0]), int(resolution[1])
        batch = motion_input.shape[0]
        layers: dict[str, torch.Tensor] = {}

        input_qmax = 32767 if self.frame_int16 else INT8_MAX
        x_q = _fq_axis1(motion_input, self.input_scale, input_qmax)
        h = self._matmul(x_q, "frame.trunk0")
        h = _fq_axis1(
            F.silu(h),
            self.in_scale["frame.trunk2"],
            self.in_qmax["frame.trunk2"],
        )
        h = self._matmul(h, "frame.trunk2")
        h = _fq_axis1(
            F.silu(h), self.in_scale["frame.z"], self.in_qmax["frame.z"]
        )
        z_q = self._matmul(h, "frame.z")
        char_warp_q = self._matmul(h, "frame.char_warp").reshape(
            batch, 2, model.warp_grid, model.warp_grid
        )
        scene_warp_q = self._matmul(h, "frame.scene_warp").reshape(
            batch, 2, model.warp_grid, model.warp_grid
        )
        dyn_q = self._matmul(h, "frame.dyn") if self.dyn["basis"] else None
        if collect:
            layers["frame.z.q"] = z_q.detach()
            layers["frame.char_warp.q"] = char_warp_q.detach()
            layers["frame.scene_warp.q"] = scene_warp_q.detach()

        # Tables are inputs to FiLM; their samples are rounded once more.
        char_table_q = self._table_q("char")
        scene_table_q = self._table_q("scene")
        base = renderer._base_grid(batch, height, width, x_q.device, x_q.dtype)

        if self.dyn["basis"]:
            s_dyn = self._dyn_coef_scale.to(x_q.device)
            s_basis = self._dyn_basis_scale.to(x_q.device)
            basis = renderer.char_dyn_basis
            dyn_int = _ste(dyn_q / s_dyn[None, :], _round_away(dyn_q / s_dyn[None, :]))
            basis_eff = basis * s_dyn[:, None, None, None]
            basis_int = _ste(
                basis_eff / s_basis[None, :, None, None].to(basis_eff.dtype),
                _round_away(basis_eff / s_basis[None, :, None, None].to(basis_eff.dtype)),
            )
            carrier = torch.float64 if self.frame_int16 else torch.float32
            acc = torch.einsum(
                "bk,kchw->bchw", dyn_int.to(carrier), basis_int.to(carrier)
            )
            table_real = acc.to(torch.float32) * s_basis[None, :, None, None]
            if self.dyn_table_dynamic:
                acc_max = acc.abs().amax(dim=(2, 3), keepdim=True)
                s_table = acc_max * s_basis[None, :, None, None] / float(
                    self.dyn_blend_qmax
                )
                s_table = torch.where(
                    acc_max > 0, s_table, torch.ones_like(s_table)
                )
                dyn_table_q = _fq_per_frame(
                    table_real, s_table, self.dyn_blend_qmax
                )
                dyn_table_q = torch.where(
                    acc_max > 0, dyn_table_q, torch.zeros_like(dyn_table_q)
                )
            else:
                s_table = self._dyn_table_ref.to(x_q.device)[None, :, None, None]
                dyn_table_q = _fq_per_frame(table_real, s_table, self.dyn_blend_qmax)
            if collect:
                layers["char.dyn_table.q"] = (dyn_table_q / torch.where(
                    s_table > 0, s_table, torch.ones_like(s_table)
                )).detach()

        def render(name: str, warp_q: torch.Tensor, table_q: torch.Tensor):
            table_scale = self.table_scale[name]
            up_q = F.interpolate(
                warp_q, size=(height, width), mode="bilinear", align_corners=True
            )
            up_q = _fq_axis1(
                up_q,
                self.out_scale[f"frame.{name}_warp"],
                self.qmax[f"frame.{name}_warp"],
            )
            offset = up_q.permute(0, 2, 3, 1) * renderer.warp_scale
            grid = base + offset
            feat = F.grid_sample(
                table_q.unsqueeze(0).expand(batch, -1, -1, -1),
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            )
            feat_q = _fq_axis1(feat, table_scale, self.table_qmax)
            if name == "char" and self.dyn["basis"]:
                local = (
                    grid - renderer.dyn_center.to(grid.dtype)
                ) / renderer.dyn_half.to(grid.dtype)
                dyn_feat = F.grid_sample(
                    dyn_table_q,
                    local,
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=True,
                )
                dyn_feat_q = _fq_per_frame(
                    dyn_feat, s_table, self.dyn_blend_qmax
                )
                taper = ((1.0 - local.abs()) * 10.0).clamp(0.0, 1.0)
                taper = (taper[..., 0] * taper[..., 1]).unsqueeze(1)
                feat_q = _fq_axis1(
                    feat_q + dyn_feat_q * taper,
                    self.feat_sum_scale,
                    self.dyn_blend_qmax,
                )
            if collect:
                layers[f"{name}.feat.q"] = feat_q.detach()

            film = self.film_scales[name]
            gamma_beta = self._matmul(z_q, f"{name}.film")
            gamma = gamma_beta[:, : model.channels]
            beta = gamma_beta[:, model.channels :]
            gain = _fq_axis1(1.0 + gamma, film["gain"])
            feat_scale = (
                self.feat_sum_scale
                if name == "char" and self.dyn["basis"]
                else self.table_scale[name]
            )
            beta_grid = np.asarray(feat_scale) * np.asarray(film["gain"])
            # beta is an INT32 FiLM term, not an INT8 activation.
            beta = _fq_bias(beta, beta_grid)
            film_q = _fq_axis1(
                feat_q * gain[:, :, None, None] + beta[:, :, None, None],
                film["act"],
                self.film_act_qmax[name],
            )
            if collect:
                layers[f"{name}.film.q"] = film_q.detach()

            h0 = self._matmul(film_q, f"{name}.conv0")
            h0 = _fq_axis1(
                F.silu(h0), self.in_scale[f"{name}.conv2"], self.in_qmax[f"{name}.conv2"]
            )
            h1 = self._matmul(h0, f"{name}.conv2")
            h1 = _fq_axis1(
                F.silu(h1), self.in_scale[f"{name}.conv4"], self.in_qmax[f"{name}.conv4"]
            )
            logits = self._matmul(h1, f"{name}.conv4")
            probs = torch.sigmoid(logits)
            probs_q = _round_away(probs * 255.0).clamp(0.0, 255.0) / 255.0
            probs = _ste(probs, probs_q)
            if collect:
                layers[f"{name}.conv4.q"] = logits.detach()
                layers[f"{name}.sigmoid.q"] = probs.detach()
            return probs

        char_probs = render("char", char_warp_q, char_table_q)
        scene_probs = render("scene", scene_warp_q, scene_table_q)
        char_rgb = char_probs[:, :3]
        alpha = char_probs[:, 3:4]
        image = alpha * char_rgb + (1.0 - alpha) * scene_probs
        image_q = _round_away(image * 255.0).clamp(0.0, 255.0) / 255.0
        image = _ste(image, image_q)
        result = {
            "image": image,
            "alpha": alpha,
            "char_rgb": char_rgb,
            "scene_rgb": scene_probs,
            "char_feat": None,
        }
        if collect:
            result["layers"] = layers
        return result


def prepare_qat(
    model: nn.Module,
    calibration: Mapping[str, Any],
    *,
    act_per_channel: Sequence[str] | None = None,
    table_per_channel: Sequence[str] | None = None,
    dyn_table_dynamic: bool = False,
    warp_heads_int16: bool = False,
    decoder_int16: bool = False,
    renderer_int16: bool = False,
    frame_int16: bool = False,
    scale_overrides: Mapping[str, Any] | None = None,
) -> QatModel:
    return QatModel(
        model,
        calibration,
        act_per_channel=act_per_channel,
        table_per_channel=table_per_channel,
        dyn_table_dynamic=dyn_table_dynamic,
        warp_heads_int16=warp_heads_int16,
        decoder_int16=decoder_int16,
        renderer_int16=renderer_int16,
        frame_int16=frame_int16,
        scale_overrides=scale_overrides,
    )


# ---------------------------------------------------------------------------
# Freeze / export
# ---------------------------------------------------------------------------


@torch.no_grad()
def freeze_qat(qat: QatModel) -> None:
    """Snap every trained parameter to the exact grid the exporter uses."""
    model = qat.model
    for name, spec in qat._specs.items():
        module = qat._layer_modules[spec.weight_key[: -len(".weight")]]
        s_in = qat.in_scale[name]
        w_scale = torch.as_tensor(
            qat.weight_scale[name], dtype=module.weight.dtype, device=module.weight.device
        ).reshape((-1,) + (1,) * (module.weight.dim() - 1))
        if np.ndim(s_in) > 0:
            s_in_t = torch.as_tensor(
                s_in, dtype=module.weight.dtype, device=module.weight.device
            ).reshape((1, -1) + (1,) * (module.weight.dim() - 2))
            weight_q = _round_away(module.weight * s_in_t / w_scale).clamp(
                INT8_MIN, INT8_MAX
            )
            module.weight.copy_(weight_q * w_scale / s_in_t)
            if module.bias is not None:
                module.bias.copy_(
                    _round_away(module.bias / w_scale.reshape(-1)).clamp(
                        -(INT32_MAX + 1), INT32_MAX
                    )
                    * w_scale.reshape(-1)
                )
        else:
            module.weight.copy_(
                _round_away(module.weight / w_scale).clamp(INT8_MIN, INT8_MAX)
                * w_scale
            )
            if module.bias is not None:
                grid = float(s_in) * w_scale.reshape(-1)
                module.bias.copy_(
                    _round_away(module.bias / grid).clamp(
                        -(INT32_MAX + 1), INT32_MAX
                    )
                    * grid
                )
    for name in ("char", "scene"):
        table = getattr(model.renderer, f"{name}_feature_table")
        scale = torch.as_tensor(
            qat.table_scale[name], dtype=table.dtype, device=table.device
        )
        if scale.numel() > 1:
            scale = scale.reshape(-1, 1, 1)
        table.copy_(
            _round_away(table / scale).clamp(-qat.table_qmax, qat.table_qmax) * scale
        )
    if qat.dyn["basis"]:
        s_dyn = torch.as_tensor(
            qat._dyn_coef_scale.cpu().numpy(),
            dtype=model.renderer.char_dyn_basis.dtype,
            device=model.renderer.char_dyn_basis.device,
        )
        s_basis = torch.as_tensor(
            qat._dyn_basis_scale.cpu().numpy(),
            dtype=model.renderer.char_dyn_basis.dtype,
            device=model.renderer.char_dyn_basis.device,
        )
        basis = model.renderer.char_dyn_basis
        basis_eff = basis * s_dyn[:, None, None, None]
        basis_q = _round_away(
            basis_eff / s_basis[None, :, None, None]
        ).clamp(INT8_MIN, INT8_MAX)
        basis.copy_(basis_q * s_basis[None, :, None, None] / s_dyn[:, None, None, None])


def _qat_metadata(qat: QatModel, **extra) -> dict[str, Any]:
    calibration = dict(qat.calibration)
    return {
        "version": 2,
        "act_per_channel": list(qat.act_per_channel),
        "table_per_channel": list(qat.table_per_channel),
        "dyn_table_dynamic": bool(qat.dyn_table_dynamic),
        "warp_heads_int16": bool(qat.warp_heads_int16),
        "decoder_int16": bool(qat.decoder_int16),
        "renderer_int16": bool(qat.renderer_int16),
        "frame_int16": bool(qat.frame_int16),
        "calibration": calibration,
        "weight_scales": {
            name: [float(v) for v in values] for name, values in qat.weight_scale.items()
        },
        "table_scales": {
            name: (
                float(values)
                if np.ndim(values) == 0
                else [float(v) for v in np.asarray(values).reshape(-1)]
            )
            for name, values in qat.table_scale.items()
        },
        "dyn_basis_scale": (
            [float(v) for v in qat._dyn_basis_scale.cpu().numpy().reshape(-1)]
            if qat.dyn["basis"]
            else None
        ),
        **extra,
    }


def export_qat_checkpoint(
    checkpoint: str | Path,
    out_dir: str | Path,
    *,
    resolution: Sequence[int] | None = None,
    fps: float = 60.0,
    device: torch.device | str = "cpu",
    decoder_block: bool = False,
    block_groups: int = 8,
    block_tile: int = 8,
    block_exponents: int = 32,
    block_step: float = 0.25,
) -> dict[str, Any]:
    """Export a frozen QAT checkpoint with the scales it was trained on."""
    payload = torch.load(Path(checkpoint), map_location="cpu", weights_only=False)
    meta = payload.get("qat")
    if not meta:
        raise ValueError(f"{checkpoint}: not a QAT checkpoint (missing 'qat')")
    model, _config, _payload = load_checkpoint_model(checkpoint, device=device)
    if resolution is None:
        resolution = model.resolution
    weight_scales = {k: np.asarray(v) for k, v in meta["weight_scales"].items()}
    if decoder_block:
        # Block-decoder weights are quantized raw (no input-scale folding), so
        # the per-channel QAT overrides are not valid for those layers.
        for name in ("char.conv0", "char.conv2", "char.conv4",
                     "scene.conv0", "scene.conv2", "scene.conv4"):
            weight_scales.pop(name, None)
    export = export_int8(
        model,
        meta["calibration"],
        out_dir,
        checkpoint=checkpoint,
        resolution=resolution,
        fps=fps,
        act_per_channel=meta["act_per_channel"] or None,
        table_per_channel=meta["table_per_channel"] or None,
        dyn_table_dynamic=bool(meta["dyn_table_dynamic"]),
        warp_heads_int16=bool(meta.get("warp_heads_int16", False)),
        decoder_int16=bool(meta.get("decoder_int16", False)),
        renderer_int16=bool(meta.get("renderer_int16", False)),
        frame_int16=bool(meta.get("frame_int16", False)),
        weight_scales=weight_scales,
        table_scales={k: np.asarray(v) for k, v in meta["table_scales"].items()},
        dyn_basis_scale=meta.get("dyn_basis_scale"),
        decoder_block=decoder_block,
        block_groups=block_groups,
        block_tile=block_tile,
        block_exponents=block_exponents,
        block_step=block_step,
    )
    return export


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def _psnr_from_tensors(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = float(((pred - target) ** 2).mean().item())
    return float(-10.0 * math.log10(max(mse, 1e-12)))


@torch.no_grad()
def _validate(
    qat: QatModel,
    dataset,
    *,
    device: torch.device,
    resolution: int | Sequence[int],
    max_frames: int,
    batch_size: int,
) -> float:
    if dataset is None or len(dataset) == 0 or max_frames <= 0:
        return float("nan")
    qat.eval()
    count = min(int(max_frames), len(dataset))
    picks = np.linspace(0, len(dataset) - 1, count).round().astype(int)
    values = []
    for start in range(0, count, batch_size):
        indices = picks[start : start + batch_size]
        motions, velocities, targets = [], [], []
        for index in indices:
            sample = dataset[int(index)]
            motions.append(sample["motion"])
            velocities.append(sample["velocity"])
            targets.append(sample["image"])
        motion = torch.stack(motions).to(device)
        velocity = torch.stack(velocities).to(device)
        target = torch.stack(targets).to(device)
        out = qat(torch.cat([motion, velocity], dim=1), resolution=resolution)
        values.append(_psnr_from_tensors(out["image"], target))
    qat.train()
    return float(np.mean(values)) if values else float("nan")


def run_qat(
    model: nn.Module,
    dataset,
    calibration: Mapping[str, Any],
    *,
    out_path: Path,
    export_dir: Path | None = None,
    act_per_channel: Sequence[str] | None = None,
    table_per_channel: Sequence[str] | None = None,
    dyn_table_dynamic: bool = False,
    warp_heads_int16: bool = False,
    decoder_int16: bool = False,
    renderer_int16: bool = False,
    frame_int16: bool = False,
    scale_overrides: Mapping[str, Any] | None = None,
    teacher: nn.Module | None = None,
    distill_weight: float = 0.0,
    train_scope: str = "all",
    resume_from: str | None = None,
    steps: int = 2000,
    batch_size: int = 8,
    lr: float = 5e-5,
    min_lr_ratio: float = 0.05,
    weight_decay: float = 1e-4,
    grad_clip: float = 1.0,
    num_workers: int = 8,
    seed: int = 0,
    device: torch.device | str = "cuda",
    resolution: int | Sequence[int] = 512,
    val_dataset=None,
    val_every: int = 250,
    val_frames: int = 32,
    val_batch_size: int = 8,
    log_every: int = 50,
    loss_weights: LossWeights | None = None,
) -> dict[str, Any]:
    device = torch.device(device)
    # Exact integer-valued fake matmuls: TF32's 10-bit mantissa would perturb
    # the quantized accumulator (and therefore the dynamic dyn scale).
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    qat = prepare_qat(
        model,
        calibration,
        act_per_channel=act_per_channel,
        table_per_channel=table_per_channel,
        dyn_table_dynamic=dyn_table_dynamic,
        warp_heads_int16=warp_heads_int16,
        decoder_int16=decoder_int16,
        renderer_int16=renderer_int16,
        frame_int16=frame_int16,
        scale_overrides=scale_overrides,
    )
    qat.to(device)
    qat.train()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if train_scope not in ("all", "decoder", "no_decoder"):
        raise ValueError(f"unknown train_scope {train_scope!r}")
    if train_scope == "no_decoder":
        for name, parameter in qat.named_parameters():
            freeze = any(
                key in name
                for key in (
                    "renderer.char_film",
                    "renderer.scene_film",
                    "renderer.char_decoder",
                    "renderer.scene_decoder",
                )
            )
            parameter.requires_grad_(not freeze)
    if train_scope == "decoder":
        for name, parameter in qat.named_parameters():
            keep = any(
                key in name
                for key in (
                    "renderer.char_film",
                    "renderer.scene_film",
                    "renderer.char_decoder",
                    "renderer.scene_decoder",
                )
            )
            parameter.requires_grad_(keep)
    if teacher is not None:
        teacher.eval()
        for parameter in teacher.parameters():
            parameter.requires_grad_(False)
    params = [p for p in qat.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=float(lr), weight_decay=float(weight_decay))
    weights = loss_weights or LossWeights(
        mse=1.0, l1=0.5, bce=0.1, face_weight=3.0, eye_weight=5.0,
        mouth_weight=5.0, region_pad=0.25,
    )
    total_steps = int(steps)
    warmup = min(200, max(1, total_steps // 20))

    def lr_at(step: int) -> float:
        if step < warmup:
            return float(lr) * (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        floor = float(lr) * float(min_lr_ratio)
        return floor + 0.5 * (float(lr) - floor) * (1.0 + math.cos(math.pi * progress))

    print(
        f"[qat] frames={len(dataset)} steps={total_steps} batch={batch_size} "
        f"lr={lr} resolution={resolution} device={device} "
        f"act_pc={list(act_per_channel or ())} table_pc={list(table_per_channel or ())} "
        f"dyn_dynamic={bool(dyn_table_dynamic)} warp_int16={bool(warp_heads_int16)} "
        f"scope={train_scope} distill={distill_weight}"
    )
    started = time.time()
    step = 0
    running: list[float] = []
    best_score = float("-inf")
    best_step = -1
    epoch = 0
    while step < total_steps:
        loader = build_dataloader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            seed=seed + epoch * 1_000_003,
            pin_memory=device.type == "cuda",
            drop_last=True,
        )
        for batch in loader:
            if step >= total_steps:
                break
            for group in optimizer.param_groups:
                group["lr"] = lr_at(step)
            image = batch["image"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            motion = batch["motion"].to(device, non_blocking=True)
            velocity = batch["velocity"].to(device, non_blocking=True)
            has_mask = batch.get("has_mask")
            if has_mask is not None:
                has_mask = has_mask.to(device, non_blocking=True)
            regions = None
            has_regions = None
            if weights.region_weighted and batch.get("regions") is not None:
                regions = batch["regions"].to(device, non_blocking=True)
                has_regions = batch.get("has_regions")
                if has_regions is not None:
                    has_regions = has_regions.to(device, non_blocking=True)
            out = qat(
                torch.cat([motion, velocity], dim=1),
                resolution=image.shape[-2:],
            )
            distill = None
            if teacher is not None and distill_weight > 0.0:
                with torch.no_grad():
                    teacher_out = teacher(
                        torch.cat([motion, velocity], dim=1),
                        resolution=image.shape[-2:],
                    )
                distill = F.mse_loss(out["image"], teacher_out["image"].detach())
            loss, parts = reconstruction_loss(
                out["image"],
                image,
                alpha=out["alpha"],
                mask=mask,
                has_mask=has_mask,
                char_rgb=out.get("char_rgb"),
                weights=weights,
                regions=regions,
                has_regions=has_regions,
            )
            if distill is not None:
                loss = loss + float(distill_weight) * distill
                parts["distill"] = float(distill.detach())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(params, float(grad_clip))
            optimizer.step()
            running.append(float(loss.detach()))
            step += 1

            if step % log_every == 0:
                recent = float(np.mean(running[-log_every:]))
                print(
                    f"[qat] step {step}/{total_steps} loss={recent:.6f} "
                    f"mse={parts['mse']:.6f} l1={parts['l1']:.6f} "
                    f"bce={parts['bce']:.6f} lr={lr_at(step):.2e} "
                    f"elapsed={time.time()-started:.1f}s",
                    flush=True,
                )
            if val_every and val_dataset is not None and step % val_every == 0:
                score = _validate(
                    qat, val_dataset, device=device, resolution=resolution,
                    max_frames=val_frames, batch_size=val_batch_size,
                )
                print(
                    f"[qat] step {step} val fake-quant PSNR {score:.4f} dB",
                    flush=True,
                )
                if score > best_score:
                    best_score = score
                    best_step = step
                    torch.save(
                        {
                            "version": 2,
                            "kind": "nru-qat",
                            "model_config": qat.model.to_config(),
                            "model": qat.model.state_dict(),
                            "qat": _qat_metadata(
                                qat,
                                best_val_psnr=float(score),
                                best_step=int(step),
                                train_scope=train_scope,
                                distill_weight=float(distill_weight),
                                resume_from=resume_from,
                            ),
                        },
                        out_path.with_name("qat_best.pth"),
                    )
            if step % 500 == 0:
                torch.save(
                    {
                        "version": 2,
                        "kind": "nru-qat",
                        "model_config": qat.model.to_config(),
                        "model": qat.model.state_dict(),
                        "qat": _qat_metadata(
                            qat,
                            steps=int(step),
                            train_scope=train_scope,
                            distill_weight=float(distill_weight),
                            resume_from=resume_from,
                        ),
                    },
                    out_path.with_name("qat_last.pth"),
                )
        epoch += 1

    elapsed = time.time() - started
    freeze_qat(qat)
    final_val = _validate(
        qat, val_dataset, device=device, resolution=resolution,
        max_frames=val_frames, batch_size=val_batch_size,
    )
    payload = {
        "version": 2,
        "kind": "nru-qat-frozen",
        "model_config": qat.model.to_config(),
        "model": qat.model.state_dict(),
        "qat": _qat_metadata(
            qat,
            steps=int(step),
            elapsed_s=round(elapsed, 2),
            finished_val_psnr=float(final_val),
            best_val_psnr=float(best_score),
            best_step=int(best_step),
            train_scope=train_scope,
            distill_weight=float(distill_weight),
            resume_from=resume_from,
        ),
    }
    torch.save(payload, out_path)
    print(
        f"[qat] frozen+snapped {out_path} ({elapsed:.1f}s, {step} steps, "
        f"final val {final_val:.4f} dB, best {best_score:.4f} dB @ {best_step})"
    )
    if export_dir is not None:
        manifest = export_qat_checkpoint(out_path, export_dir)
        print(
            f"[qat] exported {export_dir} "
            f"(npz {manifest['paths']['npz']}, {manifest['summary']['total_parameter_bytes']} B)"
        )
    return payload


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="QAT fine-tuning for the NRU student")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="continue a previous QAT checkpoint (qat_best.pth / qat_last.pth / "
        "qat_model.pth); uses its frozen scales and calibration",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--export-out", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=Path("data/pool512"))
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--val-split", type=str, default="val")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--calib-samples", type=int, default=256)
    parser.add_argument("--calib-batch-size", type=int, default=8)
    parser.add_argument("--calib-method", choices=("max-abs", "percentile"), default="percentile")
    parser.add_argument("--calib-percentile", type=float, default=99.99)
    parser.add_argument("--calib-sample-mode", choices=("strided", "random"), default="random")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--act-per-channel", nargs="*", default=("char", "scene", "feat", "film"),
        choices=("frame", "char", "scene", "feat", "film", "all"),
    )
    parser.add_argument(
        "--table-per-channel", nargs="*", default=("char", "scene"),
        choices=("char", "scene"),
    )
    parser.add_argument("--dyn-table-dynamic", action="store_true", default=True)
    parser.add_argument("--no-dyn-table-dynamic", dest="dyn_table_dynamic", action="store_false")
    parser.add_argument(
        "--warp-heads-int16",
        action="store_true",
        help="quantize the two warp-head outputs to INT16 (weights stay INT8)",
    )
    parser.add_argument(
        "--decoder-int16",
        action="store_true",
        help="INT16 pixel-decoder activations (INT8 weights, 16-bit LUTs)",
    )
    parser.add_argument(
        "--renderer-int16",
        action="store_true",
        help="INT16 renderer: tables, dyn table, feat_sum, FiLM and decoder "
        "activations (INT8 weights; implies --decoder-int16/--warp-heads-int16)",
    )
    parser.add_argument(
        "--teacher-checkpoint", type=Path, default=Path("runs/a2p_512_final/best.pth")
    )
    parser.add_argument(
        "--distill-weight",
        type=float,
        default=0.0,
        help="MSE-to-float-teacher term (guards generalisation during QAT)",
    )
    parser.add_argument("--mse-weight", type=float, default=1.0)
    parser.add_argument("--l1-weight", type=float, default=0.5)
    parser.add_argument("--bce-weight", type=float, default=0.1)
    parser.add_argument("--face-weight", type=float, default=3.0)
    parser.add_argument("--eye-weight", type=float, default=5.0)
    parser.add_argument("--mouth-weight", type=float, default=5.0)
    parser.add_argument("--region-pad", type=float, default=0.25)
    parser.add_argument(
        "--train-scope",
        choices=("all", "decoder", "no_decoder"),
        default="all",
        help="'decoder' trains FiLM+decoders only; 'no_decoder' freezes the "
        "domain-sensitive FiLM/decoders and trains FrameNet/tables",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.0,
        help="carve this fraction of clips out of --split as a held-out val "
        "split when --val-split has no clips (default 0 keeps legacy behaviour)",
    )
    parser.add_argument("--val-every", type=int, default=250)
    parser.add_argument("--val-frames", type=int, default=32)
    parser.add_argument("--log-every", type=int, default=50)
    args = parser.parse_args(argv)
    if args.resume is None and args.checkpoint is None:
        parser.error("one of --checkpoint or --resume is required")

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    scale_overrides = None
    resume_from = None
    if args.resume is not None:
        payload = torch.load(args.resume, map_location="cpu", weights_only=False)
        if payload.get("kind") not in ("nru-qat", "nru-qat-frozen"):
            raise SystemExit(f"{args.resume}: not a QAT checkpoint")
        meta = payload["qat"]
        model, _config, _payload = load_checkpoint_model(args.resume, device=device)
        calibration = meta["calibration"]
        act_per_channel = meta.get("act_per_channel") or []
        table_per_channel = meta.get("table_per_channel") or []
        dyn_table_dynamic = bool(meta.get("dyn_table_dynamic", False))
        warp_heads_int16 = bool(meta.get("warp_heads_int16", False))
        decoder_int16 = bool(meta.get("decoder_int16", False))
        renderer_int16 = bool(meta.get("renderer_int16", False))
        frame_int16 = bool(meta.get("frame_int16", False))
        scale_overrides = {
            "weight_scales": meta.get("weight_scales"),
            "table_scales": meta.get("table_scales"),
            "dyn_basis_scale": meta.get("dyn_basis_scale"),
        }
        resume_from = str(args.resume)
        print(f"[qat] resuming {args.resume} with its frozen scales")
    else:
        model, _config, _payload = load_checkpoint_model(args.checkpoint, device=device)
        act_per_channel = args.act_per_channel
        table_per_channel = args.table_per_channel
        dyn_table_dynamic = args.dyn_table_dynamic
        warp_heads_int16 = args.warp_heads_int16
        decoder_int16 = args.decoder_int16
        renderer_int16 = args.renderer_int16
        frame_int16 = bool(renderer_int16)
    if getattr(model, "iris", None) is not None:
        raise SystemExit("QAT does not support the iris layer (fixed phase-A checkpoint)")

    dataset = ClipDataset(
        args.data_root,
        split=args.split,
        resolution=args.resolution,
        load_mask=True,
    )
    if len(dataset) == 0:
        raise SystemExit(f"no clips under {args.data_root} split={args.split!r}")
    val_dataset = ClipDataset(
        args.data_root,
        split=args.val_split,
        resolution=args.resolution,
        load_mask=True,
    )
    if len(val_dataset) == 0 and float(args.val_fraction) > 0.0 and args.split == "train":
        from .train import _split_entries

        train_entries, val_entries = _split_entries(
            dataset.clips, float(args.val_fraction)
        )
        if len(train_entries) < len(dataset.clips):
            dataset = ClipDataset(
                args.data_root,
                split=args.split,
                resolution=args.resolution,
                load_mask=True,
                entries=train_entries,
            )
            val_dataset = ClipDataset(
                args.data_root,
                split=args.split,
                resolution=args.resolution,
                load_mask=True,
                entries=val_entries,
            )
            print(
                f"[qat] held-out val: {len(val_entries)} clips / "
                f"{len(val_dataset)} frames; train {len(dataset)} frames"
            )
    if len(val_dataset) == 0:
        print(f"[qat] no val split {args.val_split!r}; validation disabled")
        val_dataset = None

    if args.resume is None:
        wanted = per_channel_act_names(act_per_channel) or None
        calibration = calibrate(
            model,
            _iter_calibration_batches(
                dataset,
                num_samples=args.calib_samples,
                batch_size=args.calib_batch_size,
            ),
            resolution=args.resolution,
            method=args.calib_method,
            percentile=args.calib_percentile,
            device=device,
            per_channel=wanted,
            sample_mode=args.calib_sample_mode,
        )
        calibration["dataset"] = args.split
        calibration["num_samples"] = int(args.calib_samples)

    teacher = None
    if args.distill_weight > 0.0:
        teacher, _tc, _tp = load_checkpoint_model(args.teacher_checkpoint, device=device)
        if teacher.to_config() != model.to_config():
            raise SystemExit(
                f"teacher {args.teacher_checkpoint} architecture differs from the model"
            )

    loss_weights = LossWeights(
        mse=args.mse_weight,
        l1=args.l1_weight,
        bce=args.bce_weight,
        face_weight=args.face_weight,
        eye_weight=args.eye_weight,
        mouth_weight=args.mouth_weight,
        region_pad=args.region_pad,
    )
    run_qat(
        model,
        dataset,
        calibration,
        out_path=args.out,
        export_dir=args.export_out,
        act_per_channel=act_per_channel,
        table_per_channel=table_per_channel,
        dyn_table_dynamic=dyn_table_dynamic,
        warp_heads_int16=warp_heads_int16,
        decoder_int16=decoder_int16,
        renderer_int16=renderer_int16,
        frame_int16=frame_int16,
        scale_overrides=scale_overrides,
        teacher=teacher,
        distill_weight=args.distill_weight,
        train_scope=args.train_scope,
        resume_from=resume_from,
        loss_weights=loss_weights,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        min_lr_ratio=args.min_lr_ratio,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        num_workers=args.num_workers,
        seed=args.seed,
        device=device,
        resolution=args.resolution,
        val_dataset=val_dataset,
        val_every=args.val_every,
        val_frames=args.val_frames,
        val_batch_size=args.batch_size,
        log_every=args.log_every,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
