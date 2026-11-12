"""Post-training INT8 quantization for the NRU student (A3).

The exported artefact is a self-contained ``int8.npz`` plus a ``int8.json``
per-layer cost manifest.  ``nru.reference_int`` (NumPy) and
``nru.quantized_torch`` (PyTorch integer simulation) both read the npz and are
required to agree bit-for-bit.

Quantisation contract (``docs/spec/a3-quantization.md``)
--------------------------------------------------------
* weights: symmetric INT8, per-output-channel scale
* activations: symmetric INT8, per-tensor scale, calibrated on the ``train``
  split (max-abs by default, percentile 99.9 optional)
* bias: INT32, ``round_away(bias / (s_x * s_w))``
* MAC: INT8 x INT8 -> INT32
* requantize: ``clamp(round_away(acc * M / 2**S), -127, 127)``
* rounding: half away from zero everywhere, including LUT construction
* bit-widths and per-layer MAC counts are written to ``int8.json``

Per-frame expression layer (``model.dyn_basis``, A2+)
----------------------------------------------------
* ``frame.dyn``: INT8 linear head; its ``K`` outputs use a per-coefficient
  (per-output-channel) scale ``s_dyn[k]``, which is free because the requantize
  multiplier of a linear layer is per output channel anyway.
* basis ``(K, C, D, D)``: ``s_dyn[k]`` is folded into basis ``k`` and the result
  is quantized INT8 with a per-feature-channel scale ``s_B[c]`` (the blend
  accumulates over ``k``, so the scale cannot depend on ``k``; ``c`` is the
  output channel of the blend, matching the per-output-channel weight rule).
* blend (once per frame): ``acc = sum_k dyn_q[k] * basis_q[k, c, y, x]`` (INT32,
  ``K*C*D*D`` MACs) -> requantize per ``c`` -> INT8 table ``(C, D, D)`` with a
  calibrated per-channel scale ``s_T[c]``.
* fetch: window-local Q12 coordinates ``(grid - center) * (1/half)`` (fixed
  point multiplier), the same two-pass Q12 bilinear fetch as the feature
  tables, Q12 taper ``clamp((1-|l|)*10, 0, 1)`` (x*y).  The taper is exactly 0
  outside the window, so zero padding needs no special case.
* add: ``feat_sum = clamp(round_away((feat_q*M1 + dyn_feat_q*taper*M2[c]) /
  2**S))`` into the calibrated per-tensor INT8 scale ``char.feat_sum``, which
  replaces the table scale as the FiLM input scale.

Opt-in accuracy options (default off, old exports unchanged)
-------------------------------------------------------------
* ``logit_clip``: cap the calibrated range of the sigmoid inputs
  (``*.conv4.out``); an 8-bit sigmoid output saturates beyond ``|x| ~ 6.2``.
* ``act_per_channel``: per-channel activation scales for the pixel decoder of
  the listed branches (``char`` / ``scene``) and, with ``feat``, for
  ``char.feat_sum`` (the FiLM input of a ``dyn_basis`` model).  Input scales
  are folded into the next layer's weights, output scales into the
  per-output-channel requantize multipliers; the SiLU / sigmoid LUTs become
  per-channel (``(C, 256)``).  The integer program is unchanged apart from the
  per-channel LUT lookup.
* ``table_per_channel``: per-channel scale for the stored feature tables
  (``char`` / ``scene``).  A feature table is a weight tensor, so this follows
  the per-output-channel weight rule; the sampled value is consumed by a
  per-channel FiLM requantize that already exists.  Hardware cost: ``C`` extra
  scale words and no extra MACs.
* ``dyn_table_dynamic``: quantize the per-frame blended expression table with a
  per-frame, per-channel scale derived from the integer accumulator
  (``s_T[b,c] = max|acc[b,c]| * s_B[c] / 127``).  Cost: one ``(C, D, D)``
  max-abs reduction and ``C`` multiplier/shift words per frame; the blend
  requantize is already per-channel.

CLI::

    python -m nru.quantize --checkpoint runs/<run>/best.pth \
        --out runs/<run>/int8 --calib-split train --calib-samples 256
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import ClipDataset, SyntheticDataset
from .evaluate import load_checkpoint_model
from .block_quant import (
    BLOCK_EXPONENTS,
    BLOCK_GROUPS,
    BLOCK_STEP,
    BLOCK_TILE,
    build_sigmoid_bank,
    build_silu_bank,
    group_base_from_channel_max,
    scale_table,
)
from .reference_int import (
    BILINEAR_BITS,
    COORD_BITS,
    COORD_ONE,
    INT8_MAX,
    INT8_MIN,
    make_multiplier,
    quantize_symmetric,
    round_away,
)

__all__ = [
    "calibrate",
    "float_dyn_intermediates",
    "per_channel_act_names",
    "export_int8",
    "quantize_model_weights",
    "build_silu_lut",
    "build_sigmoid_lut",
    "build_gamma_lut",
    "main",
]

QUANT_VERSION = "0.1.0"

# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


class _ActivationRecorder:
    """Accumulate max-abs (and optionally a percentile sample) for one tensor."""

    def __init__(
        self,
        method: str,
        percentile: float,
        sample_cap: int = 131072,
        sample_mode: str = "strided",
    ):
        self.method = method
        self.percentile = float(percentile)
        self.sample_cap = int(sample_cap)
        self.sample_mode = sample_mode
        self.max_abs = 0.0
        self.numel = 0
        self._samples: torch.Tensor | None = None
        self._generator = torch.Generator().manual_seed(0)

    def update(self, tensor: torch.Tensor) -> None:
        x = tensor.detach()
        if x.numel() == 0:
            return
        self.max_abs = max(self.max_abs, float(x.abs().max().item()))
        self.numel += int(x.numel())
        if self.method != "percentile":
            return
        if self.sample_mode == "random":
            # Uniform random subsample.  The legacy strided pick below aliases
            # with the image width: for a (B, C, H, W) tensor the stride is
            # usually a multiple of W, so only image column 0 is ever sampled.
            flat = x.abs().reshape(-1)
            if flat.numel() > 32768:
                picks = torch.randint(0, flat.numel(), (32768,), generator=self._generator)
                flat = flat[picks.to(flat.device)]
            values = flat.to(device="cpu", dtype=torch.float32)
        else:
            flat = x.abs().reshape(-1).to(device="cpu", dtype=torch.float32)
            stride = max(1, flat.numel() // 32768)
            values = flat[::stride]
        if self._samples is None:
            self._samples = values
        else:
            self._samples = torch.cat([self._samples, values])
        if self._samples.numel() > self.sample_cap:
            step = math.ceil(self._samples.numel() / self.sample_cap)
            self._samples = self._samples[::step][: self.sample_cap]

    def summary(self) -> dict[str, Any]:
        stat = self.max_abs
        if self.method == "percentile" and self._samples is not None and self._samples.numel():
            stat = float(np.percentile(self._samples.numpy(), self.percentile))
            # Never let a percentile estimate be zero while values exist.
            if stat <= 0.0:
                stat = self.max_abs
        scale = max(float(stat), 1e-6) / float(INT8_MAX)
        return {
            "max_abs": float(self.max_abs),
            "stat": float(stat),
            "scale": float(scale),
            "numel": int(self.numel),
        }


class _ChannelRecorder:
    """Per-channel (axis 1) max-abs / percentile statistics for one tensor."""

    def __init__(self, method: str, percentile: float, sample_cap: int = 16384):
        self.method = method
        self.percentile = float(percentile)
        self.sample_cap = int(sample_cap)
        self.max_abs: torch.Tensor | None = None
        self.numel = 0
        self._samples: torch.Tensor | None = None
        self._generator = torch.Generator().manual_seed(0)

    def update(self, tensor: torch.Tensor) -> None:
        x = tensor.detach()
        if x.numel() == 0:
            return
        flat = x.abs().transpose(0, 1).reshape(x.shape[1], -1).to(dtype=torch.float32)
        current = flat.max(dim=1).values.cpu()
        self.max_abs = current if self.max_abs is None else torch.maximum(self.max_abs, current)
        self.numel += int(x.numel())
        if self.method != "percentile":
            return
        # Random positions (a fixed stride would alias with the image width).
        if flat.shape[1] > 2048:
            picks = torch.randint(0, flat.shape[1], (2048,), generator=self._generator)
            flat = flat[:, picks.to(flat.device)]
        values = flat.cpu()
        self._samples = values if self._samples is None else torch.cat([self._samples, values], dim=1)
        if self._samples.shape[1] > self.sample_cap:
            step = math.ceil(self._samples.shape[1] / self.sample_cap)
            self._samples = self._samples[:, ::step][:, : self.sample_cap]

    def summary(self) -> dict[str, Any]:
        max_abs = self.max_abs.numpy().astype(np.float64)
        stat = max_abs.copy()
        if self.method == "percentile" and self._samples is not None and self._samples.numel():
            stat = np.percentile(self._samples.numpy().astype(np.float64), self.percentile, axis=1)
            stat = np.where(stat > 0.0, stat, max_abs)
        scales = np.maximum(stat, 1e-6) / float(INT8_MAX)
        return {
            "max_abs": float(max_abs.max()),
            "stat": float(stat.max()),
            "scale": float(scales.max()),
            "numel": int(self.numel),
            "per_channel": True,
            "channel_max_abs": [float(v) for v in max_abs],
            "channel_scales": [float(v) for v in scales],
        }


# Activations of one pixel-decoder branch that ``act_per_channel`` switches to
# per-channel scales (FiLM output .. sigmoid input).
_PER_CHANNEL_ACTS = ("film.act", "conv0.out", "conv2.in", "conv2.out", "conv4.in", "conv4.out")

# FrameNet is a per-frame MLP: the 256-wide hidden layers have very different
# per-channel ranges, and the 36 input features mix motion (0..1) with velocity
# (~0.05), so a single per-tensor scale is a poor fit.  These are the same grid
# points the integer program already has; switching to per-channel scales only
# changes the scale words (and makes the SiLU LUTs C x 256).
_FRAME_ACTS = (
    "frame.input",
    "frame.trunk0.out",
    "frame.trunk2.in",
    "frame.trunk2.out",
    "frame.heads.in",
    "frame.z.out",
    "frame.dyn.out",
)


def per_channel_act_names(branches: Sequence[str] | None) -> list[str]:
    names: list[str] = []
    for branch in branches or ():
        if branch in ("char", "scene"):
            names.extend(f"{branch}.{suffix}" for suffix in _PER_CHANNEL_ACTS)
        elif branch == "feat":
            # FiLM input of the per-frame expression layer (char only).
            names.append("char.feat_sum")
        elif branch == "film":
            # FiLM generator outputs and the per-channel (1+gamma) gain grid.
            for name in ("char", "scene"):
                names.extend(
                    (
                        f"{name}.film.out",
                        f"{name}.film.gain",
                    )
                )
        elif branch == "frame":
            names.extend(_FRAME_ACTS)
        elif branch == "all":
            names.extend(per_channel_act_names(("frame", "char", "scene", "feat", "film")))
        else:
            raise ValueError(
                "act_per_channel branch must be 'frame', 'char', 'scene', 'feat'"
                f" or 'film', got {branch!r}"
            )
    # Preserve order, drop duplicates ("all" overlaps).
    return list(dict.fromkeys(names))


def float_dyn_intermediates(
    model: nn.Module, out: Mapping[str, torch.Tensor], resolution: int | Sequence[int]
) -> dict[str, torch.Tensor]:
    """Recompute the float tensors of the per-frame expression layer.

    ``WarpedFeatureRenderer.forward`` does not expose the blended table or the
    pre-FiLM feature sum, so calibration recomputes them with exactly the same
    operations (``tests/test_int_dyn.py`` checks the result against the model).
    """
    renderer = model.renderer
    if isinstance(resolution, (int, np.integer)):
        height = width = int(resolution)
    else:
        height, width = int(resolution[0]), int(resolution[1])
    char_warp = out["char_warp"].float()
    dyn = out["dyn"].float()
    batch = char_warp.shape[0]
    base = renderer._base_grid(batch, height, width, char_warp.device, char_warp.dtype)
    char_grid = renderer._warp_grid(char_warp, height, width, base)
    char_feat = F.grid_sample(
        renderer.char_feature_table.float().unsqueeze(0).expand(batch, -1, -1, -1),
        char_grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    dyn_table = torch.einsum("bk,kchw->bchw", dyn, renderer.char_dyn_basis.float())
    local = (char_grid - renderer.dyn_center.to(char_grid.dtype)) / renderer.dyn_half.to(char_grid.dtype)
    dyn_feat = F.grid_sample(
        dyn_table, local, mode="bilinear", padding_mode="zeros", align_corners=True
    )
    taper = ((1.0 - local.abs()) * 10.0).clamp(0.0, 1.0)
    taper = (taper[..., 0] * taper[..., 1]).unsqueeze(1)
    return {
        "dyn": dyn,
        "dyn_table": dyn_table,
        "local": local,
        "taper": taper,
        "dyn_feat": dyn_feat,
        "char_feat": char_feat,
        "feat_sum": char_feat + dyn_feat * taper,
    }


def _activation_pairs(model: nn.Module) -> list[tuple[nn.Module, str | None, str | None]]:
    renderer = model.renderer
    frame = model.frame_net
    pairs: list[tuple[nn.Module, str | None, str | None]] = [
        (frame.trunk[0], "frame.input", "frame.trunk0.out"),
        (frame.trunk[2], "frame.trunk2.in", "frame.trunk2.out"),
        (frame.z_head, "frame.heads.in", "frame.z.out"),
        (frame.char_warp_head, None, "frame.char_warp.out"),
        (frame.scene_warp_head, None, "frame.scene_warp.out"),
        (renderer.char_film, "frame.z.out", "char.film.out"),
        (renderer.char_decoder[0], "char.film.act", "char.conv0.out"),
        (renderer.char_decoder[2], "char.conv2.in", "char.conv2.out"),
        (renderer.char_decoder[4], "char.conv4.in", "char.conv4.out"),
        (renderer.scene_film, "frame.z.out", "scene.film.out"),
        (renderer.scene_decoder[0], "scene.film.act", "scene.conv0.out"),
        (renderer.scene_decoder[2], "scene.conv2.in", "scene.conv2.out"),
        (renderer.scene_decoder[4], "scene.conv4.in", "scene.conv4.out"),
    ]
    return pairs


def calibrate(
    model: nn.Module,
    batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
    *,
    resolution: int | Sequence[int] = 256,
    method: str = "max-abs",
    percentile: float = 99.9,
    device: torch.device | str | None = None,
    max_batches: int | None = None,
    per_channel: Sequence[str] | None = None,
    sample_mode: str = "strided",
) -> dict[str, Any]:
    """Run the float model over calibration batches and collect scales.

    ``batches`` yields ``(motion, velocity)`` tensors of shape ``(B, 18)``.
    The image is not needed: only FrameNet / renderer activations are
    calibrated, and those are driven by motion and resolution.

    ``per_channel`` lists activation names that additionally get per-channel
    statistics (``result["channel_scales"]``); see ``per_channel_act_names``.
    Models with ``dyn_basis`` always get ``frame.dyn.out`` / ``char.dyn_table``
    (per channel, max-abs) and ``char.feat_sum`` (per tensor).
    """
    if method not in ("max-abs", "percentile"):
        raise ValueError(f"unknown calibration method {method!r}")
    if sample_mode not in ("strided", "random"):
        raise ValueError(f"unknown percentile sample mode {sample_mode!r}")

    def _make_recorder(method, percentile):
        return _ActivationRecorder(method, percentile, sample_mode=sample_mode)
    if device is None:
        device = next(model.parameters()).device
    device = torch.device(device)
    was_training = model.training
    model.eval()

    recorders: dict[str, _ActivationRecorder] = {}
    channel_recorders: dict[str, _ChannelRecorder] = {}
    wanted_channels = set(per_channel or ())
    handles = []
    for module, input_name, output_name in _activation_pairs(model):
        if input_name is not None:
            recorders.setdefault(input_name, _make_recorder(method, percentile))
            if input_name in wanted_channels:
                channel_recorders.setdefault(input_name, _ChannelRecorder(method, percentile))

            def _pre_hook(_module, inputs, name=input_name):
                if inputs:
                    recorders[name].update(inputs[0])
                    if name in channel_recorders:
                        channel_recorders[name].update(inputs[0])

            handles.append(module.register_forward_pre_hook(_pre_hook))
        if output_name is not None:
            recorders.setdefault(output_name, _make_recorder(method, percentile))
            if output_name in wanted_channels:
                channel_recorders.setdefault(output_name, _ChannelRecorder(method, percentile))

            def _post_hook(_module, _inputs, output, name=output_name):
                if isinstance(output, torch.Tensor):
                    recorders[name].update(output)
                    if name in channel_recorders:
                        channel_recorders[name].update(output)

            handles.append(module.register_forward_hook(_post_hook))
    has_dyn = bool(getattr(model, "dyn_basis", 0))
    if has_dyn:
        # Coefficients and the blended table are bounded per channel and feed
        # integer tables, so they use max-abs like the feature tables.
        channel_recorders["frame.dyn.out"] = _ChannelRecorder("max-abs", percentile)
        channel_recorders["char.dyn_table"] = _ChannelRecorder("max-abs", percentile)
        recorders["char.feat_sum"] = _make_recorder(method, percentile)
        if "char.feat_sum" in wanted_channels:
            channel_recorders["char.feat_sum"] = _ChannelRecorder(method, percentile)

    num_batches = 0
    # FiLM gain (1 + gamma) needs its own range: trained gamma can exceed 1,
    # so the fixed Q7 suggestion would saturate.  Calibrate it separately.
    for name in ("char", "scene"):
        gain_name = f"{name}.film.gain"
        recorders[gain_name] = _make_recorder(method, percentile)
        if gain_name in wanted_channels:
            channel_recorders.setdefault(gain_name, _ChannelRecorder(method, percentile))
        channels = int(model.channels)
        film = getattr(model.renderer, f"{name}_film")

        def _gain_hook(_module, _inputs, output, recorder=recorders[gain_name], c=channels, gname=gain_name):
            if isinstance(output, torch.Tensor) and output.shape[1] >= 2 * c:
                gain = 1.0 + output[:, :c]
                recorder.update(gain)
                if gname in channel_recorders:
                    channel_recorders[gname].update(gain)

        handles.append(film.register_forward_hook(_gain_hook))
    missing = wanted_channels - set(channel_recorders)
    if missing:
        raise KeyError(f"unknown per-channel activation names: {sorted(missing)}")
    try:
        with torch.no_grad():
            for motion, velocity in batches:
                if max_batches is not None and num_batches >= int(max_batches):
                    break
                motion = motion.to(device=device, dtype=torch.float32)
                velocity = velocity.to(device=device, dtype=torch.float32)
                if motion.shape != velocity.shape:
                    raise ValueError(f"motion {motion.shape} vs velocity {velocity.shape}")
                out = model(torch.cat([motion, velocity], dim=1), resolution=resolution)
                if has_dyn:
                    parts = float_dyn_intermediates(model, out, resolution)
                    channel_recorders["frame.dyn.out"].update(parts["dyn"])
                    channel_recorders["char.dyn_table"].update(parts["dyn_table"])
                    recorders["char.feat_sum"].update(parts["feat_sum"])
                    if "char.feat_sum" in channel_recorders:
                        channel_recorders["char.feat_sum"].update(parts["feat_sum"])
                    del parts
                num_batches += 1
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)

    if num_batches == 0:
        raise ValueError("calibration received no batches")
    acts = {name: recorder.summary() for name, recorder in recorders.items()}
    channel_scales: dict[str, list[float]] = {}
    for name, recorder in channel_recorders.items():
        entry = recorder.summary()
        channel_scales[name] = entry["channel_scales"]
        if name in acts:
            acts[name]["channel_max_abs"] = entry["channel_max_abs"]
            acts[name]["channel_scales"] = entry["channel_scales"]
        else:
            acts[name] = entry
    result = {
        "method": method,
        "percentile": float(percentile) if method == "percentile" else None,
        "percentile_sample_cap": 131072 if method == "percentile" else None,
        "num_batches": num_batches,
        "resolution": [int(resolution), int(resolution)]
        if isinstance(resolution, (int, np.integer))
        else [int(resolution[0]), int(resolution[1])],
        "acts": acts,
        "scales": {name: entry["scale"] for name, entry in acts.items()},
    }
    if channel_scales:
        result["channel_scales"] = channel_scales
    if sample_mode != "strided":
        result["percentile_sample_mode"] = sample_mode
    return result


def _iter_calibration_batches(
    dataset,
    *,
    num_samples: int,
    batch_size: int,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yield ``(motion, velocity)`` batches sampled evenly across the split.

    Even spacing matters: cycling from index 0 would calibrate on the first two
    or three clips only, which under-covers the motion range.
    """
    total = len(dataset)
    if total == 0:
        return
    count = max(1, int(num_samples))
    picks = np.linspace(0, total - 1, count).round().astype(np.int64)
    for start in range(0, count, max(1, int(batch_size))):
        indices = picks[start : start + int(batch_size)]
        motions = []
        velocities = []
        for index in indices:
            item = dataset[int(index)]
            motions.append(item["motion"])
            velocities.append(item["velocity"])
        yield torch.stack(motions), torch.stack(velocities)


# ---------------------------------------------------------------------------
# Per-layer registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Layer:
    name: str
    kind: str  # "linear" | "conv1x1"
    in_ch: int
    out_ch: int
    weight_key: str
    bias_key: str
    in_scale_key: str
    out_scale_key: str
    note: str = ""


def _layer_specs(config: Mapping[str, Any]) -> list[_Layer]:
    if config.get("pos_enc"):
        raise NotImplementedError(
            "INT8 quantization does not support model.pos_enc yet (the position"
            " channels need their own integer input scale); train with pos_enc: 0"
        )
    c = int(config.get("channels", 16))
    z = int(config.get("z_dim", 16))
    fh = int(config.get("frame_hidden", 64))
    ph = int(config.get("pixel_hidden", 32))
    input_dim = int(config.get("input_dim", 36))
    warp_dim = 2 * int(config.get("warp_grid", 16)) ** 2
    layers = [
        _Layer("frame.trunk0", "linear", input_dim, fh, "frame_net.trunk.0.weight", "frame_net.trunk.0.bias", "frame.input", "frame.trunk0.out", "SiLU LUT follows"),
        _Layer("frame.trunk2", "linear", fh, fh, "frame_net.trunk.2.weight", "frame_net.trunk.2.bias", "frame.trunk2.in", "frame.trunk2.out", "SiLU LUT follows"),
        _Layer("frame.z", "linear", fh, z, "frame_net.z_head.weight", "frame_net.z_head.bias", "frame.heads.in", "frame.z.out", "z head"),
        _Layer("frame.char_warp", "linear", fh, warp_dim, "frame_net.char_warp_head.weight", "frame_net.char_warp_head.bias", "frame.heads.in", "frame.char_warp.out", "warp head"),
        _Layer("frame.scene_warp", "linear", fh, warp_dim, "frame_net.scene_warp_head.weight", "frame_net.scene_warp_head.bias", "frame.heads.in", "frame.scene_warp.out", "warp head"),
        _Layer("char.film", "linear", z, 2 * c, "renderer.char_film.weight", "renderer.char_film.bias", "frame.z.out", "char.film.out", "gamma/beta INT8"),
        _Layer("char.conv0", "conv1x1", c, ph, "renderer.char_decoder.0.weight", "renderer.char_decoder.0.bias", "char.film.act", "char.conv0.out", "SiLU LUT follows"),
        _Layer("char.conv2", "conv1x1", ph, ph, "renderer.char_decoder.2.weight", "renderer.char_decoder.2.bias", "char.conv2.in", "char.conv2.out", "SiLU LUT follows"),
        _Layer("char.conv4", "conv1x1", ph, 4, "renderer.char_decoder.4.weight", "renderer.char_decoder.4.bias", "char.conv4.in", "char.conv4.out", "sigmoid LUT follows"),
        _Layer("scene.film", "linear", z, 2 * c, "renderer.scene_film.weight", "renderer.scene_film.bias", "frame.z.out", "scene.film.out", "gamma/beta INT8"),
        _Layer("scene.conv0", "conv1x1", c, ph, "renderer.scene_decoder.0.weight", "renderer.scene_decoder.0.bias", "scene.film.act", "scene.conv0.out", "SiLU LUT follows"),
        _Layer("scene.conv2", "conv1x1", ph, ph, "renderer.scene_decoder.2.weight", "renderer.scene_decoder.2.bias", "scene.conv2.in", "scene.conv2.out", "SiLU LUT follows"),
        _Layer("scene.conv4", "conv1x1", ph, 3, "renderer.scene_decoder.4.weight", "renderer.scene_decoder.4.bias", "scene.conv4.in", "scene.conv4.out", "sigmoid LUT follows"),
    ]
    dyn = int(config.get("dyn_basis", 0) or 0)
    if dyn:
        layers.insert(
            5,
            _Layer("frame.dyn", "linear", fh, dyn, "frame_net.dyn_head.weight", "frame_net.dyn_head.bias", "frame.heads.in", "frame.dyn.out", "dyn blend coefficients, per-coefficient scale"),
        )
    return layers


# Dynamic per-frame dyn-table scale: fixed-point shifts (see module docstring).
DYN_BLEND_SHIFT = 23     # M = round(127 * 2**23 / max|acc|), M <= 2**30 for max|acc|>=1
DYN_ADD_SHIFT = 20       # shared requantize shift of the feat_sum alignment add
DYN_ADD_NORM_SHIFT = 40  # precision of the per-frame M2 multiplier computation
DYN_BLEND_SHIFT_16 = 15  # INT16 variant: M = round(32767 * 2**15 / max|acc|)
DYN_ADD_SHIFT_16 = 24    # INT16 feat_sum alignment shift


def _dyn_geometry(config: Mapping[str, Any]) -> dict[str, Any]:
    """Sizes and window constants of the per-frame expression layer."""
    window = [float(v) for v in config.get("dyn_window", (0.0, 0.0, 1.0, 1.0))]
    x0, y0, x1, y1 = window
    return {
        "basis": int(config.get("dyn_basis", 0) or 0),
        "table": int(config.get("dyn_table", 128)),
        "center": (x0 + x1 - 1.0, y0 + y1 - 1.0),
        "half": (x1 - x0, y1 - y0),
        "window": window,
    }


def _stack_luts(builder, *scales) -> np.ndarray:
    """Build one LUT (scalar scales) or a ``(C, 256)`` stack (any array scale)."""
    if not any(isinstance(scale, np.ndarray) for scale in scales):
        return builder(*[float(scale) for scale in scales])
    size = max(scale.size for scale in scales if isinstance(scale, np.ndarray))
    columns = [
        np.broadcast_to(np.asarray(scale, dtype=np.float64).reshape(-1), (size,)) for scale in scales
    ]
    return np.stack([builder(*[float(col[i]) for col in columns]) for i in range(size)])


# ---------------------------------------------------------------------------
# LUT construction
# ---------------------------------------------------------------------------


def _lut_entries() -> np.ndarray:
    return np.arange(INT8_MIN, INT8_MAX + 1, dtype=np.int64)  # 255 values


def build_silu_lut(in_scale: float, out_scale: float) -> np.ndarray:
    """256-entry SiLU LUT: index ``q + 127``, value in INT8 output units."""
    return build_silu_lut_q(in_scale, out_scale, in_qmax=INT8_MAX, out_qmax=INT8_MAX)


def build_silu_lut_q(
    in_scale: float, out_scale: float, *, in_qmax: int = INT8_MAX, out_qmax: int = INT8_MAX
) -> np.ndarray:
    """SiLU LUT for an INT8 (256) or INT16 (65536) input grid."""
    q = np.arange(-in_qmax, in_qmax + 1, dtype=np.int64)
    x = q.astype(np.float64) * float(in_scale)
    y = x / (1.0 + np.exp(-x))
    values = np.clip(round_away(y / float(out_scale)), -out_qmax, out_qmax)
    if in_qmax == INT8_MAX:
        lut = np.zeros(256, dtype=np.int8)
        lut[:255] = values.astype(np.int8)
        lut[255] = values[-1].astype(np.int8)
        return lut
    size = 1 << 16
    lut = np.zeros(size, dtype=np.int16 if out_qmax > 127 else np.int8)
    lut[: values.size] = values.astype(lut.dtype)
    lut[values.size :] = values[-1]
    return lut


def build_sigmoid_lut(in_scale: float) -> np.ndarray:
    """256-entry sigmoid LUT mapping INT8 logits to 8-bit unsigned [0, 255]."""
    return build_sigmoid_lut_q(in_scale, in_qmax=INT8_MAX)


def build_sigmoid_lut_q(in_scale: float, *, in_qmax: int = INT8_MAX) -> np.ndarray:
    """Sigmoid LUT for an INT8 (256) or INT16 (65536) logit grid."""
    q = np.arange(-in_qmax, in_qmax + 1, dtype=np.int64)
    x = q.astype(np.float64) * float(in_scale)
    y = 1.0 / (1.0 + np.exp(-x))
    values = np.clip(round_away(y * 255.0), 0, 255).astype(np.uint8)
    if in_qmax == INT8_MAX:
        lut = np.zeros(256, dtype=np.uint8)
        lut[:255] = values
        lut[255] = values[-1]
        return lut
    lut = np.zeros(1 << 16, dtype=np.uint8)
    lut[: values.size] = values
    lut[values.size :] = values[-1]
    return lut


def build_gamma_lut(film_scale: float, gain_scale: float) -> np.ndarray:
    """Map quantized gamma to INT8 ``(1 + gamma)`` in calibrated gain units.

    The spec suggests fixed Q7, but a trained FiLM can produce ``gamma > 1``
    (this checkpoint reaches ~3.3), which Q7 cannot represent.  We therefore
    use a calibration-derived symmetric per-tensor gain scale; it is still an
    INT8 x INT8 product followed by a fixed-point requantize.
    """
    q = _lut_entries()
    gamma = q.astype(np.float64) * float(film_scale)
    gain = round_away((1.0 + gamma) / float(gain_scale))
    values = np.clip(gain, -128, 127).astype(np.int8)
    lut = np.zeros(256, dtype=np.int8)
    lut[:255] = values
    lut[255] = values[-1]
    return lut


# ---------------------------------------------------------------------------
# Weight / activation quantisation
# ---------------------------------------------------------------------------


def _per_channel_scale(weight: np.ndarray) -> np.ndarray:
    """Symmetric per-output-channel scale; all-zero rows get a unit scale."""
    absmax = np.abs(weight).max(axis=1)
    scale = absmax / float(INT8_MAX)
    fallback = 1.0 / float(INT8_MAX)
    return np.where(absmax > 1e-12, scale, fallback).astype(np.float64)


def _per_tensor_scale(values: np.ndarray, percentile: float | None = None) -> float:
    abs_values = np.abs(np.asarray(values, dtype=np.float64)).reshape(-1)
    if abs_values.size == 0:
        return 1.0 / float(INT8_MAX)
    if percentile is None:
        stat = float(abs_values.max())
    else:
        stat = float(np.percentile(abs_values, float(percentile)))
        stat = max(stat, float(abs_values.max()) * 1e-6)
    if stat <= 1e-12:
        return 1.0 / float(INT8_MAX)
    return stat / float(INT8_MAX)


def quantize_model_weights(
    model: nn.Module,
    config: Mapping[str, Any],
    act_scales: Mapping[str, float],
    *,
    table_percentile: float | None = None,
    channel_scales: Mapping[str, Sequence[float]] | None = None,
    table_per_channel: Sequence[str] | None = None,
    dyn_table_dynamic: bool = False,
    table_int16: bool = False,
    frame_int16: bool = False,
    weight_scales: Mapping[str, Sequence[float]] | None = None,
    table_scales: Mapping[str, Any] | None = None,
    dyn_basis_scale: Sequence[float] | None = None,
    out_scale_overrides: Mapping[str, float] | None = None,
    in_scale_overrides: Mapping[str, float] | None = None,
    qmax_overrides: Mapping[str, int] | None = None,
    logit_clip: float | None = None,
    decoder_block: bool = False,
    block_groups: int = BLOCK_GROUPS,
    block_tile: int = BLOCK_TILE,
    block_exponents: int = BLOCK_EXPONENTS,
    block_step: float = BLOCK_STEP,
    act_stats: Mapping[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Quantize every weight/bias/LUT and return the int8.npz parameter dict.

    ``channel_scales`` maps activation names to per-channel scales; a name
    listed there overrides the per-tensor entry of ``act_scales``.
    ``table_per_channel`` lists feature tables (``char`` / ``scene``) whose
    stored scale is per output channel instead of per tensor.
    ``dyn_table_dynamic`` switches the per-frame blended expression table to a
    per-frame, per-channel scale derived from the integer accumulator.
    ``weight_scales`` / ``table_scales`` / ``dyn_basis_scale`` override the
    freshly derived scales (used to export a QAT checkpoint with exactly the
    frozen grids it was trained on).  ``out_scale_overrides`` / ``qmax_overrides``
    switch individual layers to a wider activation (the warp heads use INT16).
    With every opt-in argument left at its default the output is identical to
    the original per-tensor export.
    """
    state = {name: tensor.detach().cpu().numpy() for name, tensor in model.state_dict().items()}
    params: dict[str, np.ndarray] = {}
    channel_scales = {
        str(name): np.asarray(values, dtype=np.float64).reshape(-1)
        for name, values in (channel_scales or {}).items()
    }
    weight_overrides = {
        str(name): np.asarray(values, dtype=np.float64).reshape(-1)
        for name, values in (weight_scales or {}).items()
    }
    table_overrides = {
        str(name): np.asarray(values, dtype=np.float64)
        for name, values in (table_scales or {}).items()
    }
    basis_override = (
        None
        if dyn_basis_scale is None
        else np.asarray(dyn_basis_scale, dtype=np.float64).reshape(-1)
    )
    out_overrides = {
        str(k): float(v) for k, v in (out_scale_overrides or {}).items()
    }
    in_overrides = {
        str(k): float(v) for k, v in (in_scale_overrides or {}).items()
    }
    qmax_overrides = {
        str(k): int(v) for k, v in (qmax_overrides or {}).items()
    }
    block_names = {
        f"{branch}.conv{index}"
        for branch in ("char", "scene")
        for index in (0, 2, 4)
    } if decoder_block else set()
    table_channels = set(table_per_channel or ())
    unknown_tables = table_channels - {"char", "scene"}
    if unknown_tables:
        raise ValueError(
            f"table_per_channel accepts 'char'/'scene', got {sorted(unknown_tables)}"
        )
    if logit_clip is not None:
        if not float(logit_clip) > 0.0:
            raise ValueError(f"logit_clip must be positive, got {logit_clip!r}")
        cap = float(logit_clip) / float(INT8_MAX)
        act_scales = dict(act_scales)
        for name in ("char.conv4.out", "scene.conv4.out"):
            if name in act_scales:
                act_scales[name] = min(float(act_scales[name]), cap)
            if name in channel_scales:
                channel_scales[name] = np.minimum(channel_scales[name], cap)

    def save_scalar(key: str, value, dtype=np.float32):
        params[key] = np.asarray(value, dtype=dtype)

    def scale_of(name: str):
        """Per-tensor ``float`` or per-channel ``np.ndarray`` scale of ``name``."""
        if name in channel_scales:
            return channel_scales[name]
        if name not in act_scales:
            raise KeyError(f"missing activation scale {name!r}")
        return float(act_scales[name])

    for spec in _layer_specs(config):
        in_scale = scale_of(spec.in_scale_key)
        out_scale = scale_of(spec.out_scale_key)
        if spec.in_scale_key in in_overrides:
            in_scale = float(in_overrides[spec.in_scale_key])
        elif spec.in_scale_key in out_overrides:
            # A widened producer output feeding this layer as input.
            in_scale = float(out_overrides[spec.in_scale_key])
        if spec.out_scale_key in out_overrides:
            out_scale = float(out_overrides[spec.out_scale_key])
        qmax = int(qmax_overrides.get(spec.name, INT8_MAX))
        if qmax not in (INT8_MAX, 32767):
            raise ValueError(f"{spec.name}: unsupported qmax {qmax}")
        weight = np.asarray(state[spec.weight_key], dtype=np.float64)
        bias = np.asarray(state[spec.bias_key], dtype=np.float64)
        weight = weight.reshape(spec.out_ch, spec.in_ch)
        bias = bias.reshape(spec.out_ch)
        if weight.shape != (spec.out_ch, spec.in_ch):
            raise ValueError(f"{spec.name}: bad weight shape {weight.shape}")
        if not np.isfinite(weight).all() or not np.isfinite(bias).all():
            raise ValueError(f"{spec.name}: non-finite weights")

        if spec.name in block_names:
            # Group/tile block-floating-point decoder: the input scale is a
            # runtime per-group/per-tile value, so the weights are not folded.
            # The accumulator is int8 x int8 -> int32 per channel group; the
            # exporter stores raw per-output-channel weight scales and an
            # INT32 bias in s_w units.  The runtime combine is in
            # nru.group_decoder / nru.block_quant.
            w_scale = _per_channel_scale(weight)
            if spec.name in weight_overrides:
                w_scale = weight_overrides[spec.name]
                if w_scale.shape != (spec.out_ch,):
                    raise ValueError(
                        f"{spec.name}: weight scale override has shape {w_scale.shape}"
                    )
                if not np.all(w_scale > 0):
                    raise ValueError(f"{spec.name}: weight scale override must be positive")
            weight_q = np.clip(
                round_away(weight / w_scale[:, None]), INT8_MIN, INT8_MAX
            ).astype(np.int8)
            bias_f = round_away(bias / w_scale)
            if float(np.abs(bias_f).max()) > float((1 << 31) - 1):
                raise OverflowError(f"{spec.name}: bias does not fit INT32")
            params[f"{spec.name}.wq"] = weight_q
            params[f"{spec.name}.bq"] = bias_f.astype(np.int32)
            params[f"{spec.name}.ws"] = w_scale.astype(np.float32)
            save_scalar(f"{spec.name}.in_scale", in_scale)
            save_scalar(f"{spec.name}.out_scale", out_scale)
            continue

        # Group/tile block decoder: weights are still per-output-channel
        # INT8, but the input scale is dynamic (per group/tile), so it is not
        # folded into the weights and no per-layer M/S is stored.
        if decoder_block and spec.kind == "conv1x1":
            raw_w_scale = _per_channel_scale(weight)
            if spec.name in weight_overrides:
                raw_w_scale = weight_overrides[spec.name]
                if raw_w_scale.shape != (spec.out_ch,):
                    raise ValueError(
                        f"{spec.name}: weight scale override has shape {raw_w_scale.shape}"
                    )
                if not np.all(raw_w_scale > 0):
                    raise ValueError(f"{spec.name}: weight scale override must be positive")
            params[f"{spec.name}.wq"] = np.clip(
                round_away(weight / raw_w_scale[:, None]), INT8_MIN, INT8_MAX
            ).astype(np.int8)
            bias_q = round_away(bias / raw_w_scale)
            if float(np.abs(bias_q).max()) > float((1 << 31) - 1):
                raise OverflowError(f"{spec.name}: bias does not fit INT32")
            params[f"{spec.name}.bq"] = bias_q.astype(np.int32)
            params[f"{spec.name}.ws"] = raw_w_scale.astype(np.float32)
            save_scalar(f"{spec.name}.in_scale", in_scale)
            save_scalar(f"{spec.name}.out_scale", out_scale)
            continue

        in_scale_eff = in_scale
        if isinstance(in_scale, np.ndarray):
            # Per-channel input scale: fold it into the weights, so the layer
            # sees unit-scale integer inputs.
            if in_scale.shape != (spec.in_ch,):
                raise ValueError(f"{spec.name}: per-channel input scale has shape {in_scale.shape}")
            weight = weight * in_scale[None, :]
            in_scale_eff = 1.0
        if isinstance(out_scale, np.ndarray) and out_scale.shape != (spec.out_ch,):
            raise ValueError(f"{spec.name}: per-channel output scale has shape {out_scale.shape}")

        w_scale = _per_channel_scale(weight)
        if spec.name in weight_overrides:
            w_scale = weight_overrides[spec.name]
            if w_scale.shape != (spec.out_ch,):
                raise ValueError(
                    f"{spec.name}: weight scale override has shape {w_scale.shape}"
                )
            if not np.all(w_scale > 0):
                raise ValueError(f"{spec.name}: weight scale override must be positive")
        weight_q = np.clip(
            round_away(weight / w_scale[:, None]), INT8_MIN, INT8_MAX
        ).astype(np.int8)
        bias_f = round_away(bias / (in_scale_eff * w_scale))
        if float(np.abs(bias_f).max()) > float((1 << 31) - 1):
            raise OverflowError(f"{spec.name}: bias does not fit INT32")
        bias_q = bias_f.astype(np.int32)

        multipliers: list[int] = []
        shifts: list[int] = []
        for out_channel in range(spec.out_ch):
            out_scale_o = (
                float(out_scale[out_channel]) if isinstance(out_scale, np.ndarray) else out_scale
            )
            m, s = make_multiplier(in_scale_eff * w_scale[out_channel] / out_scale_o)
            multipliers.append(m)
            shifts.append(s)

        params[f"{spec.name}.wq"] = weight_q
        params[f"{spec.name}.bq"] = bias_q
        params[f"{spec.name}.ws"] = w_scale.astype(np.float32)
        params[f"{spec.name}.M"] = np.asarray(multipliers, dtype=np.int32)
        params[f"{spec.name}.S"] = np.asarray(shifts, dtype=np.int32)
        if qmax != INT8_MAX:
            params[f"{spec.name}.qmax"] = np.asarray(qmax, dtype=np.int32)
        save_scalar(f"{spec.name}.in_scale", in_scale)
        save_scalar(f"{spec.name}.out_scale", out_scale)

    c = int(config.get("channels", 16))
    z = int(config.get("z_dim", 16))
    warp_scale = float(config.get("warp_scale", 0.15))

    if "frame.input" not in act_scales and "frame.input" not in channel_scales:
        raise KeyError("missing activation scale 'frame.input'")
    frame_input_qmax = 32767 if frame_int16 else INT8_MAX
    if "frame.input" in in_overrides:
        frame_input_scale = float(in_overrides["frame.input"])
    elif "frame.input" in channel_scales:
        frame_input_scale = np.asarray(channel_scales["frame.input"], dtype=np.float64).reshape(-1)
        if frame_input_scale.shape != (int(config.get("input_dim", 36)),):
            raise ValueError(
                "frame.input per-channel scale has wrong shape"
                f" {frame_input_scale.shape}"
            )
    else:
        frame_input_scale = float(act_scales["frame.input"])
    save_scalar("frame.input_scale", frame_input_scale)
    if frame_int16:
        params["frame.input_qmax"] = np.asarray(32767, dtype=np.int32)

    # -- feature tables (INT8/INT16; per-tensor or per-output-channel) ----
    for name in ("char", "scene"):
        table = np.asarray(state[f"renderer.{name}_feature_table"], dtype=np.float64)
        if name in table_overrides:
            scale = table_overrides[name]
            if scale.ndim not in (0, 1):
                raise ValueError(f"{name}.table scale override has shape {scale.shape}")
        elif name in table_channels:
            qmax = 32767 if table_int16 else INT8_MAX
            absmax = np.abs(table).max(axis=(1, 2))
            scale = np.where(
                absmax > 1e-12, absmax / float(qmax), 1.0 / float(qmax)
            )
            scale = scale.astype(np.float64)
        else:
            if table_int16:
                raise ValueError("table_int16 requires table_per_channel")
            scale = _per_tensor_scale(table, table_percentile)
        qmax = 32767 if table_int16 else INT8_MAX
        params[f"{name}.table.q"] = np.clip(
            round_away(table / np.asarray(scale).reshape(-1, 1, 1)),
            -qmax,
            qmax,
        ).astype(np.int16 if table_int16 else np.int8)
        save_scalar(f"{name}.table.scale", scale)

    # -- warp offsets: INT8 warp -> Q12 normalised offset ----------------
    for name in ("char", "scene"):
        warp_key = f"frame.{name}_warp.out"
        if warp_key in out_overrides:
            raw = out_overrides[warp_key]
        elif warp_key in channel_scales:
            raw = channel_scales[warp_key]
        else:
            raw = act_scales[warp_key]
        warp_out_scale = np.asarray(raw, dtype=np.float64)
        if warp_out_scale.ndim:
            if warp_out_scale.size != 2:
                raise ValueError(
                    f"warp.{name}: only per-x/y (2) scales interpolate exactly,"
                    f" got {warp_out_scale.size}"
                )
            pairs = [
                make_multiplier(warp_scale * float(v) * COORD_ONE)
                for v in warp_out_scale.reshape(-1)
            ]
            params[f"warp.{name}.m"] = np.asarray(
                [m for m, _ in pairs], dtype=np.int64
            )
            params[f"warp.{name}.s"] = np.asarray(
                [s for _, s in pairs], dtype=np.int32
            )
        else:
            m, s = make_multiplier(
                warp_scale * float(warp_out_scale) * COORD_ONE
            )
            save_scalar(f"warp.{name}.m", m, dtype=np.int64)
            save_scalar(f"warp.{name}.s", s, dtype=np.int32)

    # -- per-frame expression layer --------------------------------------
    dyn = _dyn_geometry(config)
    if dyn["basis"]:
        for name in ("frame.dyn.out", "char.dyn_table"):
            if name not in channel_scales:
                raise KeyError(f"missing per-channel scale {name!r} (calibrate a dyn model)")
        s_dyn_raw = out_overrides.get("frame.dyn.out", channel_scales["frame.dyn.out"])
        s_dyn = (
            np.full(dyn["basis"], float(s_dyn_raw), dtype=np.float64)
            if np.ndim(s_dyn_raw) == 0
            else np.asarray(s_dyn_raw, dtype=np.float64).reshape(-1)
        )
        s_table = channel_scales["char.dyn_table"]
        basis = np.asarray(state["renderer.char_dyn_basis"], dtype=np.float64)
        if basis.shape != (dyn["basis"], c, dyn["table"], dyn["table"]):
            raise ValueError(f"char_dyn_basis: bad shape {basis.shape}")
        if not np.isfinite(basis).all():
            raise ValueError("char_dyn_basis: non-finite values")
        if s_dyn.shape != (dyn["basis"],) or s_table.shape != (c,):
            raise ValueError("dyn calibration scales have the wrong shape")
        # Fold the coefficient scale into each basis: basis_eff[k] is the table
        # contribution of one integer step of coefficient k.
        basis = basis * s_dyn[:, None, None, None]
        absmax = np.abs(basis).max(axis=(0, 2, 3))
        s_basis = np.where(absmax > 1e-12, absmax / float(INT8_MAX), 1.0 / float(INT8_MAX))
        if basis_override is not None:
            if basis_override.shape != (c,):
                raise ValueError("dyn basis scale override has the wrong shape")
            s_basis = basis_override
        np.divide(basis, s_basis[None, :, None, None], out=basis)
        params["char.dyn.basis.q"] = np.clip(round_away(basis), INT8_MIN, INT8_MAX).astype(np.int8)
        del basis
        blend = [make_multiplier(s_basis[ch] / s_table[ch]) for ch in range(c)]
        params["char.dyn.basis.scale"] = s_basis.astype(np.float32)
        params["char.dyn.coef.scale"] = s_dyn.astype(np.float32)

        params["char.dyn.center_q12"] = np.asarray(
            [int(round_away(v * COORD_ONE)) for v in dyn["center"]], dtype=np.int64
        )
        inverse = [make_multiplier(1.0 / v) for v in dyn["half"]]
        params["char.dyn.inv_half_m"] = np.asarray([m for m, _ in inverse], dtype=np.int64)
        params["char.dyn.inv_half_s"] = np.asarray([s for _, s in inverse], dtype=np.int32)

        # feat_sum = feat (table scale) + dyn_feat * taper (s_T[c] / 2**12).
        if "char.feat_sum" not in act_scales and "char.feat_sum" not in channel_scales:
            raise KeyError("missing activation scale 'char.feat_sum'")
        sum_scale = scale_of("char.feat_sum")
        char_table_scale = np.asarray(params["char.table.scale"], dtype=np.float64)
        if char_table_scale.ndim and char_table_scale.shape != (c,):
            raise ValueError("char.table scale has the wrong shape")
        if isinstance(sum_scale, np.ndarray) and np.ndim(sum_scale) and np.asarray(sum_scale).shape != (c,):
            raise ValueError("char.feat_sum scale has the wrong shape")
        sum_vec = (
            np.asarray(sum_scale, dtype=np.float64).reshape(-1)
            if np.ndim(sum_scale)
            else np.full(c, float(sum_scale), dtype=np.float64)
        )
        tab_vec = (
            np.asarray(char_table_scale, dtype=np.float64).reshape(-1)
            if char_table_scale.ndim
            else np.full(c, float(char_table_scale), dtype=np.float64)
        )
        save_scalar("char.feat_sum.scale", sum_scale)

        if dyn_table_dynamic:
            # Per-frame/per-channel scale from the integer blend accumulator:
            # s_T[b,c] = max|acc[b,c]| * s_B[c] / qmax, so the requantize
            # multiplier is qmax / max|acc[b,c]| (independent of c) and the
            # add alignment needs max|acc[b,c]| times a per-channel constant.
            if table_int16:
                blend_qmax = 32767
                shift = DYN_BLEND_SHIFT_16
                add_shift = DYN_ADD_SHIFT_16
                norm_precision = 56
            else:
                blend_qmax = INT8_MAX
                shift = DYN_BLEND_SHIFT
                add_shift = DYN_ADD_SHIFT
                norm_precision = DYN_ADD_NORM_SHIFT
            add_m1 = [
                int(round_away(tab_vec[ch] / sum_vec[ch] * float(2**add_shift)))
                for ch in range(c)
            ]
            add_m2 = [
                int(
                    round_away(
                        s_basis[ch]
                        / (float(blend_qmax) * float(COORD_ONE) * sum_vec[ch])
                        * float(2**norm_precision)
                    )
                )
                for ch in range(c)
            ]
            if max(add_m1) >= 1 << 31 or max(add_m2) >= 1 << 31:
                raise OverflowError("dynamic dyn add multiplier does not fit INT32")
            params["char.dyn.dynamic"] = np.asarray(1, dtype=np.int8)
            params["char.dyn.blend_shift"] = np.asarray(shift, dtype=np.int32)
            params["char.dyn.blend_qmax"] = np.asarray(blend_qmax, dtype=np.int32)
            params["char.dyn.add_M1"] = np.asarray(add_m1, dtype=np.int64)
            params["char.dyn.add_M2"] = np.asarray(add_m2, dtype=np.int64)
            params["char.dyn.add_S"] = np.asarray(add_shift, dtype=np.int32)
            params["char.dyn.add_norm_shift"] = np.asarray(
                norm_precision - add_shift, dtype=np.int32
            )
            params["char.feat_sum.qmax"] = np.asarray(
                32767 if table_int16 else INT8_MAX, dtype=np.int32
            )
            # Static calibrated scale retained for diagnostics only.
            params["char.dyn.table.scale_ref"] = s_table.astype(np.float32)
        else:
            if table_int16:
                raise ValueError("table_int16 requires dyn_table_dynamic")
            params["char.dyn.blend_M"] = np.asarray(
                [m for m, _ in blend], dtype=np.int32
            )
            params["char.dyn.blend_S"] = np.asarray(
                [s for _, s in blend], dtype=np.int32
            )
            params["char.dyn.table.scale"] = s_table.astype(np.float32)
            add_m1, add_m2, add_s = [], [], []
            for ch in range(c):
                ratio1 = tab_vec[ch] / sum_vec[ch]
                ratio2 = float(s_table[ch]) / (
                    float(COORD_ONE) * sum_vec[ch]
                )
                shift = min(make_multiplier(ratio1)[1], make_multiplier(ratio2)[1])
                add_m1.append(int(round_away(ratio1 * float(2**shift))))
                add_m2.append(int(round_away(ratio2 * float(2**shift))))
                add_s.append(shift)
            params["char.dyn.add_M1"] = np.asarray(add_m1, dtype=np.int64)
            params["char.dyn.add_M2"] = np.asarray(add_m2, dtype=np.int64)
            params["char.dyn.add_S"] = np.asarray(add_s, dtype=np.int32)

    # -- FrameNet SiLU LUTs ---------------------------------------------
    if frame_int16:
        def _eff(key: str) -> float:
            if key in in_overrides:
                return float(in_overrides[key])
            if key in out_overrides:
                return float(out_overrides[key])
            return float(act_scales[key])

        params["frame.silu0.lut"] = build_silu_lut_q(
            _eff("frame.trunk0.out"),
            _eff("frame.trunk2.in"),
            in_qmax=32767,
            out_qmax=32767,
        )
        params["frame.silu1.lut"] = build_silu_lut_q(
            _eff("frame.trunk2.out"),
            _eff("frame.heads.in"),
            in_qmax=32767,
            out_qmax=32767,
        )
    else:
        params["frame.silu0.lut"] = _stack_luts(
            build_silu_lut,
            scale_of("frame.trunk0.out"),
            scale_of("frame.trunk2.in"),
        )
        params["frame.silu1.lut"] = _stack_luts(
            build_silu_lut,
            scale_of("frame.trunk2.out"),
            scale_of("frame.heads.in"),
        )

    # -- renderer FiLM + decoder LUTs -----------------------------------
    def _vec(value, size: int) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float64)
        if arr.ndim == 0:
            return np.full(size, float(arr), dtype=np.float64)
        arr = arr.reshape(-1)
        if arr.size != size:
            raise ValueError(f"expected {size} scales, got {arr.size}")
        return arr

    for name in ("char", "scene"):
        film_scale = scale_of(f"{name}.film.out")
        gain_scale = scale_of(f"{name}.film.gain")
        film_vec = _vec(film_scale, 2 * c)
        gain_vec = _vec(gain_scale, c)
        table_scale = np.asarray(params[f"{name}.table.scale"], dtype=np.float64)
        if name == "char" and dyn["basis"]:
            # FiLM consumes the table + dyn sum, not the raw table sample.
            table_scale = np.asarray(params["char.feat_sum.scale"], dtype=np.float64)
        table_vec = _vec(table_scale, c)
        if np.ndim(film_scale) == 0 and np.ndim(gain_scale) == 0:
            params[f"{name}.film.gamma_lut"] = build_gamma_lut(
                float(film_scale), float(gain_scale)
            )
        else:
            # Per-channel gain LUT: 256 entries per channel (C*256 bytes).
            params[f"{name}.film.gamma_lut"] = _stack_luts(
                build_gamma_lut, film_vec[:c], gain_vec
            )
        # beta is INT8 in film_scale units; the accumulator works in
        # table_scale * gain_scale units, so requantize beta once.
        beta_grid = table_vec * gain_vec
        if (
            np.ndim(film_scale) == 0
            and np.ndim(gain_scale) == 0
            and np.ndim(table_scale) == 0
        ):
            beta_m, beta_s = make_multiplier(
                float(film_scale) / (float(table_scale) * float(gain_scale))
            )
            save_scalar(f"{name}.film.beta_m", beta_m, dtype=np.int32)
            save_scalar(f"{name}.film.beta_s", beta_s, dtype=np.int32)
        else:
            pairs = [
                make_multiplier(float(film_vec[c + ch]) / float(beta_grid[ch]))
                for ch in range(c)
            ]
            params[f"{name}.film.beta_m"] = np.asarray(
                [m for m, _ in pairs], dtype=np.int32
            )
            params[f"{name}.film.beta_s"] = np.asarray(
                [s for _, s in pairs], dtype=np.int32
            )

        act_scale = scale_of(f"{name}.film.act")
        act_vec = _vec(act_scale, c)
        if (
            np.ndim(act_scale) == 0
            and np.ndim(film_scale) == 0
            and np.ndim(gain_scale) == 0
            and np.ndim(table_scale) == 0
        ):
            film_m, film_s = make_multiplier(
                (float(table_scale) * float(gain_scale)) / float(act_scale)
            )
            params[f"{name}.film.act_M"] = np.full(c, film_m, dtype=np.int32)
            params[f"{name}.film.act_S"] = np.full(c, film_s, dtype=np.int32)
        else:
            film = [
                make_multiplier(float(beta_grid[ch]) / float(act_vec[ch]))
                for ch in range(c)
            ]
            params[f"{name}.film.act_M"] = np.asarray(
                [m for m, _ in film], dtype=np.int32
            )
            params[f"{name}.film.act_S"] = np.asarray(
                [s for _, s in film], dtype=np.int32
            )
        save_scalar(f"{name}.film.act_scale", act_scale)
        save_scalar(f"{name}.film.gain_scale", gain_scale)
        if table_int16:
            params[f"{name}.film.act_qmax"] = np.asarray(32767, dtype=np.int32)

        dec16 = any(
            int(qmax_overrides.get(f"{name}.conv{index}", INT8_MAX)) > INT8_MAX
            for index in (0, 2, 4)
        )
        if dec16:
            # INT16 pixel-decoder activations: per-tensor scales, 16-bit LUTs.
            in_scale_0 = float(in_overrides.get(f"{name}.conv2.in", 0.0))
            in_scale_1 = float(in_overrides.get(f"{name}.conv4.in", 0.0))
            out_scale_0 = float(out_overrides.get(f"{name}.conv0.out", 0.0))
            out_scale_1 = float(out_overrides.get(f"{name}.conv2.out", 0.0))
            out_scale_2 = float(out_overrides.get(f"{name}.conv4.out", 0.0))
            if not all((in_scale_0, in_scale_1, out_scale_0, out_scale_1, out_scale_2)):
                raise KeyError(
                    f"{name}: decoder_int16 needs conv0/2/4 in/out scale overrides"
                )
            params[f"{name}.silu0.lut"] = build_silu_lut_q(
                out_scale_0, in_scale_0, in_qmax=32767, out_qmax=32767
            )
            params[f"{name}.silu1.lut"] = build_silu_lut_q(
                out_scale_1, in_scale_1, in_qmax=32767, out_qmax=32767
            )
            params[f"{name}.sigmoid.lut"] = build_sigmoid_lut_q(
                out_scale_2, in_qmax=32767
            )
        else:
            params[f"{name}.silu0.lut"] = _stack_luts(
                build_silu_lut, scale_of(f"{name}.conv0.out"), scale_of(f"{name}.conv2.in")
            )
            params[f"{name}.silu1.lut"] = _stack_luts(
                build_silu_lut, scale_of(f"{name}.conv2.out"), scale_of(f"{name}.conv4.in")
            )
            params[f"{name}.sigmoid.lut"] = _stack_luts(
                build_sigmoid_lut, scale_of(f"{name}.conv4.out")
            )

    if decoder_block:
        ph = int(config.get("pixel_hidden", 32))
        stats = act_stats or {}
        block_acts: dict[str, dict[str, int]] = {}
        block_conv: dict[str, dict[str, Any]] = {}
        block_silu: dict[str, dict[str, str]] = {}
        block_sigmoid: dict[str, dict[str, str]] = {}

        def _channel_max(name: str, channels: int) -> np.ndarray:
            entry = stats.get(name, {})
            if "channel_max_abs" in entry:
                values = np.asarray(entry["channel_max_abs"], dtype=np.float64).reshape(-1)
            elif name in channel_scales:
                values = np.asarray(channel_scales[name], dtype=np.float64).reshape(-1) * 127.0
            else:
                values = np.full(channels, float(act_scales.get(name, 1.0 / 127.0)) * 127.0)
            if values.size != channels:
                raise ValueError(f"{name}: channel stats have size {values.size}, expected {channels}")
            return np.maximum(values, 1e-8)

        for name in ("char", "scene"):
            out_channels = 4 if name == "char" else 3
            act_channels = {
                f"{name}.film.act": c,
                f"{name}.conv0.out": ph,
                f"{name}.conv2.out": ph,
                f"{name}.conv4.out": out_channels,
            }
            for act, channels in act_channels.items():
                groups = int(block_groups) if channels % int(block_groups) == 0 else channels
                base = group_base_from_channel_max(_channel_max(act, channels), channels, groups)
                table = scale_table(base, block_exponents, block_step)
                params[f"{act}.block.base"] = base.astype(np.float64)
                params[f"{act}.block.table"] = table.astype(np.float64)
                params[f"{act}.block.groups"] = np.asarray(groups, dtype=np.int32)
                block_acts[act] = {"groups": groups}

            params[f"{name}.silu0.lut"] = build_silu_bank(
                params[f"{name}.conv0.out.block.table"]
            )
            params[f"{name}.silu1.lut"] = build_silu_bank(
                params[f"{name}.conv2.out.block.table"]
            )
            params[f"{name}.sigmoid.lut"] = build_sigmoid_bank(
                params[f"{name}.conv4.out.block.table"]
            )
            g_film = block_acts[f"{name}.film.act"]["groups"]
            g_hidden = block_acts[f"{name}.conv0.out"]["groups"]
            g_out = block_acts[f"{name}.conv4.out"]["groups"]
            block_conv.update(
                {
                    f"{name}.conv0": {
                        "in": f"{name}.film.act",
                        "in_scale": f"{name}.film.act",
                        "out": f"{name}.conv0.out",
                        "groups_in": g_film,
                        "groups_out": g_hidden,
                    },
                    f"{name}.conv2": {
                        "in": f"{name}.conv2.in",
                        "in_scale": f"{name}.conv0.out",
                        "out": f"{name}.conv2.out",
                        "groups_in": g_hidden,
                        "groups_out": g_hidden,
                    },
                    f"{name}.conv4": {
                        "in": f"{name}.conv4.in",
                        "in_scale": f"{name}.conv2.out",
                        "out": f"{name}.conv4.out",
                        "groups_in": g_hidden,
                        "groups_out": g_out,
                    },
                }
            )
            block_silu.update(
                {
                    f"{name}.silu0.lut": {
                        "in": f"{name}.conv0.out",
                        "out": f"{name}.conv2.in",
                    },
                    f"{name}.silu1.lut": {
                        "in": f"{name}.conv2.out",
                        "out": f"{name}.conv4.in",
                    },
                }
            )
            block_sigmoid[f"{name}.sigmoid.lut"] = {"in": f"{name}.conv4.out"}

        params["decoder_block_json"] = np.asarray(
            json.dumps(
                {
                    "tile": int(block_tile),
                    "step": float(block_step),
                    "exponents": int(block_exponents),
                    "acts": block_acts,
                    "conv": block_conv,
                    "silu": block_silu,
                    "sigmoid": block_sigmoid,
                },
                sort_keys=True,
            )
        )

    # -- model config / format version (self-contained npz) -------------
    params["config_json"] = np.asarray(json.dumps(dict(config), sort_keys=True))
    params["coord_bits"] = np.asarray(COORD_BITS, dtype=np.int32)
    return params


# ---------------------------------------------------------------------------
# Cost manifest
# ---------------------------------------------------------------------------


def _scale_repr(value) -> Any:
    """Manifest form of a stored scale: float, or a list when per-channel."""
    array = np.asarray(value)
    if array.ndim == 0:
        return float(array.item())
    return [float(v) for v in array.reshape(-1)]


def _summary_numbers(
    config: Mapping[str, Any],
    fps: float,
    *,
    resolution: Sequence[int] | None = None,
    params: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    c = int(config.get("channels", 16))
    z = int(config.get("z_dim", 16))
    fh = int(config.get("frame_hidden", 64))
    ph = int(config.get("pixel_hidden", 32))
    input_dim = int(config.get("input_dim", 36))
    warp_grid = int(config.get("warp_grid", 16))
    warp_dim = 2 * warp_grid * warp_grid

    frame_macs = (
        input_dim * fh
        + fh * fh
        + fh * z
        + 2 * fh * warp_dim
    )
    char_mlp = c * ph + ph * ph + ph * 4
    scene_mlp = c * ph + ph * ph + ph * 3
    table_sampling = 4 * c * 2
    film = 2 * c * 2
    warp_upsample = 4 * 2 * 2
    compose = 3 * 2
    renderer_macs = char_mlp + scene_mlp + table_sampling + film + warp_upsample + compose

    # Per-frame expression layer: coefficient head + basis blend once per
    # frame, one extra bilinear fetch + taper + aligned add per pixel.
    dyn = _dyn_geometry(config)
    dyn_k, dyn_d = dyn["basis"], dyn["table"]
    dyn_head_macs = fh * dyn_k
    dyn_blend_macs = dyn_k * c * dyn_d * dyn_d
    dyn_sampling = 4 * c + 3 if dyn_k else 0  # 4 taps/channel + 2 local coords + taper x*y
    dyn_add = 3 * c if dyn_k else 0  # taper multiply + two alignment multipliers
    frame_macs += dyn_head_macs + dyn_blend_macs
    renderer_macs += dyn_sampling + dyn_add

    block_info = None
    block_combine = 0
    if params is not None and "decoder_block_json" in params:
        block_cfg = json.loads(str(np.asarray(params["decoder_block_json"]).item()))
        out_channels = {"char.conv0": ph, "char.conv2": ph, "char.conv4": 4,
                        "scene.conv0": ph, "scene.conv2": ph, "scene.conv4": 3}
        for conv_name, cfg in block_cfg["conv"].items():
            block_combine += int(cfg["groups_in"]) * int(out_channels[conv_name])
        renderer_macs += block_combine
        block_info = {
            "tile": int(block_cfg["tile"]),
            "groups": {name: int(v["groups"]) for name, v in block_cfg["acts"].items()},
            "exponents": int(block_cfg["exponents"]),
            "step": float(block_cfg["step"]),
            "group_combine_macs_per_pixel": int(block_combine),
            "lut_bank_bytes": int(sum(
                int(np.asarray(value).size)
                for key, value in params.items()
                if key.endswith(".lut") and np.asarray(value).ndim == 3
            )),
        }

    hw256 = 256 * 256
    hw512 = 512 * 512
    frame_256 = renderer_macs * hw256 + frame_macs
    frame_512 = renderer_macs * hw512 + frame_macs

    weight_bytes = 0
    bias_bytes = 0
    table_bytes = 0
    weight_bits = 8
    # Matmul weights/bias.
    for spec in _layer_specs(config):
        weight_bytes += spec.in_ch * spec.out_ch
        bias_bytes += 4 * spec.out_ch

    table_bytes_per_element = 1
    if params is not None and "char.table.q" in params:
        table_bytes_per_element = int(np.asarray(params["char.table.q"]).dtype.itemsize)
    char_table = config.get("char_table", (64, 64))
    scene_table = config.get("scene_table", (128, 128))
    char_hw = (int(char_table[0]), int(char_table[1])) if not isinstance(char_table, (int, np.integer)) else (int(char_table), int(char_table))
    scene_hw = (int(scene_table[0]), int(scene_table[1])) if not isinstance(scene_table, (int, np.integer)) else (int(scene_table), int(scene_table))
    table_bytes += c * char_hw[0] * char_hw[1] * table_bytes_per_element
    table_bytes += c * scene_hw[0] * scene_hw[1] * table_bytes_per_element
    # FrameNet x2 + renderer SiLU x2 per layer + sigmoid x1 per layer.
    lut_bytes = (2 + 2 * 2 + 2) * 256
    if params is not None:
        # Per-channel LUTs (opt-in) are larger; the gamma LUTs were never part
        # of this total and stay excluded.
        lut_bytes = sum(
            int(np.asarray(value).size)
            for key, value in params.items()
            if key.endswith(".lut") and not key.endswith("gamma_lut")
        )
    dyn_basis_bytes = dyn_k * c * dyn_d * dyn_d
    dyn_table_buffer_bytes = c * dyn_d * dyn_d if dyn_k else 0

    dsp_clock = 250e6
    dsp_macs_per_cycle = 2.0
    utilization = 0.7
    macs_per_second_256 = frame_256 * float(fps)
    dsp_estimate = math.ceil(
        macs_per_second_256 / (dsp_clock * dsp_macs_per_cycle * utilization)
    )
    on_chip_pixel_bytes = (
        c  # sampled char feature
        + c  # FiLM char
        + ph  # hidden 0
        + ph  # hidden 1
        + 4  # char output
        + 2  # warp upsampled
        + 8  # Q12 grid x/y (INT32)
    )
    frame_activation_bytes = input_dim + fh + fh + z + 2 * warp_dim
    detail = {
        "char_mlp": int(char_mlp),
        "scene_mlp": int(scene_mlp),
        "feature_sampling": int(table_sampling),
        "film": int(film),
        "warp_upsample": int(warp_upsample),
        "compose": int(compose),
    }
    extra: dict[str, Any] = {}
    if dyn_k:
        on_chip_pixel_bytes += c + 2 * 4 + 2  # dyn sample, local Q12 x/y (INT32), taper (INT16)
        frame_activation_bytes += dyn_k
        detail["dyn_sampling"] = int(dyn_sampling)
        detail["dyn_add"] = int(dyn_add)
        extra["decoder_block"] = block_info
        extra["dyn"] = {
            "basis": int(dyn_k),
            "table": int(dyn_d),
            "window": list(dyn["window"]),
            "head_macs_per_frame": int(dyn_head_macs),
            "blend_macs_per_frame": int(dyn_blend_macs),
            "macs_per_pixel": int(dyn_sampling + dyn_add),
            "basis_bytes": int(dyn_basis_bytes),
            "table_buffer_bytes": int(dyn_table_buffer_bytes),
        }
    if resolution is not None:
        # Cost at the export resolution (the *_256 / *_512 keys are fixed sizes).
        height, width = int(resolution[0]), int(resolution[1])
        native = renderer_macs * height * width + frame_macs
        native_dsp = math.ceil(native * float(fps) / (dsp_clock * dsp_macs_per_cycle * utilization))
        extra["resolution"] = [height, width]
        extra["macs_per_frame"] = int(native)
        extra["macs_per_second"] = int(native * float(fps))
        extra["gmacs_per_second"] = round(native * float(fps) / 1e9, 4)
        extra["fpga_estimate_native"] = {
            "assumption": f"{height}x{width} @ {float(fps):g} fps, 250 MHz, 2 INT8 MAC/DSP/cycle, 70% utilisation",
            "dsp": int(native_dsp),
            "alm": int(math.ceil(native_dsp * 2.5)),
            "m10k": int(
                math.ceil(
                    (weight_bytes + bias_bytes + table_bytes + dyn_basis_bytes + dyn_table_buffer_bytes)
                    / 1280
                )
            ),
        }
    return {
        **extra,
        "frame_net_macs_per_frame": int(frame_macs),
        "renderer_macs_per_pixel": int(renderer_macs),
        "renderer_macs_per_pixel_detail": detail,
        "macs_per_frame_256": int(frame_256),
        "macs_per_frame_512": int(frame_512),
        "macs_per_second_60fps_256": int(frame_256 * 60),
        "macs_per_second_60fps_512": int(frame_512 * 60),
        "gmacs_per_second_60fps_256": round(frame_256 * 60 / 1e9, 4),
        "gmacs_per_second_60fps_512": round(frame_512 * 60 / 1e9, 4),
        "weight_bytes": int(weight_bytes),
        "bias_bytes": int(bias_bytes),
        "feature_table_bytes": int(table_bytes),
        "lut_bytes": int(lut_bytes),
        "total_parameter_bytes": int(
            weight_bytes + bias_bytes + table_bytes + lut_bytes + dyn_basis_bytes
        ),
        "frame_activation_bytes": int(frame_activation_bytes),
        "on_chip_pixel_bytes": int(on_chip_pixel_bytes),
        "weight_bits": int(weight_bits),
        "act_bits": 8,
        "fpga_estimate": {
            "assumption": "250 MHz, 2 INT8 MAC/DSP/cycle, 70% utilisation; ALM/M10K are first-order",
            "dsp": int(dsp_estimate),
            "alm": int(math.ceil(dsp_estimate * 2.5)),
            "m10k": int(
                math.ceil((weight_bytes + bias_bytes + table_bytes + dyn_basis_bytes) / 1280)
            ),
        },
        "fps": float(fps),
    }


def _manifest_layers(
    config: Mapping[str, Any],
    params: Mapping[str, np.ndarray],
    *,
    resolution: Sequence[int],
) -> list[dict[str, Any]]:
    c = int(config.get("channels", 16))
    z = int(config.get("z_dim", 16))
    ph = int(config.get("pixel_hidden", 32))
    height, width = int(resolution[0]), int(resolution[1])
    pixels = height * width
    layers: list[dict[str, Any]] = []

    for spec in _layer_specs(config):
        in_scale = _scale_repr(params[f"{spec.name}.in_scale"])
        out_scale = _scale_repr(params[f"{spec.name}.out_scale"])
        weight = params[f"{spec.name}.wq"]
        qmax = int(np.asarray(params.get(f"{spec.name}.qmax", INT8_MAX)).reshape(()))
        bias_absmax = int(np.abs(params[f"{spec.name}.bq"].astype(np.int64)).max())
        acc_bound = int(spec.in_ch) * INT8_MAX * qmax + bias_absmax
        if acc_bound >= 1 << 31:
            raise OverflowError(f"{spec.name}: INT32 accumulator bound {acc_bound}")
        is_pixel = spec.kind == "conv1x1"
        macs_pixel = spec.in_ch * spec.out_ch if is_pixel else 0
        macs_frame = spec.in_ch * spec.out_ch if not is_pixel else macs_pixel * pixels
        layers.append(
            {
                "name": spec.name,
                "type": spec.kind,
                "in_ch": int(spec.in_ch),
                "out_ch": int(spec.out_ch),
                "macs_per_pixel": int(macs_pixel),
                "macs_per_frame": int(macs_frame),
                "weight_bits": 8,
                "act_bits": 16 if qmax > 127 else 8,
                "weight_bytes": int(weight.size),
                "bias_bytes": int(4 * spec.out_ch),
                "act_bytes_per_pixel": int(spec.out_ch) if is_pixel else 0,
                "acc_bits": 32,
                "acc_bound": int(acc_bound),
                "int32_ok": True,
                "in_scale": in_scale,
                "out_scale": out_scale,
                "note": spec.note,
            }
        )

    for name in ("char", "scene"):
        table = params[f"{name}.table.q"]
        table_bits = int(np.asarray(table).dtype.itemsize * 8)
        layers.append(
            {
                "name": f"{name}.table_sample",
                "type": "bilinear_sample",
                "in_ch": int(c),
                "out_ch": int(c),
                "macs_per_pixel": int(4 * c),
                "macs_per_frame": int(4 * c * pixels),
                "weight_bits": 0,
                "act_bits": table_bits,
                "weight_bytes": 0,
                "bias_bytes": 0,
                "act_bytes_per_pixel": int(c) * (2 if table_bits == 16 else 1),
                "in_scale": _scale_repr(params[f"{name}.table.scale"]),
                "out_scale": _scale_repr(params[f"{name}.table.scale"]),
                "note": "INT16 Q12 weights, INT32 separable accumulation, border clamp",
            }
        )
        layers.append(
            {
                "name": f"{name}.warp_upsample",
                "type": "bilinear_upsample",
                "in_ch": 2,
                "out_ch": 2,
                "macs_per_pixel": 8,
                "macs_per_frame": int(8 * pixels),
                "weight_bits": 0,
                "act_bits": 8,
                "weight_bytes": 0,
                "bias_bytes": 0,
                "act_bytes_per_pixel": 2,
                "in_scale": _scale_repr(params[f"frame.{name}_warp.out_scale"]),
                "out_scale": _scale_repr(params[f"frame.{name}_warp.out_scale"]),
                "note": "align_corners bilinear, Q12 coords",
            }
        )
        layers.append(
            {
                "name": f"{name}.film_apply",
                "type": "film",
                "in_ch": int(c),
                "out_ch": int(c),
                "macs_per_pixel": int(2 * c),
                "macs_per_frame": int(2 * c * pixels),
                "weight_bits": 8,
                "act_bits": 8,
                "weight_bytes": int(2 * c),
                "bias_bytes": 0,
                "act_bytes_per_pixel": int(c),
                "acc_bits": 32,
                "acc_bound": int(
                    INT8_MAX * INT8_MAX
                    + math.ceil(
                        127
                        * float(
                            np.asarray(params[f"{name}.film.beta_m"], dtype=np.float64).max()
                        )
                        / float(
                            2 ** int(np.asarray(params[f"{name}.film.beta_s"]).min())
                        )
                    )
                ),
                "int32_ok": True,
                "in_scale": _scale_repr(
                    params["char.feat_sum.scale"]
                    if name == "char" and "char.feat_sum.scale" in params
                    else params[f"{name}.table.scale"]
                ),
                "out_scale": _scale_repr(params[f"{name}.film.act_scale"]),
                "note": "gain INT8 (calibrated) x INT8 -> INT32, beta INT32, requantize",
            }
        )
        layers.append(
            {
                "name": f"{name}.table",
                "type": "feature_table",
                "in_ch": int(c),
                "out_ch": int(c),
                "macs_per_pixel": 0,
                "macs_per_frame": 0,
                "weight_bits": table_bits,
                "act_bits": table_bits,
                "weight_bytes": int(np.asarray(table).nbytes),
                "bias_bytes": 0,
                "act_bytes_per_pixel": 0,
                "in_scale": None,
                "out_scale": _scale_repr(params[f"{name}.table.scale"]),
                "note": f"{table.shape[1]}x{table.shape[2]} INT8 feature table",
            }
        )

    dyn = _dyn_geometry(config)
    if dyn["basis"]:
        k, d = dyn["basis"], dyn["table"]
        basis = params["char.dyn.basis.q"]
        dynamic = bool(np.asarray(params.get("char.dyn.dynamic", 0)))
        table_scale = _scale_repr(
            params.get("char.dyn.table.scale", params.get("char.dyn.table.scale_ref"))
        )
        blend_bound = int(k) * INT8_MAX * INT8_MAX
        layers.append(
            {
                "name": "char.dyn_basis",
                "type": "dyn_basis",
                "in_ch": int(k),
                "out_ch": int(c),
                "macs_per_pixel": 0,
                "macs_per_frame": 0,
                "weight_bits": 8,
                "act_bits": 8,
                "weight_bytes": int(basis.size),
                "bias_bytes": 0,
                "act_bytes_per_pixel": 0,
                "in_scale": None,
                "out_scale": _scale_repr(params["char.dyn.basis.scale"]),
                "note": f"{k} x {c} x {d} x {d} INT8 basis, per-feature-channel scale, coefficient scale folded in",
            }
        )
        layers.append(
            {
                "name": "char.dyn_blend",
                "type": "dyn_blend",
                "in_ch": int(k),
                "out_ch": int(c),
                "macs_per_pixel": 0,
                "macs_per_frame": int(k * c * d * d),
                "macs_per_texel": int(k * c),
                "weight_bits": 8,
                "act_bits": 8,
                "weight_bytes": 0,
                "bias_bytes": 0,
                "act_bytes_per_pixel": 0,
                "act_bytes_per_frame": int(c * d * d),
                "acc_bits": 32,
                "acc_bound": int(blend_bound),
                "int32_ok": bool(blend_bound < 1 << 31),
                "in_scale": _scale_repr(params["char.dyn.coef.scale"]),
                "out_scale": "per-frame/per-channel" if dynamic else table_scale,
                "note": (
                    "once per frame: sum_k coef_q[k] * basis_q[k] (INT8xINT8 -> INT32), "
                    "requantize with a per-frame/per-channel scale "
                    "s_T[b,c] = max|acc[b,c]| * s_B[c] / 127 -> INT8 (C, D, D) table"
                    if dynamic
                    else "once per frame: sum_k coef_q[k] * basis_q[k] (INT8xINT8 -> INT32), "
                    "requantize per channel -> INT8 (C, D, D) table"
                ),
            }
        )
        layers.append(
            {
                "name": "char.dyn_sample",
                "type": "bilinear_sample",
                "in_ch": int(c),
                "out_ch": int(c),
                "macs_per_pixel": int(4 * c + 3),
                "macs_per_frame": int((4 * c + 3) * pixels),
                "weight_bits": 0,
                "act_bits": 8,
                "weight_bytes": 0,
                "bias_bytes": 0,
                "act_bytes_per_pixel": int(c),
                "in_scale": table_scale,
                "out_scale": table_scale,
                "note": (
                    "window-local Q12 coords (2 fixed-point multiplies) + Q12 taper x*y (1) + "
                    "4 taps/channel, two-pass INT32; taper is 0 outside the window (zero padding)"
                    + ("; per-frame table scale" if dynamic else "")
                ),
            }
        )
        layers.append(
            {
                "name": "char.dyn_add",
                "type": "dyn_add",
                "in_ch": int(c),
                "out_ch": int(c),
                "macs_per_pixel": int(3 * c),
                "macs_per_frame": int(3 * c * pixels),
                "weight_bits": 0,
                "act_bits": 8,
                "weight_bytes": 0,
                "bias_bytes": 0,
                "act_bytes_per_pixel": int(c),
                "acc_bits": 32,
                "acc_bound": int(INT8_MAX * COORD_ONE),
                "int32_ok": True,
                "in_scale": _scale_repr(params["char.table.scale"]),
                "out_scale": _scale_repr(params["char.feat_sum.scale"]),
                "note": (
                    "dyn_feat INT8 x taper Q12 -> INT32; feat*M1[c] + tapered*max_abs[b,c]*K2[c] "
                    "(64-bit product like requantize), shared shift, clamp to INT8"
                    if dynamic
                    else "dyn_feat INT8 x taper Q12 -> INT32; feat*M1 + tapered*M2[c] (64-bit product like requantize), shared shift, clamp to INT8"
                ),
            }
        )

    layers.append(
        {
            "name": "compose",
            "type": "compose",
            "in_ch": 3,
            "out_ch": 3,
            "macs_per_pixel": 6,
            "macs_per_frame": int(6 * pixels),
            "weight_bits": 0,
            "act_bits": 8,
            "weight_bytes": 0,
            "bias_bytes": 0,
            "act_bytes_per_pixel": 3,
            "in_scale": None,
            "out_scale": None,
            "note": "round_away((alpha*char + (255-alpha)*scene)/255)",
        }
    )
    return layers


def _lut_manifest(params: Mapping[str, np.ndarray]) -> list[dict[str, Any]]:
    luts = []
    for key in sorted(params):
        if not key.endswith(".lut"):
            continue
        lut = params[key]
        luts.append(
            {
                "name": key[: -len(".lut")],
                "entries": int(lut.shape[-1]),
                **({"channels": int(lut.shape[0])} if lut.ndim == 2 else {}),
                **(
                    {"groups": int(lut.shape[0]), "exponents": int(lut.shape[1])}
                    if lut.ndim == 3
                    else {}
                ),
                "bytes": int(lut.size),
                "dtype": str(lut.dtype),
                "min": int(lut.min()),
                "max": int(lut.max()),
                "note": "sigmoid 0..255 LUT"
                if lut.dtype == np.uint8
                else "SiLU / (1+gamma) INT8 LUT",
            }
        )
    return luts


def export_int8(
    model: nn.Module,
    calibration: Mapping[str, Any],
    out_dir: str | Path,
    *,
    checkpoint: str | Path | None = None,
    resolution: Sequence[int] | None = None,
    fps: float = 60.0,
    table_percentile: float | None = None,
    logit_clip: float | None = None,
    act_per_channel: Sequence[str] | None = None,
    table_per_channel: Sequence[str] | None = None,
    dyn_table_dynamic: bool = False,
    weight_scales: Mapping[str, Sequence[float]] | None = None,
    table_scales: Mapping[str, Any] | None = None,
    dyn_basis_scale: Sequence[float] | None = None,
    warp_heads_int16: bool = False,
    decoder_int16: bool = False,
    renderer_int16: bool = False,
    frame_int16: bool = False,
    decoder_block: bool = False,
    block_groups: int = BLOCK_GROUPS,
    block_tile: int = BLOCK_TILE,
    block_exponents: int = BLOCK_EXPONENTS,
    block_step: float = BLOCK_STEP,
) -> dict[str, Any]:
    """Quantize ``model`` and write ``int8.npz`` + ``int8.json``.

    ``logit_clip`` / ``act_per_channel`` / ``table_per_channel`` /
    ``dyn_table_dynamic`` are opt-in (see the module docstring);
    ``act_per_channel`` needs a calibration made with
    ``calibrate(..., per_channel=per_channel_act_names(act_per_channel))``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = model.to_config()
    if resolution is None:
        resolution = config.get("resolution", (256, 256))
    if isinstance(resolution, (int, np.integer)):
        resolution = (int(resolution), int(resolution))
    resolution = (int(resolution[0]), int(resolution[1]))

    started = time.time()
    available = dict(calibration.get("channel_scales") or {})
    if renderer_int16:
        # INT16 renderer front-end: tables, dyn table, feat_sum and film
        # activations use per-channel 16-bit scales; decoder_int16 follows.
        decoder_int16 = True
        warp_heads_int16 = True
        frame_int16 = True
        table_per_channel = ["char", "scene"]
        for name in ("char", "scene"):
            key = f"{name}.film.act"
            stat = float(
                calibration.get("acts", {}).get(key, {}).get(
                    "max_abs", float(calibration["scales"][key]) * float(INT8_MAX)
                )
            )
            available[key] = np.full(
                int(calibration.get("channels", model.channels)), max(stat, 1e-6) / 32767.0
            )
        stat = float(
            calibration.get("acts", {}).get("char.feat_sum", {}).get(
                "max_abs", float(calibration["scales"]["char.feat_sum"]) * float(INT8_MAX)
            )
        )
        available["char.feat_sum"] = np.full(
            int(calibration.get("channels", model.channels)), max(stat, 1e-6) / 32767.0
        )
    wanted = set(per_channel_act_names(act_per_channel))
    if renderer_int16:
        wanted |= {"char.feat_sum", "char.film.act", "scene.film.act"}
    decoder_int16_keys: set[str] = set()
    if decoder_int16:
        # The pixel-decoder activations use one 16-bit per-tensor scale each;
        # they cannot also be per-channel (a per-channel 16-bit LUT would be
        # C*65536 entries).
        decoder_int16_keys = {
            f"{branch}.{suffix}"
            for branch in ("char", "scene")
            for suffix in _PER_CHANNEL_ACTS
            if suffix != "film.act"
        }
        wanted -= decoder_int16_keys
    missing = sorted(wanted - set(available))
    if missing:
        raise KeyError(f"calibration lacks per-channel scales for {missing}")
    # Only the requested per-channel activations (plus the dyn tensors, which
    # are always per channel) reach the quantizer.
    channel_scales = {
        name: values
        for name, values in available.items()
        if name in wanted
        or name in ("frame.dyn.out", "char.dyn_table")
        or (name == "char.feat_sum" and "char.feat_sum" in wanted)
    }
    out_overrides: dict[str, float] = {}
    in_overrides: dict[str, float] = {}
    qmax_overrides: dict[str, int] = {}
    if decoder_int16:
        # 16-bit activations for the pixel decoders: INT8 weights, INT16
        # activations, INT32 accumulate; the SiLU/sigmoid LUTs grow to 65536
        # entries.  Per-tensor scales (a per-channel 16-bit LUT would be huge).
        for branch in ("char", "scene"):
            for key in _PER_CHANNEL_ACTS:
                if key == "film.act":
                    continue
                name = f"{branch}.{key}"
                stat = float(
                    calibration.get("acts", {}).get(name, {}).get(
                        "max_abs", float(calibration["scales"][name]) * float(INT8_MAX)
                    )
                )
                scale = max(stat, 1e-6) / 32767.0
                if key.endswith(".out"):
                    out_overrides[name] = scale
                else:
                    in_overrides[name] = scale
            for index in (0, 2, 4):
                qmax_overrides[f"{branch}.conv{index}"] = 32767
    if frame_int16:
        # INT16 FrameNet activations (INT8 weights): once-per-frame compute and
        # two 65536-entry SiLU LUTs; includes the dyn coefficients.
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
                calibration.get("acts", {}).get(key, {}).get(
                    "max_abs", float(calibration["scales"][key]) * float(INT8_MAX)
                )
            )
            scale = max(stat, 1e-6) / 32767.0
            if key in ("frame.input", "frame.trunk2.in", "frame.heads.in"):
                in_overrides[key] = scale
            else:
                out_overrides[key] = scale
        for layer in (
            "frame.trunk0",
            "frame.trunk2",
            "frame.z",
            "frame.char_warp",
            "frame.scene_warp",
            "frame.dyn",
        ):
            qmax_overrides[layer] = 32767
    if warp_heads_int16:
        # 16-bit warp offsets: the two head outputs are the only tensors whose
        # interpolation mixes values, so a per-tensor 16-bit scale is valid
        # (a per-element INT8 scale cannot be interpolated exactly).  The
        # weights stay INT8; only the requantized activation is INT16.
        for layer, key in (
            ("frame.char_warp", "frame.char_warp.out"),
            ("frame.scene_warp", "frame.scene_warp.out"),
        ):
            stat = float(
                calibration.get("acts", {}).get(key, {}).get(
                    "max_abs", float(calibration["scales"][key]) * float(INT8_MAX)
                )
            )
            out_overrides[key] = max(stat, 1e-6) / 32767.0
            qmax_overrides[layer] = 32767
    params = quantize_model_weights(
        model,
        config,
        calibration["scales"],
        table_percentile=table_percentile,
        channel_scales=channel_scales or None,
        table_per_channel=table_per_channel,
        dyn_table_dynamic=dyn_table_dynamic,
        table_int16=renderer_int16,
        frame_int16=frame_int16,
        weight_scales=weight_scales,
        table_scales=table_scales,
        dyn_basis_scale=dyn_basis_scale,
        out_scale_overrides=out_overrides or None,
        in_scale_overrides=in_overrides or None,
        qmax_overrides=qmax_overrides or None,
        logit_clip=logit_clip,
        decoder_block=decoder_block,
        block_groups=block_groups,
        block_tile=block_tile,
        block_exponents=block_exponents,
        block_step=block_step,
        act_stats=calibration.get("acts"),
    )
    npz_path = out_dir / "int8.npz"
    np.savez(npz_path, **params)

    summary = _summary_numbers(config, fps=fps, resolution=resolution, params=params)
    if renderer_int16 or decoder_int16 or frame_int16 or warp_heads_int16:
        # INT8xINT16 MACs take about twice the DSP resources of INT8xINT8, so
        # the INT8-equivalent estimate above doubles when the whole renderer is
        # widened; the warp-head-only option affects ~0.03% of the MACs.
        full_renderer = bool(renderer_int16 or decoder_int16)
        summary["mixed_precision"] = {
            "warp_heads_int16": bool(warp_heads_int16),
            "decoder_int16": bool(decoder_int16),
            "frame_int16": bool(frame_int16),
            "renderer_int16": bool(renderer_int16),
            "dsp_estimate_int16_equivalent": int(
                2 * summary["fpga_estimate_native"]["dsp"]
                if full_renderer
                else summary["fpga_estimate_native"]["dsp"]
            ),
            "note": "INT8 weights; the listed activations are INT16. "
            "INT8xINT16 MAC ~= 2x the INT8xINT8 DSP cost.",
        }
    layers = _manifest_layers(config, params, resolution=resolution)
    manifest = {
        "version": QUANT_VERSION,
        "kind": "nru-int8",
        "checkpoint": None if checkpoint is None else str(checkpoint),
        "model_config": config,
        "quantization": {
            "weight": "symmetric INT8, per-output-channel scale",
            "activation": "symmetric INT8, per-tensor scale",
            "bias": "INT32",
            "accumulate": "INT8xINT8 -> INT32",
            "requantize": "y_q = clamp(round_away(acc * M / 2**S), -127, 127)",
            "rounding": "round-half-away-from-zero",
            "warp_offset": "Q12 fixed point, INT16 bilinear weights",
            "silu": "256-entry LUT, input scale aligned",
            "sigmoid": "256-entry LUT, output 8-bit unsigned",
            **(
                {
                    "decoder_block": True,
                    "decoder_block_note": "pixel decoder activations are INT8 "
                    "with one scale per (channel group, 8x8 tile); the scale is "
                    "selected from a quarter-octave table and the SiLU/sigmoid "
                    "LUT banks are (group, exponent, 256). MACs are INT8xINT8 -> "
                    "INT32 per group; group accumulators are combined in INT64.",
                }
                if decoder_block
                else {}
            ),
            **(
                {
                    "dyn": "coefficients INT8 (per-coefficient scale folded into the basis); "
                    "basis INT8 per-feature-channel scale; blend INT8xINT8 -> INT32 -> INT8 table "
                    + (
                        "(per-frame/per-channel scale from max|acc|); "
                        if dyn_table_dynamic
                        else "(per-channel scale); "
                    )
                    + "Q12 window coords + Q12 taper; aligned add into "
                    "INT8 char.feat_sum (per-channel when requested)",
                }
                if config.get("dyn_basis")
                else {}
            ),
            **({"logit_clip": float(logit_clip)} if logit_clip is not None else {}),
            **(
                {
                    "activation_per_channel": sorted(wanted),
                    "activation_per_channel_note": "input scales folded into the next layer's "
                    "weights, per-channel SiLU/sigmoid LUTs",
                }
                if wanted
                else {}
            ),
            **(
                {
                    "feature_table_per_channel": sorted(table_per_channel or ()),
                    "feature_table_per_channel_note": "stored INT8 feature table with a "
                    "per-output-channel scale; no extra MACs",
                }
                if table_per_channel
                else {}
            ),
            **(
                {"dyn_table_dynamic": True}
                if dyn_table_dynamic
                else {}
            ),
            **(
                {
                    "warp_heads_int16": True,
                    "warp_heads_int16_note": "the two warp-head outputs are INT16 "
                    "(per-tensor scale); INT8 weights, INT32 accumulate. Only the "
                    "requantized activation and the Q12 offset path are 16-bit.",
                }
                if warp_heads_int16
                else {}
            ),
            **(
                {
                    "decoder_int16": True,
                    "decoder_int16_note": "pixel-decoder activations are INT16 with "
                    "per-tensor scales; INT8 weights, INT32 accumulate; SiLU/sigmoid "
                    "LUTs have 65536 entries. Film/table/FrameNet paths stay INT8.",
                }
                if decoder_int16
                else {}
            ),
            **(
                {
                    "renderer_int16": True,
                    "renderer_int16_note": "feature tables, per-frame dyn table, "
                    "char.feat_sum and FiLM activations are INT16 with per-channel "
                    "scales; INT8 weights. The pixel decoder, warp heads and "
                    "FrameNet activations are INT16.",
                }
                if renderer_int16
                else {}
            ),
            **(
                {"frame_int16": True}
                if frame_int16
                else {}
            ),
        },
        "calibration": {
            "method": calibration.get("method"),
            "percentile": calibration.get("percentile"),
            "percentile_sample_cap": calibration.get("percentile_sample_cap"),
            **(
                {"percentile_sample_mode": calibration["percentile_sample_mode"]}
                if calibration.get("percentile_sample_mode")
                else {}
            ),
            "num_batches": calibration.get("num_batches"),
            "dataset": calibration.get("dataset"),
            "num_samples": calibration.get("num_samples"),
            "resolution": list(calibration.get("resolution", resolution)),
            "acts": calibration.get("acts", {}),
        },
        "resolution": list(resolution),
        "fps": float(fps),
        "layers": layers,
        "luts": _lut_manifest(params),
        "summary": summary,
        "npz_sha256": hashlib.sha256(npz_path.read_bytes()).hexdigest(),
        "elapsed_s": round(time.time() - started, 3),
    }
    json_path = out_dir / "int8.json"
    manifest["paths"] = {"npz": str(npz_path), "json": str(json_path)}
    json_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_dataset(args) -> tuple[Any, str]:
    resolution = tuple(args.resolution) if isinstance(args.resolution, (list, tuple)) else args.resolution
    if not args.synthetic:
        dataset = ClipDataset(
            args.data_root,
            split=args.calib_split,
            resolution=resolution,
            load_mask=False,
        )
        if len(dataset) > 0:
            return dataset, str(args.calib_split)
        print(
            f"[quantize] no clips under {args.data_root} split={args.calib_split!r}; "
            "falling back to SyntheticDataset"
        )
    dataset = SyntheticDataset(
        split=str(args.calib_split),
        resolution=resolution,
        num_clips=int(args.synthetic_clips),
        num_frames=int(args.synthetic_frames),
        seed=int(args.seed),
        load_mask=False,
    )
    return dataset, f"synthetic/{args.calib_split}"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PTQ INT8 export for the NRU student")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--calib-split", type=str, default="train")
    parser.add_argument("--calib-samples", type=int, default=256)
    parser.add_argument("--calib-batch-size", type=int, default=8)
    parser.add_argument("--calib-method", choices=("max-abs", "percentile"), default="percentile")
    parser.add_argument("--calib-percentile", type=float, default=99.99)
    parser.add_argument(
        "--calib-sample-mode",
        choices=("strided", "random"),
        default="strided",
        help="percentile subsampling: 'strided' is the legacy pick (aliases with the image"
        " width, samples column 0 only); 'random' is unbiased and recommended",
    )
    parser.add_argument("--table-percentile", type=float, default=None)
    parser.add_argument("--data-root", type=Path, default=Path("data/pool"))
    parser.add_argument("--resolution", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--synthetic", action="store_true", help="force SyntheticDataset")
    parser.add_argument("--synthetic-clips", type=int, default=2)
    parser.add_argument("--synthetic-frames", type=int, default=32)
    parser.add_argument("--fps", type=float, default=60.0)
    parser.add_argument(
        "--logit-clip",
        type=float,
        default=None,
        help="opt-in: cap the calibrated range of the sigmoid inputs (e.g. 8.0)",
    )
    parser.add_argument(
        "--act-per-channel",
        nargs="*",
        default=None,
        choices=("frame", "char", "scene", "feat", "film", "all"),
        help="opt-in: per-channel activation scales for these branches"
        " ('frame' = FrameNet input/hidden/heads; 'feat' = char.feat_sum,"
        " the FiLM input of a dyn_basis model; 'film' = FiLM outputs and"
        " per-channel (1+gamma) gain; 'all' = every branch)",
    )
    parser.add_argument(
        "--table-per-channel",
        nargs="*",
        default=None,
        choices=("char", "scene"),
        help="opt-in: per-channel scale for these stored feature tables",
    )
    parser.add_argument(
        "--dyn-table-dynamic",
        action="store_true",
        help="opt-in: per-frame/per-channel scale for the blended dyn table",
    )
    parser.add_argument(
        "--warp-heads-int16",
        action="store_true",
        help="opt-in: quantize the two warp-head outputs to INT16 (weights stay INT8)",
    )
    parser.add_argument(
        "--decoder-int16",
        action="store_true",
        help="opt-in: INT16 pixel-decoder activations (INT8 weights, 16-bit LUTs)",
    )
    parser.add_argument(
        "--renderer-int16",
        action="store_true",
        help="opt-in: INT16 renderer front-end (tables/dyn/feat_sum/FiLM + decoder);"
        " INT8 weights, per-channel 16-bit scales",
    )
    parser.add_argument(
        "--frame-int16",
        action="store_true",
        help="opt-in: INT16 FrameNet activations (INT8 weights, 65536-entry SiLU LUTs)",
    )
    parser.add_argument(
        "--decoder-block",
        action="store_true",
        help="opt-in: group/tile block-floating-point INT8 pixel decoder "
        "(8x8 tiles, per-group scales, 8-bit SiLU/sigmoid LUT banks)",
    )
    parser.add_argument("--block-groups", type=int, default=BLOCK_GROUPS)
    parser.add_argument("--block-tile", type=int, default=BLOCK_TILE)
    parser.add_argument("--block-exponents", type=int, default=BLOCK_EXPONENTS)
    parser.add_argument("--block-step", type=float, default=BLOCK_STEP)
    args = parser.parse_args(argv)

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    model, _config, _payload = load_checkpoint_model(args.checkpoint, device=device)
    if args.resolution is None:
        args.resolution = int(model.resolution[0])
    dataset, dataset_name = _build_dataset(args)
    print(
        f"[quantize] checkpoint={args.checkpoint} calib={dataset_name} "
        f"frames={len(dataset)} samples={args.calib_samples} device={device}"
    )

    batches = _iter_calibration_batches(
        dataset,
        num_samples=int(args.calib_samples),
        batch_size=int(args.calib_batch_size),
    )
    calibration = calibrate(
        model,
        batches,
        resolution=args.resolution,
        method=args.calib_method,
        percentile=args.calib_percentile,
        device=device,
        per_channel=per_channel_act_names(args.act_per_channel) or None,
        sample_mode=args.calib_sample_mode,
    )
    calibration["dataset"] = dataset_name
    calibration["num_samples"] = int(args.calib_samples)
    manifest = export_int8(
        model,
        calibration,
        args.out,
        checkpoint=args.checkpoint,
        resolution=(args.resolution, args.resolution),
        fps=args.fps,
        table_percentile=args.table_percentile,
        logit_clip=args.logit_clip,
        act_per_channel=args.act_per_channel,
        table_per_channel=args.table_per_channel,
        dyn_table_dynamic=args.dyn_table_dynamic,
        warp_heads_int16=args.warp_heads_int16,
        decoder_int16=args.decoder_int16,
        renderer_int16=args.renderer_int16,
        frame_int16=args.frame_int16 or args.renderer_int16,
        decoder_block=args.decoder_block,
        block_groups=args.block_groups,
        block_tile=args.block_tile,
        block_exponents=args.block_exponents,
        block_step=args.block_step,
    )
    summary = manifest["summary"]
    print(
        json.dumps(
            {
                "out": str(args.out),
                "npz": manifest["paths"]["npz"],
                "json": manifest["paths"]["json"],
                "calibration": {
                    "dataset": dataset_name,
                    "method": calibration["method"],
                    "percentile": calibration["percentile"],
                    "samples": args.calib_samples,
                },
                "macs_per_frame_256": summary["macs_per_frame_256"],
                "dsp_estimate": summary["fpga_estimate"]["dsp"],
                "resolution": summary["resolution"],
                "renderer_macs_per_pixel": summary["renderer_macs_per_pixel"],
                "frame_net_macs_per_frame": summary["frame_net_macs_per_frame"],
                "macs_per_frame": summary["macs_per_frame"],
                "gmacs_per_second": summary["gmacs_per_second"],
                "dsp_estimate_native": summary["fpga_estimate_native"]["dsp"],
                "total_parameter_bytes": summary["total_parameter_bytes"],
                "dyn": summary.get("dyn"),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
