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
  the listed branches.  Input scales are folded into the next layer's weights,
  output scales into the per-output-channel requantize multipliers; the SiLU /
  sigmoid LUTs become per-channel (``(C, 256)``).  The integer program is
  unchanged apart from the per-channel LUT lookup.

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
from .reference_int import (
    BILINEAR_BITS,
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


def per_channel_act_names(branches: Sequence[str] | None) -> list[str]:
    names: list[str] = []
    for branch in branches or ():
        if branch not in ("char", "scene"):
            raise ValueError(f"act_per_channel branch must be 'char' or 'scene', got {branch!r}")
        names.extend(f"{branch}.{suffix}" for suffix in _PER_CHANNEL_ACTS)
    return names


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
    missing = wanted_channels - set(channel_recorders)
    if missing:
        raise KeyError(f"unknown per-channel activation names: {sorted(missing)}")

    has_dyn = bool(getattr(model, "dyn_basis", 0))
    if has_dyn:
        # Coefficients and the blended table are bounded per channel and feed
        # integer tables, so they use max-abs like the feature tables.
        channel_recorders["frame.dyn.out"] = _ChannelRecorder("max-abs", percentile)
        channel_recorders["char.dyn_table"] = _ChannelRecorder("max-abs", percentile)
        recorders["char.feat_sum"] = _make_recorder(method, percentile)

    num_batches = 0
    # FiLM gain (1 + gamma) needs its own range: trained gamma can exceed 1,
    # so the fixed Q7 suggestion would saturate.  Calibrate it separately.
    for name in ("char", "scene"):
        gain_name = f"{name}.film.gain"
        recorders[gain_name] = _make_recorder(method, percentile)
        channels = int(model.channels)
        film = getattr(model.renderer, f"{name}_film")

        def _gain_hook(_module, _inputs, output, recorder=recorders[gain_name], c=channels):
            if isinstance(output, torch.Tensor) and output.shape[1] >= 2 * c:
                recorder.update(1.0 + output[:, :c])

        handles.append(film.register_forward_hook(_gain_hook))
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
    q = _lut_entries()
    x = q.astype(np.float64) * float(in_scale)
    y = x / (1.0 + np.exp(-x))
    values = np.clip(round_away(y / float(out_scale)), INT8_MIN, INT8_MAX).astype(np.int8)
    lut = np.zeros(256, dtype=np.int8)
    lut[:255] = values
    lut[255] = values[-1]
    return lut


def build_sigmoid_lut(in_scale: float) -> np.ndarray:
    """256-entry sigmoid LUT mapping INT8 logits to 8-bit unsigned [0, 255]."""
    q = _lut_entries()
    x = q.astype(np.float64) * float(in_scale)
    y = 1.0 / (1.0 + np.exp(-x))
    values = np.clip(round_away(y * 255.0), 0, 255).astype(np.uint8)
    lut = np.zeros(256, dtype=np.uint8)
    lut[:255] = values
    lut[255] = values[-1]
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
    logit_clip: float | None = None,
) -> dict[str, np.ndarray]:
    """Quantize every weight/bias/LUT and return the int8.npz parameter dict.

    ``channel_scales`` maps activation names to per-channel scales; a name
    listed there overrides the per-tensor entry of ``act_scales``.  With both
    opt-in arguments left at ``None`` the output is identical to the original
    per-tensor export.
    """
    state = {name: tensor.detach().cpu().numpy() for name, tensor in model.state_dict().items()}
    params: dict[str, np.ndarray] = {}
    channel_scales = {
        str(name): np.asarray(values, dtype=np.float64).reshape(-1)
        for name, values in (channel_scales or {}).items()
    }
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
        weight = np.asarray(state[spec.weight_key], dtype=np.float64)
        bias = np.asarray(state[spec.bias_key], dtype=np.float64)
        weight = weight.reshape(spec.out_ch, spec.in_ch)
        bias = bias.reshape(spec.out_ch)
        if weight.shape != (spec.out_ch, spec.in_ch):
            raise ValueError(f"{spec.name}: bad weight shape {weight.shape}")
        if not np.isfinite(weight).all() or not np.isfinite(bias).all():
            raise ValueError(f"{spec.name}: non-finite weights")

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
        save_scalar(f"{spec.name}.in_scale", in_scale)
        save_scalar(f"{spec.name}.out_scale", out_scale)

    c = int(config.get("channels", 16))
    z = int(config.get("z_dim", 16))
    warp_scale = float(config.get("warp_scale", 0.15))

    if "frame.input" not in act_scales:
        raise KeyError("missing activation scale 'frame.input'")
    save_scalar("frame.input_scale", float(act_scales["frame.input"]))

    # -- feature tables (INT8 per-tensor) --------------------------------
    for name in ("char", "scene"):
        table = np.asarray(state[f"renderer.{name}_feature_table"], dtype=np.float64)
        scale = _per_tensor_scale(table, table_percentile)
        params[f"{name}.table.q"] = np.clip(
            round_away(table / scale), INT8_MIN, INT8_MAX
        ).astype(np.int8)
        save_scalar(f"{name}.table.scale", scale)

    # -- warp offsets: INT8 warp -> Q12 normalised offset ----------------
    for name in ("char", "scene"):
        warp_out_scale = float(act_scales[f"frame.{name}_warp.out"])
        m, s = make_multiplier(warp_scale * warp_out_scale * COORD_ONE)
        save_scalar(f"warp.{name}.m", m, dtype=np.int64)
        save_scalar(f"warp.{name}.s", s, dtype=np.int32)

    # -- per-frame expression layer --------------------------------------
    dyn = _dyn_geometry(config)
    if dyn["basis"]:
        for name in ("frame.dyn.out", "char.dyn_table"):
            if name not in channel_scales:
                raise KeyError(f"missing per-channel scale {name!r} (calibrate a dyn model)")
        s_dyn = channel_scales["frame.dyn.out"]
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
        np.divide(basis, s_basis[None, :, None, None], out=basis)
        params["char.dyn.basis.q"] = np.clip(round_away(basis), INT8_MIN, INT8_MAX).astype(np.int8)
        del basis
        blend = [make_multiplier(s_basis[ch] / s_table[ch]) for ch in range(c)]
        params["char.dyn.blend_M"] = np.asarray([m for m, _ in blend], dtype=np.int32)
        params["char.dyn.blend_S"] = np.asarray([s for _, s in blend], dtype=np.int32)
        params["char.dyn.basis.scale"] = s_basis.astype(np.float32)
        params["char.dyn.table.scale"] = s_table.astype(np.float32)
        params["char.dyn.coef.scale"] = s_dyn.astype(np.float32)

        params["char.dyn.center_q12"] = np.asarray(
            [int(round_away(v * COORD_ONE)) for v in dyn["center"]], dtype=np.int64
        )
        inverse = [make_multiplier(1.0 / v) for v in dyn["half"]]
        params["char.dyn.inv_half_m"] = np.asarray([m for m, _ in inverse], dtype=np.int64)
        params["char.dyn.inv_half_s"] = np.asarray([s for _, s in inverse], dtype=np.int32)

        # feat_sum = feat (table scale) + dyn_feat * taper (s_T[c] / 2**12).
        sum_scale = float(act_scales["char.feat_sum"]) if "char.feat_sum" in act_scales else None
        if sum_scale is None:
            raise KeyError("missing activation scale 'char.feat_sum'")
        char_table_scale = float(params["char.table.scale"])
        add_m1, add_m2, add_s = [], [], []
        for ch in range(c):
            ratio1 = char_table_scale / sum_scale
            ratio2 = float(s_table[ch]) / (float(COORD_ONE) * sum_scale)
            shift = min(make_multiplier(ratio1)[1], make_multiplier(ratio2)[1])
            add_m1.append(int(round_away(ratio1 * float(2**shift))))
            add_m2.append(int(round_away(ratio2 * float(2**shift))))
            add_s.append(shift)
        params["char.dyn.add_M1"] = np.asarray(add_m1, dtype=np.int64)
        params["char.dyn.add_M2"] = np.asarray(add_m2, dtype=np.int64)
        params["char.dyn.add_S"] = np.asarray(add_s, dtype=np.int32)
        save_scalar("char.feat_sum.scale", sum_scale)

    # -- FrameNet SiLU LUTs ---------------------------------------------
    params["frame.silu0.lut"] = build_silu_lut(
        float(act_scales["frame.trunk0.out"]), float(act_scales["frame.trunk2.in"])
    )
    params["frame.silu1.lut"] = build_silu_lut(
        float(act_scales["frame.trunk2.out"]), float(act_scales["frame.heads.in"])
    )

    # -- renderer FiLM + decoder LUTs -----------------------------------
    for name in ("char", "scene"):
        film_scale = float(act_scales[f"{name}.film.out"])
        gain_scale = float(act_scales[f"{name}.film.gain"])
        table_scale = float(params[f"{name}.table.scale"])
        if name == "char" and dyn["basis"]:
            # FiLM consumes the table + dyn sum, not the raw table sample.
            table_scale = float(params["char.feat_sum.scale"])
        params[f"{name}.film.gamma_lut"] = build_gamma_lut(film_scale, gain_scale)
        # beta is INT8 in film_scale units; the accumulator works in
        # table_scale * gain_scale units, so requantize beta once.
        beta_m, beta_s = make_multiplier(film_scale / (table_scale * gain_scale))
        save_scalar(f"{name}.film.beta_m", beta_m, dtype=np.int32)
        save_scalar(f"{name}.film.beta_s", beta_s, dtype=np.int32)

        act_scale = scale_of(f"{name}.film.act")
        if isinstance(act_scale, np.ndarray):
            film = [make_multiplier((table_scale * gain_scale) / float(v)) for v in act_scale]
            params[f"{name}.film.act_M"] = np.asarray([m for m, _ in film], dtype=np.int32)
            params[f"{name}.film.act_S"] = np.asarray([s for _, s in film], dtype=np.int32)
        else:
            film_m, film_s = make_multiplier((table_scale * gain_scale) / act_scale)
            params[f"{name}.film.act_M"] = np.full(c, film_m, dtype=np.int32)
            params[f"{name}.film.act_S"] = np.full(c, film_s, dtype=np.int32)
        save_scalar(f"{name}.film.act_scale", act_scale)
        save_scalar(f"{name}.film.gain_scale", gain_scale)

        params[f"{name}.silu0.lut"] = _stack_luts(
            build_silu_lut, scale_of(f"{name}.conv0.out"), scale_of(f"{name}.conv2.in")
        )
        params[f"{name}.silu1.lut"] = _stack_luts(
            build_silu_lut, scale_of(f"{name}.conv2.out"), scale_of(f"{name}.conv4.in")
        )
        params[f"{name}.sigmoid.lut"] = _stack_luts(
            build_sigmoid_lut, scale_of(f"{name}.conv4.out")
        )

    # -- model config (self-contained npz) ------------------------------
    params["config_json"] = np.asarray(json.dumps(dict(config), sort_keys=True))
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

    char_table = config.get("char_table", (64, 64))
    scene_table = config.get("scene_table", (128, 128))
    char_hw = (int(char_table[0]), int(char_table[1])) if not isinstance(char_table, (int, np.integer)) else (int(char_table), int(char_table))
    scene_hw = (int(scene_table[0]), int(scene_table[1])) if not isinstance(scene_table, (int, np.integer)) else (int(scene_table), int(scene_table))
    table_bytes += c * char_hw[0] * char_hw[1]
    table_bytes += c * scene_hw[0] * scene_hw[1]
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
        bias_absmax = int(np.abs(params[f"{spec.name}.bq"].astype(np.int64)).max())
        acc_bound = int(spec.in_ch) * INT8_MAX * INT8_MAX + bias_absmax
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
                "act_bits": 8,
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
        layers.append(
            {
                "name": f"{name}.table_sample",
                "type": "bilinear_sample",
                "in_ch": int(c),
                "out_ch": int(c),
                "macs_per_pixel": int(4 * c),
                "macs_per_frame": int(4 * c * pixels),
                "weight_bits": 0,
                "act_bits": 8,
                "weight_bytes": 0,
                "bias_bytes": 0,
                "act_bytes_per_pixel": int(c),
                "in_scale": float(np.asarray(params[f"{name}.table.scale"]).item()),
                "out_scale": float(np.asarray(params[f"{name}.table.scale"]).item()),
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
                "in_scale": float(np.asarray(params[f"frame.{name}_warp.out_scale"]).item()),
                "out_scale": float(np.asarray(params[f"frame.{name}_warp.out_scale"]).item()),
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
                        * int(np.asarray(params[f"{name}.film.beta_m"]).item())
                        / float(2 ** int(np.asarray(params[f"{name}.film.beta_s"]).item()))
                    )
                ),
                "int32_ok": True,
                "in_scale": float(
                    np.asarray(
                        params["char.feat_sum.scale"]
                        if name == "char" and "char.feat_sum.scale" in params
                        else params[f"{name}.table.scale"]
                    ).item()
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
                "weight_bits": 8,
                "act_bits": 8,
                "weight_bytes": int(table.size),
                "bias_bytes": 0,
                "act_bytes_per_pixel": 0,
                "in_scale": None,
                "out_scale": float(np.asarray(params[f"{name}.table.scale"]).item()),
                "note": f"{table.shape[1]}x{table.shape[2]} INT8 feature table",
            }
        )

    dyn = _dyn_geometry(config)
    if dyn["basis"]:
        k, d = dyn["basis"], dyn["table"]
        basis = params["char.dyn.basis.q"]
        table_scale = _scale_repr(params["char.dyn.table.scale"])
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
                "out_scale": table_scale,
                "note": "once per frame: sum_k coef_q[k] * basis_q[k] (INT8xINT8 -> INT32), requantize per channel -> INT8 (C, D, D) table",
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
                "note": "window-local Q12 coords (2 fixed-point multiplies) + Q12 taper x*y (1) + 4 taps/channel, two-pass INT32; taper is 0 outside the window (zero padding)",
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
                "in_scale": float(np.asarray(params["char.table.scale"]).item()),
                "out_scale": float(np.asarray(params["char.feat_sum.scale"]).item()),
                "note": "dyn_feat INT8 x taper Q12 -> INT32; feat*M1 + tapered*M2[c] (64-bit product like requantize), shared shift, clamp to INT8",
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
) -> dict[str, Any]:
    """Quantize ``model`` and write ``int8.npz`` + ``int8.json``.

    ``logit_clip`` / ``act_per_channel`` are opt-in (see the module docstring);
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
    wanted = set(per_channel_act_names(act_per_channel))
    missing = sorted(wanted - set(available))
    if missing:
        raise KeyError(f"calibration lacks per-channel scales for {missing}")
    # Only the requested per-channel activations (plus the dyn tensors, which
    # are always per channel) reach the quantizer.
    channel_scales = {
        name: values
        for name, values in available.items()
        if name in wanted or name in ("frame.dyn.out", "char.dyn_table")
    }
    params = quantize_model_weights(
        model,
        config,
        calibration["scales"],
        table_percentile=table_percentile,
        channel_scales=channel_scales or None,
        logit_clip=logit_clip,
    )
    npz_path = out_dir / "int8.npz"
    np.savez(npz_path, **params)

    summary = _summary_numbers(config, fps=fps, resolution=resolution, params=params)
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
                    "dyn": "coefficients INT8 (per-coefficient scale folded into the basis); "
                    "basis INT8 per-feature-channel scale; blend INT8xINT8 -> INT32 -> INT8 table "
                    "(per-channel scale); Q12 window coords + Q12 taper; aligned add into "
                    "per-tensor INT8 char.feat_sum",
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
        choices=("char", "scene"),
        help="opt-in: per-channel activation scales for these pixel-decoder branches",
    )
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
