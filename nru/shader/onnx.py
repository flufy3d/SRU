"""ONNX export helper for the conditional neural shader.

The model API uses nested dicts for readability; ONNX wants a flat argument
list.  ``ShaderOnnxWrapper`` is the only adapter: it unpacks the flat tensors
into the contract dicts and returns ``rgb/alpha/part_alpha`` (and optional
layer outputs).  No custom ops, opset 17, fixed spatial resolution.

Command::

    python -m nru.shader.onnx --config configs/neural_shader_512.yaml \\
        --output runs/neural_shader/shader_512.onnx --check
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn

from .model import NeuralShader, ShaderModelConfig

__all__ = ["ShaderOnnxWrapper", "INPUT_NAMES", "input_names", "export_onnx", "verify_onnx", "main"]


class ShaderOnnxWrapper(nn.Module):
    """Flat-tensor wrapper with the exact shader-v1 input/output names."""

    def __init__(self, model: NeuralShader, *, return_layers: bool = False) -> None:
        super().__init__()
        self.model = model
        self.return_layers = bool(return_layers)

    def forward(
        self,
        base_depth: torch.Tensor,
        base_normal: torch.Tensor,
        base_uv: torch.Tensor,
        base_part: torch.Tensor,
        base_alpha: torch.Tensor,
        base_visibility: torch.Tensor,
        landmark: torch.Tensor,
        residual_depth: torch.Tensor,
        residual_alpha: torch.Tensor,
        residual_normal: torch.Tensor,
        residual_uv: torch.Tensor,
        residual_part: torch.Tensor,
        residual_feature: torch.Tensor,
        style_code: torch.Tensor,
        motion: torch.Tensor,
        base_rgb: torch.Tensor | None = None,
    ):
        base = {
            "depth": base_depth,
            "normal": base_normal,
            "uv": base_uv,
            "part": base_part,
            "alpha": base_alpha,
            "visibility": base_visibility,
            "landmark": landmark,
        }
        if base_rgb is not None:
            base["rgb"] = base_rgb
        residual = {
            "depth": residual_depth,
            "alpha": residual_alpha,
            "normal": residual_normal,
            "uv": residual_uv,
            "part": residual_part,
            "feature": residual_feature,
        }
        out = self.model(
            base,
            residual,
            style_code,
            motion,
            camera=None,
            return_layers=self.return_layers,
        )
        values: list[torch.Tensor] = [out["rgb"], out["alpha"], out["part_alpha"]]
        if self.return_layers:
            values.extend([out["layer_rgb"], out["layer_alpha"]])
        return tuple(values)


INPUT_NAMES = [
    "base_depth",
    "base_normal",
    "base_uv",
    "base_part",
    "base_alpha",
    "base_visibility",
    "landmark",
    "residual_depth",
    "residual_alpha",
    "residual_normal",
    "residual_uv",
    "residual_part",
    "residual_feature",
    "style_code",
    "motion",
]


def input_names(model: NeuralShader) -> list[str]:
    """ONNX input names for this model; no-RGB models keep the old 15 names."""
    names = list(INPUT_NAMES)
    if model.config.base_rgb:
        names.append("base_rgb")
    return names


def _dummy_inputs(
    model: NeuralShader,
    batch_size: int = 1,
    *,
    device: torch.device | str = "cpu",
    seed: int = 0,
) -> tuple[torch.Tensor, ...]:
    cfg = model.config
    h, w = cfg.full_resolution
    generator_device = device if not isinstance(device, str) else torch.device(device)
    generator = torch.Generator(device=generator_device).manual_seed(int(seed))
    float_dtype = model.base_stem.weight.dtype

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator, device=device).to(dtype=float_dtype)

    normal = rand(batch_size, 3, h, w)
    normal = torch.nn.functional.normalize(normal, p=2, dim=1, eps=1e-6)
    rgb_like_alpha = torch.rand(
        batch_size, 1, h, w, generator=generator, device=device
    ).to(dtype=float_dtype)
    base_part = torch.randint(
        0, cfg.parts, (batch_size, 1, h, w), generator=generator, device=device
    ).long()
    res_part = torch.randint(
        0, cfg.parts, (batch_size, cfg.residual_layers, 1, h, w), generator=generator, device=device
    ).long()
    uv = torch.rand(batch_size, 2, h, w, generator=generator, device=device).to(dtype=float_dtype)
    res_uv = torch.rand(
        batch_size, cfg.residual_layers, 2, h, w, generator=generator, device=device
    ).to(dtype=float_dtype)
    res_alpha = torch.rand(
        batch_size, cfg.residual_layers, 1, h, w, generator=generator, device=device
    ).to(dtype=float_dtype)
    res_normal = torch.nn.functional.normalize(
        rand(batch_size, cfg.residual_layers, 3, h, w), p=2, dim=2, eps=1e-6
    )
    landmark = torch.rand(
        batch_size, cfg.landmark_dim, 3, generator=generator, device=device
    ).to(dtype=float_dtype)
    style = rand(batch_size, cfg.style_dim)
    motion = rand(batch_size, cfg.motion_dim)
    base_rgb = (
        torch.rand(batch_size, 3, h, w, generator=generator, device=device).to(
            dtype=float_dtype
        )
        if cfg.base_rgb
        else None
    )
    values = (
        rand(batch_size, 1, h, w) * 0.5,  # depth
        normal,
        uv,
        base_part,
        rgb_like_alpha,
        (rgb_like_alpha > 0.5).to(float_dtype),
        landmark,
        rand(batch_size, cfg.residual_layers, 1, h, w) * 0.5,
        res_alpha,
        res_normal,
        res_uv,
        res_part,
        rand(batch_size, cfg.residual_layers, cfg.residual_feature_dim, h, w),
        style,
        motion,
    )
    if base_rgb is not None:
        values = values + (base_rgb,)
    return values


def export_onnx(
    model: NeuralShader,
    output: str | Path,
    *,
    batch_size: int = 1,
    opset: int = 17,
    return_layers: bool = False,
    check: bool = False,
) -> Path:
    """Export ``model`` at its configured fixed resolution."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    model = model.eval()
    wrapper = ShaderOnnxWrapper(model, return_layers=return_layers).eval()
    args = _dummy_inputs(model, batch_size=batch_size)
    names = input_names(model)
    output_names = ["rgb", "alpha", "part_alpha"]
    if return_layers:
        output_names.extend(["layer_rgb", "layer_alpha"])
    # Shape checks on the Python side are constants for a fixed-resolution
    # export; silence the tracer warnings so export logs stay readable.
    import warnings

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
        torch.onnx.export(
            wrapper,
            args,
            str(output),
            input_names=names,
            output_names=output_names,
            opset_version=int(opset),
            do_constant_folding=True,
            dynamo=False,
            # Fixed resolution and batch: the runtime exports one graph per LOD.
        )
    if check:
        verify_onnx(model, output, batch_size=batch_size, return_layers=return_layers)
    return output


def verify_onnx(
    model: NeuralShader,
    path: str | Path,
    *,
    batch_size: int = 1,
    return_layers: bool = False,
    atol: float = 1e-4,
    rtol: float = 1e-3,
) -> dict[str, float]:
    """Compare ONNXRuntime outputs with the PyTorch forward."""
    import onnxruntime as ort

    model = model.eval()
    args = _dummy_inputs(model, batch_size=batch_size)
    with torch.no_grad():
        reference = ShaderOnnxWrapper(model, return_layers=return_layers)(*args)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    names = input_names(model)
    feed = {
        name: tensor.detach().cpu().numpy()
        for name, tensor in zip(names, args)
    }
    outputs = session.run(None, feed)
    report: dict[str, float] = {}
    for index, (name, expected) in enumerate(zip(["rgb", "alpha", "part_alpha"], reference)):
        actual = torch.from_numpy(outputs[index])
        diff = (actual - expected.detach().cpu()).abs().max().item()
        report[f"{name}_max_abs"] = float(diff)
        if diff > atol + rtol * expected.abs().max().item():
            raise AssertionError(f"ONNX parity failed for {name}: max abs {diff:g}")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export the NRU conditional shader to ONNX")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)

    import yaml

    payload = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    model_cfg = dict(payload.get("model") or {})
    checkpoint = model_cfg.pop("init_from", None) or model_cfg.pop("checkpoint", None)
    config = ShaderModelConfig.from_config(model_cfg)
    model = NeuralShader(config)
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(state.get("model", state), strict=True)
    path = export_onnx(
        model,
        args.output,
        batch_size=int(args.batch_size),
        opset=int(args.opset),
        check=bool(args.check),
    )
    print(f"[onnx] wrote {path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
