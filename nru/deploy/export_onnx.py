"""Export the float student checkpoint to ONNX for the standalone runtime.

The student is a fixed-resolution renderer: its output grid is built from the
``resolution`` argument at trace time, so the exported graph has a **fixed
spatial size** (default 512x512) and a **dynamic batch axis**.  Rendering a
different resolution requires a second export; the runtime rejects mismatched
resolutions with a clear error instead of silently resampling.

``F.grid_sample`` is exported as the standard ``GridSample`` operator (domain
``ai.onnx``, opset >= 16).  During export we set ``NRU_FAST_GRID_SAMPLE=1`` so
the tracer sees the plain PyTorch call instead of the custom autograd Function;
the forward numerics are identical (see ``nru/models/student.py``).

PyTorch 2.11's default exporter is the ``torch.export``/``onnxscript`` path.
This script uses the legacy TorchScript path (``dynamo=False``) because it is
available without extra dependencies and produces a compact, fully standard
graph.  The result is checked for custom domains before it is written.

CLI::

    python -m nru.deploy.export_onnx \
        --checkpoint runs/a2p_512_final/best.pth \
        --out runs/onnx/a2p_512_final/model.onnx \
        --opset 17 --manifest runs/onnx/a2p_512_final/export.json

    # skip the PyTorch-vs-ONNX parity check
    python -m nru.deploy.export_onnx --checkpoint ... --out ... --no-verify
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

__all__ = [
    "export_model",
    "export_checkpoint",
    "inspect_onnx",
    "load_checkpoint_model",
    "parity_check",
    "DEFAULT_OPSET",
]

DEFAULT_OPSET = 17
# Domains that are part of the ONNX standard.  Anything else (com.microsoft,
# ai.onnx.ml, ...) would be a non-portable / custom operator.
STANDARD_DOMAINS = ("", "ai.onnx")


def _make_export_module(model, resolution: int):
    """Build a temporary ``nn.Module`` that returns ``(image, alpha)``.

    ``torch`` is imported inside the factory so importing this module for
    inspection does not require it.
    """
    import torch

    class ExportModule(torch.nn.Module):
        def __init__(self, inner, res: int) -> None:
            super().__init__()
            self.inner = inner
            self.resolution = int(res)

        def forward(self, motion_input):
            out = self.inner(motion_input, resolution=self.resolution)
            return out["image"].clamp(0.0, 1.0), out["alpha"].clamp(0.0, 1.0)

    return ExportModule(model, resolution)


@contextlib.contextmanager
def _fast_grid_sample(enabled: bool = True):
    """Make ``grid_sample_deterministic`` call upstream ``F.grid_sample``.

    The custom autograd Function only differs in its backward pass; for tracing
    the plain call keeps the exported graph minimal.  Restores the previous
    value even when export fails.
    """
    key = "NRU_FAST_GRID_SAMPLE"
    old = os.environ.get(key)
    try:
        if enabled:
            os.environ[key] = "1"
        yield
    finally:
        if old is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = old


def load_checkpoint_model(checkpoint: str | Path, device: str = "cpu"):
    """Load a checkpoint exactly like :class:`nru.runtime.NeuralRenderer`.

    Reusing the runtime's config/state extraction guarantees the exported
    model is the same numerical model the PyTorch renderer runs.
    """
    import torch

    from nru.models.student import StudentModel
    from nru.runtime import _extract_config, _extract_state, _load_face_box

    checkpoint = Path(checkpoint)
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError("checkpoint must be a dict")
    cfg = _extract_config(ckpt)
    model = StudentModel.from_config(cfg)
    state = _extract_state(ckpt)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        cleaned = {
            key.replace("module.", "", 1).replace("_orig_mod.", "", 1): value
            for key, value in state.items()
        }
        try:
            model.load_state_dict(cleaned, strict=True)
        except RuntimeError as exc:  # pragma: no cover - corrupt checkpoint path
            raise RuntimeError(
                "checkpoint does not match StudentModel: "
                f"missing={missing[:8]} unexpected={unexpected[:8]}"
            ) from exc
    model.to(device).eval()
    face_box = _load_face_box(ckpt, checkpoint)
    return model, cfg, ckpt, face_box


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_onnx(path: str | Path) -> dict[str, Any]:
    """Summarise opset, operator set and input/output shapes of an ONNX file."""
    import onnx

    model = onnx.load(str(path))
    opset = {entry.domain or "ai.onnx": int(entry.version) for entry in model.opset_import}
    node_types = sorted({node.op_type for node in model.graph.node})
    domains = sorted({node.domain or "ai.onnx" for node in model.graph.node})
    custom = sorted({node.op_type for node in model.graph.node if (node.domain or "") not in STANDARD_DOMAINS})
    inputs = [
        {
            "name": value.name,
            "shape": [dim.dim_value if dim.HasField("dim_value") else dim.dim_param for dim in value.type.tensor_type.shape.dim],
            "dtype": value.type.tensor_type.elem_type,
        }
        for value in model.graph.input
    ]
    outputs = [
        {
            "name": value.name,
            "shape": [dim.dim_value if dim.HasField("dim_value") else dim.dim_param for dim in value.type.tensor_type.shape.dim],
            "dtype": value.type.tensor_type.elem_type,
        }
        for value in model.graph.output
    ]
    return {
        "path": str(path),
        "size_bytes": Path(path).stat().st_size,
        "opset": opset,
        "domains": domains,
        "operators": node_types,
        "custom_operators": custom,
        "inputs": inputs,
        "outputs": outputs,
    }


def export_model(
    model,
    out: str | Path,
    *,
    resolution: int | None = None,
    opset: int = DEFAULT_OPSET,
    dynamic_batch: bool = True,
    metadata: dict[str, Any] | None = None,
    check: bool = True,
) -> Path:
    """Export ``StudentModel`` to a float ONNX file.

    ``resolution`` defaults to the model's configured resolution.  The graph is
    exported at that fixed size; only the batch axis is dynamic by default.
    """
    import onnx
    import torch

    if int(opset) < 17:
        raise ValueError(f"opset must be >= 17, got {opset}")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    res = int(resolution if resolution is not None else model.resolution[0])
    module = _make_export_module(model, res).eval()
    dummy = torch.zeros(1, int(model.input_dim), dtype=torch.float32)
    dynamic_axes = (
        {"motion": {0: "batch"}, "image": {0: "batch"}, "alpha": {0: "batch"}}
        if dynamic_batch
        else None
    )

    with _fast_grid_sample():
        torch.onnx.export(
            module,
            (dummy,),
            str(out),
            export_params=True,
            opset_version=int(opset),
            do_constant_folding=True,
            input_names=["motion"],
            output_names=["image", "alpha"],
            dynamic_axes=dynamic_axes,
            training=torch.onnx.TrainingMode.EVAL,
            dynamo=False,
        )

    if check:
        proto = onnx.load(str(out))
        onnx.checker.check_model(proto)
        custom = [node.op_type for node in proto.graph.node if (node.domain or "") not in STANDARD_DOMAINS]
        if custom:
            raise RuntimeError(f"exported graph contains non-standard operators: {sorted(set(custom))}")

    props = {
        "format": "nru-student-onnx",
        "resolution": str(res),
        "input_dim": str(int(model.input_dim)),
        "dynamic_batch": str(bool(dynamic_batch)),
        "opset": str(int(opset)),
        "exported_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "torch_version": str(torch.__version__),
        "onnx_version": str(onnx.__version__),
        "exporter": "torch-onnx-legacy",
    }
    for key, value in (metadata or {}).items():
        props[str(key)] = value if isinstance(value, str) else json.dumps(value)
    proto = onnx.load(str(out))
    onnx.helper.set_model_props(proto, props)
    onnx.save(proto, str(out))
    return out


def export_checkpoint(
    checkpoint: str | Path,
    out: str | Path,
    *,
    resolution: int | None = None,
    opset: int = DEFAULT_OPSET,
    dynamic_batch: bool = True,
    check: bool = True,
) -> dict[str, Any]:
    """Load a checkpoint, export it and return a JSON-friendly summary."""
    model, cfg, _ckpt, face_box = load_checkpoint_model(checkpoint)
    res = int(resolution if resolution is not None else model.resolution[0])
    metadata = {
        "source_checkpoint": Path(checkpoint).name,
        "model_config": json.dumps(cfg, sort_keys=True),
        "face_box": json.dumps(list(face_box)),
        "parameters": str(int(model.count_parameters())),
    }
    path = export_model(
        model,
        out,
        resolution=res,
        opset=opset,
        dynamic_batch=dynamic_batch,
        metadata=metadata,
        check=check,
    )
    info = inspect_onnx(path)
    info["sha256"] = _sha256(path)
    info["face_box"] = list(face_box)
    info["model_config"] = cfg
    info["export_resolution"] = res
    return info


def _motions(frames: int, seed: int = 0) -> np.ndarray:
    """Deterministic Motion-State + velocity input of shape ``(frames, 36)``."""
    from nru.motion import NUM_DIMS, clamp_motion, velocity_from_motion

    rng = np.random.default_rng(seed)
    motion = clamp_motion(rng.normal(0.0, 0.35, (int(frames), NUM_DIMS)).astype(np.float32))
    velocity = velocity_from_motion(motion, fps=24.0)
    return np.concatenate([motion, velocity], axis=1).astype(np.float32)


def parity_check(
    model,
    onnx_path: str | Path,
    *,
    frames: int = 4,
    providers: Sequence[str] = ("CPUExecutionProvider",),
    seed: int = 0,
    resolution: int | None = None,
) -> dict[str, Any]:
    """Compare PyTorch (CPU fp32) with ONNX Runtime on the same motions."""
    import onnxruntime as ort
    import torch

    motions = _motions(frames, seed)
    res = int(resolution if resolution is not None else model.resolution[0])
    with torch.inference_mode():
        ref = model(torch.from_numpy(motions), resolution=res)
    ref_image = ref["image"].clamp(0.0, 1.0).numpy()
    ref_alpha = ref["alpha"].clamp(0.0, 1.0).numpy()
    report: dict[str, Any] = {
        "frames": int(frames),
        "seed": int(seed),
        "resolution": res,
        "results": {},
    }
    for provider in providers:
        available = ort.get_available_providers()
        if provider not in available:
            report["results"][provider] = {"available": False}
            continue
        session = ort.InferenceSession(str(onnx_path), providers=[provider])
        outputs = session.run(None, {"motion": motions})
        image = np.asarray(outputs[0], dtype=np.float32)
        alpha = np.asarray(outputs[1], dtype=np.float32)
        report["results"][provider] = {
            "available": True,
            "image_max_abs_diff": float(np.abs(image - ref_image).max()),
            "image_mean_abs_diff": float(np.abs(image - ref_image).mean()),
            "alpha_max_abs_diff": float(np.abs(alpha - ref_alpha).max()),
            "alpha_mean_abs_diff": float(np.abs(alpha - ref_alpha).mean()),
        }
    return report


def main(argv: Iterable[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Export an NRU student checkpoint to ONNX")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=None)
    parser.add_argument("--opset", type=int, default=DEFAULT_OPSET)
    parser.add_argument("--fixed-batch", action="store_true", help="do not mark the batch axis dynamic")
    parser.add_argument("--no-verify", action="store_true", help="skip the PyTorch-vs-ONNX parity check")
    parser.add_argument("--verify-frames", type=int, default=4)
    parser.add_argument("--manifest", type=Path, default=None, help="write the export summary JSON here")
    args = parser.parse_args(list(argv) if argv is not None else None)

    info = export_checkpoint(
        args.checkpoint,
        args.out,
        resolution=args.resolution,
        opset=args.opset,
        dynamic_batch=not args.fixed_batch,
        check=True,
    )
    print(json.dumps({k: info[k] for k in ("path", "size_bytes", "opset", "operators", "custom_operators")}, indent=2))
    print(f"face_box: {info['face_box']}")

    if not args.no_verify:
        model, _cfg, _ckpt, _box = load_checkpoint_model(args.checkpoint)
        parity = parity_check(
            model,
            args.out,
            frames=args.verify_frames,
            providers=("CPUExecutionProvider",),
            resolution=info.get("export_resolution"),
        )
        print(json.dumps(parity, indent=2))
        info["parity"] = parity
        image_diff = parity["results"].get("CPUExecutionProvider", {}).get("image_max_abs_diff")
        if image_diff is None or image_diff > 1e-4:
            raise SystemExit(f"parity check failed: image max_abs_diff={image_diff} (target <= 1e-4)")
        print(f"parity OK: image max_abs_diff={image_diff:.3e} (target <= 1e-4)")

    if args.manifest:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"manifest: {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
