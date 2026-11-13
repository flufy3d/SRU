"""Shader ONNX export entry point (thin forwarder; the model is C's).

The native rasterizer is **never** exported: the runtime split is
``native PyTorch rasterizer + ONNX neural shader`` (contract §11).  C owns the
shader model and its exporter in :mod:`nru.shader.onnx`; this module only keeps
the path promised by the M1-D brief working:

    python -m nru.deploy.export_shader_onnx --config configs/neural_shader_512.yaml \
        --output runs/neural_shader/shader_512.onnx --check

If C's exporter changes, update the wrapper here; do not fork the shader
wrapper, because the flat input names (``base_depth`` ... ``motion``) are part
of C's ONNX contract and of the runtime integration.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

__all__ = ["export_shader_onnx", "main"]


def export_shader_onnx(model: Any, output: str | Path, **kwargs: Any) -> Path:
    """Forward to :func:`nru.shader.onnx.export_onnx` (C's implementation)."""
    from ..shader.onnx import export_onnx

    return export_onnx(model, output, **kwargs)


def main(argv: Sequence[str] | None = None) -> int:
    """Forward to C's shader export CLI."""
    from ..shader.onnx import main as _main

    return _main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
