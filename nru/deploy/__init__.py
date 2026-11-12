"""Deployment helpers for the NRU student (ONNX / ONNX Runtime).

This package is import-safe without PyTorch: the inference runtime
(:mod:`nru.deploy.onnx_runtime`) only needs ``onnxruntime`` + NumPy.  The
exporter (:mod:`nru.deploy.export_onnx`) is the only module that imports
``torch`` and is used on the training/workstation side.
"""

from __future__ import annotations

from .onnx_runtime import OnnxRenderer, available_providers, resolve_providers

__all__ = ["OnnxRenderer", "available_providers", "resolve_providers"]
