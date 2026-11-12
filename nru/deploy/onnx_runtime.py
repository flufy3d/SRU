"""ONNX Runtime renderer for the exported student (CPU / DirectML).

API-compatible with :class:`nru.runtime.NeuralRenderer`:

* ``render(motion, velocity=None, resolution=None) -> {"image", "alpha"}``
* ``render_batch(motion, velocity=None, resolution=None)``
* ``render_sequence(motion, fps=24.0)``

The returned arrays are **NumPy** (``image`` HWC/WCHW float32 in ``[0, 1]``)
instead of torch tensors, because the deployment runtime deliberately does not
import PyTorch.  Everything else follows the PyTorch renderer: motion is
clamped with :func:`nru.motion.clamp_motion`, ``render`` carries the last
velocity forward when ``velocity`` is omitted, ``render_batch`` defaults to a
zero velocity and never carries it over.

Provider order is DirectML first, CPU second.  The actually active provider is
recorded in ``self.providers`` / ``self.provider``; if DirectML was requested
but is unavailable (or session creation failed) ``self.fallback_reason`` says
why.  Pass ``require_dml=True`` to turn a silent CPU fallback into an error.
"""

from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..motion import NUM_DIMS, clamp_motion, velocity_from_motion

__all__ = [
    "OnnxRenderer",
    "available_providers",
    "resolve_providers",
    "DEFAULT_PROVIDERS",
]

DML = "DmlExecutionProvider"
CPU = "CPUExecutionProvider"
DEFAULT_PROVIDERS = (DML, CPU)

# Keep in sync with nru.runtime.LEGACY_FACE_BOX (importing nru.runtime would
# pull in torch, which the deployment runtime must not need).
LEGACY_FACE_BOX = (0.33, 0.38, 0.67, 0.74)


def available_providers() -> list[str]:
    """Providers available in the installed onnxruntime build."""
    import onnxruntime as ort

    return list(ort.get_available_providers())


def resolve_providers(
    preference: str | Sequence[str] = "auto",
    *,
    available: Sequence[str] | None = None,
    dml_device_id: int | None = None,
    require_dml: bool = False,
) -> dict[str, Any]:
    """Resolve a provider preference into ORT provider entries.

    ``preference``:
      * ``"auto"`` / ``"dml"``: DirectML first, CPU fallback.
      * ``"cpu"``: CPU only.
      * an explicit sequence of provider names: used as-is (filtered to what is
        available).

    Returns a dict with ``providers`` (entries to pass to
    ``InferenceSession``), ``active`` (provider names), ``fallback`` (bool) and
    ``reason`` (str or None).
    """
    if isinstance(preference, str):
        key = preference.lower()
        if key in ("auto", "dml", "directml"):
            requested = [DML, CPU]
        elif key == "cpu":
            requested = [CPU]
        else:
            raise ValueError(f"unknown provider preference {preference!r}")
    else:
        requested = [str(item) for item in preference]

    installed = list(available) if available is not None else available_providers()
    usable = [name for name in requested if name in installed]
    reason = None
    if not usable:
        raise RuntimeError(
            f"none of the requested providers {requested} are available; installed: {installed}"
        )
    if requested and requested[0] == DML and DML not in usable:
        reason = f"DirectML requested but not in available providers: {installed}"
        if require_dml:
            raise RuntimeError(reason)

    entries: list[Any] = []
    for name in usable:
        if name == DML and dml_device_id is not None:
            entries.append((DML, {"device_id": int(dml_device_id)}))
        else:
            entries.append(name)

    return {
        "requested": requested,
        "providers": entries,
        "active": usable,
        "fallback": bool(requested and requested[0] == DML and DML not in usable),
        "reason": reason,
    }


def _as_pair(value: Any) -> tuple[int, int]:
    if isinstance(value, str):
        value = value.strip()
        try:
            return int(value), int(value)
        except ValueError:
            value = [part for part in value.replace("x", ",").split(",") if part.strip()]
    if isinstance(value, (int, np.integer)):
        return int(value), int(value)
    if isinstance(value, Sequence) and len(value) == 2:
        return int(value[0]), int(value[1])
    raise ValueError(f"expected int or (h, w), got {value!r}")


def _face_box_from_meta(meta: Mapping[str, str], model_path: Path) -> tuple[float, float, float, float]:
    """Face box from ONNX metadata, a ``face_box.json`` sidecar, or the legacy box."""
    box: Any = None
    if "face_box" in meta:
        try:
            box = json.loads(meta["face_box"])
        except ValueError:
            box = None
    if box is None:
        sidecar = model_path.parent / "face_box.json"
        if sidecar.is_file():
            try:
                box = json.loads(sidecar.read_text(encoding="utf-8")).get("face_box")
            except (OSError, ValueError):
                box = None
    if box is None or len(box) != 4:
        return LEGACY_FACE_BOX
    x0, y0, x1, y1 = (float(min(max(v, 0.0), 1.0)) for v in box)
    if x1 - x0 < 0.02 or y1 - y0 < 0.02:
        return LEGACY_FACE_BOX
    return (x0, y0, x1, y1)


class OnnxRenderer:
    """Run an exported ``model.onnx`` with the :class:`NeuralRenderer` API."""

    def __init__(
        self,
        model: str | Path,
        *,
        providers: str | Sequence[str] = "auto",
        dml_device_id: int | None = None,
        require_dml: bool = False,
        resolution: int | None = None,
        intra_op_threads: int | None = None,
        latency_window: int = 120,
    ) -> None:
        import onnxruntime as ort

        self.model_path = Path(model)
        if not self.model_path.is_file():
            raise FileNotFoundError(self.model_path)

        selection = resolve_providers(
            providers,
            dml_device_id=dml_device_id,
            require_dml=require_dml,
        )
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if intra_op_threads:
            options.intra_op_num_threads = int(intra_op_threads)

        self.fallback_reason: str | None = selection["reason"]
        try:
            self.session = ort.InferenceSession(
                str(self.model_path), sess_options=options, providers=selection["providers"]
            )
        except Exception as exc:  # noqa: BLE001 - report the real ORT error and fall back
            if require_dml and DML in selection["active"]:
                raise
            self.fallback_reason = f"DirectML session failed ({type(exc).__name__}: {exc}); fell back to CPU"
            self.session = ort.InferenceSession(
                str(self.model_path), sess_options=options, providers=[CPU]
            )

        self.providers = list(self.session.get_providers())
        self.provider = self.providers[0] if self.providers else CPU
        self.device = "DML" if self.provider == DML else "CPU"
        if self.provider != DML and selection["active"] and selection["active"][0] == DML:
            if self.fallback_reason is None:
                self.fallback_reason = "ONNX Runtime selected CPU despite DirectML being requested"
        self.dml_device_id = dml_device_id

        meta = dict(self.session.get_modelmeta().custom_metadata_map or {})
        self.metadata = meta
        try:
            self.model_config: dict[str, Any] = json.loads(meta.get("model_config", "{}"))
        except ValueError:
            self.model_config = {}
        configured = meta.get("resolution")
        if configured is None:
            configured = self.model_config.get("resolution", 512)
        self.export_resolution = _as_pair(configured)[0]
        if resolution is not None and int(resolution) != self.export_resolution:
            raise ValueError(
                f"ONNX graph was exported at {self.export_resolution}x{self.export_resolution}; "
                f"requested {int(resolution)}. Export another graph for that resolution."
            )
        self.resolution = int(resolution) if resolution is not None else self.export_resolution
        self.face_box = _face_box_from_meta(meta, self.model_path)

        inputs = self.session.get_inputs()
        if len(inputs) != 1:
            raise ValueError(f"expected a single ONNX input, got {[item.name for item in inputs]}")
        self.input_name = inputs[0].name
        shape = list(inputs[0].shape)
        if len(shape) != 2 or int(shape[1]) != 2 * NUM_DIMS:
            raise ValueError(f"expected input (B,{2 * NUM_DIMS}) = motion+velocity, got {shape}")

        self.output_names = [item.name for item in self.session.get_outputs()]
        for required in ("image", "alpha"):
            if required not in self.output_names:
                raise ValueError(f"ONNX graph is missing output {required!r}: {self.output_names}")

        self._velocity = np.zeros(NUM_DIMS, dtype=np.float32)
        self._latencies: deque[float] = deque(maxlen=int(latency_window))
        self.calls = 0

    # -- introspection ---------------------------------------------------
    def describe(self) -> dict[str, Any]:
        return {
            "model": str(self.model_path),
            "providers": self.providers,
            "provider": self.provider,
            "dml_device_id": self.dml_device_id,
            "fallback_reason": self.fallback_reason,
            "resolution": self.resolution,
            "face_box": list(self.face_box),
            "metadata": self.metadata,
        }

    def latency_ms(self) -> dict[str, float]:
        values = np.asarray(self._latencies, dtype=np.float64)
        if values.size == 0:
            return {"count": 0.0, "median": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0}
        return {
            "count": float(values.size),
            "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)),
            "min": float(values.min()),
            "max": float(values.max()),
        }

    def reset_latency(self) -> None:
        self._latencies.clear()

    # -- inference -------------------------------------------------------
    def _run(self, motion: np.ndarray, velocity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.concatenate([motion, velocity], axis=1).astype(np.float32, copy=False)
        t0 = time.perf_counter()
        outputs = self.session.run(None, {self.input_name: x})
        elapsed_ms = 1000.0 * (time.perf_counter() - t0)
        self._latencies.append(elapsed_ms)
        self.calls += 1
        image = np.asarray(outputs[self.output_names.index("image")], dtype=np.float32)
        alpha = np.asarray(outputs[self.output_names.index("alpha")], dtype=np.float32)
        return np.clip(image, 0.0, 1.0), np.clip(alpha, 0.0, 1.0)

    def render(
        self,
        motion: Sequence[float],
        velocity: Sequence[float] | None = None,
        resolution: int | None = None,
    ) -> dict[str, np.ndarray]:
        if resolution is not None and int(resolution) != self.resolution:
            raise ValueError(
                f"this ONNX graph is fixed at {self.resolution}px; got resolution={resolution}"
            )
        m = clamp_motion(np.asarray(motion, dtype=np.float32).reshape(1, NUM_DIMS))
        if velocity is None:
            v = self._velocity[None]
        else:
            v = np.asarray(velocity, dtype=np.float32).reshape(1, NUM_DIMS)
        self._velocity = v[0].copy()
        image, alpha = self._run(m, v)
        return {
            "image": np.ascontiguousarray(image[0].transpose(1, 2, 0)),
            "alpha": np.ascontiguousarray(alpha[0, 0]),
        }

    def render_batch(
        self,
        motion: np.ndarray,
        velocity: np.ndarray | None = None,
        resolution: int | None = None,
    ) -> dict[str, np.ndarray]:
        """Render ``(N, 18)`` motions; ``velocity`` defaults to zero."""
        if resolution is not None and int(resolution) != self.resolution:
            raise ValueError(
                f"this ONNX graph is fixed at {self.resolution}px; got resolution={resolution}"
            )
        m = clamp_motion(np.asarray(motion, dtype=np.float32).reshape(-1, NUM_DIMS))
        if velocity is None:
            v = np.zeros_like(m)
        else:
            v = np.asarray(velocity, dtype=np.float32).reshape(-1, NUM_DIMS)
        image, alpha = self._run(m, v)
        return {"image": image, "alpha": alpha}

    def render_sequence(self, motion: np.ndarray, fps: float = 24.0) -> np.ndarray:
        motion = clamp_motion(np.asarray(motion, dtype=np.float32))
        velocity = velocity_from_motion(motion, fps)
        frames = []
        for m, v in zip(motion, velocity):
            frames.append(self.render(m, v)["image"])
        return np.stack(frames)
