"""Checkpoint loading and single-frame inference for the NRU student."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from .motion import NUM_DIMS, clamp_motion, velocity_from_motion
from .models.student import StudentModel


def _extract_config(ckpt: dict) -> dict:
    for key in ("model_config", "model_cfg", "model"):
        value = ckpt.get(key)
        if isinstance(value, dict):
            # "model" may be a state_dict, not a config.
            if any(k in value for k in ("channels", "char_table", "scene_table", "frame_hidden")):
                return value
    cfg = ckpt.get("config")
    if isinstance(cfg, dict):
        for key in ("model", "model_config"):
            value = cfg.get(key)
            if isinstance(value, dict):
                return value
    return {}


def _extract_state(ckpt: dict) -> dict:
    for key in ("model_state", "state_dict", "model", "weights"):
        value = ckpt.get(key)
        if isinstance(value, dict) and value and all(hasattr(v, "shape") for v in value.values()):
            return value
    if all(hasattr(v, "shape") for v in ckpt.values()):
        return ckpt
    raise ValueError("could not find model weights in checkpoint")


# Face region (x0, y0, x1, y1), normalised image coordinates, for the original
# 256 framing (data/pool): the head spans roughly x 0.37-0.63, y 0.40-0.72 at
# the neutral pose.  Checkpoints trained on another framing carry their own box
# (``face_box`` in the checkpoint, or ``face_box.json`` next to it).
LEGACY_FACE_BOX = (0.33, 0.38, 0.67, 0.74)


def _load_face_box(ckpt: dict, checkpoint: Path) -> tuple[float, float, float, float]:
    import json

    box = ckpt.get("face_box")
    if box is None:
        sidecar = checkpoint.parent / "face_box.json"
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


class NeuralRenderer:
    """Load a trained student and render Motion State frames."""

    def __init__(
        self,
        checkpoint: str | Path,
        device: str = "cuda",
        resolution: int | None = None,
    ) -> None:
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        self.device = torch.device(device)
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if not isinstance(ckpt, dict):
            raise ValueError("checkpoint must be a dict")
        cfg = _extract_config(ckpt)
        self.model = StudentModel.from_config(cfg)
        state = _extract_state(ckpt)
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        if missing or unexpected:
            # Allow checkpoints saved from DataParallel / torch.compile.
            cleaned = {k.replace("module.", "", 1).replace("_orig_mod.", "", 1): v for k, v in state.items()}
            self.model.load_state_dict(cleaned, strict=True)
        self.model.to(self.device).eval()
        self.resolution = int(resolution) if resolution else int(self.model.resolution[0])
        self.face_box = _load_face_box(ckpt, Path(checkpoint))
        self._velocity = np.zeros(NUM_DIMS, dtype=np.float32)

    @torch.inference_mode()
    def render(
        self,
        motion: Sequence[float],
        velocity: Sequence[float] | None = None,
        resolution: int | None = None,
    ) -> dict:
        m = clamp_motion(np.asarray(motion, dtype=np.float32).reshape(1, NUM_DIMS))
        if velocity is None:
            v = self._velocity[None]
        else:
            v = np.asarray(velocity, dtype=np.float32).reshape(1, NUM_DIMS)
        self._velocity = v[0].copy()
        x = torch.from_numpy(np.concatenate([m, v], axis=1)).to(self.device)
        out = self.model(x, resolution=resolution or self.resolution)
        image = out["image"][0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        alpha = out["alpha"][0, 0].clamp(0, 1).cpu().numpy()
        return {"image": image, "alpha": alpha}

    @torch.inference_mode()
    def render_batch(
        self,
        motion: np.ndarray,
        velocity: np.ndarray | None = None,
        resolution: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Render ``(N, 18)`` motions and keep the result on the device.

        Returns ``image`` ``(N, 3, H, W)`` and ``alpha`` ``(N, 1, H, W)`` in
        ``[0, 1]``.  ``velocity`` defaults to zero (a static pose), it is never
        carried over from a previous call.
        """
        m = clamp_motion(np.asarray(motion, dtype=np.float32).reshape(-1, NUM_DIMS))
        if velocity is None:
            v = np.zeros_like(m)
        else:
            v = np.asarray(velocity, dtype=np.float32).reshape(-1, NUM_DIMS)
        x = torch.from_numpy(np.concatenate([m, v], axis=1)).to(self.device)
        out = self.model(x, resolution=resolution or self.resolution)
        return {"image": out["image"].clamp(0, 1), "alpha": out["alpha"].clamp(0, 1)}

    def render_sequence(self, motion: np.ndarray, fps: float = 24.0) -> np.ndarray:
        motion = clamp_motion(np.asarray(motion, dtype=np.float32))
        velocity = velocity_from_motion(motion, fps)
        frames = []
        for m, v in zip(motion, velocity):
            frames.append(self.render(m, v)["image"])
        return np.stack(frames)


class Int8Renderer:
    """Run an exported ``int8.npz`` with the same API as :class:`NeuralRenderer`.

    This is the PyTorch integer simulation used by ``nru.evaluate_int``, not an
    optimized deployment runtime.  On a modern GPU expect roughly 10-15 fps at
    512 and 30-35 fps at 256 (slider-drag frames are slower because they render
    a second image for the response heatmap).
    """

    def __init__(
        self,
        int8: str | Path,
        device: str = "cuda",
        resolution: int | None = None,
    ) -> None:
        from .quantized_torch import QuantizedTorchModel

        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        source = Path(int8)
        if source.is_dir():
            source = source / "int8.npz"
        self.device = torch.device(device)
        self.model = QuantizedTorchModel(source, device=self.device)
        configured = self.model.config.get("resolution", (256, 256))
        if isinstance(configured, (int, np.integer)):
            configured = (int(configured), int(configured))
        self.resolution = int(resolution) if resolution else int(configured[0])
        self.face_box = _load_face_box(
            {"face_box": self.model.config.get("face_box")}, source
        )
        self._velocity = np.zeros(NUM_DIMS, dtype=np.float32)

    @torch.inference_mode()
    def render(
        self,
        motion: Sequence[float],
        velocity: Sequence[float] | None = None,
        resolution: int | None = None,
    ) -> dict:
        m = clamp_motion(np.asarray(motion, dtype=np.float32).reshape(1, NUM_DIMS))
        if velocity is None:
            v = self._velocity[None]
        else:
            v = np.asarray(velocity, dtype=np.float32).reshape(1, NUM_DIMS)
        self._velocity = v[0].copy()
        out = self.render_batch(m, v, resolution=resolution)
        image = out["image"][0].permute(1, 2, 0).cpu().numpy()
        alpha = out["alpha"][0, 0].cpu().numpy()
        return {"image": image, "alpha": alpha}

    @torch.inference_mode()
    def render_batch(
        self,
        motion: np.ndarray,
        velocity: np.ndarray | None = None,
        resolution: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Render ``(N, 18)`` motions with the integer pipeline."""
        m = clamp_motion(np.asarray(motion, dtype=np.float32).reshape(-1, NUM_DIMS))
        if velocity is None:
            v = np.zeros_like(m)
        else:
            v = np.asarray(velocity, dtype=np.float32).reshape(-1, NUM_DIMS)
        out = self.model.forward(
            m,
            v,
            resolution=resolution or self.resolution,
        )
        return {"image": out["image"].clamp(0, 1), "alpha": out["alpha"].clamp(0, 1)}

    def render_sequence(self, motion: np.ndarray, fps: float = 24.0) -> np.ndarray:
        motion = clamp_motion(np.asarray(motion, dtype=np.float32))
        velocity = velocity_from_motion(motion, fps)
        return self.render_batch(motion, velocity)["image"].cpu().numpy()
