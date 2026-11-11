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

    def render_sequence(self, motion: np.ndarray, fps: float = 24.0) -> np.ndarray:
        motion = clamp_motion(np.asarray(motion, dtype=np.float32))
        velocity = velocity_from_motion(motion, fps)
        frames = []
        for m, v in zip(motion, velocity):
            frames.append(self.render(m, v)["image"])
        return np.stack(frames)
