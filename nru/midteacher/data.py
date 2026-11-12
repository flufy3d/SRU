"""Paired grey-model / H3-whale-girl frame dataset for the B4.5 middle teacher.

The driver and target videos are assumed to be frame-aligned for the first
``num_frames`` frames (B2 recipe: 1 s grey reference -> 5 s H3 output, only the
first 1 s is aligned).  Frames are decoded once with imageio/imageio-ffmpeg and
kept in memory as uint8; no pyav dependency.

Each sample is the **centre** target frame plus a temporal stack of grey-model
frames around it (default 5 frames -> 15 channels):

    input  : (K*3, H, W)  K grey frames at t + [-2, -1, 0, 1, 2] * frame_gap
    target : (3, H, W)    whale-girl frame at t
    centre : (3, H, W)    grey frame at t (for diagnostics / optional residual)

``frame_gap`` is the optional inter-frame time step.  Neighbour indices are
clamped at the clip boundary, and the actual source indices are returned so a
caller can tell real temporal pairs from duplicated edge frames.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import imageio.v2 as iio
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

__all__ = [
    "PairedFrameDataset",
    "load_pair_caches",
    "make_pair_datasets",
    "read_video_frames",
]

DEFAULT_DRIVER = "data/teacher/b2/drivers/clip_000000_b1_closeup_1s.mp4"
DEFAULT_TARGET = "data/teacher/b2/proto_1s/proto_0.mp4"


def _as_pair(value: int | Sequence[int]) -> tuple[int, int]:
    if isinstance(value, (int, np.integer)):
        return int(value), int(value)
    if isinstance(value, Sequence) and len(value) == 2:
        return int(value[0]), int(value[1])
    raise ValueError(f"expected int or (h, w), got {value!r}")


def read_video_frames(path: str | Path, num_frames: int | None = None) -> tuple[np.ndarray, float]:
    """Decode the first ``num_frames`` frames as uint8 ``(T, H, W, 3)``.

    Returns ``(frames, fps)``.  The reader is closed explicitly so imageio-ffmpeg
    does not leave the child process running.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"video not found: {path}")
    reader = iio.get_reader(str(path), format="ffmpeg")
    try:
        meta = reader.get_meta_data()
        fps = float(meta.get("fps", 24.0) or 24.0)
        frames: list[np.ndarray] = []
        for index, frame in enumerate(reader):
            if num_frames is not None and index >= int(num_frames):
                break
            array = np.asarray(frame)
            if array.ndim == 2:
                array = np.stack([array, array, array], axis=-1)
            if array.shape[-1] == 4:
                array = array[..., :3]
            if array.ndim != 3 or array.shape[-1] != 3:
                raise ValueError(f"{path}: frame {index} has unsupported shape {array.shape}")
            frames.append(np.ascontiguousarray(array.astype(np.uint8)))
    finally:
        reader.close()
    if not frames:
        raise ValueError(f"{path}: no frames decoded")
    shapes = {f.shape for f in frames}
    if len(shapes) != 1:
        raise ValueError(f"{path}: inconsistent frame shapes {sorted(shapes)}")
    return np.stack(frames, axis=0), fps


def load_pair_caches(
    driver: str | Path,
    target: str | Path,
    num_frames: int | None = None,
) -> dict[str, Any]:
    """Decode both videos once and return a cache dict shared by splits."""
    driver_frames, driver_fps = read_video_frames(driver, num_frames=num_frames)
    target_frames, target_fps = read_video_frames(target, num_frames=num_frames)
    if driver_frames.shape[1:] != target_frames.shape[1:]:
        raise ValueError(
            "driver/target resolution mismatch: "
            f"{driver_frames.shape[1:]} vs {target_frames.shape[1:]}"
        )
    if abs(driver_fps - target_fps) > 1e-3:
        raise ValueError(f"driver/target fps mismatch: {driver_fps} vs {target_fps}")
    count = min(len(driver_frames), len(target_frames))
    if num_frames is not None:
        count = min(count, int(num_frames))
    if count < 1:
        raise ValueError("no aligned frames")
    return {
        "driver": driver_frames[:count],
        "target": target_frames[:count],
        "fps": float(driver_fps),
        "num_frames": int(count),
        "height": int(driver_frames.shape[1]),
        "width": int(driver_frames.shape[2]),
        "driver_path": str(driver),
        "target_path": str(target),
    }


class PairedFrameDataset(Dataset):
    """Centre-frame samples from one aligned grey/whale video pair."""

    def __init__(
        self,
        driver: str | Path = DEFAULT_DRIVER,
        target: str | Path = DEFAULT_TARGET,
        *,
        num_frames: int | None = 24,
        input_frames: int = 5,
        frame_gap: int = 1,
        resolution: int | Sequence[int] = 512,
        split: str = "train",
        val_fraction: float = 1.0 / 6.0,
        val_mode: str = "tail",
        driver_frames: np.ndarray | None = None,
        target_frames: np.ndarray | None = None,
        fps: float | None = None,
        clip_id: str = "clip_000000",
    ) -> None:
        if input_frames < 1 or input_frames % 2 == 0:
            raise ValueError(f"input_frames must be a positive odd number, got {input_frames}")
        if frame_gap < 1:
            raise ValueError(f"frame_gap must be >= 1, got {frame_gap}")
        self.resolution = _as_pair(resolution)
        self.input_frames = int(input_frames)
        self.frame_gap = int(frame_gap)
        self.split = str(split)
        self.clip_id = str(clip_id)

        if driver_frames is None or target_frames is None:
            cache = load_pair_caches(driver, target, num_frames=num_frames)
            driver_frames = cache["driver"]
            target_frames = cache["target"]
            fps = cache["fps"]
        if driver_frames.shape[1:] != target_frames.shape[1:]:
            raise ValueError("driver/target frame shapes differ")
        if fps is None:
            fps = 24.0
        total = min(len(driver_frames), len(target_frames))
        if num_frames is not None:
            total = min(total, int(num_frames))
        if total < 1:
            raise ValueError("no aligned frames")
        self.driver_frames = driver_frames[:total]
        self.target_frames = target_frames[:total]
        self.fps = float(fps)
        self.num_frames = int(total)

        frames = np.arange(self.num_frames, dtype=np.int64)
        if self.split == "all":
            indices = frames
        elif self.split in ("train", "val"):
            fraction = float(np.clip(val_fraction, 0.0, 0.95))
            if fraction <= 0.0:
                train_idx, val_idx = frames, frames[:0]
            else:
                if val_mode == "tail":
                    n_val = max(1, int(round(self.num_frames * fraction)))
                    n_val = min(n_val, self.num_frames - 1)
                    val_idx = frames[-n_val:]
                    train_idx = frames[:-n_val]
                elif val_mode == "stride":
                    step = max(2, int(round(1.0 / fraction)))
                    val_idx = frames[::step]
                    mask = np.ones(self.num_frames, dtype=bool)
                    mask[val_idx] = False
                    train_idx = frames[mask]
                else:
                    raise ValueError(f"unknown val_mode {val_mode!r}")
            indices = train_idx if self.split == "train" else val_idx
        else:
            raise ValueError(f"split must be train/val/all, got {self.split!r}")
        if len(indices) == 0:
            raise ValueError(f"split {self.split!r} is empty (num_frames={self.num_frames})")
        self.indices = np.asarray(indices, dtype=np.int64)

    # -- helpers ---------------------------------------------------------
    @property
    def input_channels(self) -> int:
        return 3 * self.input_frames

    def _frame_tensor(self, frame: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(np.ascontiguousarray(frame)).permute(2, 0, 1).float() / 255.0
        if (tensor.shape[1], tensor.shape[2]) != self.resolution:
            tensor = F.interpolate(
                tensor.unsqueeze(0),
                size=self.resolution,
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )[0]
        return tensor

    def temporal_offsets(self) -> torch.Tensor:
        """Offsets of the stacked frames relative to the centre, in seconds."""
        half = self.input_frames // 2
        return torch.arange(-half, half + 1, dtype=torch.float32) * (self.frame_gap / self.fps)

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, index: int) -> dict[str, Any]:
        centre = int(self.indices[int(index)])
        half = self.input_frames // 2
        source_indices = np.clip(
            centre + np.arange(-half, half + 1, dtype=np.int64) * self.frame_gap,
            0,
            self.num_frames - 1,
        )
        grey = torch.cat(
            [self._frame_tensor(self.driver_frames[int(i)]) for i in source_indices], dim=0
        )
        target = self._frame_tensor(self.target_frames[centre])
        centre_grey = self._frame_tensor(self.driver_frames[centre])
        return {
            "input": grey,
            "target": target,
            "centre_grey": centre_grey,
            "frame": centre,
            "frames": torch.from_numpy(source_indices),
            "dt": float(self.frame_gap / self.fps),
            "clip_id": self.clip_id,
        }

    def summary(self) -> dict[str, Any]:
        return {
            "clip_id": self.clip_id,
            "split": self.split,
            "num_frames": self.num_frames,
            "frames_used": len(self),
            "input_frames": self.input_frames,
            "input_channels": self.input_channels,
            "frame_gap": self.frame_gap,
            "fps": self.fps,
            "resolution": list(self.resolution),
            "native_resolution": [int(self.driver_frames.shape[1]), int(self.driver_frames.shape[2])],
        }


def make_pair_datasets(
    driver: str | Path = DEFAULT_DRIVER,
    target: str | Path = DEFAULT_TARGET,
    *,
    num_frames: int | None = 24,
    input_frames: int = 5,
    frame_gap: int = 1,
    resolution: int | Sequence[int] = 512,
    val_fraction: float = 1.0 / 6.0,
    val_mode: str = "tail",
    clip_id: str = "clip_000000",
) -> tuple[PairedFrameDataset, PairedFrameDataset, dict[str, Any]]:
    """Build train/val datasets that share one decoded frame cache."""
    cache = load_pair_caches(driver, target, num_frames=num_frames)
    common = dict(
        num_frames=num_frames,
        input_frames=input_frames,
        frame_gap=frame_gap,
        resolution=resolution,
        val_fraction=val_fraction,
        val_mode=val_mode,
        driver_frames=cache["driver"],
        target_frames=cache["target"],
        fps=cache["fps"],
        clip_id=clip_id,
    )
    train = PairedFrameDataset(split="train", **common)
    val = PairedFrameDataset(split="val", **common)
    return train, val, cache
