"""Base Family v2 dataset wrapper.

Wraps :class:`nru.data.dataset.ClipDataset` (frames/masks/regions/motion) and
adds the new per-clip arrays:

* ``control.npz``  -- base geometry buffers + camera/control7 metadata;
* ``residual.npz`` -- optional residual LDI layers;
* ``part_masks.npy`` (or ``part_masks`` inside an npz) -- automatic segmentation.

The on-disk convention is ``(T, ...)`` for per-clip arrays; this wrapper indexes
the frame and converts arrays to torch tensors.  Missing optional files are
reported via ``has_control`` / ``has_residual`` / ``has_part_masks`` flags and
empty dicts, so a dataset can be built before A/B finish their assets.

Public sample keys (in addition to ``ClipDataset``):

``base``       dict of tensors (depth/normal/uv/part/alpha/visibility/landmark)
``residual``   dict of tensors (depth/alpha/normal/uv/part/feature)
``part_masks`` ``(32,H,W)`` float tensor or absent
``control7``   ``(7,)`` float tensor
``control_mask`` ``(7,)`` uint8 tensor
``camera``     dict of numpy arrays / scalars (no batch dimension)
``has_control`` / ``has_residual`` / ``has_part_masks``
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from .dataset import ClipDataset

__all__ = ["BaseFamilyDataset"]

CONTROL7_NAMES = (
    "head_yaw",
    "head_pitch",
    "head_roll",
    "eye_blink_l",
    "eye_blink_r",
    "mouth_open",
    "mouth_smile",
)

_BASE_KEYS = ("depth", "normal", "uv", "part", "alpha", "visibility", "landmark")
_RESIDUAL_KEYS = ("depth", "alpha", "normal", "uv", "part", "feature")


def _to_tensor(array: np.ndarray, dtype: torch.dtype | None = None) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(array))
    if dtype is not None:
        t = t.to(dtype)
    return t


def _as_frame_index(value, frame_index: int) -> Any:
    """Index a (T, ...) array at ``frame_index``; leave scalars alone."""
    if isinstance(value, np.ndarray) and value.ndim >= 1 and value.shape[0] > frame_index:
        return value[frame_index]
    return value


def _load_npz(path: Path) -> dict[str, np.ndarray] | None:
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as data:
        return {k: np.asarray(data[k]) for k in data.files}


class BaseFamilyDataset(Dataset):
    """Frame-level Base Family dataset with geometry/residual sidecars."""

    def __init__(
        self,
        root: str | Path,
        split: str | None = None,
        resolution: int | Sequence[int] = 512,
        load_mask: bool = True,
        load_control: bool = True,
        load_residual: bool = True,
        load_part_masks: bool = False,
        clip_ids: Sequence[str] | None = None,
    ) -> None:
        self.root = Path(root)
        self.base = ClipDataset(
            self.root,
            split=split,
            resolution=resolution,
            load_mask=load_mask,
            clip_ids=clip_ids,
        )
        self.split = split
        self.resolution = self.base.resolution
        self.load_control = bool(load_control)
        self.load_residual = bool(load_residual)
        self.load_part_masks = bool(load_part_masks)
        self.clips = self.base.clips
        self.index = self.base.index
        self._control_cache: dict[str, dict[str, np.ndarray] | None] = {}
        self._residual_cache: dict[str, dict[str, np.ndarray] | None] = {}
        self._part_cache: dict[str, np.ndarray | None] = {}
        self.has_control = False
        self.has_residual = False
        self.has_part_masks = False
        for clip in self.clips:
            control = self._control(clip.path)
            residual = self._residual(clip.path)
            parts = self._part_masks(clip.path)
            self.has_control |= control is not None
            self.has_residual |= residual is not None
            self.has_part_masks |= parts is not None

    # -- caches ----------------------------------------------------------
    def _control(self, clip_path: Path) -> dict[str, np.ndarray] | None:
        key = str(clip_path)
        if key not in self._control_cache:
            self._control_cache[key] = _load_npz(clip_path / "control.npz")
        return self._control_cache[key]

    def _residual(self, clip_path: Path) -> dict[str, np.ndarray] | None:
        key = str(clip_path)
        if key not in self._residual_cache:
            self._residual_cache[key] = _load_npz(clip_path / "residual.npz")
        return self._residual_cache[key]

    def _part_masks(self, clip_path: Path) -> np.ndarray | None:
        key = str(clip_path)
        if key in self._part_cache:
            return self._part_cache[key]
        path = clip_path / "part_masks.npy"
        value: np.ndarray | None = None
        if path.is_file():
            value = np.load(path, allow_pickle=False)
        else:
            npz = _load_npz(clip_path / "part_masks.npz")
            if npz is not None:
                value = npz.get("part_masks")
        self._part_cache[key] = value
        return value

    # -- metadata --------------------------------------------------------
    def __len__(self) -> int:
        return len(self.index)

    @property
    def clip_ids(self) -> list[str]:
        return self.base.clip_ids

    def summary(self) -> dict:
        info = self.base.summary()
        info.update(
            {
                "has_control": bool(self.has_control),
                "has_residual": bool(self.has_residual),
                "has_part_masks": bool(self.has_part_masks),
                "control7_names": list(CONTROL7_NAMES),
            }
        )
        return info

    def find_sample(self, clip_id: str, frame: int) -> int:
        return self.base.find_sample(clip_id, frame)

    # -- sample ----------------------------------------------------------
    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.base[index]
        clip_index, frame_index = self.index[index]
        clip = self.clips[clip_index]
        clip_path = clip.path

        # 7D control: prefer control.npz, then params.npz, else zeros.
        control_data = self._control(clip_path) if self.load_control else None
        control7 = np.zeros(7, dtype=np.float32)
        control_mask = np.zeros(7, dtype=np.uint8)
        if control_data is not None and "control7" in control_data:
            control7 = np.asarray(_as_frame_index(control_data["control7"], frame_index), dtype=np.float32)
            control_mask[:] = 1
        else:
            with np.load(clip_path / "params.npz", allow_pickle=False) as params:
                if "control7" in params:
                    control7 = np.asarray(params["control7"][frame_index], dtype=np.float32)
                    control_mask[:] = 1
        if control_data is not None and "control_mask" in control_data:
            control_mask = np.asarray(
                _as_frame_index(control_data["control_mask"], frame_index), dtype=np.uint8
            )
        sample["control7"] = torch.from_numpy(control7.reshape(-1))
        sample["control_mask"] = torch.from_numpy(control_mask.reshape(-1))

        # Camera: control.npz may store a JSON string or per-frame arrays.
        camera: dict[str, Any] = {}
        if control_data is not None:
            camera = self._camera_from_control(control_data, frame_index)
        if not camera:
            camera_path = clip_path / "camera.json"
            if camera_path.is_file():
                camera = json.loads(camera_path.read_text(encoding="utf-8"))
        sample["camera"] = camera

        base_buffers: dict[str, torch.Tensor] = {}
        if control_data is not None:
            for key in _BASE_KEYS:
                if key in control_data:
                    base_buffers[key] = _to_tensor(_as_frame_index(control_data[key], frame_index))
        sample["base"] = base_buffers
        sample["has_control"] = bool(base_buffers)

        residual: dict[str, torch.Tensor] = {}
        residual_data = self._residual(clip_path) if self.load_residual else None
        if residual_data is not None:
            for key in _RESIDUAL_KEYS:
                if key in residual_data:
                    residual[key] = _to_tensor(_as_frame_index(residual_data[key], frame_index))
        sample["residual"] = residual
        sample["has_residual"] = bool(residual)

        part_masks = self._part_masks(clip_path) if self.load_part_masks else None
        if part_masks is not None:
            sample["part_masks"] = _to_tensor(_as_frame_index(part_masks, frame_index))
            sample["has_part_masks"] = True
        else:
            sample["has_part_masks"] = False

        return sample

    @staticmethod
    def _camera_from_control(
        control_data: Mapping[str, np.ndarray], frame_index: int
    ) -> dict[str, Any]:
        camera: dict[str, Any] = {}
        raw = control_data.get("camera_json")
        if raw is not None:
            value = raw.item() if isinstance(raw, np.ndarray) and raw.ndim == 0 else raw
            if isinstance(value, bytes):
                value = value.decode("utf-8")
            if isinstance(value, str):
                try:
                    camera.update(json.loads(value))
                except json.JSONDecodeError:
                    pass
        for key in ("R_wc", "t_wc", "fx", "fy", "cx", "cy", "near", "far"):
            if key in control_data:
                value = _as_frame_index(control_data[key], frame_index)
                camera[key] = value.tolist() if isinstance(value, np.ndarray) else value
        return camera
