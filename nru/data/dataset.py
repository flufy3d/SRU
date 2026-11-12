"""Deterministic datasets for NRU.

Public API
----------
``ClipDataset``
    Scan ``root/**/clip_*/meta.json`` (or a manifest) and index every frame.
    Each sample is a dict with ``image``, ``mask``, ``motion``, ``velocity``,
    ``clip_id``, ``frame``, ``index``, ``has_mask``, ``regions`` and
    ``has_regions``.  ``regions`` is a float32 ``(5, 4)`` tensor of normalised
    ``[x0, y0, x1, y1]`` boxes in the order ``nru.regions.REGION_NAMES``
    (head, face, eye_l, eye_r, mouth) read from the optional per-clip
    ``regions.npz``; clips without that file get zeros and
    ``has_regions = False``.

``FrameDataset``
    A fixed subset of frames from one or more clips (used for the 20-frame
    overfit acceptance test).

``SyntheticDataset``
    A fully deterministic procedural dataset used when real Blender data is
    not available yet.  It produces the same sample contract.

All ordering is sorted by clip id / frame number, and DataLoader shuffling uses
an explicitly seeded generator (see ``build_dataloader``).
"""

from __future__ import annotations

import json
import math
import random
import warnings
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from ..motion import NUM_DIMS, velocity_from_motion
from ..regions import NUM_REGIONS, load_regions_file
from ..sampling import generate_motion, make_plan

__all__ = [
    "ClipDataset",
    "FrameDataset",
    "SyntheticDataset",
    "build_dataloader",
    "discover_clips",
]

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
KNOWN_SPLITS = ("train", "val", "combo_test", "mocap_test", "test", "overfit20")


def _as_pair(value: int | Sequence[int]) -> tuple[int, int]:
    if isinstance(value, (int, np.integer)):
        return int(value), int(value)
    if isinstance(value, Sequence) and len(value) == 2:
        return int(value[0]), int(value[1])
    raise ValueError(f"expected int or (h, w), got {value!r}")


def _numeric_key(path: Path) -> tuple[int, str]:
    try:
        return int(path.stem), path.name
    except ValueError:
        return 2**31 - 1, path.name


def _infer_split(meta: dict, relative_parts: Sequence[str], root_name: str) -> str | None:
    # The directory layout (data/pool/<split>/<clip>) is authoritative when it
    # names a known split; a few early Blender packages have meta.json with
    # ``"split": "train"`` even inside combo_test, so prefer the path.
    for part in relative_parts:
        if part in KNOWN_SPLITS:
            return part
    if root_name in KNOWN_SPLITS:
        return root_name
    if isinstance(meta.get("split"), str) and meta["split"]:
        return meta["split"]
    return None


def _load_pil(path: Path, size: tuple[int, int], mode: str, resample) -> np.ndarray:
    with Image.open(path) as image:
        image = image.convert(mode)
        if image.size != (size[1], size[0]):  # PIL is (W, H)
            image = image.resize((size[1], size[0]), resample)
        array = np.asarray(image, dtype=np.float32) / 255.0
    return np.ascontiguousarray(array)


@dataclass
class ClipEntry:
    clip_id: str
    path: Path
    meta: dict
    motion: np.ndarray
    velocity: np.ndarray
    frame_ids: np.ndarray
    frame_files: list[Path]
    mask_files: list[Path] | None
    split: str | None
    # (T, 5, 4) float32 boxes from regions.npz, or None when the clip has none.
    regions: np.ndarray | None = None

    @property
    def num_frames(self) -> int:
        return len(self.frame_files)

    @property
    def has_regions(self) -> bool:
        return self.regions is not None

    @property
    def has_mask(self) -> bool:
        return self.mask_files is not None


def _read_params(
    clip_dir: Path, motion: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    params_path = clip_dir / "params.npz"
    if not params_path.exists():
        raise FileNotFoundError(params_path)
    with np.load(params_path, allow_pickle=False) as data:
        if "motion" not in data:
            raise ValueError(f"{params_path}: missing 'motion'")
        motion = np.asarray(data["motion"], dtype=np.float32)
        velocity = np.asarray(data["velocity"], dtype=np.float32) if "velocity" in data else None
        frames = np.asarray(data["frame"]) if "frame" in data else None
    if motion.ndim != 2 or motion.shape[1] != NUM_DIMS:
        raise ValueError(f"{params_path}: motion must be (T,{NUM_DIMS}), got {motion.shape}")
    if not np.isfinite(motion).all():
        raise ValueError(f"{params_path}: motion contains NaN/Inf")
    if frames is None:
        frames = np.arange(len(motion), dtype=np.int32)
    frames = np.asarray(frames).astype(np.int64).reshape(-1)
    if velocity is None or velocity.shape != motion.shape:
        # The spec stores velocity; recompute if an old/incomplete clip lacks it.
        velocity = velocity_from_motion(motion)
    if not np.isfinite(velocity).all():
        raise ValueError(f"{params_path}: velocity contains NaN/Inf")
    return motion, velocity, frames


def _build_entry(
    clip_dir: Path,
    meta: dict,
    root: Path,
    split: str | None,
    require_frames: bool = True,
) -> ClipEntry | None:
    frames_dir = clip_dir / "frames"
    frame_files = (
        sorted(
            [p for p in frames_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS],
            key=_numeric_key,
        )
        if frames_dir.is_dir()
        else []
    )
    if require_frames and not frame_files:
        warnings.warn(f"skipping clip without frames: {clip_dir}")
        return None

    motion, velocity, frame_ids = _read_params(clip_dir)
    if len(frame_ids) != len(motion):
        raise ValueError(f"{clip_dir}: frame array length {len(frame_ids)} != motion {len(motion)}")
    if frame_files and len(frame_files) != len(motion):
        raise ValueError(
            f"{clip_dir}: {len(frame_files)} frame files != {len(motion)} motion rows"
            " (data-format-v0 requires exact frame alignment)"
        )

    masks_dir = clip_dir / "masks"
    mask_files: list[Path] | None = None
    if masks_dir.is_dir():
        by_stem = {
            p.stem: p
            for p in sorted(masks_dir.iterdir(), key=_numeric_key)
            if p.suffix.lower() in IMAGE_EXTENSIONS
        }
        candidate = [by_stem.get(p.stem) for p in frame_files]
        if frame_files and all(c is not None for c in candidate):
            mask_files = [p for p in candidate if p is not None]
        elif by_stem:
            warnings.warn(f"{clip_dir}: masks do not align with frames; ignoring masks")

    regions: np.ndarray | None = None
    regions_path = clip_dir / "regions.npz"
    if regions_path.exists():
        try:
            regions = load_regions_file(regions_path, num_frames=len(motion))
        except (ValueError, OSError, KeyError) as exc:
            warnings.warn(f"{clip_dir}: ignoring regions.npz ({exc})")
            regions = None

    clip_id = meta.get("clip_id")
    if not isinstance(clip_id, str) or not clip_id:
        try:
            clip_id = clip_dir.relative_to(root).as_posix()
        except ValueError:
            clip_id = clip_dir.name
    if "/" not in clip_id and split:
        clip_id = f"{split}/{clip_id}"

    return ClipEntry(
        clip_id=clip_id,
        path=clip_dir,
        meta=meta,
        motion=motion,
        velocity=velocity,
        frame_ids=frame_ids,
        frame_files=frame_files,
        mask_files=mask_files,
        split=split,
        regions=regions,
    )


def _manifest_clip_ids(root: Path, split: str | None) -> list[str]:
    candidates: list[Path] = []
    for folder in (root / "manifests", root.parent / "manifests"):
        if folder.is_dir():
            candidates.extend(sorted(folder.glob("*.json")))
    if root.is_dir():
        candidates.extend(sorted(root.glob("*manifest*.json")))
        candidates.extend(sorted(root.glob("manifest*.json")))
    ids: list[str] = []
    seen: set[str] = set()
    for path in candidates:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict) or "clips" not in payload:
            continue
        name = str(payload.get("name", "")) + " " + str(payload.get("split", ""))
        if split and split not in name and payload.get("split") not in (None, split):
            continue
        for item in payload.get("clips", []):
            clip_id = item.get("clip_id") if isinstance(item, dict) else None
            if isinstance(clip_id, str) and clip_id not in seen:
                seen.add(clip_id)
                ids.append(clip_id)
    return sorted(ids)


def discover_clips(
    root: str | Path,
    split: str | None = None,
    clip_ids: Sequence[str] | None = None,
) -> list[ClipEntry]:
    """Find clips by scanning ``meta.json`` (falling back to manifests)."""
    root = Path(root)
    if not root.exists():
        return []
    wanted = set(clip_ids) if clip_ids is not None else None
    entries: list[ClipEntry] = []

    meta_paths = sorted(root.rglob("meta.json"), key=lambda p: p.as_posix())
    root_name = root.name
    seen_dirs: set[Path] = set()
    for meta_path in meta_paths:
        clip_dir = meta_path.parent
        if not (clip_dir / "params.npz").exists():
            continue
        seen_dirs.add(clip_dir)
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            warnings.warn(f"skipping unreadable meta {meta_path}: {exc}")
            continue
        if not isinstance(meta, dict):
            continue
        try:
            rel = clip_dir.relative_to(root)
            rel_parts = rel.parts
        except ValueError:
            rel_parts = (clip_dir.name,)
        clip_split = _infer_split(meta, rel_parts, root_name)
        if split is not None and clip_split != split:
            continue
        clip_id = meta.get("clip_id") or (rel_parts and "/".join(rel_parts)) or clip_dir.name
        if wanted is not None and clip_id not in wanted and clip_dir.name not in wanted:
            continue
        try:
            entry = _build_entry(clip_dir, meta, root, clip_split)
        except (ValueError, OSError, KeyError) as exc:
            warnings.warn(f"skipping clip {clip_dir}: {exc}")
            continue
        if entry is not None:
            entries.append(entry)

    # Fallback for in-progress packages: a clip directory that already has
    # params.npz + frames/ but no meta.json yet is still readable.  This keeps
    # training unblocked while the Blender pipeline is writing clips.
    for params_path in sorted(root.rglob("params.npz"), key=lambda p: p.as_posix()):
        clip_dir = params_path.parent
        if clip_dir in seen_dirs:
            continue
        if not (clip_dir / "frames").is_dir():
            continue
        try:
            rel = clip_dir.relative_to(root)
            rel_parts = rel.parts
        except ValueError:
            rel_parts = (clip_dir.name,)
        clip_split = _infer_split({}, rel_parts, root_name)
        if split is not None and clip_split != split:
            continue
        clip_id = "/".join(rel_parts) if rel_parts else clip_dir.name
        if wanted is not None and clip_id not in wanted and clip_dir.name not in wanted:
            continue
        meta = {
            "clip_id": clip_id,
            "split": clip_split,
            "fps": 24,
            "num_frames": None,
            "synthetic_meta": True,
        }
        try:
            entry = _build_entry(clip_dir, meta, root, clip_split)
        except (ValueError, OSError, KeyError) as exc:
            warnings.warn(f"skipping in-progress clip {clip_dir}: {exc}")
            continue
        if entry is not None:
            entries.append(entry)

    if not entries:
        # Manifest fallback: the manifest lists clip ids relative to the data root.
        for clip_id in _manifest_clip_ids(root, split):
            if wanted is not None and clip_id not in wanted:
                continue
            clip_dir = root / clip_id
            if not (clip_dir / "meta.json").exists():
                continue
            try:
                meta = json.loads((clip_dir / "meta.json").read_text(encoding="utf-8"))
                entry = _build_entry(clip_dir, meta, root, split)
            except (ValueError, OSError, KeyError, json.JSONDecodeError) as exc:
                warnings.warn(f"skipping manifest clip {clip_dir}: {exc}")
                continue
            if entry is not None:
                entries.append(entry)

    entries.sort(key=lambda e: e.clip_id)
    # Deduplicate (a manifest and a scan may point at the same directory).
    unique: list[ClipEntry] = []
    seen_paths: set[Path] = set()
    for entry in entries:
        if entry.path in seen_paths:
            continue
        seen_paths.add(entry.path)
        unique.append(entry)
    return unique


class ClipDataset(Dataset):
    """Frame-level dataset over clip directories."""

    def __init__(
        self,
        root: str | Path,
        split: str | None = None,
        resolution: int | Sequence[int] = 256,
        load_mask: bool = True,
        clip_ids: Sequence[str] | None = None,
        entries: Sequence[ClipEntry] | None = None,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.resolution = _as_pair(resolution)
        self.load_mask = bool(load_mask)
        if entries is None:
            self.clips = discover_clips(self.root, split=split, clip_ids=clip_ids)
        else:
            self.clips = list(entries)
            if clip_ids is not None:
                wanted = set(clip_ids)
                self.clips = [
                    clip for clip in self.clips if clip.clip_id in wanted or clip.path.name in wanted
                ]
            self.clips.sort(key=lambda clip: clip.clip_id)
        self.index: list[tuple[int, int]] = []
        for clip_index, clip in enumerate(self.clips):
            for frame_index in range(clip.num_frames):
                self.index.append((clip_index, frame_index))
        self.has_masks = bool(self.load_mask) and any(clip.has_mask for clip in self.clips)
        self.has_mask = self.has_masks
        self.has_regions = any(clip.has_regions for clip in self.clips)

    # -- metadata --------------------------------------------------------
    @property
    def clip_ids(self) -> list[str]:
        return [clip.clip_id for clip in self.clips]

    def __len__(self) -> int:
        return len(self.index)

    def summary(self) -> dict:
        return {
            "root": str(self.root),
            "split": self.split,
            "clips": len(self.clips),
            "frames": len(self.index),
            "resolution": list(self.resolution),
            "has_masks": self.has_masks,
            "clips_with_regions": sum(1 for clip in self.clips if clip.has_regions),
        }

    def find_sample(self, clip_id: str, frame: int) -> int:
        """Global dataset index of ``(clip_id, frame id)``."""
        for clip_index, clip in enumerate(self.clips):
            if clip.clip_id != clip_id:
                continue
            matches = np.nonzero(clip.frame_ids == int(frame))[0]
            if len(matches) == 0:
                raise KeyError(f"{clip_id}: no frame {frame}")
            return self.index.index((clip_index, int(matches[0])))
        raise KeyError(f"unknown clip_id {clip_id!r}")

    # -- sample ----------------------------------------------------------
    def __getitem__(self, index: int) -> dict[str, Any]:
        clip_index, frame_index = self.index[index]
        clip = self.clips[clip_index]
        height, width = self.resolution

        image = _load_pil(
            clip.frame_files[frame_index],
            (height, width),
            "RGB",
            Image.Resampling.BILINEAR,
        )
        image = torch.from_numpy(np.transpose(image, (2, 0, 1))).float()

        has_mask = bool(self.load_mask and clip.has_mask)
        if has_mask:
            mask = _load_pil(
                clip.mask_files[frame_index],  # type: ignore[index]
                (height, width),
                "L",
                Image.Resampling.NEAREST,
            )
            mask = torch.from_numpy(mask[None]).float()
        else:
            mask = torch.ones(1, height, width, dtype=torch.float32)

        has_regions = clip.regions is not None
        if has_regions:
            regions = torch.from_numpy(
                np.array(clip.regions[frame_index], dtype=np.float32, copy=True)  # type: ignore[index]
            )
        else:
            regions = torch.zeros(NUM_REGIONS, 4, dtype=torch.float32)

        return {
            "image": image,
            "mask": mask,
            "motion": torch.from_numpy(np.array(clip.motion[frame_index], dtype=np.float32, copy=True)),
            "velocity": torch.from_numpy(np.array(clip.velocity[frame_index], dtype=np.float32, copy=True)),
            "clip_id": clip.clip_id,
            "frame": int(clip.frame_ids[frame_index]),
            "index": int(index),
            "has_mask": has_mask,
            "regions": regions,
            "has_regions": has_regions,
        }


class FrameDataset(Dataset):
    """A deterministic subset of frames from one or more clips."""

    def __init__(
        self,
        root: str | Path | None = None,
        split: str | None = None,
        resolution: int | Sequence[int] = 256,
        load_mask: bool = True,
        num_frames: int = 20,
        frames: Sequence[int] | Sequence[tuple[str, int]] | None = None,
        clip_ids: Sequence[str] | None = None,
        base: ClipDataset | None = None,
    ) -> None:
        self.base = base or ClipDataset(
            root, split=split, resolution=resolution, load_mask=load_mask, clip_ids=clip_ids
        )
        if len(self.base) == 0:
            raise ValueError(f"FrameDataset: no frames under {self.base.root} (split={split})")
        self.num_frames = int(num_frames)

        if frames is None:
            count = max(1, min(int(num_frames), len(self.base)))
            if count == len(self.base):
                indices = list(range(len(self.base)))
            else:
                picks = np.linspace(0, len(self.base) - 1, count)
                indices = sorted({int(round(float(p))) for p in picks})
        elif frames and isinstance(frames[0], (int, np.integer)):
            indices = sorted({int(i) for i in frames})  # type: ignore[arg-type]
        else:
            indices = sorted(
                {self.base.find_sample(str(clip_id), int(frame)) for clip_id, frame in frames}  # type: ignore[misc]
            )
        if not indices:
            raise ValueError("FrameDataset: empty frame selection")
        for i in indices:
            if not 0 <= i < len(self.base):
                raise IndexError(f"FrameDataset: frame index {i} out of range [0, {len(self.base)})")
        self.indices = indices

    @property
    def clip_ids(self) -> list[str]:
        return self.base.clip_ids

    @property
    def has_masks(self) -> bool:
        return self.base.has_masks

    @property
    def has_mask(self) -> bool:
        return self.base.has_masks

    @property
    def has_regions(self) -> bool:
        return bool(getattr(self.base, "has_regions", False))

    @property
    def resolution(self) -> tuple[int, int]:
        return self.base.resolution

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.base[self.indices[index]]

    def summary(self) -> dict:
        info = self.base.summary()
        info.update({"frames_selected": len(self.indices), "indices": self.indices[:64]})
        return info


# ---------------------------------------------------------------------------
# Synthetic fallback
# ---------------------------------------------------------------------------


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _synthetic_frame(
    motion: np.ndarray,
    resolution: tuple[int, int],
    palette: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    height, width = resolution
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    x = xs / max(width - 1, 1)
    y = ys / max(height - 1, 1)

    # Smooth background: two gradients plus a low-frequency wave.
    wave = 0.5 + 0.5 * np.sin(
        2.0 * math.pi * (palette["fx"] * x + palette["fy"] * y) + palette["phase"]
    )
    bg = np.asarray(palette["bg"], dtype=np.float32)
    scene = np.empty((height, width, 3), dtype=np.float32)
    scene[..., 0] = bg[0] + 0.13 * (x - 0.5) + 0.07 * (y - 0.5) + 0.05 * wave
    scene[..., 1] = bg[1] + 0.10 * (y - 0.5) - 0.04 * (x - 0.5) + 0.04 * wave
    scene[..., 2] = bg[2] + 0.09 * (x - 0.5) + 0.05 * (y - 0.5) + 0.03 * wave
    radius2 = (x - 0.5) ** 2 + (y - 0.5) ** 2
    scene *= (1.0 - 0.18 * radius2)[..., None]

    # Static soft ellipse ("character").
    cx = 0.5 + 0.03 * palette["cx"]
    cy = 0.55
    rx = 0.30
    ry = 0.36
    distance = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2
    alpha = _smoothstep(1.25, 0.75, distance).astype(np.float32)

    char = np.empty_like(scene)
    char[:] = np.asarray(palette["char"], dtype=np.float32)
    # Soft shading inside the character gives the table some spatial structure.
    char *= (1.0 + 0.10 * ((y - cy) / ry))[..., None]
    # A darker soft band across the lower face (mouth area).
    mouth_region = np.exp(-(((x - cx) / 0.12) ** 2 + ((y - 0.68) / 0.05) ** 2))
    char *= (1.0 - 0.10 * mouth_region)[..., None]

    yaw = float(motion[0])
    pitch = float(motion[1])
    brow = float(motion[7])
    mouth_open = float(motion[9])
    smile = float(motion[10])
    frown = float(motion[11])
    orbit_y = float(motion[16])

    # Motion only changes smooth global colour / shading, which is exactly the
    # kind of low-frequency signal the FiLM + pixel decoder can fit.
    scene_scale = 1.0 + 0.12 * yaw + 0.05 * orbit_y
    scene = scene * scene_scale
    scene[..., 0] += 0.035 * pitch
    scene[..., 2] += 0.025 * mouth_open
    scene[..., 1] += 0.020 * smile
    scene[..., 0] -= 0.020 * frown

    char_scale = 1.0 + 0.16 * smile - 0.10 * frown + 0.06 * brow
    char = char * char_scale
    char[..., 0] += 0.045 * mouth_open
    char[..., 1] += 0.035 * mouth_open
    char[..., 2] -= 0.030 * mouth_open
    char[..., 1] += 0.030 * smile

    image = alpha[..., None] * char + (1.0 - alpha[..., None]) * scene
    return np.clip(image, 0.0, 1.0), np.clip(alpha, 0.0, 1.0)


class SyntheticDataset(Dataset):
    """Deterministic procedural clips (20-64 frames) with motion and mask."""

    def __init__(
        self,
        split: str = "train",
        resolution: int | Sequence[int] = 256,
        num_clips: int = 4,
        num_frames: int = 32,
        seed: int = 0,
        load_mask: bool = True,
    ) -> None:
        self.split = split
        self.resolution = _as_pair(resolution)
        self.load_mask = bool(load_mask)
        self.num_clips = max(1, int(num_clips))
        self.num_frames = int(num_frames)
        if not 20 <= self.num_frames <= 64:
            raise ValueError(f"SyntheticDataset num_frames must be in [20, 64], got {self.num_frames}")
        split_offset = {"train": 0, "val": 100_000, "eval": 200_000, "overfit": 300_000}.get(split, 500_000)
        self.seed = int(seed) + split_offset
        self.has_masks = True
        self.has_mask = True

        self._clips: list[dict[str, Any]] = []
        for clip_index in range(self.num_clips):
            clip_seed = self.seed + clip_index * 1009
            clip_id = f"synthetic/{split}/clip_{clip_index:06d}"
            plan = make_plan(
                clip_id=clip_id,
                seed=clip_seed,
                split=split,
                num_frames=self.num_frames,
                fps=24,
            )
            motion = generate_motion(plan)
            velocity = velocity_from_motion(motion, fps=24)
            rng = np.random.default_rng(clip_seed + 17)
            palette = {
                "bg": rng.uniform(0.18, 0.42, size=3).tolist(),
                "char": rng.uniform(0.55, 0.85, size=3).tolist(),
                "fx": float(rng.uniform(0.5, 1.5)),
                "fy": float(rng.uniform(0.3, 1.2)),
                "phase": float(rng.uniform(0.0, 2.0 * math.pi)),
                "cx": float(rng.uniform(-1.0, 1.0)),
            }
            self._clips.append(
                {
                    "clip_id": clip_id,
                    "motion": motion,
                    "velocity": velocity,
                    "palette": palette,
                }
            )

    @property
    def clip_ids(self) -> list[str]:
        return [clip["clip_id"] for clip in self._clips]

    def __len__(self) -> int:
        return self.num_clips * self.num_frames

    def summary(self) -> dict:
        return {
            "root": "synthetic",
            "split": self.split,
            "clips": self.num_clips,
            "frames": len(self),
            "resolution": list(self.resolution),
            "has_masks": True,
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        if not 0 <= index < len(self):
            raise IndexError(index)
        clip_index, frame_index = divmod(int(index), self.num_frames)
        clip = self._clips[clip_index]
        image, alpha = _synthetic_frame(clip["motion"][frame_index], self.resolution, clip["palette"])
        if self.load_mask:
            mask = alpha
        else:
            mask = np.ones_like(alpha)
        return {
            "image": torch.from_numpy(np.transpose(image, (2, 0, 1))).float(),
            "mask": torch.from_numpy(mask[None]).float(),
            "motion": torch.from_numpy(np.array(clip["motion"][frame_index], dtype=np.float32)),
            "velocity": torch.from_numpy(np.array(clip["velocity"][frame_index], dtype=np.float32)),
            "clip_id": clip["clip_id"],
            "frame": int(frame_index),
            "index": int(index),
            "has_mask": bool(self.load_mask),
            "regions": torch.zeros(NUM_REGIONS, 4, dtype=torch.float32),
            "has_regions": False,
        }


# ---------------------------------------------------------------------------
# DataLoader
# ---------------------------------------------------------------------------


def _worker_init(worker_id: int, base_seed: int) -> None:
    seed = int(base_seed) + int(worker_id)
    random.seed(seed)
    np.random.seed(seed & 0xFFFFFFFF)
    torch.manual_seed(seed)


def build_dataloader(
    dataset: Dataset,
    batch_size: int = 16,
    shuffle: bool = False,
    num_workers: int = 0,
    seed: int = 0,
    drop_last: bool = False,
    pin_memory: bool | None = None,
) -> DataLoader:
    """DataLoader with a seeded generator and worker_init_fn (deterministic)."""
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()
    kwargs: dict[str, Any] = {}
    if int(num_workers) > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        num_workers=int(num_workers),
        drop_last=bool(drop_last),
        generator=generator,
        worker_init_fn=partial(_worker_init, base_seed=int(seed)),
        pin_memory=bool(pin_memory),
        **kwargs,
    )
