"""Face-crop cache and dataset for the W2 18D label regressor.

The A1 grey-mannequin pool stores one 512x512 PNG per frame plus per-clip
``params.npz`` (18D Motion State) and ``regions.npz`` (head/face/eye/mouth
boxes).  Training only needs a square face crop, so this module pre-renders the
crops once to a JPEG cache and then feeds them from disk.

Crop geometry
-------------
``regions.npz`` box values are normalised ``[x0, y0, x1, y1]``.  The crop is a
square centred on the face box with ``pad`` extra on every side (0.30 = 30%),
then clamped to the image.  A square (not the raw aspect ratio) keeps the head
from being stretched and lets the H3 evaluator reuse the exact same crop code
with a MediaPipe landmark box.

Labels and camera
-----------------
The stored 18D labels contain real camera motion (``cam_orbit_x/y``,
``cam_distance``) that a tight face crop cannot observe independently from
head pose: the camera orbit rotates the face in the image exactly like a head
turn.  We therefore:

* train the expression dims (3..14) on every frame;
* train ``head_yaw`` only on frames with ``|cam_orbit_x| <= threshold`` and
  ``head_pitch`` only on frames with ``|cam_orbit_y| <= threshold``;
* always train ``head_roll`` (a camera orbit around a world-up axis does not
  change roll);
* keep the three camera dims at the constant 0 (the H3 target domain has a
  fixed camera, matching the W1 baseline convention).

The per-sample ``head_mask`` returned by the dataset encodes exactly that.
"""

from __future__ import annotations

import json
import math
import random
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import Dataset

from nru.data.dataset import ClipEntry, discover_clips
from nru.motion import DIM_INDEX, NUM_DIMS
from nru.regions import REGION_INDEX, box_is_valid

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CACHE_VERSION = "facecrop-v1"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Expression dims are 3..14 (blink, gaze, brow, mouth), camera dims 15..17.
EXPR_START = 3
EXPR_END = 15

# Motion State head scale used by ``nru.motion.arkit_to_motion``/Blender.
HEAD_YAW_SCALE = 30.0
HEAD_PITCH_SCALE = 20.0
# Camera orbit -> apparent image-space rotation (see nru.motion.motion_to_blender:
# azimuth = 20 * cam_orbit_x, elevation = 15 * cam_orbit_y).  A face crop sees
# head + camera, so the training target is the apparent pose, exactly like the
# W1 MediaPipe facial-transformation output.
CAM_AZIMUTH_SCALE = 20.0
CAM_ELEVATION_SCALE = 15.0
APPARENT_YAW_PER_CAM = CAM_AZIMUTH_SCALE / HEAD_YAW_SCALE  # 2/3
APPARENT_PITCH_PER_CAM = CAM_ELEVATION_SCALE / HEAD_PITCH_SCALE  # 0.75

__all__ = [
    "CACHE_VERSION",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "crop_box_pixels",
    "crop_from_regions",
    "crop_image",
    "crop_regions",
    "build_cache",
    "scan_clip_records",
    "ClipRecord",
    "make_clip_split",
    "load_clip_split",
    "FaceCropDataset",
    "head_mask_from_motion",
    "apparent_motion",
    "camera_compensate",
    "augment_image",
    "augment_batch",
    "normalize_uint8",
    "denormalize",
]


# ---------------------------------------------------------------------------
# Lightweight clip index
# ---------------------------------------------------------------------------

_KNOWN_SPLITS = ("train", "val", "combo_test", "mocap_test", "test", "overfit20")


@dataclass
class ClipRecord:
    """Minimal per-clip metadata: labels + cache directory name.

    Deliberately does not carry ``regions``/frame paths: DataLoader workers get
    a copy of the dataset on Windows spawn, and ``ClipEntry`` objects with the
    full ``(T, 5, 4)`` region arrays cost seconds of pickling per worker.
    """

    clip_id: str
    name: str
    num_frames: int
    motion: np.ndarray
    frame_ids: np.ndarray

    @property
    def path_name(self) -> str:
        return self.name


def _infer_split(relative_parts: Sequence[str], root_name: str, meta: dict) -> str | None:
    for part in relative_parts:
        if part in _KNOWN_SPLITS:
            return part
    if root_name in _KNOWN_SPLITS:
        return root_name
    if isinstance(meta.get("split"), str) and meta["split"]:
        return meta["split"]
    return None


def scan_clip_records(
    root: str | Path,
    split: str | None = None,
    clip_ids: Sequence[str] | None = None,
) -> list[ClipRecord]:
    """Scan ``root/**/meta.json`` and read ``params.npz`` only.

    The crop cache already contains the images, so ``regions.npz`` is not
    needed here.  Ordering matches :func:`nru.data.dataset.discover_clips`
    (sorted by ``clip_id``), which keeps cache paths and labels aligned.
    """
    from nru.motion import NUM_DIMS

    root = Path(root)
    if not root.exists():
        return []
    wanted = set(clip_ids) if clip_ids is not None else None
    records: list[ClipRecord] = []
    for meta_path in sorted(root.rglob("meta.json"), key=lambda path: path.as_posix()):
        clip_dir = meta_path.parent
        params_path = clip_dir / "params.npz"
        if not params_path.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        try:
            relative = clip_dir.relative_to(root)
            relative_parts = relative.parts
        except ValueError:
            relative_parts = (clip_dir.name,)
        clip_split = _infer_split(relative_parts, root.name, meta)
        if split is not None and clip_split != split:
            continue
        clip_id = meta.get("clip_id") or "/".join(relative_parts) or clip_dir.name
        if wanted is not None and clip_id not in wanted and clip_dir.name not in wanted:
            continue
        try:
            with np.load(params_path, allow_pickle=False) as data:
                motion = np.asarray(data["motion"], dtype=np.float32)
                frame_ids = (
                    np.asarray(data["frame"]).astype(np.int64)
                    if "frame" in data
                    else np.arange(len(motion), dtype=np.int64)
                )
        except (OSError, ValueError, KeyError):
            continue
        if motion.ndim != 2 or motion.shape[1] != NUM_DIMS or len(frame_ids) != len(motion):
            warnings.warn(f"skipping malformed params: {params_path}")
            continue
        records.append(
            ClipRecord(
                clip_id=str(clip_id),
                name=clip_dir.name,
                num_frames=int(len(motion)),
                motion=motion,
                frame_ids=np.asarray(frame_ids, dtype=np.int64),
            )
        )
    records.sort(key=lambda record: record.clip_id)
    return records


# ---------------------------------------------------------------------------
# Crop geometry
# ---------------------------------------------------------------------------


def crop_box_pixels(
    box: Sequence[float],
    width: int,
    height: int,
    pad: float = 0.30,
) -> tuple[float, float, float, float]:
    """Normalised box -> square pixel crop ``(x0, y0, x1, y1)``.

    The square side is ``max(box_w, box_h) * (1 + 2*pad)``.  The box centre is
    shifted so the square stays inside the image whenever it fits; very large
    squares are clamped to the image long side and centred.
    """
    x0, y0, x1, y1 = (float(v) for v in box)
    bw = max(x1 - x0, 0.0) * width
    bh = max(y1 - y0, 0.0) * height
    if bw <= 1e-6 or bh <= 1e-6:
        raise ValueError(f"empty crop box {box!r}")
    cx = 0.5 * (x0 + x1) * width
    cy = 0.5 * (y0 + y1) * height
    side = max(bw, bh) * (1.0 + 2.0 * float(pad))
    long_side = float(max(width, height))
    side = min(side, long_side)
    half = 0.5 * side
    if side <= width:
        cx = min(max(cx, half), width - half)
    else:
        cx = 0.5 * width
    if side <= height:
        cy = min(max(cy, half), height - half)
    else:
        cy = 0.5 * height
    return cx - half, cy - half, cx + half, cy + half


def crop_from_regions(
    regions: np.ndarray,
    width: int,
    height: int,
    pad: float = 0.30,
) -> tuple[float, float, float, float]:
    """Pick the best available region box and return its square pixel crop.

    Preference: face -> head -> full-image centre crop.  Reflected render
    regions can be empty for a few frames; the fallback keeps every frame
    usable.
    """
    for name in ("face", "head"):
        box = regions[REGION_INDEX[name]]
        if box_is_valid(box):
            return crop_box_pixels(box, width, height, pad=pad)
    side = 0.72 * min(width, height)
    cx, cy = 0.5 * width, 0.5 * height
    return cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2


def _pil_crop_resize(
    image: Image.Image,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    size: int,
    resample: Image.Resampling,
) -> Image.Image:
    width, height = image.size
    # PIL crop accepts float boxes; clamp to the image to avoid black borders.
    x0 = max(0.0, x0)
    y0 = max(0.0, y0)
    x1 = min(float(width), x1)
    y1 = min(float(height), y1)
    return image.crop((x0, y0, x1, y1)).resize((int(size), int(size)), resample)


def crop_image(
    image: Image.Image | np.ndarray,
    box: Sequence[float],
    pad: float = 0.30,
    size: int = 256,
    resample: Image.Resampling = Image.Resampling.BICUBIC,
) -> Image.Image:
    """Crop a single normalised box out of a PIL image / HWC uint8 array."""
    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image, dtype=np.uint8))
    x0, y0, x1, y1 = crop_box_pixels(box, image.size[0], image.size[1], pad=pad)
    return _pil_crop_resize(image, x0, y0, x1, y1, size, resample)


def crop_regions(
    image: Image.Image | np.ndarray,
    regions: np.ndarray,
    pad: float = 0.30,
    size: int = 256,
    resample: Image.Resampling = Image.Resampling.BICUBIC,
) -> Image.Image:
    """Crop a ``(5, 4)`` region row (face -> head -> centre fallback)."""
    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image, dtype=np.uint8))
    x0, y0, x1, y1 = crop_from_regions(regions, image.size[0], image.size[1], pad=pad)
    return _pil_crop_resize(image, x0, y0, x1, y1, size, resample)


# ---------------------------------------------------------------------------
# JPEG cache
# ---------------------------------------------------------------------------


def _cache_one_clip(task: tuple) -> tuple[str, int]:
    """Worker: render every frame of one clip into the crop cache."""
    clip_id, out_dir, frame_files, regions, pad, size, quality, max_frames = task
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    count = len(frame_files) if max_frames is None else min(len(frame_files), int(max_frames))
    for index in range(count):
        target = out_dir / f"{index:06d}.jpg"
        if target.exists():
            continue
        with Image.open(frame_files[index]) as image:
            image = image.convert("RGB")
            crop = crop_regions(image, regions[index], pad=pad, size=size)
        crop.save(target, quality=int(quality), subsampling=0)
        written += 1
    return clip_id, written


def build_cache(
    root: str | Path,
    split: str,
    cache_dir: str | Path,
    *,
    pad: float = 0.30,
    size: int = 256,
    quality: int = 95,
    workers: int = 8,
    overwrite: bool = False,
    max_clips: int | None = None,
    max_frames: int | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Render ``root/split/*/frames/*.png`` into a face-crop JPEG cache.

    Layout: ``cache_dir/<split>/<clip_dir_name>/<frame_index:06d>.jpg``.
    Existing frames are skipped, so an interrupted build can resume.
    """
    root = Path(root)
    cache_dir = Path(cache_dir)
    entries = discover_clips(root, split=split)
    if not entries:
        raise ValueError(f"no clips found under {root} (split={split})")
    if max_clips is not None:
        entries = entries[: int(max_clips)]
    out_split = cache_dir / split
    out_split.mkdir(parents=True, exist_ok=True)

    tasks: list[tuple] = []
    for entry in entries:
        if entry.regions is None:
            warnings.warn(f"{entry.clip_id}: no regions.npz, using centre crop fallback")
            regions = np.zeros((entry.num_frames, 5, 4), dtype=np.float32)
        else:
            regions = entry.regions
        tasks.append(
            (
                entry.clip_id,
                str(out_split / entry.path.name),
                [str(p) for p in entry.frame_files],
                np.asarray(regions, dtype=np.float32),
                float(pad),
                int(size),
                int(quality),
                max_frames,
            )
        )

    if overwrite:
        for _, out_dir, *_ in tasks:
            for path in Path(out_dir).glob("*.jpg"):
                path.unlink()

    total = 0
    if workers <= 1:
        for task in tasks:
            _, written = _cache_one_clip(task)
            total += written
            if verbose:
                print(f"[cache] {task[0]} +{written}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=int(workers)) as pool:
            futures = {pool.submit(_cache_one_clip, task): task[0] for task in tasks}
            for future in as_completed(futures):
                clip_id, written = future.result()
                total += written
                if verbose:
                    print(f"[cache] {clip_id} +{written}", flush=True)
    meta = {
        "version": CACHE_VERSION,
        "root": str(root),
        "split": split,
        "pad": float(pad),
        "size": int(size),
        "quality": int(quality),
        "clips": len(entries),
        "frames_written": int(total),
    }
    (out_split / "cache_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


# ---------------------------------------------------------------------------
# Clip-level split
# ---------------------------------------------------------------------------


def make_clip_split(
    entries: Sequence[ClipEntry],
    val_fraction: float = 0.05,
    seed: int = 0,
) -> dict[str, list[str]]:
    """Deterministic clip-level train/val split (never splits inside a clip)."""
    ids = sorted(entry.clip_id for entry in entries)
    if len(ids) < 2:
        raise ValueError("need at least two clips to make a train/val split")
    order = np.random.default_rng(int(seed)).permutation(len(ids))
    n_val = max(1, int(round(len(ids) * float(val_fraction))))
    n_val = min(n_val, len(ids) - 1)
    val = {ids[int(i)] for i in order[:n_val]}
    return {
        "train": [clip_id for clip_id in ids if clip_id not in val],
        "val": [clip_id for clip_id in ids if clip_id in val],
        "seed": int(seed),
        "val_fraction": float(val_fraction),
    }


def load_clip_split(
    path: str | Path,
    entries: Sequence[ClipEntry],
    val_fraction: float = 0.05,
    seed: int = 0,
) -> dict[str, list[str]]:
    """Load a split JSON, creating it when absent or stale."""
    path = Path(path)
    known = {entry.clip_id for entry in entries}
    if path.exists():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = None
        if isinstance(payload, dict) and "train" in payload and "val" in payload:
            split = {
                "train": [c for c in payload["train"] if c in known],
                "val": [c for c in payload["val"] if c in known],
                "seed": int(payload.get("seed", seed)),
                "val_fraction": float(payload.get("val_fraction", val_fraction)),
            }
            if split["train"] and split["val"]:
                return split
    split = make_clip_split(entries, val_fraction=val_fraction, seed=seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
    return split


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


def head_mask_from_motion(motion: np.ndarray, cam_threshold: float = 0.15) -> np.ndarray:
    """``(T, 3)`` float mask for yaw/pitch/roll supervision.

    Yaw is invalid when the camera azimuth is moving, pitch when the camera
    elevation is moving; roll stays valid because the orbit has no roll.
    """
    motion = np.asarray(motion, dtype=np.float32)
    mask = np.ones((len(motion), 3), dtype=np.float32)
    mask[:, 0] = (np.abs(motion[:, DIM_INDEX["cam_orbit_x"]]) <= float(cam_threshold)).astype(np.float32)
    mask[:, 1] = (np.abs(motion[:, DIM_INDEX["cam_orbit_y"]]) <= float(cam_threshold)).astype(np.float32)
    mask[:, 2] = 1.0
    return mask


def apparent_motion(motion: np.ndarray) -> np.ndarray:
    """Convert true head labels to the image-space (apparent) pose.

    ``apparent_yaw   = head_yaw   - (20/30) * cam_orbit_x``
    ``apparent_pitch = head_pitch - (15/20) * cam_orbit_y``

    This is the pose a face crop actually shows, and it matches the semantics of
    the W1 MediaPipe transform.  On fixed-camera H3 footage (camera = 0) it is
    identical to the true head pose.  Roll is unchanged (the orbit has no roll).
    """
    out = np.array(motion, dtype=np.float32, copy=True)
    out[:, 0] = np.clip(
        out[:, 0] - APPARENT_YAW_PER_CAM * out[:, DIM_INDEX["cam_orbit_x"]], -1.0, 1.0
    )
    out[:, 1] = np.clip(
        out[:, 1] - APPARENT_PITCH_PER_CAM * out[:, DIM_INDEX["cam_orbit_y"]], -1.0, 1.0
    )
    return out


def camera_compensate(motion: np.ndarray, camera: np.ndarray) -> np.ndarray:
    """Remove known camera orbit from apparent head yaw/pitch (offline eval only)."""
    out = np.array(motion, dtype=np.float32, copy=True)
    camera = np.asarray(camera, dtype=np.float32)
    out[:, 0] = np.clip(out[:, 0] + APPARENT_YAW_PER_CAM * camera[:, 0], -1.0, 1.0)
    out[:, 1] = np.clip(out[:, 1] + APPARENT_PITCH_PER_CAM * camera[:, 1], -1.0, 1.0)
    return out


class FaceCropDataset(Dataset):
    """One face crop + 18D label per sample, read from the JPEG cache."""

    def __init__(
        self,
        root: str | Path,
        split: str,
        cache_dir: str | Path,
        *,
        clip_ids: Sequence[str] | None = None,
        size: int = 256,
        pad: float = 0.30,
        train: bool = False,
        augment: bool | None = None,
        head_cam_threshold: float = 0.15,
        apparent_head: bool = True,
        seed: int = 0,
        limit: int | None = None,
        entries: Sequence[ClipEntry | ClipRecord] | None = None,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.cache_dir = Path(cache_dir)
        self.size = int(size)
        self.pad = float(pad)
        self.train = bool(train)
        self.augment = self.train if augment is None else bool(augment)
        self.head_cam_threshold = float(head_cam_threshold)
        self.seed = int(seed)

        if entries is None:
            entries = scan_clip_records(self.root, split=split)
        if clip_ids is not None:
            wanted = set(clip_ids)
            entries = [entry for entry in entries if entry.clip_id in wanted]
        entries = [entry for entry in entries if entry.num_frames > 0]
        entries.sort(key=lambda entry: entry.clip_id)
        if not entries:
            raise ValueError(f"FaceCropDataset: no clips (root={self.root}, split={split})")

        self.clips = entries
        self.index: list[tuple[int, int]] = []
        self.frame_ids: list[int] = []
        labels: list[np.ndarray] = []
        for clip_index, clip in enumerate(entries):
            for frame_index in range(clip.num_frames):
                self.index.append((clip_index, frame_index))
                self.frame_ids.append(int(clip.frame_ids[frame_index]))
                labels.append(clip.motion[frame_index])
        self.labels_true = np.asarray(labels, dtype=np.float32)
        self.apparent_head = bool(apparent_head)
        self.labels = apparent_motion(self.labels_true) if self.apparent_head else self.labels_true
        # Camera-still mask is an evaluation slice (direct output vs true label).
        self.head_masks = head_mask_from_motion(self.labels_true, self.head_cam_threshold)
        self.train_masks = (
            np.ones_like(self.head_masks) if self.apparent_head else self.head_masks
        )
        if limit is not None:
            keep = min(int(limit), len(self.index))
            self.index = self.index[:keep]
            self.frame_ids = self.frame_ids[:keep]
            self.labels = self.labels[:keep]
            self.labels_true = self.labels_true[:keep]
            self.head_masks = self.head_masks[:keep]
            self.train_masks = self.train_masks[:keep]

    # -- metadata ---------------------------------------------------------
    @property
    def clip_ids(self) -> list[str]:
        return [clip.clip_id for clip in self.clips]

    def __len__(self) -> int:
        return len(self.index)

    def label_stats(self) -> dict[str, Any]:
        motion = self.labels_true
        return {
            "frames": int(len(motion)),
            "clips": int(len(self.clips)),
            "head_yaw_std": float(motion[:, 0].std()),
            "head_pitch_std": float(motion[:, 1].std()),
            "head_roll_std": float(motion[:, 2].std()),
            "head_yaw_valid_fraction": float(self.head_masks[:, 0].mean()),
            "head_pitch_valid_fraction": float(self.head_masks[:, 1].mean()),
            "apparent_head": self.apparent_head,
            "apparent_yaw_std": float(self.labels[:, 0].std()),
            "apparent_pitch_std": float(self.labels[:, 1].std()),
            "expr_std_mean": float(motion[:, EXPR_START:EXPR_END].std(axis=0).mean()),
        }

    # -- sample -----------------------------------------------------------
    def cache_path(self, index: int) -> Path:
        clip_index, frame_index = self.index[index]
        clip = self.clips[clip_index]
        name = getattr(clip, "name", None) or clip.path.name
        return self.cache_dir / self.split / name / f"{frame_index:06d}.jpg"

    def __getitem__(self, index: int) -> dict[str, Any]:
        clip_index, frame_index = self.index[index]
        clip = self.clips[clip_index]
        path = self.cache_path(index)
        if not path.exists():
            raise FileNotFoundError(
                f"missing crop cache {path}; run scripts/train_label_regressor.py --build-cache"
            )
        with Image.open(path) as image:
            array = np.asarray(image.convert("RGB"), dtype=np.uint8)
        # uint8 CHW keeps the worker cheap and the H2D copy 4x smaller; float
        # conversion + domain randomisation happen on the GPU in the train loop.
        image = torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1)))
        if self.augment:  # legacy CPU path, only used for explicit dataset tests
            image = augment_image(image.float().div_(255.0), random.Random(index)).mul_(255.0).byte()
        return {
            "image": image,
            "motion": torch.from_numpy(self.labels[index].copy()),
            "motion_true": torch.from_numpy(self.labels_true[index].copy()),
            "head_mask": torch.from_numpy(self.head_masks[index].copy()),
            "train_mask": torch.from_numpy(self.train_masks[index].copy()),
            "clip_id": clip.clip_id,
            "frame": int(clip.frame_ids[frame_index]),
            "index": int(index),
        }


# ---------------------------------------------------------------------------
# Domain randomisation
# ---------------------------------------------------------------------------


def _gaussian_blur(image: torch.Tensor, sigma: float) -> torch.Tensor:
    radius = max(1, int(math.ceil(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, dtype=torch.float32)
    kernel_1d = torch.exp(-(coords**2) / (2.0 * sigma * sigma))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel = kernel_1d[:, None] * kernel_1d[None, :]
    channels = image.shape[0]
    kernel = kernel.expand(channels, 1, -1, -1)
    return F.conv2d(image[None], kernel, padding=radius, groups=channels)[0]


def _hue_rotate(image: torch.Tensor, angle: float) -> torch.Tensor:
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    # Cheap hue rotation (YIQ-style); good enough for domain randomisation.
    matrix = torch.tensor(
        [
            [0.213 + cos_a * 0.787 - sin_a * 0.213, 0.715 - cos_a * 0.715 - sin_a * 0.715, 0.072 - cos_a * 0.072 + sin_a * 0.928],
            [0.213 - cos_a * 0.213 + sin_a * 0.143, 0.715 + cos_a * 0.285 + sin_a * 0.140, 0.072 - cos_a * 0.072 - sin_a * 0.283],
            [0.213 - cos_a * 0.213 - sin_a * 0.787, 0.715 - cos_a * 0.715 + sin_a * 0.715, 0.072 + cos_a * 0.928 + sin_a * 0.072],
        ],
        dtype=image.dtype,
    )
    return torch.einsum("ij,jhw->ihw", matrix, image)


def augment_image(image: torch.Tensor, rng: random.Random) -> torch.Tensor:
    """Photometric + mild geometric augmentation of a float ``(3, S, S)`` crop.

    Deliberately excludes horizontal flips: a flip would require changing the
    sign of ``head_yaw``/``eye_gaze_x`` and swapping the blink dims, and a sign
    bug there is worse than the extra augmentation.
    """
    size = image.shape[-1]

    # -- geometry ---------------------------------------------------------
    scale = rng.uniform(0.88, 1.0)
    crop_size = max(32, int(round(size * scale)))
    x0 = rng.randint(0, size - crop_size)
    y0 = rng.randint(0, size - crop_size)
    if crop_size != size:
        image = F.interpolate(
            image[:, y0 : y0 + crop_size, x0 : x0 + crop_size][None],
            size=(size, size),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )[0]
    if rng.random() < 0.35:
        angle = rng.uniform(-6.0, 6.0)
        zoom = rng.uniform(0.97, 1.03)
        tx = rng.uniform(-0.02, 0.02)
        ty = rng.uniform(-0.02, 0.02)
        rad = math.radians(angle)
        cos_a, sin_a = math.cos(rad) / zoom, math.sin(rad) / zoom
        theta = torch.tensor(
            [[cos_a, -sin_a, tx], [sin_a, cos_a, ty]], dtype=image.dtype
        )
        grid = F.affine_grid(theta[None], (1, image.shape[0], size, size), align_corners=False)
        image = F.grid_sample(
            image[None], grid, mode="bilinear", padding_mode="reflection", align_corners=False
        )[0]

    # -- photometric ------------------------------------------------------
    if rng.random() < 0.12:  # grayscale / desaturated render
        weights = torch.tensor([0.299, 0.587, 0.114], dtype=image.dtype).view(3, 1, 1)
        gray = (image * weights).sum(dim=0, keepdim=True)
        image = gray.expand_as(image).clone()

    if rng.random() < 0.8:
        image = image * rng.uniform(0.82, 1.18) + rng.uniform(-0.08, 0.08)
    if rng.random() < 0.8:
        image = (image - 0.5) * rng.uniform(0.80, 1.20) + 0.5
    if rng.random() < 0.6:
        weights = torch.tensor([0.299, 0.587, 0.114], dtype=image.dtype).view(3, 1, 1)
        gray = (image * weights).sum(dim=0, keepdim=True)
        image = gray + (image - gray) * rng.uniform(0.55, 1.45)
    if rng.random() < 0.4:
        image = _hue_rotate(image, math.radians(rng.uniform(-14.0, 14.0)))
    if rng.random() < 0.4:
        image = image.clamp(0.0, 1.0).pow(rng.uniform(0.80, 1.25))
    if rng.random() < 0.30:
        image = _gaussian_blur(image, rng.uniform(0.4, 1.4))
    if rng.random() < 0.30:
        generator = torch.Generator().manual_seed(rng.getrandbits(63))
        image = image + torch.randn(image.shape, generator=generator, dtype=image.dtype) * rng.uniform(
            0.004, 0.022
        )
    if rng.random() < 0.15:
        # Random occluder: hair/hand/microphone/crop accidents in the wild.
        width = rng.randint(max(8, size // 12), max(9, size // 5))
        height = rng.randint(max(8, size // 12), max(9, size // 5))
        ox = rng.randint(0, size - width)
        oy = rng.randint(0, size - height)
        fill = rng.uniform(0.05, 0.85)
        image[:, oy : oy + height, ox : ox + width] = fill

    return image.clamp(0.0, 1.0)


def denormalize(image: torch.Tensor) -> torch.Tensor:
    """ImageNet-normalised ``(3, H, W)`` tensor -> 0..1 tensor."""
    mean = torch.tensor(IMAGENET_MEAN, dtype=image.dtype).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=image.dtype).view(3, 1, 1)
    return (image * std + mean).clamp(0.0, 1.0)


def normalize_uint8(image: torch.Tensor) -> torch.Tensor:
    """``(B, 3, H, W)`` uint8 crop batch -> ImageNet-normalised float32."""
    if image.dtype != torch.uint8:
        raise ValueError(f"normalize_uint8 expects uint8, got {image.dtype}")
    x = image.float().div_(255.0)
    mean = torch.tensor(IMAGENET_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - mean) / std


def _gaussian_blur_batch(image: torch.Tensor, sigma: float) -> torch.Tensor:
    radius = max(1, int(math.ceil(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=image.device, dtype=image.dtype)
    kernel_1d = torch.exp(-(coords**2) / (2.0 * sigma * sigma))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel = (kernel_1d[:, None] * kernel_1d[None, :]).expand(image.shape[1], 1, -1, -1)
    return F.conv2d(image, kernel, padding=radius, groups=image.shape[1])


def augment_batch(images: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Vectorised GPU domain randomisation for a uint8 ``(B, 3, H, W)`` batch.

    One random affine (zoom/rotate/translate), then per-sample photometric
    jitter (grey, brightness, contrast, saturation, hue, gamma), optional blur,
    gaussian noise and rectangular occluders.  Horizontal flips are excluded on
    purpose (they would need label sign changes).  Returns ImageNet-normalised
    float32.
    """
    if images.dtype != torch.uint8:
        raise ValueError(f"augment_batch expects uint8, got {images.dtype}")
    device = images.device
    batch, channels, height, width = images.shape
    x = images.float().div_(255.0)

    def rand(*shape: int) -> torch.Tensor:
        return torch.rand(shape, generator=generator, device=device, dtype=torch.float32)

    # -- affine (also acts as random resized crop) -------------------------
    angle = (rand(batch) * 2.0 - 1.0) * math.radians(6.0)
    zoom = 0.88 + rand(batch) * 0.17  # 0.88..1.05 (always slightly in)
    tx = (rand(batch) * 2.0 - 1.0) * 0.03
    ty = (rand(batch) * 2.0 - 1.0) * 0.03
    cos_a = torch.cos(angle) / zoom
    sin_a = torch.sin(angle) / zoom
    theta = torch.stack([cos_a, -sin_a, tx, sin_a, cos_a, ty], dim=1).view(batch, 2, 3)
    grid = F.affine_grid(theta, (batch, channels, height, width), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

    # -- photometric -------------------------------------------------------
    # In-place ops: a 128x3x256x256 batch is 100 MB and every extra full-tensor
    # pass costs ~3 ms on the laptop GPU.
    luminance = torch.tensor([0.299, 0.587, 0.114], device=device, dtype=x.dtype).view(1, 3, 1, 1)
    grey = (x * luminance).sum(dim=1, keepdim=True)
    grey_mix = (rand(batch, 1, 1, 1) < 0.12).to(x.dtype)
    x.lerp_(grey, grey_mix)

    brightness = 0.85 + rand(batch, 1, 1, 1) * 0.30
    contrast = 0.82 + rand(batch, 1, 1, 1) * 0.36
    x.mul_(brightness * contrast).add_(0.5 - 0.5 * contrast)
    saturation = 0.55 + rand(batch, 1, 1, 1) * 0.90
    grey = (x * luminance).sum(dim=1, keepdim=True)
    x.mul_(saturation).addcmul_(grey, 1.0 - saturation)

    hue_mix = (rand(batch, 1, 1) < 0.40).to(x.dtype)
    hue_angle = (rand(batch, 1, 1) * 2.0 - 1.0) * math.radians(14.0) * hue_mix
    cos_h = torch.cos(hue_angle).view(batch)
    sin_h = torch.sin(hue_angle).view(batch)
    m00 = 0.213 + cos_h * 0.787 - sin_h * 0.213
    m01 = 0.715 - cos_h * 0.715 - sin_h * 0.715
    m02 = 0.072 - cos_h * 0.072 + sin_h * 0.928
    m10 = 0.213 - cos_h * 0.213 + sin_h * 0.143
    m11 = 0.715 + cos_h * 0.285 + sin_h * 0.140
    m12 = 0.072 - cos_h * 0.072 - sin_h * 0.283
    m20 = 0.213 - cos_h * 0.213 - sin_h * 0.787
    m21 = 0.715 - cos_h * 0.715 + sin_h * 0.715
    m22 = 0.072 + cos_h * 0.928 + sin_h * 0.072
    matrix = torch.stack(
        [torch.stack([m00, m01, m02], 1), torch.stack([m10, m11, m12], 1), torch.stack([m20, m21, m22], 1)],
        dim=1,
    )
    x = torch.einsum("bij,bjhw->bihw", matrix, x)

    gamma = 0.82 + rand(batch, 1, 1, 1) * 0.40
    x.clamp_(0.0, 1.0).pow_(gamma)

    if bool((rand(1) < 0.30).item()):
        x = _gaussian_blur_batch(x, float(0.4 + rand(1).item() * 1.0))

    noise_sigma = rand(batch, 1, 1, 1) * 0.022
    noise = torch.randn((batch, channels, height, width), generator=generator, device=device, dtype=x.dtype)
    x.add_(noise.mul_(noise_sigma))

    # -- occluders (hair / hand / microphone) ------------------------------
    occlude = rand(batch, 1, 1, 1) < 0.15
    if bool(occlude.any().item()):
        min_side = max(4, height // 12)
        max_side = max(min_side + 1, height // 5)
        box_w = torch.randint(min_side, max_side, (batch, 1, 1, 1), generator=generator, device=device)
        box_h = torch.randint(min_side, max_side, (batch, 1, 1, 1), generator=generator, device=device)
        centre_x = rand(batch, 1, 1, 1) * width
        centre_y = rand(batch, 1, 1, 1) * height
        xs = torch.arange(width, device=device).view(1, 1, 1, width)
        ys = torch.arange(height, device=device).view(1, 1, height, 1)
        mask = (
            (xs >= centre_x - box_w / 2.0)
            & (xs < centre_x + box_w / 2.0)
            & (ys >= centre_y - box_h / 2.0)
            & (ys < centre_y + box_h / 2.0)
            & occlude
        )
        fill = rand(batch, 1, 1, 1) * 0.80 + 0.05
        x = torch.where(mask, fill, x)

    mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device, dtype=x.dtype).view(1, 3, 1, 1)
    return x.clamp_(0.0, 1.0).sub_(mean).div_(std)


# ---------------------------------------------------------------------------
# Contact sheets
# ---------------------------------------------------------------------------


def save_contact_sheet(
    tiles: Sequence[tuple[torch.Tensor | np.ndarray, str]],
    path: str | Path,
    *,
    columns: int = 4,
    tile_size: int = 200,
    title: str | None = None,
) -> Path:
    """Save ``(image, caption)`` tiles as a labelled PNG grid."""
    if not tiles:
        raise ValueError("save_contact_sheet: no tiles")
    columns = max(1, int(columns))
    rows = math.ceil(len(tiles) / columns)
    label_height = 44
    title_height = 26 if title else 0
    canvas = Image.new(
        "RGB",
        (columns * tile_size, title_height + rows * (tile_size + label_height)),
        (24, 24, 24),
    )
    draw = ImageDraw.Draw(canvas)
    font = _font(12)
    title_font = _font(15)
    if title:
        draw.text((6, 5), title, fill=(235, 235, 235), font=title_font)
    for index, (tile, caption) in enumerate(tiles):
        column = index % columns
        row = index // columns
        x = column * tile_size
        y = title_height + row * (tile_size + label_height)
        if isinstance(tile, torch.Tensor):
            tensor = tile.detach().cpu()
            if tensor.dtype == torch.uint8:
                array = tensor.permute(1, 2, 0).numpy()
            else:
                array = (tensor.float().clamp(0, 1) * 255.0).byte().permute(1, 2, 0).numpy()
        else:
            array = np.asarray(tile, dtype=np.uint8)
        image = Image.fromarray(array).resize((tile_size, tile_size), Image.Resampling.BILINEAR)
        canvas.paste(image, (x, y))
        lines = str(caption).split("\n")[:3]
        for line_index, line in enumerate(lines):
            text = _fit_text(draw, line, font, tile_size - 8)
            draw.text((x + 4, y + tile_size + 2 + line_index * 14), text, fill=(225, 225, 225), font=font)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    return path


def _fit_text(draw: ImageDraw.ImageDraw, text: str, font, max_width: float) -> str:
    """Truncate a caption line until it fits the tile width."""
    if draw.textlength(text, font=font) <= max_width:
        return text
    while text and draw.textlength(text + "…", font=font) > max_width:
        text = text[:-1]
    return text + "…"


def _font(size: int):
    """Pillow's bundled bitmap font at a readable size (falls back gracefully)."""
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # pragma: no cover - old Pillow
        return ImageFont.load_default()
