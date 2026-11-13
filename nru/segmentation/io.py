"""Clip discovery, frame decoding and derived-data cache management.

The four new H3 clips exist only as MP4 files.  To keep the segmenter
deterministic and re-runnable without touching the source data, the first run
decodes them into ``data/residual/h3_cache/<clip_id>/frames``.  Those PNGs are
derived data, not new teacher labels.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .config import SegmentConfig


@dataclass
class ClipData:
    clip_id: str
    split: str
    description: str
    frames: list[np.ndarray]  # RGB uint8
    mask_paths: list[Path]
    meta: dict

    @property
    def num_frames(self) -> int:
        return len(self.frames)

    @property
    def resolution(self) -> tuple[int, int]:
        return int(self.frames[0].shape[1]), int(self.frames[0].shape[0])


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover_clips(config: SegmentConfig) -> list[dict]:
    return [dict(spec) for spec in config.clips]


def _read_video(path: Path) -> tuple[list[np.ndarray], float]:
    import imageio.v2 as iio

    reader = iio.get_reader(str(path))
    try:
        meta = reader.get_meta_data()
        fps = float(meta.get("fps", 24.0) or 24.0)
        frames = [np.asarray(frame)[..., :3] for frame in reader]
    finally:
        reader.close()
    if not frames:
        raise ValueError(f"no frames in {path}")
    return frames, fps


def _cache_frames(
    frames: list[np.ndarray], cache_dir: Path, *, force: bool = False
) -> list[Path]:
    frame_dir = cache_dir / "frames"
    if force and frame_dir.exists():
        shutil.rmtree(frame_dir)
    frame_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for index, rgb in enumerate(frames):
        path = frame_dir / f"{index:06d}.png"
        if force or not path.is_file():
            Image.fromarray(np.ascontiguousarray(rgb), mode="RGB").save(
                path, optimize=False, compress_level=1
            )
        paths.append(path)
    return paths


def load_clip(config: SegmentConfig, clip_id: str, *, force_cache: bool = False) -> ClipData:
    spec = config.clip_spec(clip_id)
    kind = spec["kind"]
    if kind == "asset":
        root = config.asset_root / spec["dir"]
        frame_dir = root / "frames"
        frames = [
            np.asarray(Image.open(path).convert("RGB"))
            for path in sorted(frame_dir.glob("*.png"))
        ]
        masks = sorted((root / "masks").glob("*.png"))
        meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
        meta["clip_id"] = clip_id
        meta["split"] = spec["split"]
        meta["description"] = spec["description"]
        meta["source"] = meta.get("source", str(root))
        return ClipData(clip_id, spec["split"], spec["description"], frames, masks, meta)

    if kind == "pilot":
        source = config.pilot_root / spec["file"]
        cache_dir = config.cache_root / clip_id
        frame_dir = cache_dir / "frames"
        expected = 124
        if force_cache or not frame_dir.is_dir() or len(list(frame_dir.glob("*.png"))) < expected:
            frames, fps = _read_video(source)
            paths = _cache_frames(frames, cache_dir, force=force_cache)
        else:
            paths = sorted(frame_dir.glob("*.png"))
            frames = [np.asarray(Image.open(path).convert("RGB")) for path in paths]
            fps = 24.0
        meta = {
            "clip_id": clip_id,
            "split": spec["split"],
            "description": spec["description"],
            "source": str(source.relative_to(config.project_root)).replace("\\", "/"),
            "source_sha256": sha256_file(source),
            "fps": float(fps),
            "num_frames": len(frames),
            "resolution": [int(frames[0].shape[1]), int(frames[0].shape[0])],
            "frame_cache": str(frame_dir.relative_to(config.project_root)).replace("\\", "/"),
            "mask_source": "automatic anime-seg foreground (no manual mask)",
        }
        (cache_dir / "meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return ClipData(clip_id, spec["split"], spec["description"], frames, [], meta)

    raise ValueError(f"unknown clip kind {kind!r}")


def load_existing_masks(clip: ClipData, expected_size: tuple[int, int]) -> list[np.ndarray]:
    """Load automatically generated MediaPipe masks (soft, 0..1)."""
    out: list[np.ndarray] = []
    for path in clip.mask_paths[: len(clip.frames)]:
        mask = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
        if mask.shape[::-1] != expected_size:
            mask = np.asarray(
                Image.fromarray((mask * 255).astype(np.uint8)).resize(
                    expected_size, Image.BILINEAR
                ),
                dtype=np.float32,
            ) / 255.0
        out.append(mask)
    return out
