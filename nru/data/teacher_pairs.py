"""Build ``ClipDataset``-compatible clips from H3 teacher output + driver motion.

An H3 teacher video is only aligned with the grey-mannequin driver for its
first second (24 frames at 24 fps); the rest is free continuation.  This module
turns a ``(driver params, teacher mp4)`` pair into the ordinary pool layout::

    <out>/clip_000000/
        frames/000000.png ... 000023.png
        params.npz               # motion / velocity / frame / time
        meta.json                # source=teacher, provenance

The target frames come from the teacher video; the 18-dim Motion State (and
velocity) come from the driver ``params.npz`` (or are regenerated from a clip
plan when the params file is missing).  Frame *i* of the teacher is paired with
motion row *i*, matching ``docs/spec/data-format-v0.md``.

Frame selection
---------------
``frames="first24"`` (default)
    Exactly 24 frames starting at ``start``.  This is the only window that is
    strictly aligned with the driver for the current H3 recipe.
``frames="all"``
    All frames from ``start`` to ``end``.  Without an explicit ``end`` the
    driver and teacher must have exactly the same length; otherwise a
    :class:`TeacherPairError` is raised instead of silently misaligning data.

Video decoding uses ``imageio.v3`` + the bundled FFmpeg (already a project
dependency), so no external ``ffmpeg`` executable is required.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..motion import MOTION_VERSION, NUM_DIMS, velocity_from_motion
from ..sampling import ClipPlan, generate_motion

__all__ = [
    "FRAME_MODES",
    "DEFAULT_FIRST_FRAMES",
    "TeacherPairError",
    "build_teacher_clip",
    "count_video_frames",
    "load_driver_params",
    "params_from_plan",
    "probe_video",
    "select_frame_range",
]

FRAME_MODES = ("first24", "all")
DEFAULT_FIRST_FRAMES = 24
REPO_ROOT = Path(__file__).resolve().parents[2]
_OWNED_NAMES = ("frames", "params.npz", "meta.json")
_VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}


class TeacherPairError(ValueError):
    """Raised when a driver/teacher pair cannot be aligned safely."""


# ---------------------------------------------------------------------------
# Paths / video probing
# ---------------------------------------------------------------------------


def _display_path(path: str | Path | None) -> str | None:
    if path is None:
        return None
    path = Path(path)
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except (OSError, ValueError):
        return path.as_posix()


def _require_file(path: str | Path, what: str) -> Path:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{what} not found: {path}")
    return path


def probe_video(path: str | Path) -> dict[str, Any]:
    """Return ``fps`` / ``resolution`` / ``duration_s`` for a video file.

    ``imageio`` reports ``nframes = inf`` for the H3 mp4 files, so the frame
    count is *not* taken from metadata; use :func:`count_video_frames`.
    """
    path = _require_file(path, "video")
    import imageio.v3 as iio

    try:
        meta = iio.immeta(str(path), plugin="FFMPEG")
    except Exception as exc:  # pragma: no cover - depends on the local codec set
        raise TeacherPairError(f"cannot read video metadata {path}: {exc}") from exc
    fps = float(meta.get("fps") or 0.0)
    size = meta.get("size")
    if not size or len(size) != 2:
        raise TeacherPairError(f"cannot determine video size for {path}")
    width, height = int(size[0]), int(size[1])
    duration = meta.get("duration")
    return {
        "path": path,
        "fps": fps,
        "width": width,
        "height": height,
        "resolution": [height, width],
        "duration_s": None if duration is None else float(duration),
        "codec": meta.get("codec"),
    }


def count_video_frames(path: str | Path) -> int:
    """Decode a video and return its exact frame count."""
    path = _require_file(path, "video")
    import imageio.v3 as iio

    total = 0
    try:
        for _ in iio.imiter(str(path), plugin="FFMPEG"):
            total += 1
    except Exception as exc:  # pragma: no cover - depends on the local codec set
        raise TeacherPairError(f"cannot decode video {path}: {exc}") from exc
    return total


def _check_video_fps(path: Path, expected_fps: float) -> float:
    info = probe_video(path)
    fps = float(info["fps"])
    if fps <= 0.0:
        raise TeacherPairError(f"{path}: video reports no usable fps")
    if abs(fps - float(expected_fps)) > 0.01:
        raise TeacherPairError(
            f"{path}: expected {expected_fps:g} fps but the video is {fps:g} fps;"
            " teacher/driver pairing does not resample"
        )
    return fps


def _extract_frames(
    video: Path,
    dest: Path,
    *,
    start: int,
    stop: int,
    resize: int | None,
) -> int:
    """Write frames ``[start, stop)`` as ``dest/000000.png ...``."""
    import imageio.v3 as iio

    dest.mkdir(parents=True, exist_ok=True)
    written = 0
    for index, array in enumerate(iio.imiter(str(video), plugin="FFMPEG")):
        if index < start:
            continue
        if index >= stop:
            break
        image = Image.fromarray(np.asarray(array)).convert("RGB")
        if resize is not None:
            image = image.resize((resize, resize), Image.Resampling.LANCZOS)
        image.save(dest / f"{index - start:06d}.png")
        written += 1
    expected = stop - start
    if written != expected:
        raise TeacherPairError(
            f"{video}: decoded {written} frames for range [{start}, {stop}), expected {expected}"
        )
    return written


# ---------------------------------------------------------------------------
# Driver parameters
# ---------------------------------------------------------------------------


def load_driver_params(path: str | Path, *, fps: float = 24.0) -> dict[str, Any]:
    """Load and validate a driver ``params.npz`` (motion / velocity / frame / time)."""
    path = _require_file(path, "driver params")
    try:
        with np.load(path, allow_pickle=False) as data:
            if "motion" not in data:
                raise TeacherPairError(f"{path}: missing 'motion'")
            motion = np.asarray(data["motion"], dtype=np.float32)
            velocity = np.asarray(data["velocity"], dtype=np.float32) if "velocity" in data else None
            frame = np.asarray(data["frame"]) if "frame" in data else None
            time = np.asarray(data["time"], dtype=np.float32) if "time" in data else None
    except TeacherPairError:
        raise
    except Exception as exc:
        raise TeacherPairError(f"cannot read driver params {path}: {exc}") from exc

    if motion.ndim != 2 or motion.shape[1] != NUM_DIMS:
        raise TeacherPairError(f"{path}: motion must be (T,{NUM_DIMS}), got {motion.shape}")
    if len(motion) == 0:
        raise TeacherPairError(f"{path}: motion is empty")
    if not np.isfinite(motion).all():
        raise TeacherPairError(f"{path}: motion contains NaN/Inf")

    if velocity is None or velocity.shape != motion.shape or not np.isfinite(velocity).all():
        velocity = velocity_from_motion(motion, fps=fps)

    if frame is None:
        frame = np.arange(len(motion), dtype=np.int32)
    frame = np.asarray(frame).astype(np.int64).reshape(-1)
    if len(frame) != len(motion):
        raise TeacherPairError(f"{path}: frame array length {len(frame)} != motion {len(motion)}")

    if time is None or np.asarray(time).reshape(-1).shape != (len(motion),):
        time = frame.astype(np.float32) / float(fps)
    time = np.asarray(time, dtype=np.float32).reshape(-1)
    if not np.isfinite(time).all():
        raise TeacherPairError(f"{path}: time contains NaN/Inf")

    return {
        "motion": np.ascontiguousarray(motion),
        "velocity": np.ascontiguousarray(velocity.astype(np.float32)),
        "frame": frame,
        "time": time,
        "source": str(path),
        "regenerated": False,
    }


def params_from_plan(path: str | Path, *, fps: float | None = None) -> dict[str, Any]:
    """Regenerate driver arrays from a stored clip plan (``data/plans``)."""
    path = _require_file(path, "driver plan")
    try:
        plan = ClipPlan.from_json(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise TeacherPairError(f"cannot read driver plan {path}: {exc}") from exc
    effective_fps = float(fps if fps is not None else plan.fps)
    if abs(float(plan.fps) - effective_fps) > 1e-6:
        raise TeacherPairError(
            f"{path}: plan fps {plan.fps} != requested {effective_fps}; no resampling is applied"
        )
    motion = generate_motion(plan)
    velocity = velocity_from_motion(motion, fps=effective_fps)
    frame = np.arange(len(motion), dtype=np.int32)
    return {
        "motion": motion.astype(np.float32),
        "velocity": velocity.astype(np.float32),
        "frame": frame,
        "time": frame.astype(np.float32) / effective_fps,
        "source": str(path),
        "regenerated": True,
    }


# ---------------------------------------------------------------------------
# Selection / meta
# ---------------------------------------------------------------------------


def select_frame_range(
    frames: str,
    *,
    start: int,
    end: int | None,
    driver_len: int,
    teacher_len: int,
) -> tuple[int, int]:
    """Resolve ``frames`` / ``start`` / ``end`` to a validated ``[start, end)``."""
    if frames not in FRAME_MODES:
        raise TeacherPairError(f"--frames must be one of {FRAME_MODES}, got {frames!r}")
    start = int(start)
    if start < 0:
        raise TeacherPairError(f"--start must be >= 0, got {start}")

    if frames == "first24":
        if end is not None and int(end) != start + DEFAULT_FIRST_FRAMES:
            raise TeacherPairError(
                "--frames first24 always selects exactly"
                f" {DEFAULT_FIRST_FRAMES} frames; got --end {end} with --start {start}"
            )
        stop = start + DEFAULT_FIRST_FRAMES
    else:
        stop = int(driver_len if end is None else end)
        if end is None and teacher_len != driver_len:
            raise TeacherPairError(
                f"length mismatch: driver has {driver_len} frames, teacher has"
                f" {teacher_len} frames; --frames all needs equal lengths"
                " (use --frames first24, or pass an explicit --start/--end)"
            )

    if stop <= start:
        raise TeacherPairError(f"empty frame window: start={start}, end={stop}")
    if stop > driver_len:
        raise TeacherPairError(
            f"frame window [{start}, {stop}) exceeds driver params length {driver_len}"
        )
    if stop > teacher_len:
        raise TeacherPairError(
            f"frame window [{start}, {stop}) exceeds teacher video length {teacher_len}"
        )
    return start, stop


def _load_teacher_info(teacher_video: Path, total: int, fps: float) -> dict[str, Any]:
    """Optional provenance from the RunningHub ``task.json`` next to the video."""
    info: dict[str, Any] = {
        "video": _display_path(teacher_video),
        "num_frames": int(total),
        "fps": float(fps),
    }
    task_path = teacher_video.parent / "task.json"
    if not task_path.is_file():
        return info
    try:
        payload = json.loads(task_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return info
    if not isinstance(payload, dict):
        return info
    raw = payload.get("raw") if isinstance(payload.get("raw"), dict) else {}
    usage = raw.get("usage") if isinstance(raw.get("usage"), dict) else {}
    info.update(
        {
            "task_json": _display_path(task_path),
            "task_id": payload.get("task_id") or raw.get("taskId"),
            "charged_points": usage.get("chargedPoint"),
        }
    )
    return info


def _load_task_meta(path: str | Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    path = _require_file(path, "task meta")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TeacherPairError(f"cannot read task meta {path}: {exc}") from exc
    if not isinstance(payload, dict):
        return None
    raw = payload.get("raw") if isinstance(payload.get("raw"), dict) else {}
    usage = raw.get("usage") if isinstance(raw.get("usage"), dict) else {}
    return {
        "source": _display_path(path),
        "task_id": payload.get("task_id") or raw.get("taskId"),
        "charged_points": usage.get("chargedPoint"),
    }


def _commit(staging: Path, clip_dir: Path, *, overwrite: bool) -> None:
    clip_dir.mkdir(parents=True, exist_ok=True)
    if overwrite:
        frames_dir = clip_dir / "frames"
        if frames_dir.exists():
            shutil.rmtree(frames_dir)
        for name in ("params.npz", "meta.json"):
            target = clip_dir / name
            if target.exists():
                target.unlink()
    for name in _OWNED_NAMES:
        source = staging / name
        target = clip_dir / name
        if not source.exists():
            continue
        if target.exists():
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()
        shutil.move(str(source), str(target))


# ---------------------------------------------------------------------------
# Public builder
# ---------------------------------------------------------------------------


def build_teacher_clip(
    teacher_video: str | Path,
    clip_dir: str | Path,
    *,
    driver_params: str | Path | None = None,
    driver_video: str | Path | None = None,
    driver_plan: str | Path | None = None,
    frames: str = "first24",
    start: int = 0,
    end: int | None = None,
    resize: int | None = 512,
    fps: float = 24.0,
    split: str = "train",
    clip_id: str | None = None,
    overwrite: bool = False,
    task_meta: str | Path | None = None,
    progress: bool = False,
) -> dict[str, Any]:
    """Build one ClipDataset-compatible teacher clip.

    Parameters
    ----------
    teacher_video:
        H3 output mp4 whose first frames match the driver.
    clip_dir:
        Destination clip directory (``<root>/<split>/clip_xxx`` or
        ``<root>/clip_xxx``; both are readable by ``ClipDataset``).
    driver_params:
        Driver ``params.npz``.  Mutually exclusive with ``driver_plan``;
        params win when both are given.
    driver_video:
        Optional driver mp4, only used for provenance and fps validation.
    driver_plan:
        Clip plan used to regenerate motion when ``driver_params`` is absent.
    frames:
        ``"first24"`` (default) or ``"all"``; see module docstring.
    start, end:
        Frame window in source-video coordinates.  ``end`` is exclusive.
    resize:
        Square output size (default 512); ``None``/``0`` keeps the source size.
    fps:
        Expected fps for both videos and for the regenerated params.
    split:
        Split recorded in ``meta.json`` (default ``train``).
    clip_id:
        Defaults to ``<split>/<clip_dir.name>``.
    overwrite:
        Replace ``frames/``, ``params.npz`` and ``meta.json`` in an existing
        clip directory.  Other files (masks, regions) are left untouched.
    task_meta:
        Optional ``task.json`` path; otherwise it is auto-discovered next to
        the teacher video.

    Returns
    -------
    dict
        ``{"clip_id", "clip_dir", "num_frames", "resolution", "fps", "meta"}``.
    """
    teacher_video = _require_file(teacher_video, "teacher video")
    if teacher_video.suffix.lower() not in _VIDEO_SUFFIXES:
        raise TeacherPairError(f"unsupported teacher video type: {teacher_video.suffix}")
    clip_dir = Path(clip_dir)
    if clip_dir.exists() and not clip_dir.is_dir():
        raise TeacherPairError(f"clip output is not a directory: {clip_dir}")

    if driver_params is not None:
        driver = load_driver_params(driver_params, fps=fps)
    elif driver_plan is not None:
        driver = params_from_plan(driver_plan, fps=fps)
    else:
        raise TeacherPairError(
            "a driver signal is required: pass driver_params (preferred) or driver_plan"
        )
    if driver_video is not None:
        _check_video_fps(_require_file(driver_video, "driver video"), fps)

    driver_len = len(driver["motion"])
    teacher_fps = _check_video_fps(teacher_video, fps)
    teacher_total = count_video_frames(teacher_video)
    if teacher_total == 0:
        raise TeacherPairError(f"{teacher_video}: no decodable frames")
    start, stop = select_frame_range(
        frames,
        start=start,
        end=end,
        driver_len=driver_len,
        teacher_len=teacher_total,
    )
    num_frames = stop - start

    resize_value: int | None = int(resize) if resize is not None else None
    if resize_value is not None and resize_value <= 0:
        resize_value = None
    probe = probe_video(teacher_video)
    resolution = (
        [resize_value, resize_value]
        if resize_value is not None
        else [int(probe["height"]), int(probe["width"])]
    )

    existing = [name for name in _OWNED_NAMES if (clip_dir / name).exists()]
    if existing and not overwrite:
        raise TeacherPairError(
            f"{clip_dir} already contains {existing}; pass --overwrite to regenerate"
        )
    if (clip_dir / "masks").is_dir():
        warnings.warn(
            f"{clip_dir}: existing masks/ is not regenerated; teacher clips carry no masks"
        )

    motion = np.ascontiguousarray(driver["motion"][start:stop], dtype=np.float32)
    velocity = np.ascontiguousarray(driver["velocity"][start:stop], dtype=np.float32)
    # Renumber frames so params row i always belongs to frames/00000i.png.
    frame = np.arange(num_frames, dtype=np.int32)
    time = np.arange(num_frames, dtype=np.float32) / float(fps)

    name = clip_id or (f"{split}/{clip_dir.name}" if split else clip_dir.name)
    meta: dict[str, Any] = {
        "clip_id": name,
        "split": split,
        "source": "teacher",
        "teacher": _display_path(teacher_video),
        "teacher_info": _load_teacher_info(teacher_video, teacher_total, teacher_fps),
        "driver": {
            "video": _display_path(driver_video),
            "params": None if driver["regenerated"] else _display_path(driver["source"]),
            "plan": _display_path(driver_plan) if driver_plan is not None else None,
            "params_regenerated": bool(driver["regenerated"]),
            "motion_start": int(start),
            "motion_end": int(stop),
            "motion_total": int(driver_len),
        },
        "fps": float(fps),
        "num_frames": int(num_frames),
        "resolution": resolution,
        "motion_version": MOTION_VERSION,
        "alignment": f"teacher frame i is driven by driver motion row {start}+i",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    task_payload = _load_task_meta(task_meta)
    if task_payload is not None:
        meta["teacher_task"] = task_payload

    clip_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_parent = clip_dir.parent
    with tempfile.TemporaryDirectory(prefix=f".{clip_dir.name}.", dir=str(staging_parent)) as tmp:
        staging = Path(tmp)
        if progress:
            print(
                f"[teacher_pairs] {clip_dir.name}: decoding teacher frames"
                f" [{start}, {stop}) of {teacher_total} ({teacher_video.name})"
            )
        written = _extract_frames(
            teacher_video,
            staging / "frames",
            start=start,
            stop=stop,
            resize=resize_value,
        )
        if written != num_frames:
            raise TeacherPairError(
                f"{teacher_video}: wrote {written} frames, expected {num_frames}"
            )
        np.savez(
            staging / "params.npz",
            motion=motion,
            velocity=velocity,
            frame=frame,
            time=time,
        )
        (staging / "meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        _commit(staging, clip_dir, overwrite=overwrite)

    if progress:
        print(
            f"[teacher_pairs] wrote {clip_dir} ({num_frames} frames,"
            f" {resolution[0]}x{resolution[1]}, clip_id={name})"
        )
    return {
        "clip_id": name,
        "clip_dir": str(clip_dir),
        "num_frames": int(num_frames),
        "resolution": resolution,
        "fps": float(fps),
        "teacher_frames_total": int(teacher_total),
        "driver_frames_total": int(driver_len),
        "range": [int(start), int(stop)],
        "meta": meta,
    }
