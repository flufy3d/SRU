"""MediaPipe Face Landmarker -> Motion State v0 label extraction.

This is the zero-training / zero-API W1 baseline.  It reads a video (or an
image), asks MediaPipe for the 52 ARKit-style blendshape scores and the 4x4
facial transformation matrix, decomposes the matrix into head yaw/pitch/roll
and maps everything through :func:`nru.motion.arkit_to_motion`.

The module deliberately does not import MediaPipe at import time.  The training
environment (torch/numpy) must stay usable even when MediaPipe is installed in
an isolated environment such as ``tmp/labels_env``.

Head-pose conventions (validated against the B2 grey-mannequin drivers):

* MediaPipe matrix is the face -> camera transform, row-major, +X right,
  +Y up, +Z away from the camera.
* Euler order used here is ``R = Rz(roll) @ Ry(yaw) @ Rx(pitch)``.
* Empirically the MediaPipe yaw/pitch signs are opposite to Motion State:
  ``head_yaw = -yaw_mp`` (character turns right = +), ``head_pitch =
  -pitch_mp`` (head up = +).  Roll already matches (``+`` = character's
  right) and is kept as-is.
* The absolute pitch contains a large model/face-geometry bias (~10 deg on the
  grey mannequin, ~16-18 deg on the anime render).  Use ``pose_baseline`` to
  subtract a neutral pose; ``"first"`` is the default for videos.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from nru.motion import (
    ARKIT_52,
    DIM_NAMES,
    NUM_DIMS,
    arkit_to_motion,
    clamp_motion,
    validate_motion,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / "runs" / "labels_baseline" / "model" / "face_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
MODEL_ENV = "NRU_FACE_LANDMARKER"

# MediaPipe returns 52 categories: ``_neutral`` plus 51 of the 52 ARKit names.
# ``tongueOut`` is not predicted by the Face Landmarker; it stays 0.
MEDIAPIPE_EXTRA_CATEGORIES: tuple[str, ...] = ("_neutral",)

DEFAULT_FPS = 24.0
DEFAULT_MIN_DENOM = 0.15


class MediaPipeUnavailable(RuntimeError):
    """Raised when the optional MediaPipe dependency is not installed."""


# ---------------------------------------------------------------------------
# Optional dependencies
# ---------------------------------------------------------------------------
def _mediapipe():
    try:
        import mediapipe as mp  # type: ignore
        from mediapipe.tasks.python import vision  # type: ignore
        from mediapipe.tasks.python.core.base_options import BaseOptions  # type: ignore
    except Exception as exc:  # pragma: no cover - environment dependent
        raise MediaPipeUnavailable(
            "mediapipe is not installed in this interpreter.  Install it in an "
            "isolated environment, e.g.\n"
            "  uv venv tmp/labels_env --python 3.12\n"
            "  uv pip install --python tmp/labels_env/Scripts/python.exe mediapipe\n"
            "  tmp/labels_env/Scripts/python.exe -m nru.labels.cli --help"
        ) from exc
    return mp, vision, BaseOptions


def resolve_model_path(path: str | Path | None = None) -> Path:
    candidate = Path(path) if path is not None else Path(os.environ.get(MODEL_ENV, DEFAULT_MODEL))
    if not candidate.is_absolute():
        candidate = ROOT / candidate
    if not candidate.exists():
        raise FileNotFoundError(
            f"face landmarker model not found: {candidate}\n"
            f"download it from {MODEL_URL} (about 3.6 MB)"
        )
    return candidate


def _cv2():
    try:
        import cv2  # type: ignore

        return cv2
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Video / image IO
# ---------------------------------------------------------------------------
def read_video_frames(path: str | Path, max_frames: int | None = None) -> tuple[list[np.ndarray], float]:
    """Read RGB uint8 frames.  Uses OpenCV when available, imageio otherwise."""
    path = Path(path)
    cv2 = _cv2()
    frames: list[np.ndarray] = []
    fps = DEFAULT_FPS
    if cv2 is not None:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise FileNotFoundError(f"cannot open video: {path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or DEFAULT_FPS)
        try:
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                if max_frames is not None and len(frames) >= max_frames:
                    break
        finally:
            cap.release()
    else:  # pragma: no cover - fallback path, used by the main .venv
        import imageio.v2 as iio

        reader = iio.get_reader(str(path))
        try:
            meta = reader.get_meta_data()
            fps = float(meta.get("fps", DEFAULT_FPS) or DEFAULT_FPS)
            for i, frame in enumerate(reader):
                frames.append(np.asarray(frame)[..., :3])
                if max_frames is not None and len(frames) >= max_frames:
                    break
        finally:
            reader.close()
    if not frames:
        raise ValueError(f"video has no readable frames: {path}")
    return frames, fps


def read_image(path: str | Path) -> np.ndarray:
    path = Path(path)
    cv2 = _cv2()
    if cv2 is not None:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"cannot read image: {path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    from PIL import Image  # pragma: no cover - main .venv fallback

    return np.asarray(Image.open(path).convert("RGB"))


def list_inputs(path: str | Path) -> list[Path]:
    """Expand a file, a directory of images, or a directory of videos."""
    path = Path(path)
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(path)
    exts = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    files = sorted(p for p in path.iterdir() if p.suffix.lower() in exts)
    if not files:
        raise ValueError(f"no videos/images in {path}")
    return files


# ---------------------------------------------------------------------------
# Pose decomposition
# ---------------------------------------------------------------------------
def rotation_to_euler_deg(matrix: np.ndarray) -> np.ndarray:
    """Return raw MediaPipe (yaw, pitch, roll) in degrees.

    ``matrix`` is the 4x4 facial transformation matrix (or its 3x3 rotation
    block).  Euler order: R = Rz(roll) @ Ry(yaw) @ Rx(pitch).
    """
    r = np.asarray(matrix, dtype=np.float64)
    if r.shape == (4, 4):
        r = r[:3, :3]
    if r.shape != (3, 3):
        raise ValueError(f"expected 3x3 or 4x4 matrix, got {r.shape}")
    # Normalise tiny numerical drift; do not re-orthogonalise aggressively.
    sin_yaw = float(np.clip(-r[2, 0], -1.0, 1.0))
    yaw = math.asin(sin_yaw)
    cos_yaw = math.cos(yaw)
    if abs(cos_yaw) < 1e-6:  # gimbal lock: pitch/roll are not separable
        pitch = math.atan2(-r[1, 2], r[1, 1])
        roll = 0.0
    else:
        pitch = math.atan2(r[2, 1], r[2, 2])
        roll = math.atan2(r[1, 0], r[0, 0])
    return np.array([math.degrees(yaw), math.degrees(pitch), math.degrees(roll)], dtype=np.float64)


def mediapipe_to_motion_head_deg(matrix: np.ndarray) -> np.ndarray:
    """Raw matrix -> Motion State head angles in degrees (no neutral offset)."""
    yaw_mp, pitch_mp, roll_mp = rotation_to_euler_deg(matrix)
    return np.array([-yaw_mp, -pitch_mp, roll_mp], dtype=np.float64)


# ---------------------------------------------------------------------------
# Calibration helpers
# ---------------------------------------------------------------------------
def _median_pose(head_deg: np.ndarray, detected: np.ndarray, mode: str, first_n: int = 3) -> np.ndarray:
    if mode == "none":
        return np.zeros(3, dtype=np.float64)
    valid = head_deg[detected]
    if len(valid) == 0:
        return np.zeros(3, dtype=np.float64)
    if mode == "first":
        valid = valid[: max(1, min(first_n, len(valid)))]
    elif mode != "median":
        raise ValueError(f"unknown pose baseline: {mode}")
    return np.median(valid, axis=0)


def _median_arkit(arkit: np.ndarray, detected: np.ndarray, mode: str, first_n: int = 3) -> np.ndarray:
    if mode == "none":
        return np.zeros(len(ARKIT_52), dtype=np.float64)
    valid = arkit[detected]
    if len(valid) == 0:
        return np.zeros(len(ARKIT_52), dtype=np.float64)
    if mode == "first":
        valid = valid[: max(1, min(first_n, len(valid)))]
    elif mode != "median":
        raise ValueError(f"unknown blendshape baseline: {mode}")
    return np.median(valid, axis=0)


def apply_blendshape_calibration(
    arkit: np.ndarray,
    base: np.ndarray,
    min_denom: float = DEFAULT_MIN_DENOM,
) -> np.ndarray:
    """Map neutral -> 0 and keep 1 -> 1: ``(v - base) / max(1 - base, min_denom)``.

    MediaPipe has large neutral biases on stylised faces (e.g. mouthPucker ~0.54
    on the anime render, browOuterUp ~0.44).  A per-character neutral reference
    removes the constant offset.  The denominator rescales the remaining head
    room so that a genuine 1.0 score still reaches 1.0.
    """
    base = np.asarray(base, dtype=np.float32).reshape(-1)
    if base.shape != (len(ARKIT_52),):
        raise ValueError(f"expected {len(ARKIT_52)} baselines, got {base.shape}")
    denom = np.maximum(1.0 - base, float(min_denom))
    return np.clip((np.asarray(arkit, dtype=np.float32) - base) / denom, 0.0, 1.0)


def motion_from_labels(arkit_row: Sequence[float], head_deg_row: Sequence[float]) -> np.ndarray:
    """One frame of 52 ARKit scores + head degrees -> 18D Motion State."""
    if len(arkit_row) != len(ARKIT_52):
        raise ValueError(f"expected {len(ARKIT_52)} ARKit values, got {len(arkit_row)}")
    if len(head_deg_row) != 3:
        raise ValueError("head_deg must be (yaw, pitch, roll)")
    arkit = {name: float(arkit_row[i]) for i, name in enumerate(ARKIT_52)}
    return arkit_to_motion(arkit, head_deg=head_deg_row, camera=(0.0, 0.0, 0.0))


def apply_missing_policy(
    arkit: np.ndarray,
    head: np.ndarray,
    detected: np.ndarray,
    policy: str = "zero",
) -> tuple[np.ndarray, np.ndarray]:
    """Fill frames without a face.  ``zero`` keeps zeros, ``hold`` repeats the last.

    ``detected`` remains untouched so callers can mask the held frames.
    """
    arkit = np.array(arkit, dtype=np.float32, copy=True)
    head = np.array(head, dtype=np.float64, copy=True)
    if policy == "zero":
        return arkit, head
    if policy != "hold":
        raise ValueError(f"unknown missing-face policy: {policy}")
    if not detected.any():
        return arkit, head
    last_a = np.zeros(len(ARKIT_52), dtype=np.float32)
    last_h = np.zeros(3, dtype=np.float64)
    for i in range(len(arkit)):
        if detected[i]:
            last_a, last_h = arkit[i].copy(), head[i].copy()
        else:
            arkit[i], head[i] = last_a, last_h
    return arkit, head


# ---------------------------------------------------------------------------
# Extractor
# ---------------------------------------------------------------------------
@dataclass
class ExtractOptions:
    model_path: Path | str | None = None
    num_faces: int = 1
    min_face_detection_confidence: float = 0.5
    min_face_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    pose_baseline: str = "first"  # none | first | median
    blendshape_baseline: str = "first"  # none | first | median
    neutral_image: Path | str | None = None
    min_denom: float = DEFAULT_MIN_DENOM
    missing: str = "zero"  # zero | hold
    max_frames: int | None = None


@dataclass
class ExtractResult:
    motion: np.ndarray
    arkit: np.ndarray
    head_deg: np.ndarray
    confidence: np.ndarray
    detected: np.ndarray
    timestamps: np.ndarray
    fps: float
    source: str
    pose_offset_deg: np.ndarray = field(default_factory=lambda: np.zeros(3))
    blendshape_base: np.ndarray = field(default_factory=lambda: np.zeros(len(ARKIT_52)))
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def num_frames(self) -> int:
        return int(len(self.motion))

    def curves(self) -> dict[str, Any]:
        return {
            "dim_names": list(DIM_NAMES),
            "arkit_names": list(ARKIT_52),
            "motion": {name: self.motion[:, i].round(6).tolist() for i, name in enumerate(DIM_NAMES)},
            "head_deg": {
                "yaw": self.head_deg[:, 0].round(4).tolist(),
                "pitch": self.head_deg[:, 1].round(4).tolist(),
                "roll": self.head_deg[:, 2].round(4).tolist(),
            },
            "confidence": self.confidence.round(5).tolist(),
            "detected": self.detected.astype(bool).tolist(),
            "time": (np.arange(self.num_frames) / max(self.fps, 1e-6)).round(6).tolist(),
        }

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for i, name in enumerate(DIM_NAMES):
            v = self.motion[:, i]
            out[name] = {
                "min": round(float(v.min()), 6),
                "max": round(float(v.max()), 6),
                "mean": round(float(v.mean()), 6),
                "std": round(float(v.std()), 6),
            }
        return out


class FaceLandmarkerExtractor:
    """Thin wrapper around MediaPipe Tasks FaceLandmarker."""

    def __init__(self, options: ExtractOptions | None = None):
        self.options = options or ExtractOptions()
        self.model_path = resolve_model_path(self.options.model_path)
        self._mp, self._vision, self._BaseOptions = _mediapipe()

    # -- landmarker lifecycle -------------------------------------------------
    def _new_landmarker(self, mode: str):
        running = (
            self._vision.RunningMode.VIDEO if mode == "video" else self._vision.RunningMode.IMAGE
        )
        opts = self._vision.FaceLandmarkerOptions(
            base_options=self._BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=running,
            num_faces=int(self.options.num_faces),
            min_face_detection_confidence=float(self.options.min_face_detection_confidence),
            min_face_presence_confidence=float(self.options.min_face_presence_confidence),
            min_tracking_confidence=float(self.options.min_tracking_confidence),
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        return self._vision.FaceLandmarker.create_from_options(opts)

    def _image(self, rgb: np.ndarray):
        return self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))

    # -- single result --------------------------------------------------------
    def _result_to_frame(self, result) -> tuple[np.ndarray, np.ndarray, bool, float]:
        arkit = np.zeros(len(ARKIT_52), dtype=np.float32)
        head = np.zeros(3, dtype=np.float64)
        if not result.face_landmarks:
            return arkit, head, False, 0.0
        if result.face_blendshapes:
            scores = {c.category_name: float(c.score) for c in result.face_blendshapes[0]}
            for i, name in enumerate(ARKIT_52):
                arkit[i] = float(np.clip(scores.get(name, 0.0), 0.0, 1.0))
        if result.facial_transformation_matrixes:
            head = mediapipe_to_motion_head_deg(np.asarray(result.facial_transformation_matrixes[0]))
        lm = result.face_landmarks[0]
        xs = np.fromiter((p.x for p in lm), dtype=np.float64, count=len(lm))
        ys = np.fromiter((p.y for p in lm), dtype=np.float64, count=len(lm))
        area = float(max(0.0, xs.max() - xs.min()) * max(0.0, ys.max() - ys.min()))
        return arkit, head, True, area

    # -- video ----------------------------------------------------------------
    def extract_video(self, path: str | Path) -> ExtractResult:
        path = Path(path)
        frames, fps = read_video_frames(path, max_frames=self.options.max_frames)
        landmarker = self._new_landmarker("video")
        arkit = np.zeros((len(frames), len(ARKIT_52)), dtype=np.float32)
        head = np.zeros((len(frames), 3), dtype=np.float64)
        detected = np.zeros(len(frames), dtype=bool)
        confidence = np.zeros(len(frames), dtype=np.float32)
        areas = np.zeros(len(frames), dtype=np.float32)
        last_ts = -1
        try:
            for i, rgb in enumerate(frames):
                timestamp_ms = max(last_ts + 1, int(round(i * 1000.0 / max(fps, 1e-6))))
                last_ts = timestamp_ms
                result = landmarker.detect_for_video(self._image(rgb), timestamp_ms)
                a, h, ok, area = self._result_to_frame(result)
                arkit[i], head[i] = a, h
                detected[i], confidence[i], areas[i] = ok, float(ok), area
        finally:
            landmarker.close()

        return self._finalize(
            arkit=arkit,
            head=head,
            detected=detected,
            confidence=confidence,
            areas=areas,
            fps=fps,
            source=str(path),
            is_video=True,
        )

    # -- image ----------------------------------------------------------------
    def extract_image(self, path: str | Path) -> ExtractResult:
        path = Path(path)
        rgb = read_image(path)
        landmarker = self._new_landmarker("image")
        try:
            result = landmarker.detect(self._image(rgb))
            a, h, ok, area = self._result_to_frame(result)
        finally:
            landmarker.close()
        return self._finalize(
            arkit=a[None],
            head=h[None],
            detected=np.array([ok]),
            confidence=np.array([float(ok)], dtype=np.float32),
            areas=np.array([area], dtype=np.float32),
            fps=0.0,
            source=str(path),
            is_video=False,
        )

    def extract(self, path: str | Path) -> ExtractResult:
        path = Path(path)
        if path.is_dir():
            raise ValueError("extract() takes a video or image file, not a directory")
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
            return self.extract_image(path)
        return self.extract_video(path)

    # -- shared post-processing ----------------------------------------------
    def _finalize(
        self,
        arkit: np.ndarray,
        head: np.ndarray,
        detected: np.ndarray,
        confidence: np.ndarray,
        areas: np.ndarray,
        fps: float,
        source: str,
        is_video: bool,
    ) -> ExtractResult:
        opts = self.options
        if opts.missing not in ("zero", "hold"):
            raise ValueError(f"unknown missing-face policy: {opts.missing}")
        arkit, head = apply_missing_policy(arkit, head, detected, opts.missing)

        # Pose neutral offset (only meaningful for videos; images keep absolute).
        pose_mode = opts.pose_baseline if is_video else "none"
        pose_offset = _median_pose(head, detected, pose_mode)
        head_cal = head - pose_offset

        # Blendshape neutral calibration.
        if opts.neutral_image is not None:
            neutral = FaceLandmarkerExtractor(
                ExtractOptions(
                    model_path=self.model_path,
                    num_faces=1,
                    min_face_detection_confidence=opts.min_face_detection_confidence,
                    min_face_presence_confidence=opts.min_face_presence_confidence,
                )
            ).extract_image(opts.neutral_image)
            if not neutral.detected[0]:
                raise ValueError(f"no face detected in neutral image: {opts.neutral_image}")
            base = neutral.arkit[0].astype(np.float64)
            bs_mode = "image"
        else:
            bs_mode = opts.blendshape_baseline if is_video else "none"
            base = _median_arkit(arkit, detected, bs_mode)
        arkit_cal = apply_blendshape_calibration(arkit, base, opts.min_denom).astype(np.float32)

        motion = np.zeros((len(arkit_cal), NUM_DIMS), dtype=np.float32)
        for i in range(len(arkit_cal)):
            motion[i] = motion_from_labels(arkit_cal[i], head_cal[i])
        motion = clamp_motion(motion)
        validate_motion(motion)

        meta = {
            "extractor": "mediapipe_face_landmarker",
            "model_path": str(self.model_path),
            "model_url": MODEL_URL,
            "source": source,
            "kind": "video" if is_video else "image",
            "num_frames": int(len(motion)),
            "fps": float(fps),
            "duration_s": round(len(motion) / fps, 4) if is_video and fps > 0 else 0.0,
            "detected_frames": int(np.sum(detected)),
            "detection_rate": round(float(np.mean(detected)), 4),
            "face_area_mean": round(float(np.mean(areas)), 5),
            "pose_baseline": pose_mode,
            "blendshape_baseline": bs_mode,
            "pose_offset_deg": pose_offset.round(5).tolist(),
            "min_denom": float(opts.min_denom),
            "missing_policy": opts.missing,
            "head_signs": {"yaw": "-1", "pitch": "-1", "roll": "+1"},
            "camera_dims": "fixed at 0",
            "notes": (
                "52 ARKit names; MediaPipe does not predict tongueOut; _neutral is ignored. "
                "H3 clips are not frame-aligned with their 1 s drivers."
            ),
        }
        return ExtractResult(
            motion=motion,
            arkit=arkit_cal,
            head_deg=head_cal,
            confidence=confidence,
            detected=detected,
            timestamps=np.arange(len(motion), dtype=np.float64) / max(fps, 1e-6) if fps > 0 else np.zeros(len(motion)),
            fps=float(fps),
            source=str(source),
            pose_offset_deg=pose_offset,
            blendshape_base=np.asarray(base, dtype=np.float32),
            meta=meta,
        )


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def save_result(
    result: ExtractResult,
    npz_path: str | Path,
    json_path: str | Path | None = None,
    extra_meta: Mapping[str, Any] | None = None,
) -> None:
    npz_path = Path(npz_path)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(result.meta)
    if extra_meta:
        meta.update(dict(extra_meta))
    np.savez(
        npz_path,
        motion=result.motion.astype(np.float32),
        arkit=result.arkit.astype(np.float32),
        head_deg=result.head_deg.astype(np.float32),
        confidence=result.confidence.astype(np.float32),
        detected=result.detected.astype(bool),
        timestamps=result.timestamps.astype(np.float64),
        pose_offset_deg=result.pose_offset_deg.astype(np.float32),
        blendshape_base=result.blendshape_base.astype(np.float32),
        dim_names=np.array(DIM_NAMES),
        arkit_names=np.array(ARKIT_52),
        fps=np.array([result.fps], dtype=np.float32),
        meta_json=np.array(json.dumps(meta, ensure_ascii=False)),
    )
    if json_path is not None:
        json_path = Path(json_path)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "meta": meta,
            "curves": result.curves(),
            "summary": result.summary(),
        }
        json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def extract_path(
    path: str | Path,
    options: ExtractOptions | None = None,
) -> ExtractResult:
    """Convenience one-shot helper used by tests and scripts."""
    return FaceLandmarkerExtractor(options).extract(path)
