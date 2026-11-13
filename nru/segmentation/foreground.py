"""Automatic foreground masks.

Primary model: anime-seg (ISNet, Apache-2.0, ``skytnt/anime-seg`` ONNX export).
Secondary (only for the two clips that already ship one): MediaPipe
selfie-multiclass foreground.  The two are fused as a consensus; MediaPipe
components that are not near the character are rejected (the desk lamp is the
main offender).  No hand-drawn mask is ever read.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from . import color
from .config import SegmentConfig
from .face import FaceGeometry, sha256_file


@dataclass
class ForegroundResult:
    alpha: np.ndarray  # (T,H,W) float32 0..1
    anime: np.ndarray
    mediapipe: np.ndarray | None
    agreement: np.ndarray  # (T,) IoU between anime and mediapipe (or 1)


class AnimeSegmenter:
    def __init__(self, model_path: Path, input_size: int = 1024):
        import onnxruntime as ort

        self.model_path = Path(model_path)
        self.input_size = int(input_size)
        available = ort.get_available_providers()
        providers = (
            ["DmlExecutionProvider", "CPUExecutionProvider"]
            if "DmlExecutionProvider" in available
            else ["CPUExecutionProvider"]
        )
        self.session = ort.InferenceSession(str(self.model_path), providers=providers)
        self.provider = self.session.get_providers()[0]
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, rgb: np.ndarray) -> np.ndarray:
        height, width = rgb.shape[:2]
        image = Image.fromarray(np.ascontiguousarray(rgb, dtype=np.uint8)).resize(
            (self.input_size, self.input_size), Image.BILINEAR
        )
        tensor = (
            np.asarray(image, dtype=np.float32) / 255.0
        ).transpose(2, 0, 1)[None].copy()
        output = self.session.run(None, {self.input_name: tensor})[0][0, 0]
        mask = np.asarray(
            Image.fromarray(output.astype(np.float32)).resize(
                (width, height), Image.BILINEAR
            ),
            dtype=np.float32,
        )
        return np.clip(mask, 0.0, 1.0)


def _keep_roi_components(
    mask: np.ndarray,
    geom: FaceGeometry,
    *,
    min_pixels: int = 30,
    x_roi: tuple[float, float] = (0.12, 0.90),
    y_roi: tuple[float, float] = (0.0, 1.0),
) -> np.ndarray:
    """Drop disconnected blobs far from the character (lamp, fish, dust)."""
    height, width = mask.shape
    labels, count = ndi.label(mask)
    if count <= 1:
        return mask
    keep = np.zeros_like(mask)
    face_center = np.asarray([geom.fcx, geom.fcy], dtype=np.float32)
    radius = 1.9 * max(geom.fw, geom.fh)
    for index in range(1, count + 1):
        component = labels == index
        size = int(component.sum())
        if size < min_pixels:
            continue
        ys, xs = np.where(component)
        cx, cy = float(xs.mean()), float(ys.mean())
        if not (x_roi[0] * width <= cx <= x_roi[1] * width):
            continue
        if not (y_roi[0] * height <= cy <= y_roi[1] * height):
            continue
        if np.linalg.norm(np.asarray([cx, cy]) - face_center) > radius:
            continue
        keep |= component
    return keep


def _fuse(
    anime: np.ndarray,
    mediapipe: np.ndarray | None,
    geom: FaceGeometry,
    *,
    threshold: float,
) -> tuple[np.ndarray, float]:
    anime_binary = anime >= threshold
    if mediapipe is None:
        fused = color.clean_mask(anime_binary, closing=1, fill=True, min_pixels=30)
        fused = _keep_roi_components(fused, geom)
        return fused.astype(np.float32), 1.0

    mp_binary = mediapipe >= threshold
    union = anime_binary | mp_binary
    union = _keep_roi_components(union, geom)
    # Components that are only in MediaPipe are allowed if they are close to
    # the anime mask; this recovers the translucent ear-fin tips without
    # pulling in the lamp.
    labels, count = ndi.label(union)
    keep = np.zeros_like(union)
    anime_dilated = ndi.binary_dilation(anime_binary, iterations=12)
    for index in range(1, count + 1):
        component = labels == index
        if not component.any():
            continue
        overlap_anime = np.logical_and(component, anime_binary).sum()
        near_anime = np.logical_and(component, anime_dilated).sum()
        if overlap_anime > 0 or near_anime >= 0.25 * component.sum():
            keep |= component
    keep = color.clean_mask(keep, closing=1, fill=True, min_pixels=30)
    agreement = color.iou(anime_binary, mp_binary)
    # Soft alpha: take the per-pixel maximum inside the accepted region, then
    # feather the silhouette slightly.
    soft = np.maximum(anime, mediapipe)
    soft = np.where(keep, np.maximum(soft, 0.55 * keep.astype(np.float32)), 0.0)
    return np.clip(soft, 0.0, 1.0), float(agreement)


def run_foreground(
    config: SegmentConfig,
    frames: list[np.ndarray],
    mediapipe_masks: list[np.ndarray] | None,
    geometries: list[FaceGeometry],
) -> ForegroundResult:
    model_path = config.anime_seg_model
    if not model_path.is_file():
        raise FileNotFoundError(
            f"anime-seg ONNX not found at {model_path}; see docs/results/b8_residual.md "
            "for the Apache-2.0 model URL and SHA256"
        )
    segmenter = AnimeSegmenter(model_path, config.anime_seg_input)
    height, width = frames[0].shape[:2]
    count = len(frames)
    anime = np.zeros((count, height, width), dtype=np.float32)
    fused = np.zeros_like(anime)
    agreement = np.zeros(count, dtype=np.float32)
    mp_stack = (
        np.asarray(mediapipe_masks, dtype=np.float32)
        if mediapipe_masks is not None
        else None
    )
    for index, rgb in enumerate(frames):
        anime[index] = segmenter.predict(rgb)
        mp = mp_stack[index] if mp_stack is not None and index < len(mp_stack) else None
        fused[index], agreement[index] = _fuse(
            anime[index], mp, geometries[index], threshold=config.fg_threshold
        )
    return ForegroundResult(
        alpha=fused,
        anime=anime,
        mediapipe=mp_stack,
        agreement=agreement,
    )


def model_meta(path: Path) -> dict:
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "bytes": int(path.stat().st_size),
    }
