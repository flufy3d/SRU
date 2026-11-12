"""MediaPipe face-box detection for H3 pilot videos (W2).

This helper intentionally avoids torch so it can run in the isolated
``tmp/labels_env`` interpreter that has MediaPipe installed:

    tmp/labels_env/Scripts/python.exe -m nru.labels.regressor.h3_boxes \
        --video data/teacher/b2free/pilot/pilot_02_turn/pilot_02_turn_0.mp4 \
        --out runs/label_regressor/h3/pilot_02_turn_boxes.npz

The stored box is the normalised bounding box of the 478 face landmarks.  The
main training venv later applies the same square crop + 30% pad used for the
grey pool (see :func:`nru.labels.regressor.dataset.crop_image`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL = ROOT / "runs" / "labels_baseline" / "model" / "face_landmarker.task"


def _cv2():
    try:
        import cv2  # type: ignore

        return cv2
    except Exception:  # pragma: no cover - environment dependent
        return None


def read_video_bgr(path: str | Path) -> tuple[list[np.ndarray], float]:
    """Read RGB uint8 frames using OpenCV (available in the labels env)."""
    cv2 = _cv2()
    if cv2 is None:  # pragma: no cover
        import imageio.v2 as iio

        reader = iio.get_reader(str(path))
        meta = reader.get_meta_data()
        frames = [np.asarray(frame)[..., :3] for frame in reader]
        reader.close()
        return frames, float(meta.get("fps", 24.0))
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 24.0)
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, bgr = capture.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    if not frames:
        raise ValueError(f"video has no frames: {path}")
    return frames, fps


def detect_face_boxes(
    frames: Sequence[np.ndarray],
    model_path: str | Path = DEFAULT_MODEL,
    *,
    min_detection_confidence: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(boxes (T,4) normalised, detected (T,), landmark_count (T,))``."""
    import mediapipe as mp  # type: ignore
    from mediapipe.tasks.python import vision  # type: ignore
    from mediapipe.tasks.python.core.base_options import BaseOptions  # type: ignore

    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"face landmarker model not found: {model_path}")
    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=float(min_detection_confidence),
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )
    landmarker = vision.FaceLandmarker.create_from_options(options)
    boxes = np.zeros((len(frames), 4), dtype=np.float32)
    detected = np.zeros(len(frames), dtype=bool)
    counts = np.zeros(len(frames), dtype=np.int32)
    try:
        for index, rgb in enumerate(frames):
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            result = landmarker.detect(image)
            if not result.face_landmarks:
                continue
            landmarks = result.face_landmarks[0]
            xs = np.fromiter((p.x for p in landmarks), dtype=np.float64, count=len(landmarks))
            ys = np.fromiter((p.y for p in landmarks), dtype=np.float64, count=len(landmarks))
            box = np.array(
                [max(0.0, xs.min()), max(0.0, ys.min()), min(1.0, xs.max()), min(1.0, ys.max())],
                dtype=np.float32,
            )
            if box[2] > box[0] and box[3] > box[1]:
                boxes[index] = box
                detected[index] = True
                counts[index] = len(landmarks)
    finally:
        landmarker.close()
    return boxes, detected, counts


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Detect H3 face boxes with MediaPipe")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--min-detection-confidence", type=float, default=0.5)
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args(argv)

    frames, fps = read_video_bgr(args.video)
    if args.max_frames:
        frames = frames[: int(args.max_frames)]
    boxes, detected, counts = detect_face_boxes(
        frames, args.model, min_detection_confidence=args.min_detection_confidence
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out,
        boxes=boxes,
        detected=detected,
        landmark_count=counts,
        fps=np.array([fps], dtype=np.float32),
        num_frames=np.array([len(frames)], dtype=np.int32),
        video=np.array(str(args.video)),
        model=np.array(str(args.model)),
        meta_json=np.array(
            json.dumps(
                {
                    "video": str(args.video),
                    "fps": fps,
                    "num_frames": len(frames),
                    "detected": int(detected.sum()),
                    "detection_rate": round(float(detected.mean()), 4),
                    "box": "478-landmark bbox, normalised",
                },
                ensure_ascii=False,
            )
        ),
    )
    print(f"[h3-boxes] {args.video.name}: {int(detected.sum())}/{len(frames)} frames -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
