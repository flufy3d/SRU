"""Run the W1 MediaPipe baseline on the W2 grey held-out clips (read-only W1).

This exists purely for the W2 report's head-to-head comparison: the same clips,
the same 18D mapping, the same per-clip neutral calibration as W1's video path,
but detection is run frame-by-frame (IMAGE mode) because the grey pool is stored
as PNG frames rather than an mp4.

Run it in the isolated MediaPipe environment:

    tmp/labels_env/Scripts/python.exe -m nru.labels.regressor.mp_baseline \
        --split-file runs/label_regressor/split.json \
        --out runs/label_regressor/mp_baseline/val_mp.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_MODEL = ROOT / "runs" / "labels_baseline" / "model" / "face_landmarker.task"


def _median_first(values: np.ndarray, detected: np.ndarray, first_n: int = 3) -> np.ndarray:
    """Median of the first ``first_n`` detected rows (W1's video default)."""
    valid = np.asarray(values)[np.asarray(detected)]
    if len(valid) == 0:
        return np.zeros(values.shape[1], dtype=np.float64)
    return np.median(valid[: max(1, min(int(first_n), len(valid)))], axis=0)


def _process_clip(landmarker, mp, clip_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from nru.labels.mediapipe_extractor import (
        apply_blendshape_calibration,
        mediapipe_to_motion_head_deg,
        motion_from_labels,
    )
    from nru.motion import ARKIT_52

    frame_paths = sorted(
        (path for path in (clip_dir / "frames").iterdir() if path.suffix.lower() == ".png"),
        key=lambda path: path.name,
    )
    count = len(frame_paths)
    arkit = np.zeros((count, len(ARKIT_52)), dtype=np.float32)
    head = np.zeros((count, 3), dtype=np.float64)
    detected = np.zeros(count, dtype=bool)
    for index, path in enumerate(frame_paths):
        rgb = np.asarray(Image.open(path).convert("RGB"))
        result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        if not result.face_landmarks:
            continue
        detected[index] = True
        if result.face_blendshapes:
            scores = {c.category_name: float(c.score) for c in result.face_blendshapes[0]}
            for i, name in enumerate(ARKIT_52):
                arkit[index, i] = float(np.clip(scores.get(name, 0.0), 0.0, 1.0))
        if result.facial_transformation_matrixes:
            head[index] = mediapipe_to_motion_head_deg(np.asarray(result.facial_transformation_matrixes[0]))

    pose_offset = _median_first(head, detected)
    head = head - pose_offset
    base = _median_first(arkit, detected)
    arkit = apply_blendshape_calibration(arkit, base, 0.15)
    motion = np.zeros((count, 18), dtype=np.float32)
    for index in range(count):
        if detected[index]:
            motion[index] = motion_from_labels(arkit[index], head[index])
    return motion, detected, head


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="W1 MediaPipe baseline on W2 grey held-out clips")
    parser.add_argument("--root", type=Path, default=ROOT / "data" / "pool512" / "train")
    parser.add_argument("--split-file", type=Path, default=ROOT / "runs/label_regressor/split.json")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/label_regressor/mp_baseline/val_mp.npz")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--max-clips", type=int)
    args = parser.parse_args(argv)

    import mediapipe as mp  # type: ignore
    from mediapipe.tasks.python import vision  # type: ignore
    from mediapipe.tasks.python.core.base_options import BaseOptions  # type: ignore

    split = json.loads(args.split_file.read_text(encoding="utf-8"))
    clip_ids = list(split["val"])
    if args.max_clips:
        clip_ids = clip_ids[: int(args.max_clips)]
    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(args.model)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.5,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    landmarker = vision.FaceLandmarker.create_from_options(options)
    motions, detected_all, head_all, clip_index, frame_index = [], [], [], [], []
    try:
        for index, clip_id in enumerate(clip_ids):
            clip_dir = args.root / clip_id.split("/")[-1]
            motion, detected, head = _process_clip(landmarker, mp, clip_dir)
            motions.append(motion)
            detected_all.append(detected)
            head_all.append(head)
            clip_index.append(np.full(len(motion), index, dtype=np.int32))
            frame_index.append(np.arange(len(motion), dtype=np.int32))
            print(
                f"[mp] {clip_id}: {int(detected.sum())}/{len(detected)} detected",
                flush=True,
            )
    finally:
        landmarker.close()

    motion = np.concatenate(motions)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out,
        motion=motion,
        detected=np.concatenate(detected_all),
        head_deg=np.concatenate(head_all),
        clip_index=np.concatenate(clip_index),
        frame=np.concatenate(frame_index),
        clip_ids=np.array(clip_ids),
        meta_json=np.array(
            json.dumps(
                {
                    "extractor": "W1 mediapipe_face_landmarker (IMAGE mode per frame)",
                    "split_file": str(args.split_file),
                    "model": str(args.model),
                    "calibration": "per-clip first-3-detected pose + blendshape median (W1 video defaults)",
                    "camera_dims": "fixed at 0",
                },
                ensure_ascii=False,
            )
        ),
    )
    print(f"[mp] wrote {args.out} ({len(motion)} frames)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
