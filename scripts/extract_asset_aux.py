"""Extract optional W5 asset-training aids from an H3 clip (local, zero API).

Two MediaPipe models are used in an isolated environment (the main training
``.venv`` does not need MediaPipe):

* Face Landmarker -> per-frame ``head/face/eye_l/eye_r/mouth`` boxes for
  ``regions.npz`` and the face-region loss / face-PSNR metrics.
* Selfie multiclass segmenter -> soft character masks (``1 - P(background)``)
  for the optional alpha BCE and mask-IoU evaluation.  The multiclass model is
  preferred over the binary selfie model because the latter also paints the
  desk lamp in the 溟月 aquarium scene as "person".

Model files (public, ~3.6 MB and ~16 MB)::

    runs/labels_baseline/model/face_landmarker.task
    tmp/b5_asset/model/selfie_multiclass_256x256.tflite

Download URLs are in ``nru.labels.mediapipe_extractor.MODEL_URL`` and
``SELFIE_MULTICLASS_URL`` below.  Run with the isolated label environment::

    tmp/labels_env/Scripts/python.exe scripts/extract_asset_aux.py \
        --root data/teacher_whale/asset_mingyue

Outputs are written to ``<root>/_aux`` and ``<root>/_masks``; pass ``--aux``
and ``--masks`` of :mod:`scripts.build_asset_clips` afterwards.  This script is
optional: ``build_asset_clips.py`` also works without masks/regions (the alpha
BCE and face-region weighting are then skipped).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SELFIE_MULTICLASS_URL = (
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
    "selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite"
)

# MediaPipe FaceMesh landmark groups (standard 468-point topology).
EYE_L = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
EYE_R = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
MOUTH = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409,
         270, 269, 267, 0, 37, 39, 40, 185]

DEFAULT_CLIPS = [
    {
        "stem": "pilot_03_face_chain_0",
        "video": "data/teacher/b2free/pilot/pilot_03_face_chain/pilot_03_face_chain_0.mp4",
        "labels": "tmp/verify/labels18/pilot_03_face_chain_0_labels.npz",
    },
    {
        "stem": "pilot_02_turn_0",
        "video": "data/teacher/b2free/pilot/pilot_02_turn/pilot_02_turn_0.mp4",
        "labels": "tmp/verify/labels18/pilot_02_turn_0_labels.npz",
    },
]


def _boxes_from_landmarks(lm: np.ndarray) -> np.ndarray:
    xs, ys = lm[:, 0], lm[:, 1]

    def group(idx: list[int]) -> list[float]:
        gx, gy = xs[idx], ys[idx]
        return [float(gx.min()), float(gy.min()), float(gx.max()), float(gy.max())]

    face = group(list(range(len(lm))))
    fx0, fy0, fx1, fy1 = face
    fw, fh = fx1 - fx0, fy1 - fy0
    head = [fx0 - 0.35 * fw, fy0 - 0.42 * fh, fx1 + 0.35 * fw, fy1 + 0.30 * fh]
    boxes = np.array([head, face, group(EYE_L), group(EYE_R), group(MOUTH)], dtype=np.float32)
    return np.clip(boxes, 0.0, 1.0)


def _read_frames(video: Path) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(video)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames, fps


def extract_clip(
    stem: str,
    video: Path,
    labels: Path,
    *,
    aux_path: Path,
    mask_dir: Path,
    face_model: Path,
    seg_model: Path,
) -> dict:
    import mediapipe as mp
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core.base_options import BaseOptions

    with np.load(labels, allow_pickle=False) as data:
        detected = np.asarray(data["detected"]).astype(bool)
        num_labels = len(detected)
    frames, fps = _read_frames(video)
    if len(frames) != num_labels:
        raise ValueError(f"{stem}: {len(frames)} frames != {num_labels} label rows")

    face_opts = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(face_model)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )
    seg_opts = vision.ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_path=str(seg_model)),
        running_mode=vision.RunningMode.VIDEO,
        output_category_mask=True,
        output_confidence_masks=True,
    )
    face = vision.FaceLandmarker.create_from_options(face_opts)
    seg = vision.ImageSegmenter.create_from_options(seg_opts)
    regions = np.zeros((len(frames), 5, 4), dtype=np.float32)
    landmark_detected = np.zeros(len(frames), dtype=bool)
    mask_dir.mkdir(parents=True, exist_ok=True)
    try:
        for i, rgb in enumerate(frames):
            timestamp = i * 1000 // 24
            image = mp.Image(
                image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)
            )
            result = face.detect_for_video(image, timestamp)
            if result.face_landmarks:
                lm = np.array(
                    [[p.x, p.y] for p in result.face_landmarks[0]], dtype=np.float32
                )
                regions[i] = _boxes_from_landmarks(lm)
                landmark_detected[i] = True
            seg_result = seg.segment_for_video(image, timestamp)
            background = seg_result.confidence_masks[0].numpy_view()[..., 0]
            soft = np.clip(1.0 - background, 0.0, 1.0)
            cv2.imwrite(
                str(mask_dir / f"{i:06d}.png"),
                (soft * 255.0 + 0.5).astype(np.uint8),
            )
    finally:
        face.close()
        seg.close()

    # Fill missing boxes by linear interpolation between detected frames.
    idx = np.nonzero(landmark_detected)[0]
    if len(idx) == 0:
        raise RuntimeError(f"{stem}: no face landmarks")
    for region in range(5):
        for edge in range(4):
            regions[:, region, edge] = np.interp(
                np.arange(len(frames), dtype=np.float64),
                idx,
                regions[idx, region, edge],
            )
    aux_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        aux_path,
        regions=regions.astype(np.float32),
        landmark_detected=landmark_detected,
        label_detected=detected,
        fps=np.array([fps], dtype=np.float32),
    )
    return {
        "stem": stem,
        "frames": len(frames),
        "fps": fps,
        "landmark_detected": int(landmark_detected.sum()),
        "label_detected": int(detected.sum()),
        "masks": len(frames),
        "aux": str(aux_path),
        "masks_dir": str(mask_dir),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT / "data/teacher_whale/asset_mingyue",
        help="dataset root; _aux/ and _masks/ are written below it",
    )
    parser.add_argument(
        "--face-model",
        type=Path,
        default=ROOT / "runs/labels_baseline/model/face_landmarker.task",
    )
    parser.add_argument(
        "--seg-model",
        type=Path,
        default=ROOT / "tmp/b5_asset/model/selfie_multiclass_256x256.tflite",
    )
    parser.add_argument("--stem", help="only this clip stem")
    args = parser.parse_args(argv)

    clips = [c for c in DEFAULT_CLIPS if args.stem in (None, c["stem"])]
    if not clips:
        raise SystemExit(f"unknown stem {args.stem!r}")
    for clip in clips:
        info = extract_clip(
            clip["stem"],
            ROOT / clip["video"],
            ROOT / clip["labels"],
            aux_path=args.root / "_aux" / f"{clip['stem']}_aux.npz",
            mask_dir=args.root / "_masks" / clip["stem"],
            face_model=args.face_model,
            seg_model=args.seg_model,
        )
        print(
            f"{info['stem']}: frames={info['frames']} masks={info['masks']} "
            f"landmark_det={info['landmark_detected']} label_det={info['label_detected']}"
        )
    print(f"wrote {args.root / '_aux'} and {args.root / '_masks'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
