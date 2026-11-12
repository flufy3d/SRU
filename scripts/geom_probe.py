"""Extract MediaPipe 478 landmarks for the geometry-fusion probe.

Runs in the isolated ``tmp/labels_env`` interpreter (MediaPipe installed).
Saves normalised landmarks for a stratified sample of grey frames and both H3
pilots.  The main venv consumes the npz to test whether iris/eyelid/lip geometry
explains the weak dims better than face texture.

    tmp/labels_env/Scripts/python.exe scripts/geom_probe.py --grey 300 --h3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "runs" / "labels_baseline" / "model" / "face_landmarker.task"
OUT = ROOT / "runs" / "weak_dims_audit"
POOL = ROOT / "data" / "pool512" / "train"


def _landmarker():
    import mediapipe as mp
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core.base_options import BaseOptions

    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.3,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )
    return mp, vision.FaceLandmarker.create_from_options(options)


def _detect(landmarker, rgb: np.ndarray):
    import mediapipe as mp

    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    result = landmarker.detect(image)
    if not result.face_landmarks:
        return None
    pts = np.array([[p.x, p.y, p.z] for p in result.face_landmarks[0]], dtype=np.float32)
    return pts


def grey_frames(count: int) -> list[tuple[str, int, Path]]:
    split = json.loads((ROOT / "runs" / "label_regressor" / "split.json").read_text())
    clips = sorted(split["val"])
    out = []
    per = max(1, count // len(clips))
    for clip_id in clips:
        name = clip_id.split("/")[-1]
        frames = sorted((POOL / name / "frames").glob("*.png"))
        picks = np.linspace(0, len(frames) - 1, per).round().astype(int)
        out.extend((name, int(i), frames[i]) for i in picks)
    return out[:count]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--grey", type=int, default=300)
    parser.add_argument("--h3", action="store_true")
    args = parser.parse_args(argv)
    mp, landmarker = _landmarker()
    try:
        # grey images
        items = grey_frames(args.grey)
        pts = np.zeros((len(items), 478, 3), dtype=np.float32)
        ok = np.zeros(len(items), dtype=bool)
        names, frames = [], []
        from PIL import Image

        for i, (name, frame, path) in enumerate(items):
            with Image.open(path) as image:
                rgb = np.asarray(image.convert("RGB"))
            result = _detect(landmarker, rgb)
            if result is not None:
                pts[i] = result
                ok[i] = True
            names.append(name)
            frames.append(frame)
            if (i + 1) % 50 == 0:
                print(f"[grey] {i + 1}/{len(items)} ok={ok.sum()}", flush=True)
        np.savez_compressed(
            OUT / "geom_grey.npz", landmarks=pts, ok=ok,
            names=np.array(names), frames=np.array(frames),
        )
        print(f"[grey] saved {ok.sum()}/{len(items)}")

        if args.h3:
            import cv2

            for name, path in (
                ("pilot_02_turn", ROOT / "data/teacher/b2free/pilot/pilot_02_turn/pilot_02_turn_0.mp4"),
                ("pilot_03_face_chain", ROOT / "data/teacher/b2free/pilot/pilot_03_face_chain/pilot_03_face_chain_0.mp4"),
            ):
                cap = cv2.VideoCapture(str(path))
                vids = []
                while True:
                    ok_frame, bgr = cap.read()
                    if not ok_frame:
                        break
                    vids.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                cap.release()
                pts = np.zeros((len(vids), 478, 3), dtype=np.float32)
                ok = np.zeros(len(vids), dtype=bool)
                for i, rgb in enumerate(vids):
                    result = _detect(landmarker, rgb)
                    if result is not None:
                        pts[i] = result
                        ok[i] = True
                np.savez_compressed(OUT / f"geom_{name}.npz", landmarks=pts, ok=ok)
                print(f"[h3] {name} {ok.sum()}/{len(vids)}")
    finally:
        landmarker.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
