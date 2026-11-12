"""Run a W2-compatible checkpoint on the two H3 pilots and save predictions.

    .venv/Scripts/python.exe scripts/predict_h3_checkpoint.py \
        --ckpt runs/label_regressor_hard/best.pth \
        --out-dir runs/label_regressor_hard/eval/h3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nru.labels.regressor.eval import load_checkpoint  # noqa: E402
from nru.labels.regressor.h3 import load_boxes, predict_video, read_video_rgb  # noqa: E402

SPECS = [
    ("pilot_02_turn", "data/teacher/b2free/pilot/pilot_02_turn/pilot_02_turn_0.mp4",
     "runs/label_regressor/h3/pilot_02_turn_boxes.npz"),
    ("pilot_03_face_chain", "data/teacher/b2free/pilot/pilot_03_face_chain/pilot_03_face_chain_0.mp4",
     "runs/label_regressor/h3/pilot_03_face_chain_boxes.npz"),
]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, default=ROOT / "runs/label_regressor_hard/best.pth")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs/label_regressor_hard/eval/h3")
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, config, payload = load_checkpoint(args.ckpt, device)
    print(f"[predict] ckpt={args.ckpt} epoch={payload.get('epoch')} device={device}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, video, boxes_path in SPECS:
        frames, fps = read_video_rgb(ROOT / video)
        boxes, detected = load_boxes(ROOT / boxes_path)
        result = predict_video(model, frames, boxes, detected, device=device, amp="bf16")
        np.savez(
            args.out_dir / f"{name}_pred.npz",
            motion=result["motion"].astype(np.float32),
            valid=result["valid"],
            boxes=boxes[: len(result["motion"])],
            detected=detected[: len(result["motion"])],
            fps=np.array([fps], dtype=np.float32),
            ckpt=np.array(str(args.ckpt)),
        )
        print(f"[predict] {name}: {len(result['motion'])} frames -> {args.out_dir / (name + '_pred.npz')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
