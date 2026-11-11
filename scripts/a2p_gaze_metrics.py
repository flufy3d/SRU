"""Measure eye-gaze response: iris centroid shift and eye-box change.

The A2+ acceptance gate only checks that eye_gaze changes the face by a tiny
amount.  This tool answers the stronger question: *does the iris move in the
right direction?*

    python scripts/a2p_gaze_metrics.py --checkpoint runs/a2p_512_final/best.pth \
        --sweep data/sweep512 --out tmp/a2p/gaze.json

It renders the neutral frame and the +1/-1 frames of ``eye_gaze_x`` /
``eye_gaze_y``, then compares the dark-pixel (iris/pupil) centroid inside each
``regions.npz`` eye box with the ground truth.  The centroid is in crop pixels;
``shift`` is relative to neutral.  Small crops can be noisy, so the eye-box MAE
and the per-eye values are reported as well.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nru.evaluate import load_checkpoint_model  # noqa: E402
from nru.regions import REGION_INDEX, box_to_pixels  # noqa: E402

DIMS = ("eye_gaze_x", "eye_gaze_y")
SIDES = ("eye_l", "eye_r")


def _centroid(crop: np.ndarray, threshold: float = 0.35) -> tuple[float, float, int]:
    luma = crop[..., 0] * 0.299 + crop[..., 1] * 0.587 + crop[..., 2] * 0.114
    ys, xs = np.nonzero(luma < threshold)
    if len(xs) == 0:
        return float("nan"), float("nan"), 0
    return float(xs.mean()), float(ys.mean()), int(len(xs))


def _crop(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    y0, y1, x0, x1 = box
    return image[y0:y1, x0:x1]


def _render(model, motion: np.ndarray, device: torch.device, resolution: tuple[int, int]) -> np.ndarray:
    velocity = np.zeros_like(motion, dtype=np.float32)
    outputs = []
    with torch.no_grad():
        for start in range(0, len(motion), 8):
            batch = torch.from_numpy(motion[start : start + 8].astype(np.float32)).to(device)
            vel = torch.from_numpy(velocity[start : start + 8]).to(device)
            pred = model(torch.cat([batch, vel], dim=1), resolution=resolution)["image"]
            outputs.append(pred.float().clamp(0.0, 1.0).cpu().numpy().transpose(0, 2, 3, 1))
    return np.concatenate(outputs, axis=0)


def measure(args) -> dict[str, Any]:
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    model, _config, _ = load_checkpoint_model(args.checkpoint, device=device)
    sweep = Path(args.sweep)
    motion = np.load(sweep / "motion.npy")
    labels = json.loads((sweep / "labels.json").read_text(encoding="utf-8"))
    index = {row["dim"] + ("+" if row["value"] > 0 else "-" if row["value"] < 0 else ""): row["index"] for row in labels}
    meta = json.loads((sweep / "meta.json").read_text(encoding="utf-8")) if (sweep / "meta.json").exists() else {}
    meta_res = meta.get("resolution", [args.resolution or model.resolution[0]] * 2)
    size = int(meta_res[0] if isinstance(meta_res, (list, tuple)) else meta_res)
    resolution = (size, size)
    pred = _render(model, motion, device, resolution)
    gt = np.stack(
        [np.asarray(Image.open(sweep / "frames" / f"{i:06d}.png"), dtype=np.float32) / 255.0 for i in range(len(motion))]
    )
    regions = np.load(sweep / "regions.npz")
    neutral_pred = pred[index["neutral"]]
    neutral_gt = gt[index["neutral"]]

    rows = []
    for dim in DIMS:
        for sign in ("+", "-"):
            idx = index[dim + sign]
            row: dict[str, Any] = {"dim": dim, "sign": sign, "frame": idx, "eyes": {}}
            for side in SIDES:
                box = box_to_pixels(regions[side][0], height=size, width=size)
                if box is None:
                    continue
                gp, gg = _crop(pred[idx], box), _crop(gt[idx], box)
                np_, ng = _crop(neutral_pred, box), _crop(neutral_gt, box)
                cp, cg = _centroid(gp), _centroid(gg)
                cnp, cng = _centroid(np_), _centroid(ng)
                row["eyes"][side] = {
                    "gt_centroid": [cg[0], cg[1]],
                    "pred_centroid": [cp[0], cp[1]],
                    "gt_shift": [cg[0] - cng[0], cg[1] - cng[1]],
                    "pred_shift": [cp[0] - cnp[0], cp[1] - cnp[1]],
                    "gt_mae_vs_neutral": float(np.abs(gg - ng).mean()),
                    "pred_mae_vs_neutral": float(np.abs(gp - np_).mean()),
                }
            eyes = list(row["eyes"].values())
            if eyes:
                gt_shift = np.mean([e["gt_shift"] for e in eyes], axis=0)
                pred_shift = np.mean([e["pred_shift"] for e in eyes], axis=0)
                row["gt_shift_mean"] = gt_shift.tolist()
                row["pred_shift_mean"] = pred_shift.tolist()
                row["gt_shift_norm"] = float(np.linalg.norm(gt_shift))
                row["pred_shift_norm"] = float(np.linalg.norm(pred_shift))
                row["shift_ratio"] = (
                    float(np.linalg.norm(pred_shift) / np.linalg.norm(gt_shift))
                    if np.linalg.norm(gt_shift) > 1e-6
                    else None
                )
                row["gt_mae"] = float(np.mean([e["gt_mae_vs_neutral"] for e in eyes]))
                row["pred_mae"] = float(np.mean([e["pred_mae_vs_neutral"] for e in eyes]))
            rows.append(row)
    return {
        "checkpoint": str(args.checkpoint),
        "sweep": str(sweep),
        "resolution": list(resolution),
        "conditions": rows,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Eye-gaze iris-centroid response")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sweep", type=Path, default=ROOT / "data" / "sweep512")
    parser.add_argument("--resolution", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    result = measure(args)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
