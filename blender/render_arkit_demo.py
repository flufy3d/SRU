"""Render a Live Link Face-style ARKit clip on the NRU grey model.

Usage:
    blender -b assets/grey_model.blend -P blender/render_arkit_demo.py -- \
        --csv path/to/live_link_face.csv --out-dir tmp/blender/arkit_demo \
        --seconds 5 --fps 24 --resolution 256 --mask

    # no real CSV available: generate an explicitly labelled stand-in CSV and
    # feed it through the exact same read_arkit_csv() path.
    blender -b assets/grey_model.blend -P blender/render_arkit_demo.py -- \
        --synthetic --out-dir tmp/blender/arkit_demo --mask

Output layout is identical to render_clip.py (frames/, masks/, params.npz,
meta.json, plan.json).  The synthetic CSV is written to the output directory
and its rows carry StandIn=synthetic-arkit-standin.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import bpy
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import nru_blender as nb  # noqa: E402
from nru.motion import (  # noqa: E402
    ARKIT_52,
    NUM_DIMS,
    _resample,
    clamp_motion,
    read_arkit_csv,
)
from nru.sampling import ClipPlan  # noqa: E402


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=None, help="Live Link Face CSV")
    parser.add_argument("--synthetic", action="store_true",
                        help="generate a labelled ARKit stand-in CSV")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--mask", action="store_true")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--clip-id", type=str, default=None)
    parser.add_argument("--split", type=str, default="mocap_test")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--camera", type=float, nargs=3, default=(0.0, 0.0, 0.0))
    return parser.parse_args(argv)


def _bump(t: np.ndarray, start: float, end: float) -> np.ndarray:
    """Smooth 0 -> 1 -> 0 bump between start and end seconds."""
    u = np.clip((t - start) / max(end - start, 1e-6), 0.0, 1.0)
    return np.sin(np.pi * u) ** 2


def _blink(t: np.ndarray, centers: list[float], width: float = 0.055) -> np.ndarray:
    out = np.zeros_like(t)
    for c in centers:
        out = np.maximum(out, np.exp(-0.5 * ((t - c) / width) ** 2))
    return np.clip(out, 0.0, 1.0)


def write_synthetic_csv(path: Path, seconds: float, fps_in: float = 60.0) -> None:
    """Write a deterministic Live Link Face-style CSV, clearly labelled stand-in."""
    n = int(round(seconds * fps_in))
    t = np.arange(n, dtype=np.float64) / fps_in

    yaw = 16.0 * np.sin(2.0 * math.pi * 0.22 * t)
    pitch = 9.0 * np.sin(2.0 * math.pi * 0.16 * t + 0.7)
    roll = 7.0 * np.sin(2.0 * math.pi * 0.19 * t + 1.3)

    blink_l = _blink(t, [1.1, 2.9, 4.3])
    blink_r = _blink(t, [1.13, 2.93, 4.33])

    gaze_x = 0.75 * np.sin(2.0 * math.pi * 0.23 * t + 0.2)
    gaze_y = 0.45 * np.sin(2.0 * math.pi * 0.17 * t + 0.9)
    gx_pos = np.clip(gaze_x, 0.0, 1.0)
    gx_neg = np.clip(-gaze_x, 0.0, 1.0)
    gy_pos = np.clip(gaze_y, 0.0, 1.0)
    gy_neg = np.clip(-gaze_y, 0.0, 1.0)

    brow_raise = 0.55 * _bump(t, 0.35, 1.25) + 0.30 * _bump(t, 3.6, 4.2)
    brow_furrow = 0.55 * _bump(t, 2.0, 2.7)
    smile = 0.55 * _bump(t, 1.4, 3.3)
    frown = 0.45 * _bump(t, 3.7, 4.6)
    funnel = 0.65 * _bump(t, 2.25, 2.8)
    pucker = 0.55 * _bump(t, 3.0, 3.45)
    jaw_open = 0.70 * _bump(t, 1.0, 2.15) + 0.40 * _bump(t, 3.1, 3.9)
    mouth_close = 0.45 * _bump(t, 4.1, 4.7)
    tongue = 0.35 * _bump(t, 2.3, 2.55)
    cheek = 0.30 * _bump(t, 2.0, 2.8)
    nose = 0.25 * _bump(t, 2.1, 2.6)

    rows = []
    for i in range(n):
        values = {name: 0.0 for name in ARKIT_52}
        values.update({
            "eyeBlinkLeft": blink_l[i],
            "eyeBlinkRight": blink_r[i],
            "eyeLookInLeft": gx_pos[i],
            "eyeLookOutRight": gx_pos[i],
            "eyeLookOutLeft": gx_neg[i],
            "eyeLookInRight": gx_neg[i],
            "eyeLookUpLeft": gy_pos[i],
            "eyeLookUpRight": gy_pos[i],
            "eyeLookDownLeft": gy_neg[i],
            "eyeLookDownRight": gy_neg[i],
            "browInnerUp": 0.8 * brow_raise[i],
            "browOuterUpLeft": brow_raise[i],
            "browOuterUpRight": brow_raise[i],
            "browDownLeft": 0.8 * brow_furrow[i],
            "browDownRight": 0.8 * brow_furrow[i],
            "mouthSmileLeft": smile[i],
            "mouthSmileRight": 0.92 * smile[i],
            "mouthFrownLeft": frown[i],
            "mouthFrownRight": 0.95 * frown[i],
            "jawOpen": jaw_open[i],
            "mouthFunnel": funnel[i],
            "mouthPucker": pucker[i],
            "mouthClose": mouth_close[i],
            "tongueOut": tongue[i],
            "cheekSquintLeft": cheek[i],
            "cheekSquintRight": cheek[i],
            "noseSneerLeft": nose[i],
            "noseSneerRight": nose[i],
        })
        rows.append({
            "timestamp": f"{t[i]:.6f}",
            "HeadYaw": f"{yaw[i]:.6f}",
            "HeadPitch": f"{pitch[i]:.6f}",
            "HeadRoll": f"{roll[i]:.6f}",
            "StandIn": "synthetic-arkit-standin",
            **{f"FaceBlendShape.{k}": f"{values[k]:.6f}" for k in ARKIT_52},
        })

    fieldnames = ["timestamp", "HeadYaw", "HeadPitch", "HeadRoll", "StandIn"] + [
        f"FaceBlendShape.{k}" for k in ARKIT_52
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    scene = bpy.context.scene
    if not scene.get("nru_scene_version"):
        raise RuntimeError("this script must be run on assets/grey_model.blend")
    if bool(args.csv) == bool(args.synthetic):
        raise SystemExit("pass exactly one of --csv PATH or --synthetic")

    out_dir = nb.resolve_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fps = int(args.fps)
    num_frames = int(round(float(args.seconds) * fps))

    if args.synthetic:
        csv_path = out_dir / "synthetic_arkit_standin.csv"
        write_synthetic_csv(csv_path, float(args.seconds), fps_in=60.0)
        source = "procedural"
        standin = True
        note = f"SYNTHETIC ARKit stand-in (no real CSV supplied): {csv_path.name}"
        print("WARN: --synthetic in use; this clip is a labelled stand-in, not real mocap.")
    else:
        csv_path = nb.resolve_path(args.csv)
        source = "mocap"
        standin = False
        note = f"ARKit CSV: {csv_path}"
        if not csv_path.exists():
            raise FileNotFoundError(csv_path)

    motions, csv_meta = read_arkit_csv(csv_path)
    motion = _resample(motions, csv_meta["fps"], fps, num_frames)
    motion[:, 15:18] = np.clip(np.asarray(args.camera, dtype=np.float32), -1.0, 1.0)
    motion = clamp_motion(motion)

    active = [i for i in range(NUM_DIMS) if float(np.max(np.abs(motion[:, i]))) > 1e-6]
    amplitudes = []
    for i in active:
        peak = int(np.argmax(np.abs(motion[:, i])))
        amplitudes.append(float(motion[peak, i]))
    stem = "synthetic_arkit_standin" if standin else csv_path.stem
    clip_id = args.clip_id or f"{args.split}/{stem}"
    plan = ClipPlan(
        clip_id=clip_id,
        seed=int(args.seed),
        split=args.split,
        active_dims=active,
        amplitudes=amplitudes,
        num_frames=num_frames,
        fps=fps,
        camera_enabled=any(i >= 15 for i in active),
        style="external",
        notes=note + f"; rows={csv_meta['num_frames']}, source_fps={csv_meta['fps']}",
    )

    print(
        f"ARKit demo: {'stand-in' if standin else 'csv'} rows={csv_meta['num_frames']} "
        f"-> {num_frames} frames @ {fps}fps; active dims={active}"
    )
    nb.render_clip_arrays(
        scene,
        nb.find_rig(),
        motion,
        plan,
        out_dir=out_dir,
        fps=fps,
        resolution=int(args.resolution),
        samples=int(args.samples),
        mask=bool(args.mask),
        start=int(args.start),
        end=args.end,
        clip_id=clip_id,
        split=args.split,
        source=source,
        seed=int(args.seed),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
