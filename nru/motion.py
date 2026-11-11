"""Motion State v0: schema, ARKit mapping and Blender mapping.

Pure Python (numpy only) so Blender's bundled Python and the training
environment can both import it.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

MOTION_VERSION = "0.1.0"

DIM_NAMES: tuple[str, ...] = (
    "head_yaw",
    "head_pitch",
    "head_roll",
    "eye_blink_l",
    "eye_blink_r",
    "eye_gaze_x",
    "eye_gaze_y",
    "brow_raise",
    "brow_furrow",
    "mouth_open",
    "mouth_smile",
    "mouth_frown",
    "mouth_o",
    "mouth_u",
    "mouth_close",
    "cam_orbit_x",
    "cam_orbit_y",
    "cam_distance",
)

DIM_INDEX: dict[str, int] = {name: i for i, name in enumerate(DIM_NAMES)}
NUM_DIMS = len(DIM_NAMES)

# (lo, hi) for the stored value. Expression dims are clamped to [0, 1] at drive time.
DIM_RANGES: dict[str, tuple[float, float]] = {
    "head_yaw": (-1.0, 1.0),
    "head_pitch": (-1.0, 1.0),
    "head_roll": (-1.0, 1.0),
    "eye_blink_l": (0.0, 1.0),
    "eye_blink_r": (0.0, 1.0),
    "eye_gaze_x": (-1.0, 1.0),
    "eye_gaze_y": (-1.0, 1.0),
    "brow_raise": (0.0, 1.0),
    "brow_furrow": (0.0, 1.0),
    "mouth_open": (0.0, 1.0),
    "mouth_smile": (0.0, 1.0),
    "mouth_frown": (0.0, 1.0),
    "mouth_o": (0.0, 1.0),
    "mouth_u": (0.0, 1.0),
    "mouth_close": (0.0, 1.0),
    "cam_orbit_x": (-1.0, 1.0),
    "cam_orbit_y": (-1.0, 1.0),
    "cam_distance": (-1.0, 1.0),
}

DEFAULT_FPS = 24

# ARKit blendshape names (the 52 used by Live Link Face / iFacialMocap).
ARKIT_52: tuple[str, ...] = (
    "eyeBlinkLeft", "eyeLookDownLeft", "eyeLookInLeft", "eyeLookOutLeft",
    "eyeLookUpLeft", "eyeSquintLeft", "eyeWideLeft",
    "eyeBlinkRight", "eyeLookDownRight", "eyeLookInRight", "eyeLookOutRight",
    "eyeLookUpRight", "eyeSquintRight", "eyeWideRight",
    "jawForward", "jawLeft", "jawRight", "jawOpen",
    "mouthClose", "mouthFunnel", "mouthPucker", "mouthLeft", "mouthRight",
    "mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthDimpleLeft", "mouthDimpleRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthPressLeft", "mouthPressRight", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthUpperUpLeft", "mouthUpperUpRight",
    "browDownLeft", "browDownRight", "browInnerUp",
    "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "noseSneerLeft", "noseSneerRight", "tongueOut",
)


def clamp(value: float, lo: float, hi: float) -> float:
    return min(max(float(value), lo), hi)


def clamp_motion(motion: np.ndarray) -> np.ndarray:
    """Clamp a (..., 18) array to the declared ranges."""
    motion = np.asarray(motion, dtype=np.float32)
    if motion.shape[-1] != NUM_DIMS:
        raise ValueError(f"expected last dim {NUM_DIMS}, got {motion.shape}")
    lo = np.array([DIM_RANGES[n][0] for n in DIM_NAMES], dtype=np.float32)
    hi = np.array([DIM_RANGES[n][1] for n in DIM_NAMES], dtype=np.float32)
    return np.clip(motion, lo, hi)


def validate_motion(motion: np.ndarray) -> None:
    motion = np.asarray(motion)
    if motion.ndim != 2 or motion.shape[1] != NUM_DIMS:
        raise ValueError(f"motion must be (T, {NUM_DIMS}), got {motion.shape}")
    if not np.isfinite(motion).all():
        raise ValueError("motion contains NaN/Inf")
    lo = np.array([DIM_RANGES[n][0] for n in DIM_NAMES])
    hi = np.array([DIM_RANGES[n][1] for n in DIM_NAMES])
    if np.any(motion < lo - 1e-5) or np.any(motion > hi + 1e-5):
        bad = np.argwhere((motion < lo - 1e-5) | (motion > hi + 1e-5))
        raise ValueError(f"motion out of range at indices {bad[:5].tolist()}")


def velocity_from_motion(motion: np.ndarray, fps: float = DEFAULT_FPS) -> np.ndarray:
    """Per-frame velocity, rescaled to the 24fps training convention."""
    motion = np.asarray(motion, dtype=np.float32)
    vel = np.zeros_like(motion)
    if len(motion) > 1:
        vel[1:] = (motion[1:] - motion[:-1]) * (DEFAULT_FPS / float(fps))
    return vel


def motion_to_input(motion: np.ndarray, velocity: np.ndarray | None = None) -> np.ndarray:
    """(T,18) -> (T,36) frame-network input."""
    motion = np.asarray(motion, dtype=np.float32)
    if velocity is None:
        velocity = velocity_from_motion(motion)
    return np.concatenate([motion, np.asarray(velocity, dtype=np.float32)], axis=-1)


def _arkit_get(arkit: Mapping[str, float], name: str) -> float:
    value = arkit.get(name, 0.0)
    if value is None:
        return 0.0
    return float(value)


def _head_component(head_deg: Sequence[float] | None, index: int, scale: float) -> float:
    if head_deg is None:
        return 0.0
    if len(head_deg) != 3:
        raise ValueError("head_deg must be (yaw, pitch, roll) in degrees")
    return clamp(float(head_deg[index]) / float(scale), -1.0, 1.0)


def arkit_to_motion(
    arkit: Mapping[str, float],
    head_deg: Sequence[float] | None = None,
    camera: Sequence[float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Map 52 ARKit blendshapes (+ optional head angles in degrees) to Motion State v0."""
    g = lambda name: _arkit_get(arkit, name)  # noqa: E731

    gaze_x = 0.5 * (g("eyeLookInLeft") + g("eyeLookOutRight")) - 0.5 * (
        g("eyeLookOutLeft") + g("eyeLookInRight")
    )
    gaze_y = 0.5 * (g("eyeLookUpLeft") + g("eyeLookUpRight")) - 0.5 * (
        g("eyeLookDownLeft") + g("eyeLookDownRight")
    )

    motion = np.zeros(NUM_DIMS, dtype=np.float32)
    motion[0] = _head_component(head_deg, 0, 30.0)
    motion[1] = _head_component(head_deg, 1, 20.0)
    motion[2] = _head_component(head_deg, 2, 20.0)
    motion[3] = clamp(g("eyeBlinkLeft"), 0.0, 1.0)
    motion[4] = clamp(g("eyeBlinkRight"), 0.0, 1.0)
    motion[5] = clamp(gaze_x, -1.0, 1.0)
    motion[6] = clamp(gaze_y, -1.0, 1.0)
    motion[7] = clamp(g("browInnerUp") + 0.5 * (g("browOuterUpLeft") + g("browOuterUpRight")), 0.0, 1.0)
    motion[8] = clamp(0.5 * (g("browDownLeft") + g("browDownRight")), 0.0, 1.0)
    motion[9] = clamp(g("jawOpen"), 0.0, 1.0)
    motion[10] = clamp(0.5 * (g("mouthSmileLeft") + g("mouthSmileRight")), 0.0, 1.0)
    motion[11] = clamp(0.5 * (g("mouthFrownLeft") + g("mouthFrownRight")), 0.0, 1.0)
    motion[12] = clamp(g("mouthFunnel"), 0.0, 1.0)
    motion[13] = clamp(g("mouthPucker"), 0.0, 1.0)
    motion[14] = clamp(g("mouthClose"), 0.0, 1.0)
    if len(camera) != 3:
        raise ValueError("camera must be (orbit_x, orbit_y, distance)")
    motion[15:18] = np.clip(np.asarray(camera, dtype=np.float32), -1.0, 1.0)
    return motion


def motion_to_blender(motion: Sequence[float]) -> dict:
    """Return semantic Blender parameters.

    bones: world-axis Euler angles (radians) keyed by bone name. The Blender
    script converts these to the bone's local space.
    """
    m = np.asarray(motion, dtype=np.float32)
    if m.shape != (NUM_DIMS,):
        raise ValueError(f"expected ({NUM_DIMS},), got {m.shape}")
    m = clamp_motion(m)

    # Same shape key driven by several dims: take the max, never sum.
    sk: dict[str, float] = {}

    def put(name: str, value: float) -> None:
        value = clamp(value, 0.0, 1.0)
        sk[name] = max(sk.get(name, 0.0), value)

    put("eyeBlinkLeft", m[3])
    put("eyeBlinkRight", m[4])
    put("browInnerUp", 0.8 * m[7])
    put("browOuterUpLeft", m[7])
    put("browOuterUpRight", m[7])
    put("browDownLeft", 0.8 * m[8])
    put("browDownRight", 0.8 * m[8])
    put("browInnerUp", 0.2 * m[8])
    put("jawOpen", m[9])
    put("mouthSmileLeft", m[10])
    put("mouthSmileRight", m[10])
    put("mouthFrownLeft", m[11])
    put("mouthFrownRight", m[11])
    put("mouthFunnel", m[12])
    put("mouthPucker", m[13])
    put("mouthClose", m[14])

    d = math.radians
    bones = {
        "head": (d(20.0 * m[1]), d(20.0 * m[2]), d(30.0 * m[0])),
        "eye.L": (d(20.0 * m[6]), 0.0, d(25.0 * m[5])),
        "eye.R": (d(20.0 * m[6]), 0.0, d(25.0 * m[5])),
    }
    camera = {
        "azimuth_deg": 20.0 * float(m[15]),
        "elevation_deg": 15.0 * float(m[16]),
        "distance_scale": 1.0 + 0.15 * float(m[17]),
    }
    return {
        "motion_version": MOTION_VERSION,
        "shape_keys": sk,
        "bones": bones,
        "camera": camera,
        "reserved": {},
    }


def read_arkit_csv(path: str | Path) -> tuple[list[np.ndarray], dict]:
    """Read a Live Link Face-style CSV.

    Accepts columns prefixed with ``FaceBlendShape.`` and optional
    ``HeadYaw``/``HeadPitch``/``HeadRoll`` (degrees). Returns motions and meta.
    """
    path = Path(path)
    motions: list[np.ndarray] = []
    head_deg = [0.0, 0.0, 0.0]
    timestamps: list[float] = []
    fps = 60.0
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"{path}: no header")
        for row in reader:
            arkit: dict[str, float] = {}
            timestamp: float | None = None
            for key, value in row.items():
                if key is None or value is None or value == "":
                    continue
                name = key.strip()
                if name.startswith("FaceBlendShape."):
                    name = name[len("FaceBlendShape."):]
                if name in ARKIT_52:
                    try:
                        arkit[name] = float(value)
                    except ValueError:
                        pass
                elif name in ("HeadYaw", "HeadPitch", "HeadRoll"):
                    try:
                        head_deg[("HeadYaw", "HeadPitch", "HeadRoll").index(name)] = float(value)
                    except ValueError:
                        pass
                elif name.lower() in ("timestamp", "time", "timecode"):
                    try:
                        timestamp = float(value)
                    except ValueError:
                        pass
            if timestamp is not None:
                timestamps.append(timestamp)
            motions.append(arkit_to_motion(arkit, head_deg=head_deg))
    if not motions:
        raise ValueError(f"{path}: no rows")
    if len(timestamps) == len(motions) and len(timestamps) > 1:
        duration = timestamps[-1] - timestamps[0]
        if duration > 1e-6:
            fps = (len(timestamps) - 1) / duration
    return motions, {"fps": fps, "source": str(path), "num_frames": len(motions)}


def _resample(motions: Iterable[np.ndarray], fps_in: float, fps_out: float, num_frames: int) -> np.ndarray:
    arr = np.asarray(list(motions), dtype=np.float32)
    if len(arr) == 1:
        return np.repeat(arr, num_frames, axis=0)
    t_in = np.arange(len(arr)) / fps_in
    t_out = np.arange(num_frames) / fps_out
    out = np.empty((num_frames, NUM_DIMS), dtype=np.float32)
    for d in range(NUM_DIMS):
        out[:, d] = np.interp(t_out, t_in, arr[:, d])
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Motion State v0 utilities")
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--arkit-csv", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--camera", type=float, nargs=3, default=(0.0, 0.0, 0.0))
    args = parser.parse_args(argv)

    if args.selftest:
        assert len(DIM_NAMES) == 18
        assert len(set(DIM_NAMES)) == 18
        neutral = np.zeros(NUM_DIMS, dtype=np.float32)
        validate_motion(neutral[None])
        v = velocity_from_motion(np.stack([neutral, neutral + 0.1]))
        assert np.allclose(v[1], 0.1)
        arkit = {name: 0.0 for name in ARKIT_52}
        arkit["eyeBlinkLeft"] = 1.0
        arkit["jawOpen"] = 0.5
        arkit["mouthSmileLeft"] = 1.0
        arkit["mouthSmileRight"] = 1.0
        m = arkit_to_motion(arkit, head_deg=(15.0, -10.0, 5.0))
        assert abs(m[3] - 1.0) < 1e-6
        assert abs(m[9] - 0.5) < 1e-6
        assert abs(m[10] - 1.0) < 1e-6
        assert abs(m[0] - 0.5) < 1e-6
        b = motion_to_blender(m)
        assert b["shape_keys"]["eyeBlinkLeft"] == 1.0
        assert b["shape_keys"]["jawOpen"] == 0.5
        print("motion selftest: OK")
        return 0

    if args.arkit_csv:
        if args.out is None:
            parser.error("--out is required with --arkit-csv")
        motions, meta = read_arkit_csv(args.arkit_csv)
        num_frames = int(round(args.seconds * args.fps))
        arr = _resample(motions, meta["fps"], args.fps, num_frames)
        cam = np.asarray(args.camera, dtype=np.float32)
        arr[:, 15:18] = np.clip(cam, -1.0, 1.0)
        arr = clamp_motion(arr)
        vel = velocity_from_motion(arr, args.fps)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            args.out,
            motion=arr,
            velocity=vel,
            frame=np.arange(num_frames, dtype=np.int32),
            time=np.arange(num_frames, dtype=np.float32) / args.fps,
        )
        print(f"wrote {args.out} ({num_frames} frames, {args.fps} fps)")
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
