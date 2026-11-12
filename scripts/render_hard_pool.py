"""Generate and render the E2 hard-combination clip pool (80 clips).

The A1 pool samples every Motion State dimension independently with smooth
min-jerk trajectories.  That leaves two gaps for W2:

* **no fast transients** -- blink runs have a median of 49 frames and there is
  no blink shorter than 5 frames, while H3/live-action blinks close for 2-5;
* **almost no joint mouth / extreme-pose combinations** -- frames with >=2
  mouth dims >0.3 carry 76.5% of the mouth MSE, but the joint target is rare in
  training.

This script authors 80 deterministic 120-frame 18D motions with numpy and
renders them through ``scripts/render_clip_fast.py --motion-npz`` (no change to
``nru/sampling.py``).  All clips are fixed-camera, 512 px, ``tight512`` framing,
with masks and ``regions.npz``:

* 24 fast blink clips: 3/4/5/7-frame closures, wink, half-closed, double blink,
  blink+gaze;
* 24 fast mouth clips: one-hot open/smile/frown/O/U/close and six plausible
  pairs, each event holds 8-12 frames with 3-frame transitions;
* 16 gaze saccade clips: +-0.9 x/y, four diagonals, gaze+yaw (+-0.5);
* 12 extreme head-pose combinations (yaw+pitch+roll, up to +-0.9, fixed camera);
* 4 neutral / micro-motion clips.

Ten clips are held out as ``hard-val`` (2 per category); the other 70 join the
570 original train clips.  The split is written to
``runs/label_regressor_hard/split.json``.

Usage::

    # generate motions + manifest + split, then render with 4 Blender workers
    .venv/Scripts/python.exe scripts/render_hard_pool.py --workers 4

    # only write/refresh the motion npz + manifest (no render)
    .venv/Scripts/python.exe scripts/render_hard_pool.py --generate-only

    # re-render specific clips
    .venv/Scripts/python.exe scripts/render_hard_pool.py --only "hard_blink7_.*" --overwrite

Outputs:
    tmp/hard_motion/<clip>.npz                 motion/velocity/frame/time
    data/pool512/train/<clip>/                 frames/masks/params/meta/regions
    runs/label_regressor_hard/hard_manifest.json
    runs/label_regressor_hard/hard_motion_stats.json
    runs/label_regressor_hard/split.json
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nru.motion import (  # noqa: E402
    DIM_INDEX,
    NUM_DIMS,
    clamp_motion,
    validate_motion,
    velocity_from_motion,
)

FRAMES = 120
FPS = 24
POOL = ROOT / "data" / "pool512" / "train"
MOTION_DIR = ROOT / "tmp" / "hard_motion"
RUN_DIR = ROOT / "runs" / "label_regressor_hard"
BLENDER = Path("D:/Tools/blender-4.5.16-windows-x64/blender.exe")
BLEND = ROOT / "assets" / "grey_model_fast.blend"
RENDER_SCRIPT = ROOT / "scripts" / "render_clip_fast.py"

BASE_SEED = 20261112

# Held-out hard clips: two per category (blink/mouth/gaze/head/neutral), chosen
# to cover different archetypes.  They are never in the train list.
HARD_VAL: tuple[str, ...] = (
    "hard_blink_half_02",
    "hard_blink_double_02",
    "hard_mouth_u_01",
    "hard_mouth_pair_openu_01",
    "hard_gaze_diag_pm",
    "hard_gaze_yaw_03",
    "hard_head_combo_06",
    "hard_head_combo_10",
    "hard_neutral_01",
    "hard_neutral_03",
)

# ---------------------------------------------------------------------------
# Motion authoring helpers
# ---------------------------------------------------------------------------

I = DIM_INDEX


def _zeros() -> np.ndarray:
    return np.zeros((FRAMES, NUM_DIMS), dtype=np.float32)


def _put(motion: np.ndarray, frame: int, dim: str, value: float) -> None:
    if 0 <= frame < FRAMES:
        motion[frame, I[dim]] = float(value)


def _blink_values(closed: int, peak: float = 1.0) -> list[float]:
    """One-frame attack, ``closed`` frames >=0.5, one-frame release."""
    return [0.30] + [float(peak)] * int(closed) + [0.30]


def _add_blink(motion: np.ndarray, start: int, closed: int, peak: float = 1.0) -> int:
    for k, value in enumerate(_blink_values(closed, peak)):
        _put(motion, start + k, "eye_blink_l", value)
        _put(motion, start + k, "eye_blink_r", value)
    return start + closed + 2


def _add_wink(
    motion: np.ndarray, start: int, closed: int, eye: str, peak: float = 1.0
) -> int:
    values = _blink_values(closed, peak)
    dim = "eye_blink_l" if eye == "l" else "eye_blink_r"
    for k, value in enumerate(values):
        _put(motion, start + k, dim, value)
    return start + closed + 2


def _add_hold(
    motion: np.ndarray,
    start: int,
    plateau: dict[str, float],
    *,
    hold: int,
    attack: int = 3,
    release: int = 3,
    attack_curve: tuple[float, ...] = (0.35, 0.65, 0.90),
    release_curve: tuple[float, ...] = (0.85, 0.55, 0.25),
) -> int:
    """Ramp in, hold at the plateau, ramp out.  Returns the next free frame."""
    frame = start
    for value in attack_curve[:attack]:
        for dim, peak in plateau.items():
            _put(motion, frame, dim, peak * value)
        frame += 1
    for _ in range(int(hold)):
        for dim, peak in plateau.items():
            _put(motion, frame, dim, peak)
        frame += 1
    for value in release_curve[:release]:
        for dim, peak in plateau.items():
            _put(motion, frame, dim, peak * value)
        frame += 1
    return frame


def _ramp(
    motion: np.ndarray, start: int, steps: int, dims: dict[str, tuple[float, float]]
) -> int:
    """Linear ramp for ``steps`` frames from the current value to the target."""
    for step in range(1, int(steps) + 1):
        frac = step / float(steps)
        for dim, (source, target) in dims.items():
            _put(motion, start + step - 1, dim, source + (target - source) * frac)
    return start + steps


def _gaze(motion: np.ndarray, frame: int, x: float, y: float) -> None:
    _put(motion, frame, "eye_gaze_x", x)
    _put(motion, frame, "eye_gaze_y", y)


# ---------------------------------------------------------------------------
# Clip builders
# ---------------------------------------------------------------------------


def build_fast_blink(closed: int) -> Callable[[np.ndarray, np.random.Generator], None]:
    def build(motion: np.ndarray, rng: np.random.Generator) -> None:
        # 8 events spread over 120 frames; 1-frame attack/release keeps
        # ``closed`` frames >=0.5 so event F1 sees the intended duration.
        for event in range(8):
            center = int((event + 0.5) * FRAMES / 8)
            start = center - (closed + 2) // 2 + int(rng.integers(-2, 3))
            peak = 0.95 + 0.05 * float(rng.random())
            _add_blink(motion, max(0, start), closed, peak=peak)

    return build


def build_wink(motion: np.ndarray, rng: np.random.Generator) -> None:
    for event in range(6):
        center = int((event + 0.5) * FRAMES / 6)
        closed = int(rng.integers(3, 6))
        eye = "l" if event % 2 == 0 else "r"
        _add_wink(motion, center - closed // 2, closed, eye, peak=0.97)

    # A couple of binocular blinks so a wink clip is not a pure single-eye
    # distribution.
    _add_blink(motion, 15, 3, peak=0.9)
    _add_blink(motion, 100, 4, peak=0.95)


def build_half_closed(motion: np.ndarray, rng: np.random.Generator) -> None:
    # Plateau stays below the 0.5 closed threshold on at least one eye; this is
    # the ambiguous "half closed" case the H3 audit found missing.
    for event in range(5):
        center = int((event + 0.5) * FRAMES / 5)
        hold = int(rng.integers(5, 9))
        left = 0.42 + 0.06 * float(rng.random())
        right = 0.34 + 0.10 * float(rng.random())
        _add_hold(
            motion,
            center - hold // 2,
            {"eye_blink_l": left, "eye_blink_r": right},
            hold=hold,
            attack=2,
            release=2,
            attack_curve=(0.55, 0.9),
            release_curve=(0.75, 0.3),
        )


def build_double_blink(motion: np.ndarray, rng: np.random.Generator) -> None:
    for pair in range(3):
        base = 8 + pair * 38
        closed = int(rng.integers(3, 5))
        _add_blink(motion, base, closed, peak=0.98)
        gap = int(rng.integers(6, 10))
        _add_blink(motion, base + closed + 2 + gap, closed, peak=0.96)


def build_blink_gaze(motion: np.ndarray, rng: np.random.Generator) -> None:
    # Gaze is averted while the eye closes: a real co-articulation that the A1
    # pool never produces.  A couple of plain blinks fill the gaps.
    targets = [(0.9, 0.0), (-0.9, 0.0), (0.0, 0.85), (0.7, -0.7), (-0.8, 0.6)]
    for event, (gx, gy) in enumerate(targets):
        start = 4 + event * 23
        # 2-frame saccade, hold, blink in the middle, return.
        for k in range(2):
            _gaze(motion, start + k, gx * (k + 1) / 2.0, gy * (k + 1) / 2.0)
        hold_start = start + 2
        for k in range(10):
            _gaze(motion, hold_start + k, gx, gy)
        _add_blink(motion, hold_start + 4, int(rng.integers(3, 6)), peak=1.0)
        for k in range(2):
            _gaze(motion, hold_start + 10 + k, gx * (1 - (k + 1) / 2.0), gy * (1 - (k + 1) / 2.0))
    _add_blink(motion, 2, 4, peak=0.95)
    _add_blink(motion, 114, 3, peak=0.95)


MOUTH_DIMS = ("mouth_open", "mouth_smile", "mouth_frown", "mouth_o", "mouth_u", "mouth_close")
PAIRS: dict[str, tuple[str, str]] = {
    "opensmile": ("mouth_open", "mouth_smile"),
    "openo": ("mouth_open", "mouth_o"),
    "openu": ("mouth_open", "mouth_u"),
    "smileclose": ("mouth_smile", "mouth_close"),
    "frownclose": ("mouth_frown", "mouth_close"),
    "uclose": ("mouth_u", "mouth_close"),
}


def build_mouth_onehot(dim: str) -> Callable[[np.ndarray, np.random.Generator], None]:
    def build(motion: np.ndarray, rng: np.random.Generator) -> None:
        amplitudes = [1.0, 0.68, 0.86, 0.52]
        order = rng.permutation(len(amplitudes))
        for event in range(4):
            start = 5 + event * 29 + int(rng.integers(0, 3))
            hold = int(rng.integers(8, 13))
            peak = float(amplitudes[int(order[event])])
            _add_hold(motion, start, {dim: peak}, hold=hold)

    return build


def build_mouth_pair(pair: str) -> Callable[[np.ndarray, np.random.Generator], None]:
    first, second = PAIRS[pair]

    def build(motion: np.ndarray, rng: np.random.Generator) -> None:
        # Natural co-articulation ratios: one dim dominates, the other rides
        # along at 0.45-1.0 of its own peak.
        ratios = [(1.0, 0.65), (0.72, 0.95), (0.55, 0.55), (0.9, 0.4)]
        order = rng.permutation(len(ratios))
        for event in range(4):
            start = 5 + event * 29 + int(rng.integers(0, 3))
            hold = int(rng.integers(8, 13))
            a, b = ratios[int(order[event])]
            _add_hold(motion, start, {first: a, second: b}, hold=hold)

    return build


def _saccade(
    motion: np.ndarray,
    start: int,
    target: tuple[float, float],
    *,
    hold: int,
    source: tuple[float, float] = (0.0, 0.0),
) -> int:
    """2-frame saccade to ``target``, hold, 2-frame return to ``source``."""
    frame = start
    for k in range(2):
        frac = (k + 1) / 2.0
        _gaze(
            motion,
            frame,
            source[0] + (target[0] - source[0]) * frac,
            source[1] + (target[1] - source[1]) * frac,
        )
        frame += 1
    for _ in range(int(hold)):
        _gaze(motion, frame, *target)
        frame += 1
    for k in range(2):
        frac = (k + 1) / 2.0
        _gaze(
            motion,
            frame,
            target[0] + (source[0] - target[0]) * frac,
            target[1] + (source[1] - target[1]) * frac,
        )
        frame += 1
    return frame


def build_gaze_axis(axis: str, sign: float) -> Callable[[np.ndarray, np.random.Generator], None]:
    def build(motion: np.ndarray, rng: np.random.Generator) -> None:
        frame = 3
        event = 0
        while frame < FRAMES - 14 and event < 7:
            hold = int(rng.integers(6, 11))
            if axis == "x":
                target = (0.9 * sign, 0.0)
            else:
                target = (0.0, 0.9 * sign)
            frame = _saccade(motion, frame, target, hold=hold)
            frame += int(rng.integers(3, 7))
            event += 1

    return build


def build_gaze_diag(sx: float, sy: float) -> Callable[[np.ndarray, np.random.Generator], None]:
    def build(motion: np.ndarray, rng: np.random.Generator) -> None:
        target = (0.9 * sx, 0.9 * sy)
        frame = 4
        for event in range(5):
            hold = int(rng.integers(7, 12))
            frame = _saccade(motion, frame, target, hold=hold)
            frame += int(rng.integers(4, 8))
            # Alternate between the corner and the centre so the centre is not
            # only seen in the 2-frame transitions.
            if event == 2:
                frame = _saccade(motion, frame, (0.0, 0.0), hold=6)
                frame += 3

    return build


def build_gaze_yaw(sign: float, variant: int) -> Callable[[np.ndarray, np.random.Generator], None]:
    def build(motion: np.ndarray, rng: np.random.Generator) -> None:
        yaw = 0.5 * sign
        # Fixed camera, head yaw block: neutral -> +yaw -> -yaw -> neutral.
        frames = np.arange(FRAMES, dtype=np.float32)
        profile = np.zeros(FRAMES, dtype=np.float32)
        profile[24:28] = np.linspace(0.0, yaw, 4, endpoint=False)
        profile[28:54] = yaw
        profile[54:60] = np.linspace(yaw, -yaw, 6, endpoint=False)
        profile[60:88] = -yaw
        profile[88:94] = np.linspace(-yaw, 0.0, 6)
        motion[:, I["head_yaw"]] = profile
        _ = frames
        # Gaze alternates horizontally while the head is turned; on the second
        # half add a vertical component (3/4 face + up/down).
        frame = 8
        event = 0
        while frame < FRAMES - 14 and event < 6:
            sx = 0.9 if event % 2 == 0 else -0.9
            sy = 0.55 if (variant == 1 and event >= 3) else 0.0
            frame = _saccade(motion, frame, (sx, sy), hold=int(rng.integers(6, 10)))
            frame += int(rng.integers(3, 6))
            event += 1

    return build


def build_head_combo(base: tuple[float, float, float], variant: int) -> Callable[[np.ndarray, np.random.Generator], None]:
    def build(motion: np.ndarray, rng: np.random.Generator) -> None:
        # Six 20-frame blocks: neutral, +base, partial -base, mirrored base,
        # a second partial, neutral.  Fixed camera: only head dims move.
        yaw, pitch, roll = base
        poses = [
            (0.0, 0.0, 0.0),
            (yaw, pitch, roll),
            (-0.7 * yaw, -0.7 * pitch, -0.7 * roll),
            (0.75 * yaw, -0.9 * pitch, 0.9 * roll),
            (-0.9 * yaw, 0.7 * pitch, -0.6 * roll),
            (0.25 * yaw, 0.2 * pitch, 0.25 * roll),
        ]
        current = (0.0, 0.0, 0.0)
        for block, target in enumerate(poses):
            start = block * 20
            if block == 0:
                frames = [(0.0, 0.0, 0.0)] * 4
            else:
                frames = []
                for k in range(3):
                    frac = (k + 1) / 3.0
                    frames.append(tuple(current[i] + (target[i] - current[i]) * frac for i in range(3)))
                hold = 20 - 3 if block < len(poses) - 1 else 20 - 3
                frames.extend([target] * hold)
            for offset, pose in enumerate(frames):
                if start + offset >= FRAMES:
                    break
                for dim, value in zip(("head_yaw", "head_pitch", "head_roll"), pose):
                    _put(motion, start + offset, dim, value)
            current = target if block else (0.0, 0.0, 0.0)

        # Tiny per-frame head jitter and a couple of blinks make the clip less
        # artificially static without changing the pose combo.
        for frame in range(FRAMES):
            for dim in ("head_yaw", "head_pitch", "head_roll"):
                motion[frame, I[dim]] += float(rng.normal(0.0, 0.006))
        _add_blink(motion, 47, 3, peak=0.9)
        _add_blink(motion, 101, 3, peak=0.9)
        _ = variant

    return build


def build_neutral(variant: int) -> Callable[[np.ndarray, np.random.Generator], None]:
    def build(motion: np.ndarray, rng: np.random.Generator) -> None:
        t = np.arange(FRAMES, dtype=np.float32)
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        motion[:, I["head_yaw"]] = 0.05 * np.sin(2.0 * np.pi * t / 97.0 + phase)
        motion[:, I["head_pitch"]] = 0.035 * np.sin(2.0 * np.pi * t / 83.0 + 0.7 * phase)
        motion[:, I["head_roll"]] = 0.025 * np.sin(2.0 * np.pi * t / 71.0 + 1.3 * phase)
        motion[:, I["eye_gaze_x"]] = 0.07 * np.sin(2.0 * np.pi * t / 59.0 + phase)
        motion[:, I["eye_gaze_y"]] = 0.05 * np.sin(2.0 * np.pi * t / 67.0 + 0.4 * phase)
        motion[:, I["mouth_open"]] = 0.045 + 0.025 * np.sin(2.0 * np.pi * t / 90.0)
        motion[:, I["mouth_smile"]] = 0.035 + 0.02 * np.sin(2.0 * np.pi * t / 77.0 + phase)
        motion[:, I["brow_raise"]] = 0.03 + 0.02 * np.sin(2.0 * np.pi * t / 101.0)
        for frame in range(FRAMES):
            for dim in (
                "head_yaw",
                "head_pitch",
                "head_roll",
                "eye_gaze_x",
                "eye_gaze_y",
                "mouth_open",
                "mouth_smile",
            ):
                motion[frame, I[dim]] += float(rng.normal(0.0, 0.004))
        # Sub-threshold blinks and one small O: neutral is not perfectly zero.
        for start in (18, 62, 96):
            values = [0.18, 0.26, 0.22, 0.12]
            for k, value in enumerate(values):
                _put(motion, start + k, "eye_blink_l", value)
                _put(motion, start + k, "eye_blink_r", value * 0.9)
        _add_hold(motion, 40, {"mouth_o": 0.12}, hold=5, attack=2, release=2)
        _ = variant

    return build


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------

HEAD_COMBOS: tuple[tuple[float, float, float], ...] = (
    (0.9, 0.9, 0.9),
    (0.9, -0.9, -0.9),
    (-0.9, 0.9, -0.9),
    (-0.9, -0.9, 0.9),
    (0.9, 0.5, -0.9),
    (-0.9, -0.5, 0.9),
    (0.5, 0.9, -0.5),
    (-0.5, -0.9, 0.5),
    (0.9, 0.5, 0.9),
    (-0.9, -0.5, -0.9),
    (0.9, -0.9, 0.5),
    (-0.9, 0.9, -0.5),
)


def catalog() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for closed in (3, 4, 5, 7):
        for index in range(3):
            specs.append(
                {
                    "name": f"hard_blink{closed}_{index:02d}",
                    "category": "blink",
                    "archetype": f"fast{closed}",
                    "builder": build_fast_blink(closed),
                }
            )
    for index in range(3):
        specs.append({"name": f"hard_blink_wink_{index:02d}", "category": "blink", "archetype": "wink", "builder": build_wink})
    for index in range(3):
        specs.append({"name": f"hard_blink_half_{index:02d}", "category": "blink", "archetype": "half", "builder": build_half_closed})
    for index in range(3):
        specs.append({"name": f"hard_blink_double_{index:02d}", "category": "blink", "archetype": "double", "builder": build_double_blink})
    for index in range(3):
        specs.append({"name": f"hard_blink_gaze_{index:02d}", "category": "blink", "archetype": "blink_gaze", "builder": build_blink_gaze})

    for dim in MOUTH_DIMS:
        short = dim.replace("mouth_", "")
        for index in range(2):
            specs.append(
                {
                    "name": f"hard_mouth_{short}_{index:02d}",
                    "category": "mouth",
                    "archetype": f"onehot_{short}",
                    "builder": build_mouth_onehot(dim),
                }
            )
    for pair in PAIRS:
        for index in range(2):
            specs.append(
                {
                    "name": f"hard_mouth_pair_{pair}_{index:02d}",
                    "category": "mouth",
                    "archetype": f"pair_{pair}",
                    "builder": build_mouth_pair(pair),
                }
            )

    for axis, sign in (("x", 1.0), ("x", -1.0), ("y", 1.0), ("y", -1.0)):
        tag = f"{axis}{'pos' if sign > 0 else 'neg'}"
        for index in range(2):
            specs.append(
                {
                    "name": f"hard_gaze_{tag}_{index:02d}",
                    "category": "gaze",
                    "archetype": f"axis_{tag}",
                    "builder": build_gaze_axis(axis, sign),
                }
            )
    for sx, sy, tag in ((1.0, 1.0, "pp"), (1.0, -1.0, "pm"), (-1.0, 1.0, "mp"), (-1.0, -1.0, "mm")):
        specs.append(
            {
                "name": f"hard_gaze_diag_{tag}",
                "category": "gaze",
                "archetype": f"diag_{tag}",
                "builder": build_gaze_diag(sx, sy),
            }
        )
    for index in range(4):
        sign = 1.0 if index % 2 == 0 else -1.0
        specs.append(
            {
                "name": f"hard_gaze_yaw_{index:02d}",
                "category": "gaze",
                "archetype": "gaze_yaw",
                "builder": build_gaze_yaw(sign, variant=index // 2),
            }
        )

    for index, base in enumerate(HEAD_COMBOS):
        specs.append(
            {
                "name": f"hard_head_combo_{index:02d}",
                "category": "head",
                "archetype": "yaw_pitch_roll",
                "builder": build_head_combo(base, variant=index),
            }
        )

    for index in range(4):
        specs.append(
            {
                "name": f"hard_neutral_{index:02d}",
                "category": "neutral",
                "archetype": "micro",
                "builder": build_neutral(index),
            }
        )

    names = [spec["name"] for spec in specs]
    if len(names) != 80 or len(set(names)) != 80:
        raise RuntimeError(f"catalog must contain 80 unique clips, got {len(names)}")
    if set(HARD_VAL) - set(names):
        raise RuntimeError(f"hard-val names missing from catalog: {sorted(set(HARD_VAL) - set(names))}")
    for spec in specs:
        spec["hard_val"] = spec["name"] in HARD_VAL
    return specs


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


def generate(specs: list[dict[str, Any]], overwrite: bool = False) -> dict[str, Any]:
    MOTION_DIR.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    for index, spec in enumerate(specs):
        name = spec["name"]
        rng = np.random.default_rng(BASE_SEED + index * 37)
        motion = _zeros()
        spec["builder"](motion, rng)
        motion = clamp_motion(motion)
        validate_motion(motion)
        velocity = velocity_from_motion(motion, FPS)
        path = MOTION_DIR / f"{name}.npz"
        if overwrite or not path.exists():
            np.savez(
                path,
                motion=motion,
                velocity=velocity,
                frame=np.arange(FRAMES, dtype=np.int32),
                time=np.arange(FRAMES, dtype=np.float32) / FPS,
            )
        manifest.append(
            {
                "name": name,
                "clip_id": f"train/{name}",
                "category": spec["category"],
                "archetype": spec["archetype"],
                "hard_val": bool(spec["hard_val"]),
                "frames": FRAMES,
                "fps": FPS,
                "motion_npz": str(path.relative_to(ROOT)),
                "out_dir": str((POOL / name).relative_to(ROOT)),
                "seed": BASE_SEED + index * 37,
                "active_dims": [int(i) for i in np.nonzero(np.abs(motion).max(axis=0) > 1e-6)[0]],
                "peak_abs": [round(float(v), 4) for v in np.abs(motion).max(axis=0)],
            }
        )
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    (RUN_DIR / "hard_manifest.json").write_text(
        json.dumps(
            {
                "num_clips": len(manifest),
                "num_train": sum(1 for item in manifest if not item["hard_val"]),
                "num_hard_val": sum(1 for item in manifest if item["hard_val"]),
                "hard_val": list(HARD_VAL),
                "categories": {category: sum(1 for item in manifest if item["category"] == category)
                               for category in ("blink", "mouth", "gaze", "head", "neutral")},
                "clips": manifest,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "motion_dir": str(MOTION_DIR.relative_to(ROOT)),
        "manifest": str((RUN_DIR / "hard_manifest.json").relative_to(ROOT)),
        "clips": len(manifest),
        "hard_val": len(HARD_VAL),
    }


def _runs(mask: np.ndarray) -> list[int]:
    out: list[int] = []
    run = 0
    for value in mask:
        if value:
            run += 1
        elif run:
            out.append(run)
            run = 0
    if run:
        out.append(run)
    return out


def motion_stats(specs: list[dict[str, Any]]) -> dict[str, Any]:
    """Coverage diagnostics proving the pool has fast transients/combos."""
    stats: dict[str, Any] = {"clips": {}, "summary": {}}
    blink_runs: list[int] = []
    mouth_holds: list[int] = []
    for spec in specs:
        name = spec["name"]
        motion = np.load(MOTION_ROOT_ABS / f"{name}.npz")["motion"]
        item: dict[str, Any] = {
            "category": spec["category"],
            "archetype": spec["archetype"],
            "hard_val": spec["hard_val"],
            "active_dims": [int(i) for i in np.nonzero(np.abs(motion).max(axis=0) > 1e-6)[0]],
            "peak_abs": {dim: round(float(np.abs(motion[:, I[dim]]).max()), 3) for dim in DIM_INDEX},
        }
        if spec["category"] == "blink":
            runs_l = _runs(motion[:, I["eye_blink_l"]] >= 0.5)
            runs_r = _runs(motion[:, I["eye_blink_r"]] >= 0.5)
            item["blink_runs_ge05_l"] = runs_l
            item["blink_runs_ge05_r"] = runs_r
            item["blink_closed_frames"] = int(((motion[:, I["eye_blink_l"]] >= 0.5)).sum())
            item["blink_max_run"] = max(runs_l + runs_r + [0])
            item["blink_median_run"] = float(np.median(runs_l + runs_r)) if (runs_l or runs_r) else 0.0
            blink_runs.extend(runs_l + runs_r)
        if spec["category"] == "mouth":
            wait = 0
            for d in MOUTH_DIMS:
                vals = np.where(motion[:, I[d]] >= 0.95, 1, 0)
                runs = _runs(vals >= 0.5)
                if runs:
                    mouth_holds.extend([r for r in runs])
            _ = wait
            item["mouth_active_frames"] = int((motion[:, [I[d] for d in MOUTH_DIMS]].max(axis=1) >= 0.3).sum())
            item["mouth_max"] = {d.replace("mouth_", ""): round(float(motion[:, I[d]].max()), 2) for d in MOUTH_DIMS}
        if spec["category"] == "gaze":
            max_gaze = np.abs(motion[:, [I["eye_gaze_x"], I["eye_gaze_y"]]]).max(axis=1)
            item["gaze_frames_ge06"] = int((max_gaze >= 0.6).sum())
            item["gaze_max"] = round(float(max_gaze.max()), 3)
            item["yaw_max"] = round(float(np.abs(motion[:, I["head_yaw"]]).max()), 3)
        if spec["category"] == "head":
            item["head_peak"] = {
                dim: round(float(np.abs(motion[:, I[dim]]).max()), 3)
                for dim in ("head_yaw", "head_pitch", "head_roll")
            }
            item["camera_max"] = round(float(np.abs(motion[:, 15:18]).max()), 6)
        if spec["category"] == "neutral":
            item["expr_max"] = round(float(np.abs(motion[:, 3:15]).max()), 3)
        stats["clips"][name] = item

    stats["summary"] = {
        "blink_runs_n": len(blink_runs),
        "blink_run_min": int(min(blink_runs)) if blink_runs else None,
        "blink_run_median": float(np.median(blink_runs)) if blink_runs else None,
        "blink_run_max": int(max(blink_runs)) if blink_runs else None,
        "blink_run_hist": {str(k): int(v) for k, v in zip(*np.unique(blink_runs, return_counts=True))} if blink_runs else {},
        "mouth_hold_min": int(min(mouth_holds)) if mouth_holds else None,
        "mouth_hold_median": float(np.median(mouth_holds)) if mouth_holds else None,
        "mouth_hold_max": int(max(mouth_holds)) if mouth_holds else None,
    }
    (RUN_DIR / "hard_motion_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


MOTION_ROOT_ABS = ROOT / "tmp" / "hard_motion"


# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------


def write_split(specs: list[dict[str, Any]]) -> dict[str, Any]:
    original_path = ROOT / "runs" / "label_regressor" / "split.json"
    original = json.loads(original_path.read_text(encoding="utf-8"))
    if len(original["train"]) != 570 or len(original["val"]) != 30:
        raise ValueError(
            f"unexpected W2 split sizes: {len(original['train'])}/{len(original['val'])}"
        )
    hard_train = [f"train/{spec['name']}" for spec in specs if not spec["hard_val"]]
    hard_val = [f"train/{spec['name']}" for spec in specs if spec["hard_val"]]
    split = {
        "train": list(original["train"]) + hard_train,
        "val": list(original["val"]) + hard_val,
        "val_main": list(original["val"]),
        "hard_val": hard_val,
        "seed": int(original.get("seed", 0)),
        "val_fraction": float(original.get("val_fraction", 0.05)),
        "notes": (
            "E2 hard pool: train = 570 original + 70 hard clips; val = 30 original "
            "(main comparison) + 10 hard-val (reported separately)."
        ),
    }
    path = RUN_DIR / "split.json"
    path.write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
    return {
        "path": str(path.relative_to(ROOT)),
        "train": len(split["train"]),
        "val": len(split["val"]),
        "val_main": len(split["val_main"]),
        "hard_val": len(split["hard_val"]),
    }


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _render_one(task: tuple[str, Path, Path, bool]) -> tuple[str, str, float]:
    name, npz_path, out_dir, overwrite = task
    started = time.time()
    frames_dir = out_dir / "frames"
    meta_path = out_dir / "meta.json"
    if meta_path.exists() and not overwrite:
        frames = list(frames_dir.glob("*.png")) if frames_dir.is_dir() else []
        if len(frames) == FRAMES and (out_dir / "regions.npz").exists():
            return name, "skip", 0.0
    if overwrite and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(BLENDER),
        "-b",
        str(BLEND),
        "-P",
        str(RENDER_SCRIPT),
        "--",
        "--motion-npz",
        str(npz_path),
        "--out-dir",
        str(out_dir),
        "--frames",
        str(FRAMES),
        "--fps",
        str(FPS),
        "--resolution",
        "512",
        "--mask",
        "--samples",
        "16",
        "--framing",
        "tight512",
        "--regions",
        "--split",
        "train",
        "--clip-id",
        f"train/{name}",
    ]
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    log = (proc.stdout or "") + (proc.stderr or "")
    (out_dir / "render.log").write_text(log, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"{name}: blender exited {proc.returncode}; see {out_dir / 'render.log'}")
    frames = list(frames_dir.glob("*.png")) if frames_dir.is_dir() else []
    if len(frames) != FRAMES:
        raise RuntimeError(f"{name}: expected {FRAMES} frames, got {len(frames)}")
    if not (out_dir / "regions.npz").exists() or not (out_dir / "params.npz").exists():
        raise RuntimeError(f"{name}: missing regions.npz/params.npz")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("split") != "train" or meta.get("clip_id") != f"train/{name}":
        raise RuntimeError(f"{name}: bad meta split/clip_id: {meta.get('split')} {meta.get('clip_id')}")
    return name, "rendered", time.time() - started


def render(specs: list[dict[str, Any]], workers: int, overwrite: bool, only: str | None) -> dict[str, Any]:
    pattern = re.compile(only) if only else None
    tasks = []
    for spec in specs:
        if pattern is not None and not pattern.search(spec["name"]):
            continue
        tasks.append(
            (
                spec["name"],
                MOTION_DIR / f"{spec['name']}.npz",
                POOL / spec["name"],
                bool(overwrite),
            )
        )
    started = time.time()
    results = {"rendered": [], "skipped": [], "failed": [], "seconds": 0.0}
    if workers <= 1:
        for task in tasks:
            try:
                name, status, seconds = _render_one(task)
                results["skipped" if status == "skip" else "rendered"].append(name)
                print(f"[render] {name}: {status} {seconds:.1f}s", flush=True)
            except Exception as exc:  # noqa: BLE001
                results["failed"].append({"name": task[0], "error": str(exc)})
                print(f"[render] FAILED {task[0]}: {exc}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=int(workers)) as pool:
            futures = {pool.submit(_render_one, task): task[0] for task in tasks}
            for future in as_completed(futures):
                name = futures[future]
                try:
                    _, status, seconds = future.result()
                    results["skipped" if status == "skip" else "rendered"].append(name)
                    print(f"[render] {name}: {status} {seconds:.1f}s", flush=True)
                except Exception as exc:  # noqa: BLE001
                    results["failed"].append({"name": name, "error": str(exc)})
                    print(f"[render] FAILED {name}: {exc}", flush=True)
    results["seconds"] = round(time.time() - started, 1)
    results["workers"] = int(workers)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    (RUN_DIR / "render_summary.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate-only", action="store_true", help="write motions/manifest/split, no render")
    parser.add_argument("--workers", type=int, default=4, help="parallel Blender processes")
    parser.add_argument("--overwrite", action="store_true", help="delete and re-render existing clips")
    parser.add_argument("--only", type=str, default=None, help="regex over clip names")
    parser.add_argument("--skip-split", action="store_true", help="do not rewrite split.json")
    parser.add_argument("--skip-render", action="store_true", help="alias for --generate-only")
    args = parser.parse_args(argv)

    specs = catalog()
    info = generate(specs, overwrite=args.overwrite)
    stats = motion_stats(specs)
    split = None if args.skip_split else write_split(specs)
    print(json.dumps({"generate": info, "split": split, "stats": stats["summary"]}, indent=2))

    if args.generate_only or args.skip_render:
        return 0
    if not BLENDER.exists():
        raise SystemExit(f"Blender not found: {BLENDER}")
    result = render(specs, workers=args.workers, overwrite=args.overwrite, only=args.only)
    print(
        json.dumps(
            {
                "rendered": len(result["rendered"]),
                "skipped": len(result["skipped"]),
                "failed": result["failed"],
                "seconds": result["seconds"],
                "workers": result["workers"],
            },
            indent=2,
        )
    )
    return 1 if result["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
