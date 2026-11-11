"""Smooth clip sampling for Motion State v0.

Every clip starts at the neutral pose (all zeros) as required by the plan.
A plan is deterministic from its seed and is stored next to the clip so that
rendering and training can reproduce it exactly.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from .motion import DIM_NAMES, DIM_RANGES, NUM_DIMS, clamp_motion, velocity_from_motion

FACE_DIMS = tuple(range(15))
CAMERA_DIMS = (15, 16, 17)


def _min_jerk(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def _smoothstep(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


@dataclass
class ClipPlan:
    clip_id: str
    seed: int
    split: str
    active_dims: list[int]
    amplitudes: list[float]
    num_frames: int = 120
    fps: int = 24
    camera_enabled: bool = True
    style: str = "minjerk"
    notes: str = ""
    version: str = "0.1.0"
    extra: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> "ClipPlan":
        return cls(**json.loads(text))


def _amplitude_for(dim: int, rng: np.random.Generator) -> float:
    lo, hi = DIM_RANGES[DIM_NAMES[dim]]
    if lo >= 0.0:
        # Expression dims: avoid tiny movements, bias toward readable ones.
        return float(rng.uniform(0.35, 1.0))
    # Signed dims: random sign, magnitude 0.35..1.0.
    return float(rng.choice([-1.0, 1.0]) * rng.uniform(0.35, 1.0))


def make_plan(
    clip_id: str,
    seed: int,
    split: str = "train",
    num_frames: int = 120,
    fps: int = 24,
    forced_dims: Sequence[int] | None = None,
    min_dims: int = 3,
    max_dims: int = 6,
    camera_enabled: bool = True,
    style: str = "minjerk",
) -> ClipPlan:
    rng = np.random.default_rng(seed)
    if forced_dims is not None:
        dims = sorted({int(d) for d in forced_dims})
    else:
        k = int(rng.integers(min_dims, max_dims + 1))
        pool = list(FACE_DIMS)
        dims = sorted(rng.choice(pool, size=min(k, len(pool)), replace=False).tolist())
        if camera_enabled and rng.random() < 0.7:
            dims.extend(CAMERA_DIMS)
            dims = sorted(set(dims))
    amplitudes = [_amplitude_for(d, rng) for d in dims]
    return ClipPlan(
        clip_id=clip_id,
        seed=seed,
        split=split,
        active_dims=dims,
        amplitudes=amplitudes,
        num_frames=num_frames,
        fps=fps,
        camera_enabled=camera_enabled,
        style=style,
    )


def generate_motion(plan: ClipPlan) -> np.ndarray:
    """Generate (T,18) smooth motion, starting at neutral."""
    rng = np.random.default_rng(plan.seed + 7919)
    T = plan.num_frames
    t = np.linspace(0.0, 1.0, T, dtype=np.float32)
    motion = np.zeros((T, NUM_DIMS), dtype=np.float32)

    if not plan.active_dims:
        return motion

    # Two or three keyframes, always starting from neutral at t=0.
    n_segments = 2 if T < 90 else int(rng.integers(2, 4))
    knots = np.linspace(0.0, 1.0, n_segments + 1)
    # Slightly jitter interior knots so clips do not share one rhythm.
    for i in range(1, len(knots) - 1):
        knots[i] += float(rng.uniform(-0.08, 0.08))
    knots = np.clip(np.sort(knots), 0.0, 1.0)
    knots[0], knots[-1] = 0.0, 1.0

    for dim, amp in zip(plan.active_dims, plan.amplitudes):
        lo, hi = DIM_RANGES[DIM_NAMES[dim]]
        values = [0.0]  # first keyframe is neutral
        for _ in range(n_segments):
            if lo >= 0.0:
                values.append(float(np.clip(abs(amp) * rng.uniform(0.55, 1.0), 0.0, 1.0)))
            else:
                values.append(float(np.clip(amp * rng.uniform(0.55, 1.0), lo, hi)))
        # Optional return toward neutral at the end for half of the clips.
        if rng.random() < 0.5:
            values[-1] *= float(rng.uniform(0.0, 0.4))

        curve = np.zeros(T, dtype=np.float32)
        for seg in range(n_segments):
            a, b = knots[seg], knots[seg + 1]
            mask = (t >= a) & (t <= b)
            if b <= a:
                continue
            u = (t[mask] - a) / (b - a)
            s = _min_jerk(u) if plan.style == "minjerk" else _smoothstep(u)
            curve[mask] = values[seg] + (values[seg + 1] - values[seg]) * s
        # Add a tiny independent tremor to make the teacher less toy-like.
        if lo >= 0.0:
            curve = np.clip(curve, 0.0, 1.0)
        motion[:, dim] = curve

    # A gentle constant breathing/idle on camera distance is not applied: the
    # clip must start exactly neutral. Camera dims only move when active.
    return clamp_motion(motion)


def save_clip_arrays(out_path: str | Path, motion: np.ndarray, fps: int = 24) -> None:
    motion = np.asarray(motion, dtype=np.float32)
    np.savez(
        out_path,
        motion=motion,
        velocity=velocity_from_motion(motion, fps),
        frame=np.arange(len(motion), dtype=np.int32),
        time=np.arange(len(motion), dtype=np.float32) / float(fps),
    )
