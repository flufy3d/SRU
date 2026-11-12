"""Numeric verification helpers for the base/asset split.

Shared by ``scripts/merge_checkpoint.py`` and ``tests/test_assets.py`` so both
use exactly the same fixed motion sequence and the same diff metrics.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import torch

from ..motion import DIM_INDEX, NUM_DIMS, motion_to_input

__all__ = [
    "VERIFY_FRAMES",
    "fixed_motion_sequence",
    "state_diff",
    "render_compare",
]

VERIFY_FRAMES = 8


def fixed_motion_sequence() -> np.ndarray:
    """Eight fixed frames covering head, eyes, brows, mouth and camera.

    Frame 0 is neutral (so velocity is zero there); frames 1-7 sweep the four
    groups separately and then combined.  Values stay inside the Motion State v0
    ranges, so ``clamp_motion`` is a no-op and the sequence is deterministic.
    """

    frames = np.zeros((VERIFY_FRAMES, NUM_DIMS), dtype=np.float32)

    def put(index: int, **values: float) -> None:
        for name, value in values.items():
            frames[index, DIM_INDEX[name]] = float(value)

    # 1: head yaw / pitch / roll.
    put(1, head_yaw=0.90, head_pitch=-0.60, head_roll=0.50)
    # 2: eyes + brows (asymmetric blink).
    put(2, eye_blink_l=1.00, eye_blink_r=0.10, brow_raise=0.80, brow_furrow=0.60)
    # 3: gaze both axes.
    put(3, eye_gaze_x=0.95, eye_gaze_y=-0.85)
    # 4: mouth open + smile + close.
    put(4, mouth_open=0.90, mouth_smile=0.80, mouth_close=0.20)
    # 5: mouth O / U / frown.
    put(5, mouth_o=0.95, mouth_u=0.35, mouth_frown=0.40)
    # 6: camera orbit + distance.
    put(6, cam_orbit_x=0.70, cam_orbit_y=-0.60, cam_distance=0.80)
    # 7: everything combined (including negative head directions).
    put(
        7,
        head_yaw=-0.70,
        head_pitch=0.55,
        head_roll=-0.45,
        eye_blink_l=0.30,
        eye_blink_r=0.90,
        eye_gaze_x=-0.75,
        eye_gaze_y=0.65,
        brow_raise=0.40,
        brow_furrow=0.30,
        mouth_open=0.35,
        mouth_smile=0.55,
        mouth_u=0.45,
        cam_orbit_x=-0.50,
        cam_orbit_y=0.40,
        cam_distance=-0.60,
    )
    return frames


def _max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    diff = a - b
    if diff.dtype in (torch.float16, torch.bfloat16):
        diff = diff.float()
    if diff.numel() == 0:
        return 0.0
    return float(diff.abs().max().item())


def state_diff(
    reference: Mapping[str, torch.Tensor],
    candidate: Mapping[str, torch.Tensor],
    *,
    per_key: bool = False,
) -> dict:
    """Compare two state dicts; ``max_abs_diff`` covers every common key."""
    missing = sorted(set(reference) - set(candidate))
    unexpected = sorted(set(candidate) - set(reference))
    shape_mismatch: dict[str, list[list[int]]] = {}
    per_key_diff: dict[str, float] = {}
    max_diff = 0.0
    bitwise = not missing and not unexpected
    for key in sorted(set(reference) & set(candidate)):
        ref = reference[key]
        cand = candidate[key]
        if tuple(ref.shape) != tuple(cand.shape):
            shape_mismatch[key] = [list(ref.shape), list(cand.shape)]
            bitwise = False
            continue
        if ref.dtype != cand.dtype:
            bitwise = False
        value = _max_abs_diff(ref, cand)
        per_key_diff[key] = value
        max_diff = max(max_diff, value)
        if not torch.equal(ref, cand):
            bitwise = False
    result = {
        "keys_equal": not missing and not unexpected,
        "missing": missing,
        "unexpected": unexpected,
        "shape_mismatch": shape_mismatch,
        "max_abs_diff": max_diff,
        "bitwise_equal": bitwise,
        "num_keys": len(set(reference) | set(candidate)),
    }
    if per_key:
        result["per_key_max_abs_diff"] = per_key_diff
    return result


@torch.inference_mode()
def render_compare(
    model_reference: torch.nn.Module,
    model_candidate: torch.nn.Module,
    motion: np.ndarray,
    *,
    resolution: int | Sequence[int] | None = None,
) -> dict:
    """Render the same motion through both models and diff image / alpha."""
    motion = np.asarray(motion, dtype=np.float32)
    if motion.ndim != 2 or motion.shape[1] != NUM_DIMS:
        raise ValueError(f"motion must be (T, {NUM_DIMS}), got {motion.shape}")
    inputs = torch.from_numpy(motion_to_input(motion))

    device_ref = next(model_reference.parameters()).device
    device_cand = next(model_candidate.parameters()).device
    model_reference.eval()
    model_candidate.eval()
    out_ref = model_reference(inputs.to(device_ref), resolution=resolution)
    out_cand = model_candidate(inputs.to(device_cand), resolution=resolution)

    result: dict = {
        "frames": int(motion.shape[0]),
        "resolution": [int(v) for v in out_ref["image"].shape[-2:]],
        "image": {},
        "alpha": {},
    }
    for name in ("image", "alpha"):
        ref = out_ref[name]
        cand = out_cand[name].to(ref.device)
        per_frame = [
            _max_abs_diff(ref[i], cand[i]) for i in range(ref.shape[0])
        ]
        result[name] = {
            "max_abs_diff": max(per_frame) if per_frame else 0.0,
            "per_frame_max_abs_diff": per_frame,
            "bitwise_equal": torch.equal(ref, cand),
        }
    result["max_abs_diff"] = max(
        result["image"]["max_abs_diff"], result["alpha"]["max_abs_diff"]
    )
    result["bitwise_equal"] = (
        result["image"]["bitwise_equal"] and result["alpha"]["bitwise_equal"]
    )
    return result
