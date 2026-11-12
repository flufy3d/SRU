"""Tests for the W1 MediaPipe label extractor (pure helpers + optional smoke)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from nru.labels.mediapipe_extractor import (
    ExtractResult,
    apply_blendshape_calibration,
    apply_missing_policy,
    mediapipe_to_motion_head_deg,
    motion_from_labels,
    rotation_to_euler_deg,
)
from nru.motion import ARKIT_52, DIM_INDEX, DIM_NAMES, DIM_RANGES, NUM_DIMS

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "runs" / "labels_baseline" / "model" / "face_landmarker.task"


def _rot(axis: str, deg: float) -> np.ndarray:
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)
    if axis == "z":
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)
    raise ValueError(axis)


def _neutral_arkit() -> dict[str, float]:
    return {name: 0.0 for name in ARKIT_52}


# ---------------------------------------------------------------------------
# Pose decomposition
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "yaw,pitch,roll",
    [(0, 0, 0), (27, 0, 0), (-15, 10, -5), (30, -20, 12), (-40, 5, 20)],
)
def test_euler_decomposition_and_motion_signs(yaw: float, pitch: float, roll: float) -> None:
    r = _rot("z", roll) @ _rot("y", yaw) @ _rot("x", pitch)
    got = rotation_to_euler_deg(r)
    assert np.allclose(got, [yaw, pitch, roll], atol=1e-6)
    # Motion State: yaw/pitch are negated, roll keeps MediaPipe's sign.
    head = mediapipe_to_motion_head_deg(r)
    assert np.allclose(head, [-yaw, -pitch, roll], atol=1e-6)


def test_euler_accepts_4x4() -> None:
    m = np.eye(4)
    m[:3, :3] = _rot("y", 20)
    assert np.allclose(rotation_to_euler_deg(m), [20, 0, 0], atol=1e-6)


def test_euler_gimbal_lock_is_finite() -> None:
    r = _rot("y", 90)
    got = rotation_to_euler_deg(r)
    assert np.all(np.isfinite(got))
    assert abs(got[0] - 90) < 1e-6


# ---------------------------------------------------------------------------
# 52 -> 18D
# ---------------------------------------------------------------------------
def test_motion_from_labels_head_and_camera() -> None:
    arkit = _neutral_arkit()
    m = motion_from_labels([arkit[n] for n in ARKIT_52], (15.0, -10.0, 5.0))
    assert m.shape == (NUM_DIMS,)
    assert m[DIM_INDEX["head_yaw"]] == pytest.approx(0.5)
    assert m[DIM_INDEX["head_pitch"]] == pytest.approx(-0.5)
    assert m[DIM_INDEX["head_roll"]] == pytest.approx(0.25)
    assert np.all(m[15:18] == 0.0)  # fixed camera


def test_motion_from_labels_arkit_mapping() -> None:
    arkit = _neutral_arkit()
    arkit["eyeBlinkLeft"] = 1.0
    arkit["jawOpen"] = 0.7
    arkit["mouthSmileLeft"] = 0.4
    arkit["mouthSmileRight"] = 0.6
    arkit["mouthFunnel"] = 0.3
    arkit["mouthPucker"] = 0.2
    arkit["mouthClose"] = 0.1
    arkit["browInnerUp"] = 0.2
    arkit["browOuterUpLeft"] = 0.4
    arkit["browOuterUpRight"] = 0.6
    arkit["browDownLeft"] = 0.2
    arkit["browDownRight"] = 0.4
    arkit["eyeLookInLeft"] = 0.8
    arkit["eyeLookOutRight"] = 0.6
    arkit["eyeLookOutLeft"] = 0.1
    arkit["eyeLookInRight"] = 0.3

    m = motion_from_labels([arkit[n] for n in ARKIT_52], (0.0, 0.0, 0.0))
    assert m[DIM_INDEX["eye_blink_l"]] == pytest.approx(1.0)
    assert m[DIM_INDEX["mouth_open"]] == pytest.approx(0.7)
    assert m[DIM_INDEX["mouth_smile"]] == pytest.approx(0.5)
    assert m[DIM_INDEX["mouth_o"]] == pytest.approx(0.3)
    assert m[DIM_INDEX["mouth_u"]] == pytest.approx(0.2)
    assert m[DIM_INDEX["mouth_close"]] == pytest.approx(0.1)
    # brow_raise = inner + 0.5*(outerL+outerR), clamped at 1.
    assert m[DIM_INDEX["brow_raise"]] == pytest.approx(0.7)
    assert m[DIM_INDEX["brow_furrow"]] == pytest.approx(0.3)
    # gaze_x = 0.5*(inL + outR) - 0.5*(outL + inR)
    assert m[DIM_INDEX["eye_gaze_x"]] == pytest.approx(0.5)


def test_motion_shape_and_range_for_random_input() -> None:
    rng = np.random.default_rng(0)
    arkit = rng.random(len(ARKIT_52), dtype=np.float32)
    head = rng.uniform(-50, 50, size=3)
    m = motion_from_labels(arkit, head)
    assert m.shape == (NUM_DIMS,)
    assert np.isfinite(m).all()
    for i, name in enumerate(DIM_NAMES):
        lo, hi = DIM_RANGES[name]
        assert lo - 1e-6 <= m[i] <= hi + 1e-6, (name, m[i])


def test_motion_from_labels_validates_lengths() -> None:
    with pytest.raises(ValueError):
        motion_from_labels(np.zeros(51), (0, 0, 0))
    with pytest.raises(ValueError):
        motion_from_labels(np.zeros(52), (0, 0))


# ---------------------------------------------------------------------------
# Calibration and missing faces
# ---------------------------------------------------------------------------
def test_blendshape_calibration_neutral_to_zero_and_one_to_one() -> None:
    base = np.zeros(len(ARKIT_52), dtype=np.float32)
    base[ARKIT_52.index("mouthPucker")] = 0.84
    raw = base.copy()
    raw[ARKIT_52.index("mouthPucker")] = 1.0
    cal = apply_blendshape_calibration(raw, base)
    assert cal[ARKIT_52.index("mouthPucker")] == pytest.approx(1.0)
    assert apply_blendshape_calibration(base, base).max() == pytest.approx(0.0)
    assert cal.min() >= 0.0 and cal.max() <= 1.0


def test_blendshape_calibration_denominator_floor() -> None:
    base = np.ones(len(ARKIT_52), dtype=np.float32)
    cal = apply_blendshape_calibration(np.ones(len(ARKIT_52)), base, min_denom=0.25)
    assert np.all(cal == 0.0)


def test_missing_policy_zero_and_hold() -> None:
    arkit = np.zeros((3, len(ARKIT_52)), dtype=np.float32)
    head = np.zeros((3, 3), dtype=np.float64)
    arkit[0, 0], head[0] = 0.5, [10, 0, 0]
    arkit[2, 0], head[2] = 0.9, [20, 0, 0]
    detected = np.array([True, False, True])

    zero_a, zero_h = apply_missing_policy(arkit, head, detected, "zero")
    assert np.all(zero_a[1] == 0.0) and np.all(zero_h[1] == 0.0)

    hold_a, hold_h = apply_missing_policy(arkit, head, detected, "hold")
    assert np.allclose(hold_a[1], arkit[0])
    assert np.allclose(hold_h[1], head[0])
    # Frames without a face remain flagged as undetected.
    assert detected.tolist() == [True, False, True]

    with pytest.raises(ValueError):
        apply_missing_policy(arkit, head, detected, "bogus")


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------
def test_extract_result_curves_and_summary() -> None:
    t = 5
    motion = np.zeros((t, NUM_DIMS), dtype=np.float32)
    motion[:, DIM_INDEX["head_yaw"]] = np.linspace(-0.2, 0.2, t)
    result = ExtractResult(
        motion=motion,
        arkit=np.zeros((t, len(ARKIT_52)), dtype=np.float32),
        head_deg=np.zeros((t, 3), dtype=np.float32),
        confidence=np.ones(t, dtype=np.float32),
        detected=np.ones(t, dtype=bool),
        timestamps=np.arange(t, dtype=np.float64) / 24.0,
        fps=24.0,
        source="unit-test",
    )
    curves = result.curves()
    assert curves["dim_names"] == list(DIM_NAMES)
    assert set(curves["motion"]) == set(DIM_NAMES)
    assert len(curves["motion"]["head_yaw"]) == t
    summary = result.summary()
    assert summary["head_yaw"]["max"] == pytest.approx(0.2)
    assert json.dumps({"curves": curves, "summary": summary})  # serialisable


# ---------------------------------------------------------------------------
# CLI / optional MediaPipe smoke
# ---------------------------------------------------------------------------
def test_cli_help_without_mediapipe() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "nru.labels.cli", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--neutral-image" in proc.stdout
    assert "--pose-baseline" in proc.stdout


def test_extract_image_smoke() -> None:
    pytest.importorskip("mediapipe")
    pytest.importorskip("cv2")
    image = ROOT / "data" / "teacher" / "b2" / "tests" / "gemini_yaw30" / "v1_0.png"
    if not (MODEL.exists() and image.exists()):
        pytest.skip("model or test image missing")

    from nru.labels.mediapipe_extractor import ExtractOptions, FaceLandmarkerExtractor

    result = FaceLandmarkerExtractor(ExtractOptions(model_path=MODEL, pose_baseline="none")).extract_image(image)
    assert result.motion.shape == (1, NUM_DIMS)
    assert result.arkit.shape == (1, len(ARKIT_52))
    assert result.head_deg.shape == (1, 3)
    assert result.detected[0]
    # The "yaw30" still is actually near frontal; MediaPipe should say |yaw| < 15 deg.
    assert abs(result.head_deg[0, 0]) < 15.0
