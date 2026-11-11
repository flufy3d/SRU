from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nru.motion import DIM_NAMES, DIM_RANGES, NUM_DIMS, validate_motion, velocity_from_motion
from nru.sampling import CAMERA_DIMS, FACE_DIMS, ClipPlan, generate_motion, make_plan

SPLIT_CONFIG = REPO_ROOT / "configs" / "split_v0.json"


def test_make_plan_is_deterministic() -> None:
    a = make_plan("train/clip_000123", seed=20261234, min_dims=3, max_dims=6)
    b = make_plan("train/clip_000123", seed=20261234, min_dims=3, max_dims=6)
    assert a.to_json() == b.to_json()
    np.testing.assert_array_equal(generate_motion(a), generate_motion(b))


def test_plan_dimension_ranges() -> None:
    for seed in range(1000, 1080):
        plan = make_plan(f"train/clip_{seed}", seed=seed, min_dims=3, max_dims=6, camera_enabled=True)
        face_count = sum(1 for d in plan.active_dims if d in FACE_DIMS)
        assert 3 <= face_count <= 6
        assert plan.active_dims == sorted(plan.active_dims)
        assert len(plan.active_dims) == len(set(plan.active_dims))
        assert len(plan.amplitudes) == len(plan.active_dims)
        assert all(0 <= d < NUM_DIMS for d in plan.active_dims)
        assert all(d in FACE_DIMS or d in CAMERA_DIMS for d in plan.active_dims)
        for dim, amp in zip(plan.active_dims, plan.amplitudes):
            lo, hi = DIM_RANGES[DIM_NAMES[dim]]
            assert lo - 1e-9 <= amp <= hi + 1e-9


def test_forced_dims_and_camera_disabled() -> None:
    plan = make_plan(
        "combo_test/combo_x",
        seed=7,
        split="combo_test",
        forced_dims=[9, 0, 15],
        camera_enabled=False,
    )
    assert plan.active_dims == [0, 9, 15]
    assert plan.split == "combo_test"
    assert len(plan.amplitudes) == 3


def test_motion_contract() -> None:
    plan = make_plan("train/clip_contract", seed=424242, min_dims=3, max_dims=6)
    motion = generate_motion(plan)
    assert motion.shape == (plan.num_frames, NUM_DIMS)
    assert motion.dtype == np.float32
    assert np.allclose(motion[0], 0.0)
    validate_motion(motion)
    velocity = velocity_from_motion(motion, plan.fps)
    assert velocity.shape == motion.shape
    assert np.allclose(velocity[0], 0.0)
    expected = (motion[1:] - motion[:-1]).astype(np.float32)
    np.testing.assert_allclose(velocity[1:], expected, atol=1e-6)


def test_plan_json_roundtrip() -> None:
    plan = make_plan("train/clip_roundtrip", seed=99, min_dims=3, max_dims=4)
    plan.extra = {"hello": "world"}
    restored = ClipPlan.from_json(plan.to_json())
    assert restored == plan


@pytest.mark.skipif(not SPLIT_CONFIG.is_file(), reason="configs/split_v0.json not generated")
def test_split_v0_config_invariants() -> None:
    config = json.loads(SPLIT_CONFIG.read_text(encoding="utf-8"))
    assert config["name"] == "split_v0"
    assert config["motion_version"] == "0.1.0"
    assert config["fps"] == 24
    assert config["num_frames"] == 120

    splits = config["splits"]
    assert splits["train"]["count"] == 600
    assert splits["combo_test"]["count"] == 40
    assert splits["mocap_test"]["count"] == 5
    assert len(splits["train"]["clips"]) == 600
    assert len(splits["combo_test"]["clips"]) == 40
    assert len(splits["mocap_test"]["clips"]) == 5

    per_dim = config["coverage"]["per_dim"]
    assert [row["dim"] for row in per_dim] == list(range(NUM_DIMS))
    assert all(row["train"] >= 20 for row in per_dim)

    checks = config["checks"]
    for key in (
        "train_each_dim_at_least_min",
        "combo_active_sets_disjoint_from_train",
        "combo_signatures_disjoint_from_train",
        "combo_unique",
        "all_first_frame_neutral",
        "all_velocity_first_zero",
    ):
        assert checks[key] is True, key

    train_sets = {tuple(clip["active_dims"]) for clip in splits["train"]["clips"]}
    combo_sets = {tuple(clip["active_dims"]) for clip in splits["combo_test"]["clips"]}
    assert not (train_sets & combo_sets)
    assert len(combo_sets) == 40

    def signature(clip: dict) -> tuple:
        return tuple(
            (int(dim), clip["amplitude_buckets"][str(dim)]) for dim in clip["active_dims"]
        )

    train_signatures = {signature(clip) for clip in splits["train"]["clips"]}
    combo_signatures = {signature(clip) for clip in splits["combo_test"]["clips"]}
    assert not (train_signatures & combo_signatures)


@pytest.mark.skipif(not (REPO_ROOT / "data" / "plans" / "mocap_test").is_dir(), reason="plans not generated")
def test_mocap_plans_and_npz_match() -> None:
    plan_dir = REPO_ROOT / "data" / "plans" / "mocap_test"
    plans = sorted(plan_dir.glob("mocap_*.json"))
    assert len(plans) == 5
    for path in plans:
        plan = ClipPlan.from_json(path.read_text(encoding="utf-8"))
        assert plan.style == "mocap"
        assert plan.split == "mocap_test"
        npz_path = Path(plan.extra["motion_npz"])
        if not npz_path.is_absolute():
            npz_path = REPO_ROOT / npz_path
        with np.load(npz_path, allow_pickle=False) as npz:
            motion = npz["motion"]
            velocity = npz["velocity"]
            frame = npz["frame"]
            time = npz["time"]
        assert motion.shape == (120, NUM_DIMS)
        assert velocity.shape == motion.shape
        assert np.array_equal(frame, np.arange(120, dtype=np.int32))
        np.testing.assert_allclose(time, np.arange(120, dtype=np.float32) / 24.0)
        validate_motion(motion)
        assert np.allclose(motion[0], 0.0)
        assert np.allclose(velocity[0], 0.0)
