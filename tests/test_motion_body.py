"""M3.5 身体动作 / v1 片段的快速测试。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from sru.rig import clips, motion as M

REPO = Path(__file__).resolve().parents[1]
ASSET = REPO / "tmp" / "m3_1_mingyue.sru"
CLIP = REPO / "sru" / "data" / "clips" / "body_wave.motion.json"


@pytest.fixture(scope="module")
def rig():
    if not ASSET.exists():
        pytest.skip(f"缺少 {ASSET}")
    from sru.asset.format import read_sru

    asset = read_sru(ASSET)
    return M.PoseRig.from_asset(asset)


def test_v0_pose_bitwise_matches_head_only(rig):
    motion = np.zeros(18)
    motion[0], motion[1], motion[2] = 0.7, -0.4, 0.3
    pose = rig.pose_world(motion)
    rest = rig.rest
    rel = rig.rest_relative()
    old = np.empty_like(rest)
    head = rig.head_bone
    for b in rig.order:
        p = int(rig.parents[b])
        base = rel[b].copy() if p < 0 else old[p] @ rel[b]
        if b == head:
            anchor = rest[head][:3, 3]
            r3 = M.head_world_rotation(motion)
            tr = np.eye(4)
            tr[:3, :3] = r3
            tr[:3, 3] = anchor - r3 @ anchor
            loc = np.linalg.inv(rest[int(rig.parents[head])]) @ tr @ rest[head]
            base = loc if p < 0 else old[p] @ loc
        old[b] = base
    assert np.array_equal(pose, old)


def test_body_rotations_move_expected_bones(rig):
    body = np.zeros((6, 6))
    body[0, 1] = 20.0            # spine yaw
    body[3, 0] = 70.0            # right upper arm raise
    body[3, 3] = 60.0            # right elbow
    p0 = rig.pose_world(np.zeros(18))
    p1 = rig.pose_world(np.zeros(18), body=body)
    for name in ("spine", "rightUpperArm", "rightLowerArm"):
        b = rig.humanoid[name]
        assert np.abs(p1[b] - p0[b]).max() > 1e-3
    hand = rig.humanoid["rightLowerArm"]
    assert np.linalg.norm(p1[hand][:3, 3] - p0[hand][:3, 3]) > 0.05


def test_body_clamp_ranges():
    body = np.full((6, 6), 999.0)
    b = M.body_clamped(body)
    assert b[0, 1] == 40.0 and b[0, 0] == 20.0
    assert b[2, 3] == 120.0 and b[3, 3] == 120.0
    assert np.all(b[2:4, 4:] == 0.0)
    assert np.all(b[4:] == 0.0)


def test_body_clip_format_v1():
    motion, fps, meta = clips.read_clip(CLIP)
    assert meta.get("version") in ("1.0.0", "1.1.0")
    assert meta.get("type") == "motion-state-v1"
    body = np.asarray(meta["body"], dtype=np.float64)
    assert body.shape == (motion.shape[0], 6, 6)
    assert body[:, :, :4].max() <= 120.0
    assert np.all(body[:, 2:4, 4:] == 0.0)
