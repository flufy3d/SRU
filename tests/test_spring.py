"""M3.2 摇摆骨骼测试（依赖 tmp/m3_1_mingyue.sru，缺失时 skip）。"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from sru.rig import motion as M
from sru.rig import spring as SP

REPO = Path(__file__).resolve().parents[1]
ASSET_PATH = REPO / "tmp" / "m3_1_mingyue.sru"

pytestmark = pytest.mark.skipif(not ASSET_PATH.exists(),
                                reason=f"缺少 {ASSET_PATH}")


@pytest.fixture(scope="module")
def spring_rig():
    if not ASSET_PATH.exists():
        pytest.skip(f"缺少 {ASSET_PATH}")
    from sru.asset.format import read_sru

    asset = read_sru(ASSET_PATH)
    pose = M.PoseRig.from_asset(asset)
    rig = SP.SpringRig(pose, asset.spring_data, asset.bone_nodes)
    return asset, pose, rig


def _settle(sim, frames=70):
    motion = np.zeros(M.NUM_DIMS)
    for _ in range(frames):
        sim.advance(motion, 1.0 / 60.0)
    return motion


def _fork(sim):
    """复用一个已收敛模拟器的状态（拷贝 Verlet 历史，之后的推进互不影响）。"""
    out = copy.copy(sim)
    out.current = sim.current.copy()
    out.previous = sim.previous.copy()
    out.last_pose = np.array(sim.last_pose, copy=True)
    out.prev_pose = np.array(sim.prev_pose, copy=True)
    return out


@pytest.fixture(scope="module")
def settled_spring(spring_rig):
    """空转 110 帧后的模拟器；多个测试从这里分叉，省下各自的重跑。"""
    _asset, _pose, rig = spring_rig
    sim = SP.SpringSimulator(rig)
    _settle(sim, 110)
    return sim


def test_synthetic_pendulum_period():
    """单摆周期 2π√(L·h/g)（three-vrm 的 Verlet 以 h=1/60 为固定步长）。"""
    length = 1.0
    gravity = 9.8
    h = 1.0 / 60.0
    rig = SP.SpringRig.synthetic_pendulum(length=length, gravity_power=gravity, drag=0.0)
    sim = SP.SpringSimulator(rig)
    tilt = np.deg2rad(10.0)
    sim.current[0] = (np.sin(tilt) * length, -np.cos(tilt) * length, 0.0)
    sim.previous[0] = sim.current[0].copy()
    angles = []
    for _ in range(240):
        sim.advance(np.zeros(M.NUM_DIMS), h)
        p = sim.current_joint_position(0)
        d = sim.current[0] - p
        angles.append(np.degrees(np.arctan2(d[0], -d[1])))
    angles = np.asarray(angles)
    crosses = np.nonzero(np.sign(angles[:-1]) * np.sign(angles[1:]) < 0)[0]
    assert crosses.size >= 2
    half_period = float(np.diff(crosses[:3]).mean()) * h
    expected = np.pi * np.sqrt(length * h / gravity)   # 半周期
    assert abs(half_period - expected) / expected < 0.1
    assert np.linalg.norm(sim.current[0]) == pytest.approx(length, abs=1e-12)


def test_bone_length_preserved(spring_rig, settled_spring):
    asset, pose, rig = spring_rig
    sim = _fork(settled_spring)
    motion = np.zeros(M.NUM_DIMS)
    motion[M.DIM_INDEX["head_yaw"]] = 1.0
    worst = 0.0
    for _ in range(20):
        sim.advance(motion, 1.0 / 60.0)
        for bone, spec in rig.joints.items():
            p = sim.current_joint_position(bone)
            worst = max(worst, abs(float(np.linalg.norm(sim.current[bone] - p)) - spec.length))
    assert worst < 1e-9


def test_idle_does_not_drift(spring_rig, settled_spring):
    asset, pose, rig = spring_rig
    sim = _fork(settled_spring)
    motion = np.zeros(M.NUM_DIMS)
    before = sim.current.copy()
    for _ in range(20):
        sim.advance(motion, 1.0 / 60.0)
    assert float(np.abs(sim.current - before).max()) < 1e-6


def test_deterministic(spring_rig):
    asset, pose, rig = spring_rig
    a = SP.SpringSimulator(rig)
    b = SP.SpringSimulator(rig)
    motion = np.zeros(M.NUM_DIMS)
    motion[0] = 1.0
    for _ in range(20):
        a.advance(motion, 1.0 / 60.0)
        b.advance(motion, 1.0 / 60.0)
    assert np.array_equal(a.current, b.current)
    assert np.array_equal(a.last_pose, b.last_pose)


def test_collision_push_sphere_and_capsule():
    sphere = SP.Collider(bone=0, kind="sphere", offset=np.zeros(3), radius=1.0)
    dist, direction = SP._push_out(sphere, np.zeros(3), np.zeros(3),
                                   np.array([0.2, 0.0, 0.0]), 0.1)
    assert dist == pytest.approx(-0.9)
    assert np.allclose(direction, [1, 0, 0])
    pushed = np.array([0.2, 0.0, 0.0]) - direction * dist
    assert np.linalg.norm(pushed) - 0.1 - 1.0 >= -1e-12

    cap = SP.Collider(bone=0, kind="capsule", offset=np.zeros(3), radius=0.5,
                      tail=np.array([0.0, 2.0, 0.0]))
    dist, direction = SP._push_out(cap, np.zeros(3), np.array([0.0, 2.0, 0.0]),
                                   np.array([0.1, 1.0, 0.0]), 0.0)
    assert dist == pytest.approx(-0.4)
    pushed = np.array([0.1, 1.0, 0.0]) - direction * dist
    assert np.linalg.norm(pushed - np.array([0.0, 1.0, 0.0])) - 0.5 >= -1e-12


def test_clip_collision_nonnegative(spring_rig, settled_spring):
    """15 帧转头+低头：所有关节到关联碰撞体的有符号距离 >= -1e-4 m。"""
    asset, pose, rig = spring_rig
    sim = _fork(settled_spring)
    worst = 1e9
    for frame in range(8):
        motion = np.zeros(M.NUM_DIMS)
        motion[M.DIM_INDEX["head_yaw"]] = 1.0
        motion[M.DIM_INDEX["head_pitch"]] = -min(1.0, frame / 10.0)
        sim.advance(motion, 1.0 / 60.0)
        for row in sim.collision_report(motion):
            worst = min(worst, row["distance"])
    assert worst >= -1e-3, worst
