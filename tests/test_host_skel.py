"""动画浮点段 C 金模型（`board/host/rt_skel.c`，经 `sru/rig/native.py`）与 Python 参考的对拍。

计划书已定事项第 58 条：浮点段以 C 实现为准，Python 原实现（`sru/rig/motion.py`、
`sru/rig/spring.py`）用 LAPACK / OpenBLAS，无法与 C 逐位相同，按容差对拍：

- 合成小骨架（带缩放与旋转的静止矩阵、球 / 胶囊碰撞体、链末端的 0.07 规则、摇摆关节的
  后代、v1 body / root）：蒙皮矩阵与摇摆末端差在 1e-9 m 以内；表情权重 Q16 完全相同；
- 正式资产（`tmp/m41_shade.sru`，没有就跳过）上三个内置片段，照
  `tools/render_clip.py::control_frames` 预热 120 步再逐帧推进：权重 Q16 完全相同，
  蒙皮矩阵 / 末端位置差 < 1 µm，量化后的旋转 / 平移最多差 1 LSB；
- 同一输入跑两次逐位相同；
- 片段解析与 `clips.clip_argument` 相同；超出量化范围时报错。

`rt` fixture（编模拟后端 DLL、设 SRU_RT_DLL_DIR）复用 tests/test_host_rt.py。
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from tests.test_host_rt import rt  # noqa: F401  (session fixture)

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "tmp" / "m41_shade.sru"
CLIP_DIR = ROOT / "sru" / "data" / "clips"
WARMUP = 120            # 与 tools/render_clip.py 相同
CLIP_FRAMES = 4         # 正式资产每个片段比几帧（Python 摇摆骨骼一帧约 0.1 s）


# --------------------------------------------------------------------------- 合成小骨架

def _rot(axis: str, deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    r = {"x": [[1, 0, 0], [0, c, -s], [0, s, c]],
         "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]],
         "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis]
    return np.asarray(r, dtype=np.float64)


def _local(t, axis="z", deg=0.0, scale=1.0) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = _rot(axis, deg) * scale
    m[:3, 3] = t
    return m


# 骨骼：(名字, 父, 局部变换)。hair0 带 0.95 的缩放，几根骨骼带静止旋转。
BONES = [
    ("hips", -1, _local((0.0, 1.0, 0.02), "y", 5.0)),
    ("spine", 0, _local((0.0, 0.12, 0.0))),
    ("neck", 1, _local((0.0, 0.25, -0.01), "x", 3.0)),
    ("head", 2, _local((0.0, 0.08, 0.0))),
    ("hair0", 3, _local((0.05, 0.12, -0.06), "z", -20.0, 0.95)),
    ("hair1", 4, _local((0.0, -0.08, 0.0))),
    ("hair2", 5, _local((0.0, -0.07, -0.01), "x", 10.0)),
    ("hairtip", 6, _local((0.0, -0.05, 0.0))),          # 关节的后代，不是关节
    ("leftUpperArm", 1, _local((0.15, 0.22, 0.0), "z", 40.0)),
    ("leftLowerArm", 8, _local((0.0, -0.25, 0.0))),
    ("skirt0", 0, _local((0.0, -0.05, 0.1), "x", 15.0)),
    ("skirt1", 10, _local((0.0, -0.15, 0.0))),
    ("ribbon", 3, _local((-0.06, 0.1, -0.08))),          # 单关节链：末端用 0.07 规则
]


def _spring_data() -> dict:
    node = lambda b: 100 + b  # noqa: E731
    return {
        "colliders": [
            {"node": node(3), "name": "head",
             "shape": {"sphere": {"offset": [0.0, 0.06, 0.0], "radius": 0.1}}},
            {"node": node(0), "name": "hip",
             "shape": {"capsule": {"offset": [0.0, -0.1, 0.0], "radius": 0.09,
                                   "tail": [0.0, -0.3, 0.05]}}},
            {"node": 999, "name": "unmapped",                 # 节点不在骨骼表：跳过
             "shape": {"sphere": {"offset": [0, 0, 0], "radius": 1.0}}},
            {"node": node(1), "name": "spine",
             "shape": {"capsule": {"offset": [0.0, 0.0, 0.0], "radius": 0.08,
                                   "tail": [0.0, 0.0, 0.0]}}},   # 退化胶囊
        ],
        "colliderGroups": [{"colliders": [0, 2]}, {"colliders": [1, 2, 1]}],
        "springs": [
            {"name": "hair", "colliderGroups": [0, 5],
             "joints": [
                 {"node": node(4), "stiffness": 0.8, "gravityPower": 0.6,
                  "gravityDir": [0.0, -1.0, 0.0], "dragForce": 0.3, "hitRadius": 0.02},
                 {"node": node(5), "stiffness": 0.5, "gravityPower": 0.6, "dragForce": 0.25,
                  "hitRadius": 0.015},
                 {"node": node(6), "gravityPower": 1.0, "hitRadius": 0.01},
                 {"node": 555}]},                                  # 不在骨骼表：跳过
            {"name": "skirt", "colliderGroups": [1, 0],
             "joints": [
                 {"node": node(10), "stiffness": 1.5, "gravityPower": 0.3,
                  "gravityDir": [0.0, -0.8, 0.6], "dragForce": 0.5, "hitRadius": 0.03},
                 {"node": node(11)}]},
            {"name": "ribbon", "joints": [{"node": node(12), "stiffness": 0.2,
                                           "gravityPower": 2.0, "dragForce": 0.1}]},
        ],
    }


EXPR_NAMES = ["aa", "detail_aa", "detail_happy_mouth", "detail_sad_mouth", "detail_oh",
              "detail_ou", "detail_ih", "detail_blink_L", "detail_blink_R",
              "detail_brow_surprised", "detail_brow_angry", "lookLeft", "lookRight", "lookUp",
              "lookDown", "neutral", "detail_aa"]


def _small_asset():
    from sru.asset.format import SruAsset

    world = []
    for _name, parent, local in BONES:
        world.append(local if parent < 0 else world[parent] @ local)
    rest = np.asarray(world)
    names = [b[0] for b in BONES]
    ctrl = np.zeros((16, 3), np.int64)
    ctrl[:, 0] = np.arange(16) * 64
    return SruAsset(
        control_points=ctrl,
        patch_indices=np.arange(16, dtype=np.int64).reshape(1, 4, 4),
        patch_basis=np.zeros(1, np.int8), patch_material=np.zeros(1, np.int32),
        patch_double_sided=np.ones(1, np.uint8), patch_flip=np.zeros(1, np.uint8),
        patch_texture_slot=np.full(1, -1, np.int32),
        patch_max_displacement=np.zeros(1, np.int32),
        bone_names=names,
        bone_parents=np.array([b[1] for b in BONES], np.int32),
        bone_rest_matrices=rest,
        bone_inverse_bind_matrices=np.linalg.inv(rest),
        bone_nodes=[100 + i for i in range(len(BONES))],
        humanoid={n: i for i, n in enumerate(names)
                  if n in ("hips", "spine", "neck", "head", "leftUpperArm", "leftLowerArm")},
        expression_names=list(EXPR_NAMES),
        spring_data=_spring_data(),
        metadata={"source": "test_host_skel"},
    )


@pytest.fixture(scope="module")
def small(rt, tmp_path_factory):  # noqa: F811
    from sru.asset.format import read_sru, write_sru
    from sru.rig import motion as M
    from sru.rig import spring as SP

    path = tmp_path_factory.mktemp("skel") / "small.sru"
    write_sru(path, _small_asset())
    py = read_sru(path)
    pose = M.PoseRig.from_asset(py)
    rig = SP.SpringRig(pose, py.spring_data, py.bone_nodes)
    return path, py, pose, rig


def _motions(n: int, seed: int = 3):
    """随机 18 维（含越界值，验证钳制）+ body + root。"""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        m = rng.uniform(-1.3, 1.3, 18)
        body = rng.uniform(-60.0, 60.0, (6, 6))
        root = {"position": rng.uniform(-0.2, 0.2, 3).tolist(),
                "rotation_euler": rng.uniform(-30.0, 30.0, 3).tolist()}
        out.append((m, body if i % 3 else None, root if i % 2 else None))
    return out


def _joint_order(pose, rig):
    return [b for b in pose.order if b in rig.joints]


def test_small_rig_matches_python(small):
    from sru.rig import motion as M
    from sru.rig import spring as SP
    from sru.rig.native import NativeSkel

    path, py, pose, rig = small
    nk = NativeSkel(path)
    assert (nk.num_bones, nk.num_expr) == (len(BONES), len(EXPR_NAMES))
    assert (nk.num_joints, nk.num_colliders) == (len(rig.joints), len(rig.colliders)) == (6, 3)
    order = _joint_order(pose, rig)
    sim = SP.SpringSimulator(rig)
    assert np.abs(nk.tails() - sim.current[order]).max() < 1e-12     # reset = 静止尾端

    worst_skin = worst_tail = 0.0
    lsb = 0
    for k, (m, body, root) in enumerate(_motions(40)):
        dt = (1 / 24, 1 / 60, 0.05, 1 / 30)[k % 4]
        skin = sim.advance(m, dt, body=body, root=root)
        w, rot, trans = nk.advance(m, dt, body=body, root=root)
        worst_skin = max(worst_skin, float(np.abs(nk.skin_float() - skin).max()))
        worst_tail = max(worst_tail, float(np.abs(nk.tails() - sim.current[order]).max()))
        want_w = M.quantize_expression_weights(M.expression_weight_vector(m, py.expression_names))
        assert np.array_equal(w, want_w), k
        rp, tp = M.quantize_skin_matrices(skin)
        lsb = max(lsb, int(np.abs(rp - rot).max()), int(np.abs(tp - trans).max()))
    assert worst_skin < 1e-9, worst_skin
    assert worst_tail < 1e-9, worst_tail
    assert lsb <= 1


def test_small_rig_pose_only_and_no_spring(small):
    """dt <= 0 只算姿态（_base_pose），use_spring = 0 是 pose_world · ibm。"""
    from sru.rig import spring as SP
    from sru.rig.native import NativeSkel

    path, _py, pose, rig = small
    nk = NativeSkel(path)
    sim = SP.SpringSimulator(rig)
    for m, body, root in _motions(6, seed=8):
        want = pose.pose_world(m, body=body, root=root) @ pose.ibm
        nk.advance(m, 1 / 24, body=body, root=root, use_spring=False)
        assert np.abs(nk.skin_float() - want).max() < 1e-12
        got_tails = nk.tails().copy()
        skin0 = sim.advance(m, 0.0, body=body, root=root)
        nk.advance(m, 0.0, body=body, root=root)
        assert np.abs(nk.skin_float() - skin0).max() < 1e-12
        assert np.array_equal(nk.tails(), got_tails)             # 不推进


def test_pendulum_period(small):
    """单关节（ribbon 链）只受重力：C 与 Python 长时间推进后仍在 1e-9 m 以内。"""
    from sru.rig import spring as SP
    from sru.rig.native import NativeSkel

    path, _py, pose, rig = small
    nk = NativeSkel(path)
    sim = SP.SpringSimulator(rig)
    m = np.zeros(18)
    m[0] = 0.4
    for _ in range(300):
        sim.advance(m, 1 / 60)
        nk.advance(m, 1 / 60)
    assert np.abs(nk.tails() - sim.current[_joint_order(pose, rig)]).max() < 1e-9


def test_expression_weights_exact(small):
    """表情权重只有比较、加减乘除与钳制：与 Python 逐位相同（含嘴形合计 > 1 的归一化）。"""
    from sru.rig import motion as M
    from sru.rig.native import NativeSkel

    path, py, _pose, _rig = small
    nk = NativeSkel(path)
    rng = np.random.default_rng(5)
    for k in range(300):
        m = rng.uniform(-1.5, 1.5, 18)
        if k % 5 == 0:
            m[9:15] = rng.uniform(0.5, 1.0, 6)                  # 嘴形合计 > 1
        if k % 7 == 0:
            m[5:7] = 0.0
        w, _r, _t = nk.advance(m, 0.0)
        want = M.quantize_expression_weights(M.expression_weight_vector(m, py.expression_names))
        assert np.array_equal(w, want), (k, w, want)


def test_quantize_range_error(small):
    from sru.board.rt import RtError
    from sru.rig.native import NativeSkel

    path, *_ = small
    nk = NativeSkel(path)
    with pytest.raises(RtError, match="Q20"):
        nk.advance(np.zeros(18), 0.0, root={"position": [20.0, 0.0, 0.0]})
    nk.advance(np.zeros(18), 0.0, root={"position": [1.0, 0.0, 0.0]})


def test_deterministic_twice(small):
    from sru.rig.native import NativeSkel

    path = OFFICIAL if OFFICIAL.is_file() else small[0]
    nk = NativeSkel(path)
    runs = []
    for _ in range(2):
        nk.reset()
        outs = []
        for m, body, root in _motions(30, seed=11):
            w, r, t = nk.advance(m, 1 / 24, body=body, root=root)
            outs.append((w, r, t, nk.skin_float().tobytes(), nk.tails().tobytes()))
        runs.append(outs)
    for a, b in zip(*runs):
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
        assert np.array_equal(a[2], b[2]) and a[3] == b[3] and a[4] == b[4]


# --------------------------------------------------------------------------- 片段

@pytest.mark.parametrize("path", sorted(CLIP_DIR.glob("*.motion.json")), ids=lambda p: p.name)
def test_clip_parse_matches_python(rt, path):  # noqa: F811
    from sru.rig import clips
    from sru.rig.native import NativeClip

    motion, fps, meta = clips.clip_argument(str(path))
    c = NativeClip(path)
    assert c.fps == fps
    assert np.array_equal(c.motion, np.asarray(motion, dtype=np.float64))
    if meta.get("body") is not None:
        assert np.array_equal(c.body, np.asarray(meta["body"], dtype=np.float64))
    else:
        assert c.body is None
    if meta.get("root") is not None:
        for got, want in zip(c.root, meta["root"]):
            assert got["position"] == [float(x) for x in want.get("position", [0, 0, 0])]
            assert got["rotation_euler"] == [float(x) for x in want.get("rotation_euler", [0, 0, 0])]
    else:
        assert c.root is None


def test_clip_errors(rt, tmp_path):  # noqa: F811
    from sru.board.rt import RtError
    from sru.rig.native import NativeClip

    bad = tmp_path / "bad.motion.json"
    bad.write_text('{"fps": 30, "motion": [[0, 1, 2]]}', encoding="utf-8")
    with pytest.raises(RtError, match="motion"):
        NativeClip(bad)
    lst = tmp_path / "list.json"
    lst.write_text("[" + ",".join(["[" + ",".join(["2.0"] * 18) + "]"] * 3) + "]",
                   encoding="utf-8")
    c = NativeClip(lst)
    assert c.fps == 24.0 and c.motion.shape == (3, 18) and c.motion.max() == 1.0
    with pytest.raises(RtError, match="打不开"):
        NativeClip(tmp_path / "missing.json")


# --------------------------------------------------------------------------- 正式资产

@pytest.fixture(scope="module")
def official(rt):  # noqa: F811
    if not OFFICIAL.is_file():
        pytest.skip("没有正式资产 tmp/m41_shade.sru")
    from sru.asset.format import read_sru
    from sru.rig import motion as M
    from sru.rig import spring as SP

    py = read_sru(OFFICIAL)
    pose = M.PoseRig.from_asset(py)
    rig = SP.SpringRig(pose, py.spring_data, py.bone_nodes)
    return py, pose, rig


@pytest.mark.parametrize("name", ["blink_talk", "look_around", "expression_combo"])
def test_official_clips_match_python(official, name):
    from sru.rig import clips
    from sru.rig import motion as M
    from sru.rig import spring as SP
    from sru.rig.native import NativeSkel

    py, pose, rig = official
    motion, fps, _meta = clips.clip_argument(name)
    nk = NativeSkel(OFFICIAL)
    sim = SP.SpringSimulator(rig)
    order = _joint_order(pose, rig)
    assert nk.num_joints == len(order) and nk.num_bones == len(pose.order)
    first = np.asarray(motion[0], dtype=np.float64)
    for _ in range(WARMUP):
        sim.advance(first, 1 / 60)
        nk.advance(first, 1 / 60)
    tail0 = float(np.abs(nk.tails() - sim.current[order]).max())
    worst_skin = worst_tail = 0.0
    diff_rot = diff_trans = lsb = 0
    for f in range(CLIP_FRAMES):
        m = np.asarray(motion[f], dtype=np.float64)
        skin = sim.advance(m, 1 / fps)
        w, rot, trans = nk.advance(m, 1 / fps)
        want_w = M.quantize_expression_weights(M.expression_weight_vector(m, py.expression_names))
        assert np.array_equal(w, want_w), f
        rp, tp = M.quantize_skin_matrices(skin)
        diff_rot += int((rp != rot).sum())
        diff_trans += int((tp != trans).sum())
        lsb = max(lsb, int(np.abs(rp - rot).max()), int(np.abs(tp - trans).max()))
        worst_skin = max(worst_skin, float(np.abs(nk.skin_float() - skin).max()))
        worst_tail = max(worst_tail, float(np.abs(nk.tails() - sim.current[order]).max()))
    print(f"{name}: 预热后末端 {tail0:.3g} m；{CLIP_FRAMES} 帧 蒙皮 {worst_skin:.3g} "
          f"末端 {worst_tail:.3g} m；量化不同 rot {diff_rot} trans {diff_trans}（最多 {lsb} LSB）")
    assert tail0 < 1e-6
    assert worst_skin < 1e-6, worst_skin
    assert worst_tail < 1e-6, worst_tail
    assert lsb <= 1
