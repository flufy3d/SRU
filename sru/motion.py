"""Motion State v0: schema, ARKit mapping and Blender mapping.

Pure Python (numpy only) so Blender's bundled Python and the training
environment can both import it.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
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


# --------------------------------------------------------------------------- #
# M3.1：Motion State -> VRM 表情权重 + 蒙皮矩阵（主机端，允许浮点）
# --------------------------------------------------------------------------- #
#
# 规则与 docs/spec/vrm-motion-bridge-v0.md 和 vrm-viewer/src/vrmBridge.js 逐条对应：
#
# - 10 个表情维 -> 1 个 detail_* 表情（增益见下表）；同一目标被多于一维驱动时取 max。
# - 视线是 expression 型 lookAt：三个 three-vrm 动作
#     yaw = -90·eye_gaze_x, pitch = -90·eye_gaze_y
#     lookLeft/lookRight/lookUp/lookDown = range_map(同号分量)
#   模型 lookAt 的四个 range map 都是 inputMaxValue=90、outputScale=1，所以
#     +eye_gaze_x -> lookRight = x；-eye_gaze_x -> lookLeft = -x；
#     +eye_gaze_y -> lookUp   = y；-eye_gaze_y -> lookDown = -y。
# - 头部只驱动 `head` 一根标准化骨骼：
#     q = qYaw(-30·yaw) · qPitch(-20·pitch) · qRoll(+20·roll)
#   标准化骨骼静止旋转为单位阵、坐标轴就是世界轴，所以这是绕 head 静止世界位置的
#   世界轴旋转；符号与查看器一致（+yaw 向角色右、+pitch 抬头、+roll 向右倾）。
# - 相机三维不进入控制点更新。

EXPRESSION_BINDINGS: dict[str, tuple[tuple[str, float], ...]] = {
    "eye_blink_l": (("detail_blink_L", 1.0),),
    "eye_blink_r": (("detail_blink_R", 1.0),),
    "brow_raise": (("detail_brow_surprised", 1.0),),
    "brow_furrow": (("detail_brow_angry", 1.0),),
    "mouth_open": (("detail_aa", 1.0),),
    "mouth_smile": (("detail_happy_mouth", 1.0),),
    "mouth_frown": (("detail_sad_mouth", 1.0),),
    "mouth_o": (("detail_oh", 1.0),),
    "mouth_u": (("detail_ou", 1.0),),
    # VRM 1.0 没有 mouthClose；ih 是这个模型最接近的闭口形状，按规范用 0.65 增益。
    "mouth_close": (("detail_ih", 0.65),),
}

HEAD_LIMITS_DEG = {"head_yaw": 30.0, "head_pitch": 20.0, "head_roll": 20.0}
GAZE_INPUT_DEG = 90.0
# DeepSeek-chan 的 lookAt.rangeMap*：inputMaxValue = 90, outputScale = 1。
LOOK_RANGE_INPUT_DEG = 90.0
LOOK_RANGE_OUTPUT_SCALE = 1.0

# 芯片接口的定点格式（与 sru/control_update.py 保持一致）
EXPR_WEIGHT_FRAC_BITS = 16  # 表情权重：无符号 Q1.16，值域 [0, 65536]
ROT_FRAC_BITS = 14          # 蒙皮矩阵旋转：有符号 Q2.14（int16，±2）
TRANS_FRAC_BITS = 20        # 蒙皮矩阵平移：有符号 Q12.20（int32，±2048 m）
CTRL_FRAC_BITS = 12         # 笼顶点 / 输出控制点：有符号 Q12（int16，±8 m）

# 定点控制点更新相对浮点参考的误差上界（见 docs/spec/fixed-point-v0.md「控制点更新」）：
#   输出量化 0.5 ulp Q12 = 0.1221 mm
#   + 旋转矩阵 Q14 量化 3.05e-5 × sqrt(3) × |D| ≤ 3.05e-5 × 1.733 × 1.8 m = 0.095 mm
#   + 权重 Q16 / 中间舍入 < 0.01 mm
#   合计 0.23 mm。取 0.25 mm 作为测试断言上界。
CONTROL_UPDATE_ERROR_BOUND_MM = 0.25


def round_half_up(values: np.ndarray) -> np.ndarray:
    """向最近舍入、半数向上（与芯片端 round_shift 同一规则）。"""
    return np.floor(np.asarray(values, dtype=np.float64) + 0.5)


def expression_weights(motion: Sequence[float]) -> dict[str, float]:
    """18 维 -> VRM 表情权重（未列出的表情权重为 0）。

    只返回 Motion State v0 会驱动的 14 个表情名；资产里其余 27 个 preset/custom
    权重恒为 0。
    """
    m = clamp_motion(np.asarray(motion, dtype=np.float64).reshape(NUM_DIMS))

    def put(weights: dict[str, float], name: str, value: float) -> None:
        value = clamp(value, 0.0, 1.0)
        if value > weights.get(name, 0.0):
            weights[name] = value

    out: dict[str, float] = {}
    for dim, binds in EXPRESSION_BINDINGS.items():
        value = clamp(float(m[DIM_INDEX[dim]]), 0.0, 1.0)
        for name, gain in binds:
            put(out, name, value * gain)

    gx = clamp(float(m[DIM_INDEX["eye_gaze_x"]]), -1.0, 1.0)
    gy = clamp(float(m[DIM_INDEX["eye_gaze_y"]]), -1.0, 1.0)
    if gx >= 0.0:
        put(out, "lookRight", gx * LOOK_RANGE_OUTPUT_SCALE)
    else:
        put(out, "lookLeft", -gx * LOOK_RANGE_OUTPUT_SCALE)
    if gy >= 0.0:
        put(out, "lookUp", gy * LOOK_RANGE_OUTPUT_SCALE)
    else:
        put(out, "lookDown", -gy * LOOK_RANGE_OUTPUT_SCALE)
    return out


def expression_weight_vector(motion: Sequence[float],
                             names: Sequence[str]) -> np.ndarray:
    """按资产的表情名顺序返回浮点权重（未驱动的名字为 0）。"""
    weights = expression_weights(motion)
    return np.array([weights.get(str(n), 0.0) for n in names], dtype=np.float64)


def quantize_expression_weights(weights: Sequence[float],
                                frac_bits: int = EXPR_WEIGHT_FRAC_BITS) -> np.ndarray:
    """表情权重 -> 无符号 Q(frac_bits) 整数（半数向上），0..2^frac_bits。"""
    w = np.clip(np.asarray(weights, dtype=np.float64), 0.0, 1.0)
    return round_half_up(w * float(1 << int(frac_bits))).astype(np.int64)


def head_world_rotation(motion: Sequence[float]) -> np.ndarray:
    """头部世界轴旋转矩阵 R = Ry(-30·yaw) · Rx(-20·pitch) · Rz(+20·roll)。"""
    m = clamp_motion(np.asarray(motion, dtype=np.float64).reshape(NUM_DIMS))
    yaw = math.radians(-HEAD_LIMITS_DEG["head_yaw"] * float(m[DIM_INDEX["head_yaw"]]))
    pitch = math.radians(-HEAD_LIMITS_DEG["head_pitch"] * float(m[DIM_INDEX["head_pitch"]]))
    roll = math.radians(HEAD_LIMITS_DEG["head_roll"] * float(m[DIM_INDEX["head_roll"]]))

    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)
    rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return ry @ rx @ rz


def camera_from_motion(motion: Sequence[float],
                       eye: Sequence[float], target: Sequence[float],
                       azimuth_deg: float = 20.0, elevation_deg: float = 15.0,
                       distance_scale: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    """按查看器语义绕 target 环绕：+orbit_x 相机向角色右（-X）移，+orbit_y 升高，
    +distance 拉远。返回 (eye, target) 世界坐标。"""
    m = clamp_motion(np.asarray(motion, dtype=np.float64).reshape(NUM_DIMS))
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    offset = eye - target
    radius = float(np.linalg.norm(offset))
    if radius <= 1e-12:
        return eye, target
    base_elev = math.asin(float(np.clip(offset[1] / radius, -1.0, 1.0)))
    base_az = math.atan2(float(offset[0]), float(offset[2]))
    # 角色面向 +Z、+Y 向上时角色右侧是 -X；+orbit_x 应把相机转到 -X 一侧。
    az = base_az - math.radians(azimuth_deg * float(m[DIM_INDEX["cam_orbit_x"]]))
    el = base_elev + math.radians(elevation_deg * float(m[DIM_INDEX["cam_orbit_y"]]))
    el = float(np.clip(el, -1.5, 1.5))
    r = radius * (1.0 + distance_scale * float(m[DIM_INDEX["cam_distance"]]))
    new_eye = target + r * np.array([math.sin(az) * math.cos(el),
                                     math.sin(el),
                                     math.cos(az) * math.cos(el)], dtype=np.float64)
    return new_eye, target


@dataclass
class PoseRig:
    """骨骼表 + 蒙皮所需的主机端缓存（与具体笼无关，只依赖资产的骨骼块）。"""

    rest: np.ndarray            # (B,4,4) 静止世界矩阵
    ibm: np.ndarray             # (B,4,4) inverse bind
    parents: np.ndarray         # (B,) 父骨骼索引，-1 为根
    head_bone: int              # humanoid `head` 的骨骼索引
    order: list[int]            # 从根到叶的骨骼顺序

    @classmethod
    def from_asset(cls, asset) -> "PoseRig":
        rest = np.asarray(asset.bone_rest_matrices, dtype=np.float64)
        ibm = np.asarray(asset.bone_inverse_bind_matrices, dtype=np.float64)
        parents = np.asarray(asset.bone_parents, dtype=np.int64).reshape(-1)
        num = int(rest.shape[0])
        head = int(dict(asset.humanoid)["head"])
        # 拓扑排序：父骨骼一定在子骨骼之前
        children = [[] for _ in range(num)]
        roots = []
        for b in range(num):
            p = int(parents[b])
            if 0 <= p < num:
                children[p].append(b)
            else:
                roots.append(b)
        order: list[int] = []
        stack = list(roots)
        while stack:
            b = stack.pop()
            order.append(b)
            stack.extend(children[b])
        if len(order) != num:
            raise ValueError("骨骼父表有环")
        return cls(rest=rest, ibm=ibm, parents=parents, head_bone=head, order=order)

    def rest_relative(self) -> np.ndarray:
        """每个骨骼相对父骨骼的静止变换 (B,4,4)；根骨骼为自身世界矩阵。"""
        num = int(self.rest.shape[0])
        rel = np.empty_like(self.rest)
        for b in range(num):
            p = int(self.parents[b])
            rel[b] = self.rest[b] if p < 0 else np.linalg.inv(self.rest[p]) @ self.rest[b]
        return rel

    def skin_matrices_float(self, motion: Sequence[float],
                            spring_simulator=None,
                            dt: float = 1.0 / 60.0) -> np.ndarray:
        """返回 (B,4,4) 蒙皮矩阵 S_j = pose_world_j · IBM_j。

        Motion State v0 只旋转 head；head 的世界轴旋转绕它的静止世界位置，
        并按骨骼层级带动所有后代（头发、眼睛、下巴等）。

        M3.2：传入 `SpringSimulator` 时，先按固定 1/60 s 子步推进摇摆骨骼，
        再由它返回包含发/裙/丝带关节的完整蒙皮矩阵。不传时是单帧无历史渲染
        的静止姿态（与 M3.1 行为逐位相同）。
        """
        if spring_simulator is not None:
            return spring_simulator.advance(np.asarray(motion, dtype=np.float64), dt)
        node = self.rest
        num = int(node.shape[0])
        rel = self.rest_relative()
        head = self.head_bone
        anchor = node[head][:3, 3]
        r3 = head_world_rotation(motion)
        trot = np.eye(4)
        trot[:3, :3] = r3
        trot[:3, 3] = anchor - r3 @ anchor
        # 旋转在「父静止坐标系」里左乘到该骨骼的静止变换上。M3.1 只有 head 一根骨骼被驱动，
        # 它的父链（neck/spine/...）没有姿态，所以这等于绕 head 静止世界位置的世界轴旋转。
        if int(self.parents[head]) >= 0:
            local_head = np.linalg.inv(node[int(self.parents[head])]) @ trot @ node[head]
        else:
            local_head = trot @ node[head]

        pose = np.empty_like(node)
        for b in self.order:
            p = int(self.parents[b])
            base = rel[b].copy() if p < 0 else pose[p] @ rel[b]
            if b == head:
                base = local_head if p < 0 else pose[p] @ local_head
            pose[b] = base
        return pose @ self.ibm


def quantize_skin_matrices(skin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """蒙皮矩阵 3×4 -> (旋转 Q14 int16, 平移 Q20 int32)。

    检查取值范围：|R| ≤ 1 -> |R_q14| ≤ 16384（int16 安全）；
    |t| < 16 m -> |t_q20| < 2^24（int32 安全）。超出时抛错，不静默截断。
    """
    s = np.asarray(skin, dtype=np.float64)
    rot = round_half_up(s[:, :3, :3] * float(1 << ROT_FRAC_BITS)).astype(np.int64)
    trans = round_half_up(s[:, :3, 3] * float(1 << TRANS_FRAC_BITS)).astype(np.int64)
    if rot.size and int(np.abs(rot).max()) > 32767:
        raise ValueError("蒙皮旋转超出 int16 Q14 范围")
    if trans.size and int(np.abs(trans).max()) >= (1 << 24):
        raise ValueError("蒙皮平移超出 int32 Q20 的 ±16 m 设计范围")
    return rot, trans


def float_control_points(data, weights: Sequence[float],
                         skin: np.ndarray) -> np.ndarray:
    """浮点 64 位参考：表情增量 + 线性混合蒙皮。

    data 需要提供 control_points_q12 / cp_bone_indices / cp_bone_weights /
    expr_cps / expr_dx / expr_dy / expr_dz / expr_frac_bits（见
    `sru.control_update.ControlUpdateData`）。
    """
    ctrl = np.asarray(data.control_points_q12, dtype=np.float64) / float(1 << CTRL_FRAC_BITS)
    ctrl = ctrl.copy()
    expr_scale = float(1 << int(data.expr_frac_bits))
    for e, weight in enumerate(np.asarray(weights, dtype=np.float64)):
        if weight == 0.0:
            continue
        cps = data.expr_cps[e]
        if cps is None or len(cps) == 0:
            continue
        ctrl[cps, 0] += weight * np.asarray(data.expr_dx[e], dtype=np.float64) / expr_scale
        ctrl[cps, 1] += weight * np.asarray(data.expr_dy[e], dtype=np.float64) / expr_scale
        ctrl[cps, 2] += weight * np.asarray(data.expr_dz[e], dtype=np.float64) / expr_scale

    idx = np.asarray(data.cp_bone_indices, dtype=np.int64)
    w = np.asarray(data.cp_bone_weights, dtype=np.float64) / float(1 << 12)
    mats = np.asarray(skin, dtype=np.float64)
    out = np.zeros_like(ctrl)
    for k in range(4):
        wk = w[:, k]
        nz = wk > 0.0
        if not nz.any():
            continue
        s = mats[idx[nz, k]]
        q = np.einsum("nij,nj->ni", s[:, :3, :3], ctrl[nz]) + s[:, :3, 3]
        out[nz] += wk[nz, None] * q
    return out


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
