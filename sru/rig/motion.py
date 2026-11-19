"""Motion State v0: schema, ARKit mapping and Blender mapping.

Pure Python (numpy only) so Blender's bundled Python and the training
environment can both import it.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass, field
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

# 嘴形组：名字以 mouth_ 开头、且在 EXPRESSION_BINDINGS 里有表情目标的维度。
# 这 6 个 detail_* 表情每个都会移动舌头和牙齿（见 docs/spec/vrm-motion-bridge-v0.md §3.1），
# 叠加后会把舌头推出下巴；因此这一组的权重合计按 §3.1.1 归一化到 1。
# mouth_close 也在组内：它对应 detail_ih（增益 0.65），同样参与合计。
MOUTH_GROUP_DIMS: tuple[str, ...] = tuple(
    dim for dim in EXPRESSION_BINDINGS if dim.startswith("mouth_")
)
MOUTH_GROUP_DIM_SET = frozenset(MOUTH_GROUP_DIMS)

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
# v1 camera / root 的定点接口（motion-state-v1 §6）。相机最终仍走
# quantize.quantize_camera 的 Q12 视图矩阵；这里只规定输入的量化步长。
CAMERA_POS_FRAC_BITS = 12    # 位置：Q12，0.244 mm
CAMERA_ANGLE_FRAC_BITS = 16  # 欧拉角：Q16 度，1.53e-5 度
CAMERA_FOV_FRAC_BITS = 8     # 视场角：Q8 度，0.0039 度
ROOT_POS_FRAC_BITS = 12      # 根节点平移：Q12，0.244 mm
ROOT_ANGLE_FRAC_BITS = 16    # 根节点欧拉角：Q16 度

# 定点控制点更新相对浮点参考的误差上界（见 docs/spec/fixed-point-v0.md「控制点更新」）：
#   输出量化 0.5 ulp Q12 = 0.1221 mm
#   + 旋转矩阵 Q14 量化 3.05e-5 × sqrt(3) × |D| ≤ 3.05e-5 × 1.733 × 1.8 m = 0.095 mm
#   + 权重 Q16 / 中间舍入 < 0.01 mm
#   合计 0.23 mm。取 0.25 mm 作为测试断言上界。
CONTROL_UPDATE_ERROR_BOUND_MM = 0.25


def round_half_up(values: np.ndarray) -> np.ndarray:
    """向最近舍入、半数向上（与芯片端 round_shift 同一规则）。"""
    return np.floor(np.asarray(values, dtype=np.float64) + 0.5)


def _mouth_group_scale(m: np.ndarray) -> float:
    """嘴形组归一化系数：S = Σ clamp(dim·gain, 0, 1)，S > 1 时返回 1/S，否则 1.0。

    求和顺序固定为 EXPRESSION_BINDINGS 中嘴形维度的出现顺序，与
    vrmBridge.js 的 `MOUTH_GROUP_DIMS` 一致，保证两边浮点结果相同。
    """
    total = 0.0
    for dim in MOUTH_GROUP_DIMS:
        value = clamp(float(m[DIM_INDEX[dim]]), 0.0, 1.0)
        for _name, gain in EXPRESSION_BINDINGS[dim]:
            total += clamp(value * gain, 0.0, 1.0)
    return 1.0 / total if total > 1.0 else 1.0


def expression_weights(motion: Sequence[float]) -> dict[str, float]:
    """18 维 -> VRM 表情权重（未列出的表情权重为 0）。

    只返回 Motion State v0 会驱动的 14 个表情名；资产里其余 27 个 preset/custom
    权重恒为 0。嘴形组（MOUTH_GROUP_DIMS）的权重先按各自 gain 算出，合计 S > 1
    时整组乘以 1/S（见 docs/spec/vrm-motion-bridge-v0.md §3.1.1），其它维度不受影响。
    """
    # 用 float64 计算，不经过 clamp_motion 的 float32 中转：所有实际用到的维度
    # （表情、视线）都在下面按范围钳制，保留 float64 才能和 vrmBridge.js 的
    # JS double 逐位一致。
    m = np.asarray(motion, dtype=np.float64).reshape(NUM_DIMS)

    def put(weights: dict[str, float], name: str, value: float) -> None:
        value = clamp(value, 0.0, 1.0)
        if value > weights.get(name, 0.0):
            weights[name] = value

    # 先按现有规则（gain + 钳制）算出每个维度对每个目标的权重，再统一归一化；
    # max 合并放在归一化之后，语义与查看器的 em.setValue(max) 一致。
    entries: list[tuple[str, str, float]] = []
    for dim, binds in EXPRESSION_BINDINGS.items():
        value = clamp(float(m[DIM_INDEX[dim]]), 0.0, 1.0)
        for name, gain in binds:
            entries.append((dim, name, clamp(value * gain, 0.0, 1.0)))

    scale = _mouth_group_scale(m)
    out: dict[str, float] = {}
    for dim, name, value in entries:
        put(out, name, value * scale if dim in MOUTH_GROUP_DIM_SET else value)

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


def _euler_world(entries) -> np.ndarray:
    """按给定顺序左乘世界轴旋转：[(axis, deg), ...]。"""
    out = np.eye(3)
    for axis, deg in entries:
        a = math.radians(float(deg))
        c, s = math.cos(a), math.sin(a)
        if axis == "x":
            r = np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)
        elif axis == "y":
            r = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)
        else:
            r = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)
        out = out @ r
    return out


def body_clamped(body) -> np.ndarray:
    """v1 body -> (6,6) clamp 后的数组。"""
    b = np.asarray(body, dtype=np.float64).reshape(6, 6).copy()
    b[0, :3] = np.clip(b[0, :3], [-20, -40, -20], [20, 40, 20])
    b[1, :3] = np.clip(b[1, :3], [-20, -20, -20], [20, 20, 20])
    b[2:4, :4] = np.clip(b[2:4, :4], [-90, -90, -60, 0], [90, 90, 60, 120])
    b[0, 3:] = 0.0
    b[1, 3:] = 0.0
    b[2:4, 4:] = 0.0
    b[4:6] = 0.0
    return b


def camera_from_v1(camera, base_eye, base_target):
    """v1 camera：position 偏移 + rotation_euler 绕目标点的世界轴旋转 + fov。"""
    eye = np.asarray(base_eye, dtype=np.float64)
    target = np.asarray(base_target, dtype=np.float64)
    pos = np.asarray(camera.get("position", [0, 0, 0]), dtype=np.float64)
    rot = np.asarray(camera.get("rotation_euler", [0, 0, 0]), dtype=np.float64)
    offset = eye - target
    R = _euler_world([("x", float(rot[0])), ("y", float(rot[1])), ("z", float(rot[2]))])
    return target + R @ offset + pos, target + pos, float(camera.get("fov_deg", 0.0) or 0.0)


def quantize_v1_camera(camera) -> dict:
    """v1 camera -> 定点参数（motion-state-v1 §6）。

    position Q12 / rotation_euler Q16 度 / fov_deg Q8 度。数值是整数，供硬件
    接口使用；最终视图矩阵仍由 `quantize.quantize_camera` 量化到 Q12。
    """
    pos = np.asarray(camera.get("position", [0, 0, 0]), dtype=np.float64)
    rot = np.asarray(camera.get("rotation_euler", [0, 0, 0]), dtype=np.float64)
    fov = float(camera.get("fov_deg", 0.0) or 0.0)
    return {
        "position_q12": round_half_up(pos * float(1 << CAMERA_POS_FRAC_BITS)).astype(np.int64),
        "rotation_q16_deg": round_half_up(rot * float(1 << CAMERA_ANGLE_FRAC_BITS)).astype(np.int64),
        "fov_q8_deg": int(round_half_up(np.asarray([fov]) * float(1 << CAMERA_FOV_FRAC_BITS))[0]),
    }


def quantize_v1_root(root) -> dict:
    """v1 root -> 定点参数（motion-state-v1 §6）：位置 Q12、欧拉角 Q16 度。"""
    pos = np.asarray(root.get("position", [0, 0, 0]), dtype=np.float64)
    rot = np.asarray(root.get("rotation_euler", [0, 0, 0]), dtype=np.float64)
    return {
        "position_q12": round_half_up(pos * float(1 << ROOT_POS_FRAC_BITS)).astype(np.int64),
        "rotation_q16_deg": round_half_up(rot * float(1 << ROOT_ANGLE_FRAC_BITS)).astype(np.int64),
    }


@dataclass
class PoseRig:
    """骨骼表 + 蒙皮所需的主机端缓存（与具体笼无关，只依赖资产的骨骼块）。"""

    rest: np.ndarray            # (B,4,4) 静止世界矩阵
    ibm: np.ndarray             # (B,4,4) inverse bind
    parents: np.ndarray         # (B,) 父骨骼索引，-1 为根
    head_bone: int              # humanoid `head` 的骨骼索引
    order: list[int]            # 从根到叶的骨骼顺序
    names: list = field(default_factory=list)
    humanoid: dict = field(default_factory=dict)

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
        return cls(rest=rest, ibm=ibm, parents=parents, head_bone=head, order=order,
                   names=list(getattr(asset, "bone_names", [])),
                   humanoid=dict(getattr(asset, "humanoid", {}) or {}))

    def rest_relative(self) -> np.ndarray:
        """每个骨骼相对父骨骼的静止变换 (B,4,4)；根骨骼为自身世界矩阵。"""
        num = int(self.rest.shape[0])
        rel = np.empty_like(self.rest)
        for b in range(num):
            p = int(self.parents[b])
            rel[b] = self.rest[b] if p < 0 else np.linalg.inv(self.rest[p]) @ self.rest[b]
        return rel

    def _rotations_for(self, motion, body=None) -> dict:
        """18 维 + 可选 v1 body -> {bone: [(axis, deg), ...]}。"""
        rot = {}
        m = clamp_motion(np.asarray(motion, dtype=np.float64).reshape(NUM_DIMS))
        head = int(self.head_bone)
        rot[head] = [("y", -HEAD_LIMITS_DEG["head_yaw"] * float(m[DIM_INDEX["head_yaw"]])),
                     ("x", -HEAD_LIMITS_DEG["head_pitch"] * float(m[DIM_INDEX["head_pitch"]])),
                     ("z", HEAD_LIMITS_DEG["head_roll"] * float(m[DIM_INDEX["head_roll"]]))]
        if body is None:
            return rot
        b = np.asarray(body, dtype=np.float64).reshape(6, 6)
        h = self.humanoid
        def put(name, entries):
            bone = h.get(name)
            if bone is not None and entries:
                rot.setdefault(int(bone), []).extend(entries)
        put("spine", [("y", float(b[0, 1])), ("x", float(b[0, 0])), ("z", float(b[0, 2]))])
        put("neck", [("y", float(b[1, 1])), ("x", float(b[1, 0])), ("z", float(b[1, 2]))])
        for col, (upper, lower, sgn) in enumerate((
                ("leftUpperArm", "leftLowerArm", 1.0),
                ("rightUpperArm", "rightLowerArm", -1.0))):
            put(upper, [("z", sgn * float(b[2 + col, 0])),
                        ("y", -sgn * float(b[2 + col, 1])),
                        ("x", float(b[2 + col, 2]))])
            put(lower, [("y", -sgn * float(b[2 + col, 3]))])
        return rot

    def pose_world(self, motion, body=None, root=None) -> np.ndarray:
        """18 维 + 可选 body/root -> 所有骨骼的世界矩阵。"""
        rot = self._rotations_for(motion, body)
        rest = self.rest
        parents = self.parents
        rel = self.rest_relative()
        pose = np.empty_like(rest)
        for b in self.order:
            p = int(parents[b])
            base = rel[b].copy() if p < 0 else pose[p] @ rel[b]
            entries = rot.get(b)
            if entries:
                mrot = _euler_world(entries)
                anchor = rest[b][:3, 3]
                trot = np.eye(4)
                trot[:3, :3] = mrot
                trot[:3, 3] = anchor - mrot @ anchor
                if p >= 0:
                    base = pose[p] @ (np.linalg.inv(rest[p]) @ trot @ rest[b])
                else:
                    base = trot @ rest[b]
            pose[b] = base
        if root is not None:
            rp = np.asarray(root.get("position", [0, 0, 0]), dtype=np.float64)
            re = np.asarray(root.get("rotation_euler", [0, 0, 0]), dtype=np.float64)
            r4 = np.eye(4)
            r4[:3, :3] = _euler_world([("x", float(re[0])), ("y", float(re[1])), ("z", float(re[2]))])
            r4[:3, 3] = rp
            for b in range(pose.shape[0]):
                pose[b] = r4 @ pose[b]
        return pose

    def skin_matrices_float(self, motion: Sequence[float],
                            spring_simulator=None,
                            dt: float = 1.0 / 60.0,
                            body=None, root=None) -> np.ndarray:
        """返回 (B,4,4) 蒙皮矩阵 S_j = pose_world_j · IBM_j。

        18 维只驱动 head；v1 的 `body` 可驱动 spine/neck/双臂，`root` 给整身
        平移/旋转（只影响蒙皮结果，摇摆骨骼仍按世界坐标模拟）。传
        `SpringSimulator` 时先推进摇摆骨骼并返回含发/裙/丝带的完整矩阵。
        """
        if spring_simulator is not None:
            return spring_simulator.advance(np.asarray(motion, dtype=np.float64), dt,
                                            body=body, root=root)
        return self.pose_world(motion, body=body, root=root) @ self.ibm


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
    `sru.rig.control_update.ControlUpdateData`）。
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
