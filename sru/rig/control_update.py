"""M3.1 芯片端控制点更新：全整数（进 AST 无浮点检查）。

每帧对每个笼顶点做两件事：

  1. 稀疏表情增量：
         D = P_rest + Σ_e α_e · Δ_e
     P_rest 是 Q12 int16（资产 CTRL），Δ_e 是 Q16 int16 稀疏增量（资产 EXPR），
     α_e 是无符号 Q16 权重（0..65536）。所有项在 int64 里精确乘加、只舍入一次。
  2. 线性混合蒙皮（最多 4 根骨骼，权重 Q12、每行和 = 4096）：
         P_out = Σ_j w_j · (R_j · D + t_j)
     R_j 是有符号 Q14 int16，t_j 是有符号 Q20 int32。

舍入统一为「向最近舍入、半数向上」：round_shift(x, s) = floor(x / 2^s + 1/2)，
在整数里写成 (x + 2^(s-1)) >> s（算术右移，负数也如此）。

位宽（最坏情况证明）：

  - 表达式权重 17 位（0..2^16）；Δ_e 16 位；单项乘积 33 位。
    18 维最多同时激活 14 个表情（10 个表情维 + 4 个视线表情），
    累加 ≤ 14 × 2^16 × 2^15 = 2^34，用 36 位有符号累加器；int64 实现远有余量。
  - 变形位置 D 是 Q16：|P_rest| ≤ 8 m -> 2^19；Σ|α Δ| ≤ 14 × 0.5 m -> 2^19；
    |D| < 16 m -> 21 位有符号。
  - R·D：Q14 × Q16 = Q30，|R·D| ≤ 2^14 × 2^20 = 2^34；平移 |t| < 16 m Q20 = 2^24，
    对齐到 Q30 为 2^34；每根骨骼的 Q30 累加 < 2^35，用 36 位有符号。
  - 加权和：先舍入到 Q20（|p| < 32 m = 2^25），乘 Q12 权重 ≤ 2^12，
    4 项累加 ≤ 2^39，用 40 位有符号累加器（int64 实现）。
  - 结果右移 20 位回到 Q12，量化误差 ≤ 0.5 ulp Q12 = 0.122 mm；
    再饱和到 int16（±8 m）。实际资产（控制点 ±1.74 m）不触发饱和。

向量化实现：一次更新约 5000 个顶点在毫秒量级（见 M3.1 结果文档）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence

import numpy as np

CTRL_FRAC_BITS = 12
CTRL_ONE = 1 << CTRL_FRAC_BITS
SKIN_WEIGHT_FRAC = 12
SKIN_WEIGHT_ONE = 1 << SKIN_WEIGHT_FRAC
EXPR_FRAC_BITS = 16
EXPR_WEIGHT_ONE = 1 << EXPR_FRAC_BITS
ROT_FRAC_BITS = 14
ROT_ONE = 1 << ROT_FRAC_BITS
TRANS_FRAC_BITS = 20
TRANS_ONE = 1 << TRANS_FRAC_BITS

INT16_MIN = -(1 << 15)
INT16_MAX = (1 << 15) - 1
# 18 维 Motion State 最多同时激活的表情数：10 个表情维（每个 1 个 detail 表情）
# 加 4 个视线表情（lookLeft/lookRight 二选一、lookUp/lookDown 二选一）最多 12 个。
# 取 14 留出以后 18 维增加重叠映射的余量。
MAX_ACTIVE_EXPRESSIONS = 14
# 每帧乘加：表情增量的非零项 × 3 个坐标 + 笼顶点数 × 4 根骨骼 × 12 次乘。
LBS_MACS_PER_BONE = 12


def round_shift(values, bits: int) -> np.ndarray:
    """向最近舍入、半数向上：floor(x / 2^bits + 1/2)，整数算术。"""
    if bits <= 0:
        raise ValueError("bits 必须为正")
    x = np.asarray(values, dtype=np.int64)
    return (x + (1 << (bits - 1))) >> bits


def saturate_int16(values) -> np.ndarray:
    """饱和到 int16 [-32768, 32767]。"""
    return np.clip(np.asarray(values, dtype=np.int64), INT16_MIN, INT16_MAX)


def count_saturated(values) -> int:
    """饱和前的整数里有几个超出 int16（用于诊断，不参与计算）。"""
    x = np.asarray(values, dtype=np.int64)
    return int(np.count_nonzero((x < INT16_MIN) | (x > INT16_MAX)))


def expression_arrays(entry: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """资产 EXPR 的一条表情 -> (cps, dx_q, dy_q, dz_q)，兼容旧 per-entry 形式。"""
    if "cps" in entry:
        cps = np.asarray(entry.get("cps", []), dtype=np.int64).reshape(-1)
        dx = np.asarray(entry.get("dx", []), dtype=np.int64).reshape(-1)
        dy = np.asarray(entry.get("dy", []), dtype=np.int64).reshape(-1)
        dz = np.asarray(entry.get("dz", []), dtype=np.int64).reshape(-1)
        return cps, dx, dy, dz
    items = entry.get("increments", entry if isinstance(entry, list) else [])
    if not items:
        z = np.zeros(0, dtype=np.int64)
        return z, z, z, z
    cps = np.array([int(x["cp"]) for x in items], dtype=np.int64)
    dx = np.array([int(x["dx"]) for x in items], dtype=np.int64)
    dy = np.array([int(x["dy"]) for x in items], dtype=np.int64)
    dz = np.array([int(x["dz"]) for x in items], dtype=np.int64)
    return cps, dx, dy, dz


@dataclass
class ControlUpdateData:
    """运行时数据：静止控制点、蒙皮权重、稀疏表情增量。"""

    control_points_q12: np.ndarray                 # (V,3) int64，值域 int16
    cp_bone_indices: np.ndarray                    # (V,4) int64
    cp_bone_weights: np.ndarray                    # (V,4) int64，Q12，每行和 4096
    expr_cps: List[np.ndarray] = field(default_factory=list)
    expr_dx: List[np.ndarray] = field(default_factory=list)
    expr_dy: List[np.ndarray] = field(default_factory=list)
    expr_dz: List[np.ndarray] = field(default_factory=list)
    expr_names: List[str] = field(default_factory=list)
    expr_frac_bits: int = EXPR_FRAC_BITS
    skin_weight_frac: int = SKIN_WEIGHT_FRAC
    ctrl_frac_bits: int = CTRL_FRAC_BITS

    @property
    def num_control_points(self) -> int:
        return int(self.control_points_q12.shape[0])

    @classmethod
    def from_asset(cls, asset) -> "ControlUpdateData":
        cp = np.asarray(asset.control_points, dtype=np.int64)
        idx = np.asarray(asset.cp_bone_indices, dtype=np.int64).reshape(cp.shape[0], 4)
        w = np.asarray(asset.cp_bone_weights, dtype=np.int64).reshape(cp.shape[0], 4)
        cps: list[np.ndarray] = []
        dx: list[np.ndarray] = []
        dy: list[np.ndarray] = []
        dz: list[np.ndarray] = []
        names: list[str] = []
        one = int(getattr(asset, "expr_frac_bits", EXPR_FRAC_BITS))
        for entry in asset.expression_increments:
            a, b, c, d = expression_arrays(entry)
            cps.append(a)
            dx.append(b)
            dy.append(c)
            dz.append(d)
            names.append(str(entry.get("name", "")))
        return cls(
            control_points_q12=cp,
            cp_bone_indices=idx,
            cp_bone_weights=w,
            expr_cps=cps,
            expr_dx=dx,
            expr_dy=dy,
            expr_dz=dz,
            expr_names=names,
            expr_frac_bits=one,
            skin_weight_frac=int(getattr(asset, "skin_weight_frac", SKIN_WEIGHT_FRAC)),
            ctrl_frac_bits=int(getattr(asset, "ctrl_frac_bits", CTRL_FRAC_BITS)),
        )

    def expression_index(self, name: str) -> int:
        return self.expr_names.index(str(name))


def expression_delta_q16(data: ControlUpdateData,
                         weights_q16: Sequence[int]) -> np.ndarray:
    """Σ_e α_e · Δ_e，结果 Q16 (V,3) int64；只舍入一次。"""
    num = data.num_control_points
    acc = np.zeros((num, 3), dtype=np.int64)
    bits = int(data.expr_frac_bits)
    for e, weight in enumerate(weights_q16):
        w = int(weight)
        if w == 0:
            continue
        cps = data.expr_cps[e]
        if cps is None or cps.size == 0:
            continue
        acc[cps, 0] += w * data.expr_dx[e]
        acc[cps, 1] += w * data.expr_dy[e]
        acc[cps, 2] += w * data.expr_dz[e]
    return round_shift(acc, bits)


def deform_positions_q16(data: ControlUpdateData,
                         weights_q16: Sequence[int]) -> np.ndarray:
    """D = P_rest + Σ α_e Δ_e，Q16 (V,3) int64。"""
    shift = int(data.expr_frac_bits) - int(data.ctrl_frac_bits)
    base = data.control_points_q12 << shift
    return base + expression_delta_q16(data, weights_q16)


def skin_positions_q12(data: ControlUpdateData, deform_q16: np.ndarray,
                       rot_q14: np.ndarray, trans_q20: np.ndarray,
                       return_saturated: bool = False):
    """线性混合蒙皮；返回 Q12 int64 (V,3)（可选返回饱和计数）。"""
    deform = np.asarray(deform_q16, dtype=np.int64)
    rot = np.asarray(rot_q14, dtype=np.int64)
    trans = np.asarray(trans_q20, dtype=np.int64)
    num = deform.shape[0]
    acc = np.zeros((num, 3), dtype=np.int64)

    # R(D) 是 Q(ROT+16)=Q30；对齐到 Q20 需要右移 ROT + 16 - 20 = 10 位。
    to_trans = ROT_FRAC_BITS + EXPR_FRAC_BITS - TRANS_FRAC_BITS
    idx = np.asarray(data.cp_bone_indices, dtype=np.int64)
    w = np.asarray(data.cp_bone_weights, dtype=np.int64)

    for k in range(4):
        wk = w[:, k]
        nz = wk > 0
        if not nz.any():
            continue
        d = deform[nz]
        r = rot[idx[nz, k]]
        t = trans[idx[nz, k]]
        p_q30 = (r[:, :, 0] * d[:, 0:1] +
                 r[:, :, 1] * d[:, 1:2] +
                 r[:, :, 2] * d[:, 2:3])
        p_q20 = round_shift(p_q30, to_trans) + t
        acc[nz] += wk[nz, None] * p_q20

    total_shift = int(data.skin_weight_frac) + TRANS_FRAC_BITS - int(data.ctrl_frac_bits)
    raw = round_shift(acc, total_shift)
    saturated = count_saturated(raw)
    out = saturate_int16(raw)
    if return_saturated:
        return out, saturated
    return out


def update(data: ControlUpdateData, weights_q16: Sequence[int],
           rot_q14: np.ndarray, trans_q20: np.ndarray,
           return_saturated: bool = False):
    """一帧控制点更新：表情增量 + 蒙皮 -> Q12 笼顶点。"""
    deform = deform_positions_q16(data, weights_q16)
    return skin_positions_q12(data, deform, rot_q14, trans_q20,
                              return_saturated=return_saturated)


def frame_macs(data: ControlUpdateData, weights_q16: Sequence[int]) -> dict:
    """纸面硬件代价：表情非零项、LBS 乘加、片上存储位数。"""
    terms = 0
    components = 0
    active = 0
    for e, weight in enumerate(weights_q16):
        if int(weight) == 0:
            continue
        cps = data.expr_cps[e]
        if cps is None or cps.size == 0:
            continue
        active += 1
        terms += int(cps.size)
        components += int(np.count_nonzero(data.expr_dx[e])) + \
            int(np.count_nonzero(data.expr_dy[e])) + \
            int(np.count_nonzero(data.expr_dz[e]))
    num = data.num_control_points
    expr_macs = components              # 每个非零分量一次乘法（α × Δ）
    lbs_macs = num * 4 * LBS_MACS_PER_BONE
    # 片上存储（运行时）：控制点 3×16 位；表情增量 3×16 位/项 + 16 位索引；
    # 蒙皮 4×12 位权重 + 4×9 位骨骼索引（229 根骨骼）。
    ctrl_bits = num * 3 * 16
    expr_bits = terms * (3 * 16 + 16)
    skin_bits = num * (4 * 12 + 4 * 9)
    return {
        "active_expressions": int(active),
        "expression_terms": int(terms),
        "expression_nonzero_components": int(components),
        "expression_macs": int(expr_macs),
        "lbs_macs": int(lbs_macs),
        "total_macs": int(expr_macs + lbs_macs),
        "ctrl_bits": int(ctrl_bits),
        "expr_bits": int(expr_bits),
        "skin_bits": int(skin_bits),
        "runtime_bits": int(ctrl_bits + expr_bits + skin_bits),
    }
