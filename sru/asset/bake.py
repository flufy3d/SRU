"""M2.5 离线烘焙：从面片表面沿法线对原网格求交，烘焙标量位移、颜色与 alpha。

本模块是离线资产工具（允许浮点与 scipy）。运行时（`sru/fill.py`、`sru/golden.py`）
只读量化后的整数贴图。

约定
----
- 每片面片在自己的参数域 (u,v) 上烘焙一张 N×N 的贴图，格点取 u = i/(N-1)，
  u=0/1 的格点正好落在面片边界上，公共边两侧可以逐点配对。
- 位移：8 位，`d_m = (q - 128) * step_m`，`step_m` 每片一个（Q16 米，整数）。
- 颜色：RGB565，按解码值最近取整；平滑渐变的片用 4x4 Bayer 有序抖动
  （常数色片和边长 < 4 的片不抖动，见 `COLOR_DITHER`）。alpha：8 位。
- 只对「本部件」的原网格求交；有 orig_comp 时再限定到该片角点所属的分量。

公共边：同一笼边上的两个面片，格点按边参数配对（同向 i↔i，反向 i↔N-1-i），
位移与 alpha 取两侧平均（四舍五入）。

用法（由 `sru.asset.compile` 调用）::

    res = bake_asset(units, C_all, patch_unit, model)
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

# 与 scripts/m2_5_eval.py 共用的验收镜头（胸像 = 主验收镜头）
PRESETS = {
    "full": ((0.0, 0.90, 3.40), (0.0, 0.90, 0.0), 30.0),
    "upper": ((0.0, 1.40, 1.75), (0.0, 1.40, 0.0), 30.0),
    "face": ((0.0, 1.50, 0.55), (0.0, 1.50, 0.0), 25.0),
}

N_MAX = 64
LEVELS = (1, 2, 4, 8, 16, 32, 64)
COLOR_BY_COMPONENT = True
# M2.49：取色候选范围。
#   "nearest"（默认）= 每个纹素在本分量内独立找最近原三角形（逐位不变）；
#   "region"         = 先给每个面片在**原网格的连通区域**里定一个取色范围（见
#                      `sru/asset/colorregion.py`），纹素只在区域 + 一圈余量里找最近点。
COLOR_MODE = "nearest"
# M2.50：颜色的取色位置。
#   "base"（默认）= 在**未位移**的面片曲面点 S(u,v) 上取色（逐位不变）；
#   "displaced"   = 在渲染时该 (u,v) 实际落到的点 P = S + d·n 上取色。d 由定稿后的
#                   位移贴图 / 边列 / 顶点样本按渲染器的整数公式重建（`sample_disp_code`）。
# 粗笼时 S 离原网格有 1 mm 甚至几 mm，多层结构（裙摆内外层、蝴蝶结内折、嘴缝折回面、
# 相邻发束）上最近点会落到错的层；P 在原网格表面 0.1–0.3 mm 以内，也没有歧义。
COLOR_SAMPLE = "base"
# 位移后的点离「本分量最近原三角形」超过这个距离（mm）时计数：说明位移没有把它送到
# 表面上（钉 0 的开放边界附近、射线打空的地方）。只记录，仍取最近点。
COLOR_SAMPLE_MAX_MM = 0.5
# 法线同向保护的松弛量（mm）：同向候选只要不比最近点远出这么多就优先用同向的。
# 硬性只取同向会把单面薄片（丝带/发片整片法线可能与面片相反）的纹素扔到几毫米外。
COLOR_SAMPLE_FACE_SLACK_MM = 0.2
COLOR_CONST_RANGE = 3.0  # 片内颜色极差不超过这么多灰度级时存成常数色片
COLOR_UV_INSET_TEXELS = 1.0  # 取色的 UV 向所在三角形的重心收 1 个纹素（见 closest_uv）
DISP_CAP_MM = 4.0           # 射线距离上限（每方向）的兜底值：只在没有几何信息时用
DISP_CAP_MIN_MM = 0.5       # 每片搜索半径下限
DISP_CAP_MAX_MM = 16.0      # 每片搜索半径上限（防打穿到别的层；弦误差 p95 约 7 mm）
DISP_CAP_DIAG_FRAC = 0.25   # 每片搜索半径 = 该片控制点包围盒对角线 × 该系数
DISP_CAP_INITIAL_MM = 2.0   # 第一段（便宜）搜索的半径；没打到的点再按探测半径找一遍
DISP_CAP_QUANTILE = 99.5    # 每片实际上限 = 该片位移绝对值的该分位数（去离群尖刺）
# 位移上限规则：
#   "unit"  = 每单元 clamp(3×拟合中位误差, 0.5, 8) mm，打不到记 0（正式资产用，默认）
#   "patch" = 每片按面片尺寸自动定 + 打不到时用最近点投影（M2.43 实验规则）
# M2.43 实测：在「面片边界位移恒为 0」的规范下，"patch" 让位移变大但画面略差
# （三镜头深度 p95 +0.5%~+7%），所以默认仍是 "unit"；边界规则改动后再切换。
DISP_CAP_MODE = "unit"
DISP_NOHIT_FALLBACK = True  # 射线打不到的纹素用「最近点距离在法线上的投影」，不记 0
# M2.47：共享边模式下，位移幅度 ≤ 该点到「另一层」（法线相反的那一面）的距离 × 该比例。
# 0 = 关闭（默认/旧模式路径不受影响）。1.0 = 「位移不许把这一点送到另一层上」。
# 薄壳、手指缝、裙摆内外层靠这条上限避免位移挤穿、在轮廓上鼓包（M2.46 手部锯齿）。
# 取 1.0 而不是更小：0.5 会连带压低鼻/耳/唇这些折片处的合法位移（整套三镜头
# 深度中位 0.339→0.450 mm，见 M2.47 结果文档第 2.2 节），1.0 只在「已经穿到另一层」时生效。
DISP_OPP_CAP_RATIO = 1.0


PILOT_N = 16                # 先按 16×16 试点，估计位移方差
COLOR_FORMAT = "RGB565+A8"
DISP_BITS = 8


@dataclass
class BakeResult:
    levels: np.ndarray            # (P,) int64，每片**颜色/alpha** 贴图边长（1..64）
    disp: List[np.ndarray]        # 每片 (Ldisp,Ldisp) uint8，128 = 0
    color: List[np.ndarray]       # 每片 (Lcolor,Lcolor) uint16 RGB565
    alpha: List[np.ndarray]       # 每片 (Lcolor,Lcolor) uint8
    step_q16: np.ndarray          # (P,) int32，位移每级 Q16 米
    max_disp_mm: np.ndarray       # (P,) float32
    disp_const: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    color_const: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    alpha_const: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    nohit: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    disp_cap_mm: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    probe_cap_mm: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    ray_miss: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    stats: dict = field(default_factory=dict)
    # M2.58：位移贴图的等级表（与颜色/alpha 那张分开）。None = 与 `levels` 相同。
    # 默认规则（view）与旧的单表路径都保持 None，写出的资产仍是 0.4.1 布局。
    disp_levels: Optional[np.ndarray] = None
    # M2.44 可选模式：共享边位移（公共边上位移不为 0）
    edge_table: Optional[dict] = None
    edge_cols: np.ndarray = field(default_factory=lambda: np.zeros((0, 1), np.uint8))
    edge_len: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))
    edge_step_q16: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))
    vert_disp: np.ndarray = field(default_factory=lambda: np.zeros(0, np.uint8))
    vert_step_q16: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))
    # M2.45 诊断（`diag_rays=True` 才有值，正常路径为 None）
    ray_cls: Optional[np.ndarray] = None      # (P,16,16) 射线类别
    ray_d16: Optional[np.ndarray] = None      # (P,16,16) 夹上限前的试点位移（米）
    patch_cap_mm: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))

    @property
    def num_patches(self) -> int:
        return int(self.levels.shape[0])

    def level_color(self) -> np.ndarray:
        """(P,) 颜色/alpha 贴图边长。"""
        return np.asarray(self.levels, dtype=np.int64).reshape(-1)

    def level_disp(self) -> np.ndarray:
        """(P,) 位移贴图边长（M2.58 起可以比颜色那张小）。"""
        if self.disp_levels is None:
            return np.asarray(self.levels, dtype=np.int64).reshape(-1)
        return np.asarray(self.disp_levels, dtype=np.int64).reshape(-1)

    def bytes_by_patch(self) -> np.ndarray:
        Lc = self.level_color()
        Ld = self.level_disp()
        L2c = Lc ** 2
        L2d = Ld ** 2
        dc = np.asarray(self.disp_const, dtype=bool)
        cc = np.asarray(self.color_const, dtype=bool)
        if dc.size != L2c.size:
            dc = np.zeros(L2c.size, bool)
        if cc.size != L2c.size:
            cc = np.zeros(L2c.size, bool)
        ac = np.asarray(self.alpha_const, dtype=bool)
        if ac.size != L2c.size:
            ac = np.ones(L2c.size, bool)
        return (np.where(dc, 1, L2d)          # 位移 1 B/纹素，常数片 1 B（位移表）
                + np.where(cc, 2, L2c * 2)    # 颜色 2 B/纹素（颜色表）
                + np.where(ac, 1, L2c))       # alpha 8 位，常数片 1 B（颜色表）

    def total_bytes(self) -> int:
        return int(self.bytes_by_patch().sum())

    def bytes_full64(self) -> int:
        return int(self.num_patches * N_MAX * N_MAX * 4)

    def dense(self, stride: int = N_MAX):
        """把每片贴图最近邻放大到 stride×stride，供金模型按 (P,S,S) 采样。

        位移用位移等级表，颜色/alpha 用颜色等级表（M2.58）。
        """
        P = self.num_patches
        Lc = self.level_color()
        Ld = self.level_disp()
        dm = np.zeros((P, stride, stride), dtype=np.int64)
        cm = np.zeros((P, stride, stride), dtype=np.int64)
        am = np.zeros((P, stride, stride), dtype=np.int64)
        for p in range(P):
            ld = int(Ld[p])
            lc = int(Lc[p])
            li = (np.arange(stride, dtype=np.int64) * ld) // stride
            dm[p] = self.disp[p][li][:, li].astype(np.int64)
            lj = (np.arange(stride, dtype=np.int64) * lc) // stride
            cm[p] = self.color[p][lj][:, lj].astype(np.int64)
            am[p] = self.alpha[p][lj][:, lj].astype(np.int64)
        return dm, cm, am


# ---------------------------------------------------------------- 几何

_MB = np.array([[1.0, 0.0, 0.0, 0.0],
                [-3.0, 3.0, 0.0, 0.0],
                [3.0, -6.0, 3.0, 0.0],
                [-1.0, 3.0, -3.0, 1.0]], dtype=np.float64)
_MBD = np.array([[0.0, 0.0, 0.0, 0.0],
                 [3.0, 0.0, 0.0, 0.0],
                 [-6.0, 6.0, 0.0, 0.0],
                 [3.0, -6.0, 3.0, 0.0]], dtype=np.float64)


def patch_grid(C, n):
    """参数域格点上的 (S, du, dv)，各 (n,n,3)；C 是 (4,4,3)，C[v,u]。"""
    t = np.linspace(0.0, 1.0, int(n))
    bu = np.stack([t ** i for i in range(4)], axis=-1) @ _MB
    bv = bu
    # d/dt 的基：对幂基求导后再乘 Bernstein 矩阵
    bud = np.stack([np.zeros_like(t), np.ones_like(t), 2.0 * t, 3.0 * t * t],
                   axis=-1) @ _MB
    bvd = bud
    # C[v,u]（与 stencil 的 k = 4v + u 一致）
    C = np.asarray(C, dtype=np.float64)
    S = np.einsum("vb,ua,bac->vuc", bv, bu, C)
    du = np.einsum("vb,ua,bac->vuc", bv, bud, C)
    dv = np.einsum("vb,ua,bac->vuc", bvd, bu, C)
    return S, du, dv


def _unit_normals(du, dv):
    n = np.cross(du, dv)
    ln = np.linalg.norm(n, axis=-1, keepdims=True)
    return n / np.maximum(ln, 1e-30)


def patch_grid_color_points(C, n):
    """颜色贴图的格点：第 i 个纹素取参数 i/n。

    金模型取样（`golden.sample_patch_map_565`）按 `iu = floor(u*S)` 取第 i 个纹素，也就是
    「第 i 个纹素代表参数 i/L」。烘焙原先把第 i 个纹素放在 i/(L-1)（参数域两端都贴边），
    整张贴图在片内被压缩了 L/(L-1)：片中间差半个纹素、到 u≈1 差将近 1 个纹素，颜色与参考
    的细节错开（高频贴图上就是细线错位）。位移贴图仍用 `patch_grid`：规范要求面片边界上的
    位移恒为 0，必须让第 0 / 最后一个纹素正好落在 u=0/1 上。
    """
    t = np.arange(int(n), dtype=np.float64) / float(n)
    bu = np.stack([t ** i for i in range(4)], axis=-1) @ _MB
    C = np.asarray(C, dtype=np.float64)
    return np.einsum("vb,ua,bac->vuc", bu, bu, C)


def _color_grid_basis(n):
    """颜色格点上的基函数与其导数：都取参数 t = i/n（与 `patch_grid_color_points` 一致）。"""
    t = np.arange(int(n), dtype=np.float64) / float(n)
    b = np.stack([t ** i for i in range(4)], axis=-1) @ _MB
    d = np.stack([np.zeros_like(t), np.ones_like(t), 2.0 * t, 3.0 * t * t],
                 axis=-1) @ _MB
    return b, d


def patch_normal_color_points(C, n):
    """颜色格点上**渲染器用的**单位法线 n = cross(∂/∂a, ∂/∂b)（a = 第一个控制点下标）。

    金模型的 `normal_from_tangents(du, dv)` 是 `cross(du, dv)`，而它的 u 沿控制点
    **第一个**下标（`tests/test_asset_bake.py::test_golden_u_follows_first_control_index`）。
    `patch_grid` 里的 `cross(du, dv)` 把两个下标对调了，所以与它相差 180°（M2.45 第 4 节
    (1)）；`bake_patch` 因此固定用 `dir_sign=-1`，位移 d 的正方向就是这里的 n。

    返回 (n,n,3)，下标顺序与 `patch_grid_color_points` 的返回一致（先第一个下标、后第二个）。
    """
    b, d = _color_grid_basis(n)
    C = np.asarray(C, dtype=np.float64)
    da = np.einsum("vb,ua,bac->vuc", d, b, C)     # 沿控制点第一个下标（金模型的 u）
    db = np.einsum("vb,ua,bac->vuc", b, d, C)     # 沿控制点第二个下标（金模型的 v）
    nrm = np.cross(da, db)
    ln = np.linalg.norm(nrm, axis=-1, keepdims=True)
    return nrm / np.maximum(ln, 1e-30)


def dense_row(grid, stride: int = N_MAX):
    """一张 (L,L) 贴图按金模型的多级取样放大到 (stride,stride)。

    与 `scripts/m2_5_eval.py::dense_maps` / `BakeResult.dense` 同一个下标公式
    （`li = j*L//stride`，最近邻），保证烘焙侧看到的贴图与渲染时逐位相同。
    """
    a = np.asarray(grid, dtype=np.int64)
    L = int(a.shape[0])
    li = (np.arange(int(stride), dtype=np.int64) * L) // int(stride)
    return a[li][:, li]


def _edge_samples_single(a, step, pids, vu, vv, de, disp_zero=128):
    """单个面片上一批参数点的共享边取样，与 `fill._shared_edge_samples` 同一个规则。

    与 `fill` 的区别只是「不按子片网格成批」：这里直接对每个 (u,v) 点判断它在哪条边 /
    哪个角，剩下的（角点读顶点样本、边读边列、钉 0 的边取 `disp_zero`）逐条照抄，
    并直接调用 `fill._sample_edge_col` / `fill._CORNER_LUT`。沿边参数与 `fill` 用的是
    同一个 Q16 有理数（`u_q16 = round(i·65536/L)`），所以取样逐位相同
    （`tests/test_m2_50_displaced_color.py` 用端到端的深度差验证）。
    """
    from .. import fill as _fill

    peid = np.asarray(de["patch_edge_id"], dtype=np.int64)
    pflip = np.asarray(de["patch_edge_flip"], dtype=bool)
    ppin = (np.asarray(de["patch_edge_pinned"], dtype=bool)
            if "patch_edge_pinned" in de else np.zeros_like(peid, dtype=bool))
    pcorner = np.asarray(de["patch_corner_vid"], dtype=np.int64)
    cols = de["edge_cols"]
    lens = de["edge_len"]
    estep = np.asarray(de["edge_step_q16"], dtype=np.int64)
    vdisp = np.asarray(de["vert_disp"], dtype=np.int64)
    vstep = np.asarray(de["vert_step_q16"], dtype=np.int64)

    a = np.array(a, dtype=np.int64, copy=True)
    step = np.array(step, dtype=np.int64, copy=True)
    bu = (vu <= 0) | (vu >= 65535)
    bv = (vv <= 0) | (vv >= 65535)
    corner = bu & bv
    if bool(corner.any()):
        ci = _fill._CORNER_LUT[(vv[corner] >= 65535).astype(np.int64),
                               (vu[corner] >= 65535).astype(np.int64)]
        vid = pcorner[pids[corner], ci]
        a[corner] = vdisp[vid]
        step[corner] = vstep[vid]
    u1 = (vu >= 65535)
    v1 = (vv >= 65535)
    for side, u_edge in ((0, True), (1, True), (2, False), (3, False)):
        # 侧槽位与 fill 一致：0/1 = u 在边界（沿 v），2/3 = v 在边界（沿 u）。
        if u_edge:
            m = bu & ~bv & (u1 if side == 1 else ~u1)
        else:
            m = bv & ~bu & (v1 if side == 3 else ~v1)
        if not bool(m.any()):
            continue
        idx = np.nonzero(m)[0]
        eid = peid[pids[idx], side]
        ok = (~ppin[pids[idx], side]) & (eid >= 0)
        a[idx[~ok]] = int(disp_zero)
        step[idx[~ok]] = 1
        if not bool(ok.any()):
            continue
        jj = idx[ok]
        fl = pflip[pids[jj], side]
        t = vv[jj] if u_edge else vu[jj]
        t = np.where(fl, 65536 - t, t)
        a[jj] = _fill._sample_edge_col(cols, lens, eid[ok], t)
        step[jj] = estep[eid[ok]]
    return a, step


def sample_disp_code(dense, step, patch_id, u_q16, v_q16, disp_edge=None,
                     disp_zero: int = 128):
    """按渲染器的整数公式重建一批 (u,v) 点的位移码值与步长。

    `dense` 是该片放大到 64×64 的位移贴图（`dense_row`，扣掉面片维），`step` 是该片
    的 Q16 步长。返回 (code, step_used)：
    位移（米）= (code − 128) · step_used / 65536，方向沿 `patch_normal_color_points`
    的法线（= 金模型法线 = 烘焙射线方向 `dir_sign=-1`）。

    内部直接调用 `fill._sample_attr_q16`（片内双线性）与 `_edge_samples_single`
    （边列 / 顶点样本 / 钉 0），与 `fill.prepare` 的取样路径同一套整数运算。
    """
    from .. import fill as _fill

    pids = np.zeros(np.shape(u_q16), dtype=np.int64)
    a = np.asarray(_fill._sample_attr_q16(dense[None], pids, u_q16, v_q16),
                   dtype=np.int64)
    st = np.full(a.shape, int(step), dtype=np.int64)
    if disp_edge is None:
        edge = ((u_q16 <= 0) | (u_q16 >= 65535) | (v_q16 <= 0) | (v_q16 >= 65535))
        a = np.where(edge, int(disp_zero), a)
    else:
        a, st = _edge_samples_single(a, st, np.full(a.shape, int(patch_id), np.int64),
                                     u_q16, v_q16, disp_edge, disp_zero)
    return a, st


def ray_triangles(orig, dirs, tris):
    """Möller–Trumbore 向量化。返回 (t (R,T), bary (R,T,3), hit (R,T))。"""
    v0 = tris[None, :, 0, :]
    e1 = tris[None, :, 1, :] - v0
    e2 = tris[None, :, 2, :] - v0
    pv = np.cross(dirs[:, None, :], e2)
    det = np.einsum("rtc,rtc->rt", pv, e1)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    tv = orig[:, None, :] - v0
    uu = np.einsum("rtc,rtc->rt", tv, pv) * inv
    qv = np.cross(tv, e1)
    vv = np.einsum("rtc,rtc->rt", dirs[:, None, :], qv) * inv
    tt = np.einsum("rtc,rtc->rt", e2, qv) * inv
    hit = ok & (uu >= -1e-7) & (vv >= -1e-7) & (uu + vv <= 1 + 1e-7) & (tt > -1e-6)
    bary = np.stack([1.0 - uu - vv, uu, vv], axis=-1)
    return tt, bary, hit


def _pos_key(p):
    return tuple(np.round(np.asarray(p, dtype=np.float64) * 1e6).astype(np.int64).tolist())


# ---------------------------------------------------------------- RGB565 量化

COLOR_DITHER = False  # 平滑渐变片用 4x4 Bayer 有序抖动；常数色片 / L < 4 仍最近取整

# 4x4 Bayer 有序抖动矩阵，阈值 t = (B + 0.5) / 16；三个通道共用同一个阈值。
BAYER4 = np.array([[0, 8, 2, 10],
                   [12, 4, 14, 6],
                   [3, 11, 1, 9],
                   [15, 7, 13, 5]], dtype=np.int64)


def _rgb565_levels(bits):
    """码值 -> 解码后的 8 位值（与 `sru.golden.unpack_rgb565` 的位复制一致）。

    5 位：(c << 3) | (c >> 2)；6 位：(c << 2) | (c >> 4)。
    """
    c = np.arange(1 << int(bits), dtype=np.int64)
    s = 8 - int(bits)
    return (c << s) | (c >> (int(bits) - s))


def _nearest_code_lut(dec):
    """8 位输入 -> 解码值最近（并列取较小码）的码值，256 项，模块加载时算好。

    直接截断低位（`>>3` / `>>2`）最多偏 7 / 3 个 8 位级；线性公式
    `(x*31+127)//255` 也不是处处最近（实测 5 位有 12 个输入、6 位有 30 个输入
    会选到相邻的另一档），所以这里对 256 个输入穷举，保证「按解码值最近」。
    """
    x = np.arange(256, dtype=np.int64)
    return np.abs(dec[None, :] - x[:, None]).argmin(axis=1).astype(np.int64)


_R5_DEC = _rgb565_levels(5)
_G6_DEC = _rgb565_levels(6)
_B5_DEC = _R5_DEC
_R5_LUT = _nearest_code_lut(_R5_DEC)
_G6_LUT = _nearest_code_lut(_G6_DEC)
_B5_LUT = _R5_LUT


def rgb_to_565(rgb):
    """(K,3) 的 0..255 整数 -> (K,) RGB565，按解码值最近取整。

    取整后再解码（`unpack_rgb565` 的位复制）与输入的差不超过半档：R/B ≤ 4、
    G ≤ 2 个 8 位级。截断低位会让平滑渐变出现 8 级一档的台阶和整体偏暗。
    """
    v = np.clip(np.asarray(rgb, dtype=np.int64), 0, 255)
    r = _R5_LUT[v[:, 0]]
    g = _G6_LUT[v[:, 1]]
    b = _B5_LUT[v[:, 2]]
    return (r << 11) | (g << 5) | b


def _dither_channel(x, dec, lut, t):
    """单个通道 (L,L) 浮点 -> 抖动后的码 (L,L)。

    lo/hi 是输入两侧相邻的解码档位，f = (x - lo) / (hi - lo)；纹素 (i,j) 在
    f > t[i,j] 时取 hi，否则取 lo。四条边（第 0 行、最后一行、第 0 列、最后一列）
    不用抖动、改用最近取整，这样相邻片在公共边上的颜色仍然一致。
    """
    idx = np.clip(np.searchsorted(dec, x, side="right") - 1, 0, dec.size - 2)
    lo = dec[idx]
    hi = dec[idx + 1]
    f = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    code = np.where(f > t, idx + 1, idx)
    near = lut[np.clip(np.rint(x), 0, 255).astype(np.int64)]
    code[0, :] = near[0, :]
    code[-1, :] = near[-1, :]
    code[:, 0] = near[:, 0]
    code[:, -1] = near[:, -1]
    return code


def rgb_to_565_dither(rgb, L):
    """(L,L,3) 浮点或 uint8 颜色 -> (L,L) uint16 RGB565，4x4 Bayer 有序抖动。

    有序抖动把「离哪一档更近」的决定摊到 4x4 纹素上：每 16 个纹素里约有
    16*f 个取 hi，块均值因此接近未量化的输入，而不是被整档吸走。
    输入应保持浮点（不要先取整到 uint8），否则小数位置的信息就丢了。
    """
    x = np.asarray(rgb, dtype=np.float64)
    L = int(L)
    if x.shape != (L, L, 3):
        raise ValueError(f"rgb_to_565_dither 需要 ({L},{L},3) 的输入，得到 {x.shape}")
    x = np.clip(x, 0.0, 255.0)
    side = int(BAYER4.shape[0])
    ii = np.arange(L, dtype=np.int64)[:, None] % side
    jj = np.arange(L, dtype=np.int64)[None, :] % side
    t = (BAYER4[ii, jj] + 0.5) / float(side * side)
    r = _dither_channel(x[..., 0], _R5_DEC, _R5_LUT, t)
    g = _dither_channel(x[..., 1], _G6_DEC, _G6_LUT, t)
    b = _dither_channel(x[..., 2], _B5_DEC, _B5_LUT, t)
    return ((r << 11) | (g << 5) | b).astype(np.uint16)


def _sample_tex(tex, uv):
    """REPEAT 双线性采样。uv (K,2)，返回 rgb (K,3) uint8, a (K,) uint8。"""
    rgb, a = tex
    if rgb is None:
        return np.full((uv.shape[0], 3), 255, np.uint8), np.full(uv.shape[0], 255, np.uint8)
    h, w = rgb.shape[:2]
    x = (uv[:, 0] % 1.0) * w - 0.5
    y = (uv[:, 1] % 1.0) * h - 0.5
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx = (x - x0)[:, None]
    fy = (y - y0)[:, None]
    x0 %= w
    x1 = (x0 + 1) % w
    y0 %= h
    y1 = (y0 + 1) % h
    c00 = rgb[y0, x0].astype(np.float64)
    c10 = rgb[y0, x1].astype(np.float64)
    c01 = rgb[y1, x0].astype(np.float64)
    c11 = rgb[y1, x1].astype(np.float64)
    out = ((c00 * (1 - fx) + c10 * fx) * (1 - fy) + (c01 * (1 - fx) + c11 * fx) * fy)
    a00 = a[y0, x0].astype(np.float64)
    a10 = a[y0, x1].astype(np.float64)
    a01 = a[y1, x0].astype(np.float64)
    a11 = a[y1, x1].astype(np.float64)
    ao = ((a00 * (1 - fx[:, 0]) + a10 * fx[:, 0]) * (1 - fy[:, 0])
          + (a01 * (1 - fx[:, 0]) + a11 * fx[:, 0]) * fy[:, 0])
    return (np.clip(out + 0.5, 0, 255).astype(np.uint8),
            np.clip(ao + 0.5, 0, 255).astype(np.uint8))


# ---------------------------------------------------------------- 原网格上下文

def _image_rgba(model, image_index):
    im = model.images[int(image_index)]
    if im.buffer_view is None:
        return None, None
    bv = model.gltf["bufferViews"][int(im.buffer_view)]
    off = int(bv.get("byteOffset", 0))
    ln = int(bv["byteLength"])
    try:
        pil = Image.open(io.BytesIO(model.bin_data[off:off + ln])).convert("RGBA")
    except Exception:
        return None, None
    arr = np.asarray(pil)
    return arr[:, :, :3].astype(np.uint8), arr[:, :, 3].astype(np.uint8)


def _apply_color_factor(rgb, factor):
    """glTF 的底色系数在线性空间里乘：sRGB 贴图 → 线性 → 乘系数 → sRGB。逐通道查表。"""
    x = np.arange(256, dtype=np.float64) / 255.0
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    out = np.empty_like(rgb)
    for ch in range(3):
        y = np.clip(lin * float(factor[ch]), 0.0, 1.0)
        srgb = np.where(y <= 0.0031308, y * 12.92, 1.055 * y ** (1.0 / 2.4) - 0.055)
        lut = np.clip(np.rint(srgb * 255.0), 0, 255).astype(rgb.dtype)
        out[..., ch] = lut[rgb[..., ch]]
    return out


def _material_texture(model, mat_index, cache):
    """材质的底色贴图 (rgb, alpha)，已乘上材质的底色系数。

    口腔内壁、牙齿这类材质没有贴图，颜色全靠系数（内壁是 (0.27, 0.037, 0.037)）；上衣、下身的系数是 0.8。
    不乘系数的话内壁和牙齿是纯白，衣服比查看器里亮。没有贴图的材质返回 1×1 的纯色贴图。
    """
    if mat_index is None or not (0 <= int(mat_index) < len(model.materials)):
        return (None, None)
    mat = model.materials[int(mat_index)]
    factor = tuple(float(x) for x in (list(mat.base_color_factor or [1, 1, 1, 1]) + [1, 1, 1, 1])[:3])
    img = None
    if mat.base_color_texture is not None:
        ti = int(mat.base_color_texture)
        if ti < len(model.textures) and model.textures[ti].source_image is not None:
            img = int(model.textures[ti].source_image)
    unit = all(abs(f - 1.0) < 1e-6 for f in factor)
    if img is None and unit:
        return (None, None)
    key = img if unit else (img, factor)
    if key not in cache:
        if img is None:
            base = (np.full((1, 1, 3), 255, np.uint8), np.full((1, 1), 255, np.uint8))
        else:
            if img not in cache:
                cache[img] = _image_rgba(model, img)
            base = cache[img]
        cache[key] = base if unit else (_apply_color_factor(base[0], factor), base[1])
    return cache[key]


def unit_name_table(model):
    """safe_name -> (mesh_name, node_name, prim_index, material)，来自 parts 的命名。"""
    from .parts import build_unit_set
    tab = {}
    try:
        us = build_unit_set(model).units
    except Exception:
        us = []
    for u in us:
        tab[u.safe_name] = (u.mesh_name, u.node_name, int(u.prim_index), None)
    return tab


def _prim_uv_tris(model, mesh_name, node_name, prim_index, unit_pos, unit_tris):
    """单元原三角形 -> 原 primitive 的 UV（角点顺序与单元三角形一致）。"""
    T = int(unit_tris.shape[0])
    tri_uv = np.zeros((T, 3, 2), dtype=np.float64)
    matched = np.zeros(T, dtype=bool)
    mi = next((i for i, m in enumerate(model.meshes) if m.name == mesh_name), None)
    if mi is None or prim_index >= len(model.meshes[mi].primitives):
        return tri_uv, matched
    prim = model.meshes[mi].primitives[int(prim_index)]
    if prim.uvs is None or prim.indices is None:
        return tri_uv, matched
    node = next((n for n in model.nodes if n.name == node_name and n.mesh == mi), None)
    world = node.world_matrix if node is not None else np.eye(4, dtype=np.float64)
    pos = np.asarray(prim.positions, dtype=np.float64)
    pos = np.concatenate([pos, np.ones((pos.shape[0], 1))], axis=1) @ np.asarray(world).T
    pos = pos[:, :3]
    uv = np.asarray(prim.uvs, dtype=np.float64)
    tris = np.asarray(prim.indices, dtype=np.int64).reshape(-1, 3)
    tri_map = {}
    for t in tris:
        keys = [_pos_key(pos[c]) for c in t]
        tri_map.setdefault(tuple(sorted(keys)), []).append((keys, uv[t]))
    for i, t in enumerate(unit_tris):
        keys = [_pos_key(unit_pos[c]) for c in t]
        ent = tri_map.get(tuple(sorted(keys)))
        if not ent:
            continue
        kk, uvs = ent[0]
        for a in range(3):
            tri_uv[i, a] = uvs[kk.index(keys[a])]
        matched[i] = True
    if (~matched).any() and tris.size:
        cent = pos[tris].mean(axis=1)
        tree = cKDTree(cent)
        pc = unit_pos[unit_tris[~matched]].mean(axis=1)
        _, j = tree.query(pc, k=1)
        tri_uv[~matched] = uv[tris[j]][:, None, :].repeat(3, axis=1)
    return tri_uv, matched


def _closest_bary(p, a, b, c):
    """点到三角形的最近点重心坐标（向量化，返回形状 (...,3)）。

    投影落在三角形内部时取平面投影点；否则在三条边上各取最近点，选距离最小者。
    外部点的初值距离取 +inf，否则平面投影点到 p 的距离永远不大于边上的点，三条边
    都赢不了，会返回外推的重心坐标（负分量）。退化三角形（|ab × ac| 相对 |ab||ac|
    可忽略）一律当作不在内部，只走边分支。返回各分量 >= 0、和为 1。
    """
    ab = b - a
    ac = c - a
    n = np.cross(ab, ac)
    nn = (n * n).sum(-1)
    w = p - a
    proj = w - n * ((w * n).sum(-1, keepdims=True)
                    / np.maximum(nn, 1e-30)[..., None])
    d00 = (ab * ab).sum(-1)
    d01 = (ab * ac).sum(-1)
    d11 = (ac * ac).sum(-1)
    d20 = (proj * ab).sum(-1)
    d21 = (proj * ac).sum(-1)
    den = np.maximum(d00 * d11 - d01 * d01, 1e-30)
    v = (d11 * d20 - d01 * d21) / den
    ww = (d00 * d21 - d01 * d20) / den
    u = 1.0 - v - ww
    # sin^2(夹角) = |ab × ac|^2 / (|ab|^2 |ac|^2)；<= 1e-24 视为退化（共线/重合）
    deg = nn <= 1e-24 * np.maximum(d00 * d11, 1e-300)
    inside = (u >= 0) & (v >= 0) & (ww >= 0) & ~deg
    proj_pt = a + proj
    # 内部：投影点就是最近点；外部：初值无效，让下面三条边依次竞争
    best = np.where(inside[..., None], np.stack([u, v, ww], axis=-1),
                    np.array([1.0, 0.0, 0.0]))
    best_d = np.where(inside, ((p - proj_pt) ** 2).sum(-1), np.inf)
    for e0, e1, k0, k1 in ((a, b, 0, 1), (a, c, 0, 2), (b, c, 1, 2)):
        e = e1 - e0
        ee = np.maximum((e * e).sum(-1), 1e-30)
        t = np.clip(((p - e0) * e).sum(-1) / ee, 0.0, 1.0)
        bary = np.zeros_like(best)
        bary[..., k0] = 1.0 - t
        bary[..., k1] = t
        cand = bary[..., 0:1] * a + bary[..., 1:2] * b + bary[..., 2:3] * c
        dd = ((p - cand) ** 2).sum(-1)
        take = dd < best_d
        best = np.where(take[..., None], bary, best)
        best_d = np.where(take, dd, best_d)
    return best


def closest_uv(points, tri_pos, tri_uv, tree, k: int = 6, chunk: int = 2048,
               inset: float = 0.0):
    """每个点到原网格的最近点 UV（用单元原网格三角形与其 primitive UV）。"""
    n = int(points.shape[0])
    out = np.zeros((n, 2), dtype=np.float64)
    if n == 0 or tri_pos.shape[0] == 0:
        return out
    k = int(min(max(k, 1), tri_pos.shape[0]))
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        p = points[s:e]
        _d, idx = tree.query(p, k=k)
        if k == 1:
            idx = np.asarray(idx)[:, None]
        idx = np.asarray(idx, dtype=np.int64)
        tp = tri_pos[idx]
        a = tp[:, :, 0, :]; b = tp[:, :, 1, :]; c = tp[:, :, 2, :]
        pb = p[:, None, :]
        bary = _closest_bary(pb, a, b, c)
        q = bary[..., 0:1] * a + bary[..., 1:2] * b + bary[..., 2:3] * c
        d2 = ((q - pb) ** 2).sum(-1)
        pick = d2.argmin(axis=1)
        rows = np.arange(p.shape[0])
        bb = bary[rows, pick]
        tt = tri_uv[idx[rows, pick]]
        uv = np.einsum("nc,ncd->nd", bb, tt)
        if inset > 0.0:
            # 最近点常常正好落在三角形的边上；每个三角形单独占一小块贴图的零件（嘴唇）在那里
            # 双线性取样会混进块与块之间的白色空隙。向三角形的 UV 重心收 inset（UV 单位）。
            cen = tt.mean(axis=1)
            dv = uv - cen
            ln = np.linalg.norm(dv, axis=1, keepdims=True)
            uv = cen + dv * np.clip(1.0 - inset / np.maximum(ln, 1e-12), 0.0, 1.0)
        out[s:e] = uv
    return out


def closest_uv_checked(points, tri_pos, tri_uv, tri_n, tree, face_n,
                       k: int = 8, inset: float = 0.0, max_mm=None,
                       face_slack_mm: float = 0.2):
    """带两条几何保护的最近点取色（M2.50 的 `displaced` 取色用）。

    1. **法线同向**：命中的三角形法线应与面片法线同向（`dot > 0`）。最近的那一个
       不同向、而同向的候选里又有**距离相差不超过 `face_slack_mm`** 的时候，取同向
       里最近的那个（`n_switched`）；否则保留最近的那个（`n_opposite`）。
       加这条「松弛」是实测的必要条件：单面薄片（丝带、发片）的整片法线可能整体
       与面片相反，硬性只取同向会把纹素扔到几毫米外的另一个三角形上（丝带实测
       最近点距离 p50 从 0.1 mm 涨到 3.1 mm，颜色误差 3.2 → 21）。M2.40 也测过
       硬性同向过滤变差（褶边 7.28 → 8.32）。
    2. **距离**：位移后的点到最近点的距离超过 `max_mm` 时计数（`n_far`），仍取最近点。

    返回 `(uv, dist (K,), info)`；`dist` 是被选中的三角形的最近点距离（米）。
    `inset` 与 `closest_uv` 同一个含义。
    """
    n = int(points.shape[0])
    uv = np.zeros((n, 2), dtype=np.float64)
    dist = np.zeros(n, dtype=np.float64)
    info = {"n_opposite": 0, "n_switched": 0, "n_far": 0}
    if n == 0 or tri_pos.shape[0] == 0:
        return uv, dist, info
    k = int(min(max(k, 1), tri_pos.shape[0]))
    slack = float(face_slack_mm) * 1e-3
    for s in range(0, n, 2048):
        e = min(s + 2048, n)
        p = points[s:e]
        _d, idx = tree.query(p, k=k)
        if k == 1:
            idx = np.asarray(idx)[:, None]
        idx = np.asarray(idx, dtype=np.int64)
        tp = tri_pos[idx]
        a = tp[:, :, 0, :]; b = tp[:, :, 1, :]; c = tp[:, :, 2, :]
        pb = p[:, None, :]
        bary = _closest_bary(pb, a, b, c)
        q = bary[..., 0:1] * a + bary[..., 1:2] * b + bary[..., 2:3] * c
        d2 = ((q - pb) ** 2).sum(-1)
        pick0 = d2.argmin(axis=1)
        same = np.einsum("nkc,nc->nk", tri_n[idx], face_n[s:e]) > 0.0
        d2s = np.where(same, d2, np.inf)
        have = same.any(axis=1)
        rows = np.arange(p.shape[0])
        d0 = np.sqrt(d2[rows, pick0])
        d_s = np.sqrt(d2s[rows, np.where(have, d2s.argmin(axis=1), 0)])
        take_same = have & (d_s <= d0 + slack)
        pick = np.where(take_same, d2s.argmin(axis=1), pick0)
        info["n_switched"] += int((take_same & (pick != pick0)).sum())
        info["n_opposite"] += int((~have).sum())
        dd = np.sqrt(d2[rows, pick])
        if max_mm is not None:
            info["n_far"] += int((dd > float(max_mm) * 1e-3).sum())
        bb = bary[rows, pick]
        tt = tri_uv[idx[rows, pick]]
        u = np.einsum("nc,ncd->nd", bb, tt)
        if inset > 0.0:
            cen = tt.mean(axis=1)
            dv = u - cen
            ln = np.linalg.norm(dv, axis=1, keepdims=True)
            u = cen + dv * np.clip(1.0 - inset / np.maximum(ln, 1e-12), 0.0, 1.0)
        uv[s:e] = u
        dist[s:e] = dd
    return uv, dist, info


def _fill_invalid(a, valid):
    """无效格点用最近有效值外推（迭代膨胀）。"""
    a = np.asarray(a, dtype=np.float64).copy()
    v = np.asarray(valid, dtype=bool).copy()
    if v.all() or not v.any():
        return a
    for _ in range(128):
        a_pad = np.pad(a, 1, mode="edge")
        v_pad = np.pad(v, 1, mode="constant", constant_values=False)
        acc = np.zeros_like(a)
        cnt = np.zeros_like(a)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                acc += np.where(v_pad[1 + dy:1 + dy + a.shape[0],
                                      1 + dx:1 + dx + a.shape[1]],
                                a_pad[1 + dy:1 + dy + a.shape[0],
                                      1 + dx:1 + dx + a.shape[1]], 0.0)
                cnt += v_pad[1 + dy:1 + dy + a.shape[0], 1 + dx:1 + dx + a.shape[1]]
        grow = (~v) & (cnt > 0)
        a[grow] = acc[grow] / cnt[grow]
        v = v | grow
        if v.all():
            break
    return a


# ---------------------------------------------------------------- 单面片

def patch_probe_cap_mm(ctrl_pts, frac=DISP_CAP_DIAG_FRAC,
                       lo=DISP_CAP_MIN_MM, hi=DISP_CAP_MAX_MM):
    """每片的射线搜索半径（mm）：该片控制点包围盒对角线 × frac，夹到 [lo, hi]。

    面片越粗、弦离原曲面越远，需要的位移越大；用面片自身的尺寸做尺度，不用
    按零件/单元名冻结的常数。裁剪上限只防「射线打穿到别的层」，不是精度上限。
    """
    p = np.asarray(ctrl_pts, dtype=np.float64).reshape(-1, 3)
    if p.shape[0] == 0:
        return float(lo)
    diag = float(np.linalg.norm(p.max(axis=0) - p.min(axis=0)))
    return float(np.clip(float(frac) * diag * 1000.0, float(lo), float(hi)))


def _opp_layer_dist(pts, dirs, tris, max_mm=20.0, k=12, cos_thresh=-0.3):
    """每个采样点到「背向的那一层」的最近距离（米；找不到时 +inf）。

    M2.47：薄壳（手、手指、裙摆内外层、发片）上，位移贴图沿法线把表面推出去，
    如果该处离「另一层」（法线与本片相反的那一面）很近，位移超过层间距离就会
    把两层挤穿、在轮廓上鼓出包。这里给每个采样点量一个几何尺度：到法线相反
    的最近三角形的距离。只用几何量，不按单元/类别。
    """
    flag = np.asarray(tris, dtype=np.float64)
    if flag.shape[0] == 0:
        return np.full(np.asarray(pts).shape[0], np.inf)
    n_tri = np.cross(flag[:, 1] - flag[:, 0], flag[:, 2] - flag[:, 0])
    n_tri /= np.maximum(np.linalg.norm(n_tri, axis=1, keepdims=True), 1e-30)
    tree = cKDTree(flag.mean(axis=1))
    p = np.asarray(pts, dtype=np.float64)
    d = np.asarray(dirs, dtype=np.float64)
    kk = int(min(max(int(k), 1), flag.shape[0]))
    _dd, ii = tree.query(p, k=kk)
    if kk == 1:
        ii = ii[:, None]
    a = flag[ii][..., 0, :]
    b = flag[ii][..., 1, :]
    c = flag[ii][..., 2, :]
    bary = _closest_bary(p[:, None, :], a, b, c)
    q = bary[..., 0:1] * a + bary[..., 1:2] * b + bary[..., 2:3] * c
    dist = np.sqrt(((q - p[:, None, :]) ** 2).sum(-1))
    opp = np.einsum("kc,krc->kr", d, n_tri[ii]) < float(cos_thresh)
    lim = float(max_mm) * 1e-3
    dist = np.where(opp & (dist <= lim), dist, np.inf)
    return dist.min(axis=1)


def _ray_search(pts, dirs, tris, tree, cap_mm, comp_ids=None, comps=None, bound_pts=None,
                same_face=False):
    """沿 ±dirs 找最近的原始面（|cos|>0.5、半径 cap_mm）。

    `same_face=True` 时要求命中面法线与射线**同向**（`dot > 0.5`），而不是取
    绝对值：薄壳/相邻手指上，沿法线的射线可能穿过本层直接打到折回去的另一层，
    那一层的法线与射线相反，位移会是层间厚度量级（M2.47 手部轮廓鼓包）。

    返回 (t (K,) 带符号、tri (K,) 全局三角形号、bary (K,3)、hit (K,))。
    """
    K = pts.shape[0]
    t_out = np.zeros(K)
    tri_out = np.full(K, -1, dtype=np.int64)
    bary_out = np.zeros((K, 3))
    hit_out = np.zeros(K, dtype=bool)
    if K == 0 or tris.shape[0] == 0:
        return t_out, tri_out, bary_out, hit_out
    cap = float(cap_mm) * 1e-3
    p = np.asarray(pts, dtype=np.float64)
    # 候选三角形的搜索球：给了 bound_pts（该片控制点）就按它的均值和包围盒定，
    # 与 M2.43 之前的烘焙逐位一致；否则按采样点的包围盒。
    if bound_pts is not None:
        bp = np.asarray(bound_pts, dtype=np.float64).reshape(-1, 3)
        center = bp.mean(axis=0)
        radius = float(np.linalg.norm(bp.max(axis=0) - bp.min(axis=0))) * 0.5 + cap
    else:
        center = 0.5 * (p.min(axis=0) + p.max(axis=0))
        radius = float(np.linalg.norm(p.max(axis=0) - p.min(axis=0))) * 0.5 + cap
    idx = np.asarray(tree.query_ball_point(center, radius), dtype=np.int64)
    if comp_ids is not None and comps is not None and idx.size:
        keepc = np.isin(comp_ids[idx], comps)
        if int(keepc.sum()) >= 8:
            idx = idx[keepc]
    if idx.size == 0:
        idx = np.arange(tris.shape[0], dtype=np.int64)
    sub = tris[idx]
    best_abs = np.full(K, np.inf)
    fn = np.cross(sub[:, 1] - sub[:, 0], sub[:, 2] - sub[:, 0])
    fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-30)
    chunk = max(1, int(2_000_000 // max(sub.shape[0], 1)))
    for s in range(0, K, chunk):
        e = min(s + chunk, K)
        o = p[s:e]
        d = np.asarray(dirs[s:e], dtype=np.float64)
        t1, b1, h1 = ray_triangles(o, d, sub)
        t2, b2, h2 = ray_triangles(o, -d, sub)
        if same_face:
            # M2.47：命中面必须与本片法线同向（去掉 |cos| 的绝对值，避免打到折回的
            # 另一层/另一侧）。t1 沿 +d，t2 沿 -d（反号使用）。
            sgn = np.einsum("rc,tc->rt", d, fn)
            ok1 = sgn > 0.5
            ok2 = sgn < -0.5
        else:
            # 命中面法线与曲面法线夹角 < 60 度（|dot| > 0.5），排除打到侧壁/别的层
            align = np.abs(np.einsum("rc,tc->rt", d, fn))
            ok1 = ok2 = align > 0.5
        t1 = np.where(h1 & (t1 >= -1e-6) & (t1 <= cap) & ok1, t1, np.inf)
        t2 = np.where(h2 & (t2 >= -1e-6) & (t2 <= cap) & ok2, -t2, np.inf)
        both = np.concatenate([t1, t2], axis=1)
        pick = np.argmin(np.abs(both), axis=1)
        tt = both[np.arange(both.shape[0]), pick]
        tri_pick = np.where(pick < t1.shape[1], pick, pick - t1.shape[1])
        bary_pick = np.where((pick < t1.shape[1])[:, None],
                             b1[np.arange(b1.shape[0]), tri_pick],
                             b2[np.arange(b2.shape[0]), tri_pick])
        upd = np.abs(tt) < best_abs[s:e]
        best_abs[s:e] = np.where(upd, np.abs(tt), best_abs[s:e])
        t_out[s:e] = np.where(upd, tt, t_out[s:e])
        tri_out[s:e] = np.where(upd, idx[tri_pick], tri_out[s:e])
        bary_out[s:e] = np.where(upd[:, None], bary_pick, bary_out[s:e])
    hit_out = np.isfinite(best_abs) & (tri_out >= 0)
    return t_out, tri_out, bary_out, hit_out


def _nohit_projection(pts, dirs, tris, comp_ids=None, comps=None, cap_mm=None):
    """射线没打到的点：用最近点距离在法线上的投影当位移（不是记 0）。

    粗笼把面片放到原曲面之外时，法线往往斜着指向曲面，射线可能擦过边界打空；
    最近点仍然存在，取 `dot(q - p, n)` 作为一阶估计。候选三角形先按分量过滤，
    再用局部 KD 树取最近的 16 个做精确最近点。
    """
    K = pts.shape[0]
    out = np.zeros(K)
    if K == 0 or tris.shape[0] == 0:
        return out
    if comp_ids is not None and comps is not None:
        m = np.isin(comp_ids, comps)
        if int(m.sum()) >= 8:
            tris = tris[m]
    cen = tris.mean(axis=1)
    tree = cKDTree(cen)
    kk = int(min(16, tris.shape[0]))
    _dd, ii = tree.query(pts, k=kk)
    if kk == 1:
        ii = ii[:, None]
    a = tris[ii][..., 0, :]
    b = tris[ii][..., 1, :]
    c = tris[ii][..., 2, :]
    bary = _closest_bary(np.asarray(pts)[:, None, :], a, b, c)
    q = bary[..., 0:1] * a + bary[..., 1:2] * b + bary[..., 2:3] * c
    d2 = ((q - np.asarray(pts)[:, None, :]) ** 2).sum(-1)
    pick = d2.argmin(axis=1)
    rows = np.arange(K)
    cp = q[rows, pick]
    proj = ((cp - np.asarray(pts)) * np.asarray(dirs)).sum(-1)
    if cap_mm is not None:
        lim = float(cap_mm) * 1e-3
        proj = np.clip(proj, -lim, lim)
    out[:] = proj
    return out


def bake_patch(C, n, ctrl_pts, tris, tri_uv, tex, comp_ids=None, comps=None,
               cap_mm=DISP_CAP_MM, tree=None, cap_probe_mm=None,
               nohit_fallback=False, diag=None, dir_sign=-1.0,
               validate_hits=False, same_face_hits=False, opp_cap_ratio=0.0,
               hit_proj_tol_mm=None):
    """烘焙一片，返回 (disp_m (n,n), rgb (n,n,3), alpha (n,n), hit (n,n))。

    两段式射线搜索：先用 cap_mm 找（便宜），没打到的点再用 cap_probe_mm 找一遍
    （面片外的法线方向），仍打不到且 nohit_fallback 时用最近点距离在法线上的投影。

    `dir_sign` = -1 时沿 -n 射线（= 金模型 `normal.normal_from_tangents` 的方向，
    见 M2.45 结果文档：`patch_grid` 的 `cross(du,dv)` 与金模型的叉积顺序相反）。

    `diag` 非 None 时填入诊断（M2.45 残差探针用，不影响正常路径）：`cls (n,n)`
    是每个纹素的射线类别（1=第一段命中、2=第二段命中、3=nohit 回退、0=nohit 记 0），
    `d_raw (n,n)` 是夹上限之前的位移（米）。
    """
    S, du, dv = patch_grid(C, n)
    nrm = _unit_normals(du, dv)
    pts = S.reshape(-1, 3)
    dirs = float(dir_sign) * nrm.reshape(-1, 3)
    if tris.size == 0:
        return (np.zeros((n, n)), np.zeros((n, n, 3), np.uint8),
                np.zeros((n, n), np.uint8), np.zeros((n, n), bool))
    if tree is None:
        tree = cKDTree(tris.mean(axis=1))
    t, tri, bary, hit = _ray_search(pts, dirs, tris, tree, cap_mm,
                                    comp_ids=comp_ids, comps=comps, bound_pts=ctrl_pts,
                                    same_face=same_face_hits)
    cls = np.where(hit, 1, 0).astype(np.int64)
    if cap_probe_mm is not None and cap_probe_mm > cap_mm and (~hit).any():
        miss = np.nonzero(~hit)[0]
        t2, tri2, bary2, hit2 = _ray_search(pts[miss], dirs[miss], tris, tree,
                                            cap_probe_mm,
                                            comp_ids=comp_ids, comps=comps,
                                            same_face=same_face_hits)
        t[miss] = t2
        tri[miss] = tri2
        bary[miss] = bary2
        hit[miss] = hit2
        cls[miss] = np.where(hit2, 2, 0)
    disp = np.where(hit, t, 0.0)
    if nohit_fallback and (~hit).any():
        miss = np.nonzero(~hit)[0]
        lim = max(float(cap_mm), float(cap_probe_mm or cap_mm))
        disp[miss] = _nohit_projection(pts[miss], dirs[miss], tris,
                                       comp_ids=comp_ids, comps=comps,
                                       cap_mm=lim)
        cls[miss] = 3
    if validate_hits:
        # M2.45：命中点必须与「同一分量的最近点」一致。射线在 ±cap 内可能打到
        # 折回的另一层（裙摆内外、发束前后），位移会远大于该点到原曲面的真实
        # 距离；这些纹素改用最近点在法线上的投影（与 nohit 回退同一个公式）。
        near = _nohit_projection(pts, dirs, tris, comp_ids=comp_ids, comps=comps,
                                 cap_mm=None)
        if hit_proj_tol_mm is None:
            bad = np.abs(disp) > 1.5 * np.abs(near) + 0.5e-3
        else:
            # M2.62：更紧的口径——命中距离与最近点投影的**差**超过该容差就换成投影。
            # 空手部实测：贴近轮廓处射线沿极限法线擦过曲面、打到 1–5 mm 外，
            # 误差（对「本来该落在原曲面上」的偏差）是片内的 6 倍，也是每片沿
            # 轮廓鼓包的来源。容差是几何量（mm），不按零件名。
            bad = np.abs(disp - near) > float(hit_proj_tol_mm) * 1e-3
        if bool(bad.any()):
            disp[bad] = near[bad]
            cls[bad] = 4
    if float(opp_cap_ratio) > 0.0:
        # M2.47：位移幅度不得超过该点到「另一层」（法线相反的那一面）距离的一个
        # 比例。薄壳的折边/手指缝里，沿法线的位移一旦超过层间距离就会挤穿、
        # 在轮廓上鼓出包；这条上限随「层间距离」自动收紧，厚的地方不起作用。
        dl = _opp_layer_dist(pts, dirs, tris)
        lim = float(opp_cap_ratio) * dl
        if bool((np.abs(disp) > lim).any()):
            disp = np.clip(disp, -lim, lim)
    if diag is not None:
        diag["cls"] = cls.reshape(n, n)
        diag["d_raw"] = disp.reshape(n, n)
        diag["hit"] = hit.reshape(n, n)
    rgb = np.full((pts.shape[0], 3), 255, np.uint8)
    alpha = np.where(hit, np.uint8(255), np.uint8(0))
    if hit.any():
        ti = tri[hit]
        uvh = np.einsum("kc,kcl->kl", bary[hit], tri_uv[ti])
        rgbs, alphas = _sample_tex(tex, uvh)
        rgb[hit] = rgbs
        alpha[hit] = alphas
    return (disp.reshape(n, n), rgb.reshape(n, n, 3),
            alpha.reshape(n, n), hit.reshape(n, n))


# ---------------------------------------------------------------- 公共边

def _edge_index_pairs(n):
    # 格点数组索引是 (v 索引, u 索引)
    i = np.arange(n)
    z = np.zeros(n, dtype=np.int64)
    m = np.full(n, n - 1, dtype=np.int64)
    return {"u0": (i, z), "u1": (i, m), "v0": (z, i), "v1": (m, i)}


def _edge_corners(q):
    c = [int(x) for x in q]
    return {"u0": (c[0], c[3]), "u1": (c[1], c[2]),
            "v0": (c[0], c[1]), "v1": (c[3], c[2])}


def _average_seams(res: BakeResult, units, patch_unit, patch_offsets, do_disp=True):
    pairs = []
    for ui, u in enumerate(units):
        qs = np.asarray(u.quads, dtype=np.int64)
        m = {}
        for li, q in enumerate(qs):
            p = int(patch_offsets[ui] + li)
            for side, (a, b) in _edge_corners(q).items():
                m.setdefault((min(a, b), max(a, b)), []).append((p, side, a < b))
        for _key, lst in m.items():
            if len(lst) == 2:
                pairs.append((lst[0], lst[1]))
    n_ok = 0
    n_ok_disp = 0
    P = int(res.levels.shape[0])
    Lc = res.level_color()
    Ld = res.level_disp()
    for (p1, s1, f1), (p2, s2, f2) in pairs:
        if p1 >= P or p2 >= P:
            continue
        # M2.58：位移走位移等级表、alpha 走颜色等级表，两张表各自要求两侧同等级。
        if do_disp and Ld[p1] == Ld[p2]:
            n = int(Ld[p1])
            i0, j0 = _edge_index_pairs(n)[s1]
            i1, j1 = _edge_index_pairs(n)[s2]
            idx0 = np.stack([i0, j0], axis=-1)
            idx1 = np.stack([i1, j1], axis=-1)
            if f1 != f2:
                idx1 = idx1[::-1]
            a = res.disp[p1][idx0[:, 0], idx0[:, 1]].astype(np.int64)
            b = res.disp[p2][idx1[:, 0], idx1[:, 1]].astype(np.int64)
            avg = ((a + b + 1) // 2).astype(np.uint8)
            res.disp[p1][idx0[:, 0], idx0[:, 1]] = avg
            res.disp[p2][idx1[:, 0], idx1[:, 1]] = avg
            n_ok_disp += 1
        if Lc[p1] != Lc[p2]:
            continue
        n = int(Lc[p1])
        i0, j0 = _edge_index_pairs(n)[s1]
        i1, j1 = _edge_index_pairs(n)[s2]
        idx0 = np.stack([i0, j0], axis=-1)
        idx1 = np.stack([i1, j1], axis=-1)
        if f1 != f2:
            idx1 = idx1[::-1]
        aa = res.alpha[p1][idx0[:, 0], idx0[:, 1]].astype(np.int64)
        bb = res.alpha[p2][idx1[:, 0], idx1[:, 1]].astype(np.int64)
        avga = ((aa + bb + 1) // 2).astype(np.uint8)
        res.alpha[p1][idx0[:, 0], idx0[:, 1]] = avga
        res.alpha[p2][idx1[:, 0], idx1[:, 1]] = avga
        n_ok += 1
    res.stats["seam_pairs"] = n_ok
    if not np.array_equal(Lc, Ld):
        # 只有两张表不同（0.5.0 / intrinsic）才写，保证默认 view 路径的 META 逐字节不变。
        res.stats["seam_pairs_disp"] = n_ok_disp


# ---------------------------------------------------------------- 主入口

def _fit_caps(budget: int = 5000):
    """旧规则（M2.5–M2.42）：每单元位移上限 = clamp(3 x 拟合中位误差, 0.5, 8) mm。

    M2.43 起烘焙不再用它（改成每片按几何量算，见 `patch_probe_cap_mm`）；
    保留这个函数只是为了让实验脚本还能读旧规则的数字做对照。
    """
    root = Path(__file__).resolve().parents[2] / "tmp" / "fit" / str(budget)
    out = {}
    p = root / "_summary.json"
    if p.exists():
        d = json.loads(p.read_text(encoding="utf-8"))
        for r in d.get("units", []):
            med = float(r.get("forward_median_mm", 1.0))
            out[r["safe_name"]] = min(8.0, max(0.5, 3.0 * med))
    return out


def _median3(a, valid, tol):
    """3x3 中值滤波：只替换 |a - median| > tol 的有效点（去孤立尖刺）。"""
    h, w = a.shape
    if h < 2 or w < 2:
        return a
    pa = np.pad(a, 1, mode="edge")
    pv = np.pad(valid, 1, constant_values=False)
    stack = []
    mask = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            stack.append(pa[1 + dy:1 + dy + h, 1 + dx:1 + dx + w])
            mask.append(pv[1 + dy:1 + dy + h, 1 + dx:1 + dx + w])
    vals = np.where(np.stack(mask, 0), np.stack(stack, 0), np.nan)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(vals, axis=0)
    bad = valid & np.isfinite(med) & (np.abs(a - med) > tol)
    out = a.copy()
    out[bad] = med[bad]
    return out


def _coons_subtract(d):
    """d <- d - Coons 边界插值，使位移在四条边上恒为 0。返回 (d2, 边界原始位移)。"""
    n = d.shape[0]
    t = np.linspace(0.0, 1.0, n)
    E0 = d[0, :]
    E1 = d[-1, :]
    F0 = d[:, 0]
    F1 = d[:, -1]
    u = t[None, :]
    v = t[:, None]
    d00 = d[0, 0]; d10 = d[0, -1]; d01 = d[-1, 0]; d11 = d[-1, -1]
    B = ((1.0 - v) * E0[None, :] + v * E1[None, :]
         + (1.0 - u) * F0[:, None] + u * F1[:, None]
         - ((1.0 - u) * (1.0 - v) * d00 + u * (1.0 - v) * d10
            + (1.0 - u) * v * d01 + u * v * d11))
    out = d - B
    out[0, :] = 0.0
    out[-1, :] = 0.0
    out[:, 0] = 0.0
    out[:, -1] = 0.0
    edges = np.concatenate([E0, E1, F0, F1])
    return out, edges


def _downsample(a, f):
    """2^m 倍面积的箱式平均（保持 (L,L) 形状）。"""
    f = int(f)
    if f <= 1:
        return a
    h, w = a.shape[:2]
    if a.ndim == 2:
        return a.reshape(h // f, f, w // f, f).mean(axis=(1, 3))
    return a.reshape(h // f, f, w // f, f, a.shape[2]).mean(axis=(1, 3))


def _smooth_levels(levels, units, patch_unit, offsets):
    """相邻面片等级差不超过一级（只升不降）。返回 (levels, diff_hist_before)。"""
    P = int(levels.shape[0])
    pairs = []
    for ui, u in enumerate(units):
        qs = np.asarray(u.quads, dtype=np.int64)
        m = {}
        for li, q in enumerate(qs):
            p = int(offsets[ui] + li)
            for a, b in ((q[0], q[3]), (q[1], q[2]), (q[0], q[1]), (q[3], q[2])):
                m.setdefault((min(int(a), int(b)), max(int(a), int(b))), []).append(p)
        for _k, lst in m.items():
            if len(lst) == 2 and max(lst) < int(levels.shape[0]):
                pairs.append((lst[0], lst[1]))
    before = {}
    for p1, p2 in pairs:
        r = int(abs(np.log2(levels[p1] / levels[p2])))
        before[r] = before.get(r, 0) + 1
    lv = np.array(levels, dtype=np.int64)
    for _ in range(8):
        changed = 0
        for p1, p2 in pairs:
            a, b = int(lv[p1]), int(lv[p2])
            if a > 2 * b:
                lv[p2] = a // 2
                changed += 1
            elif b > 2 * a:
                lv[p1] = b // 2
                changed += 1
        if not changed:
            break
    after = {}
    for p1, p2 in pairs:
        r = int(abs(np.log2(lv[p1] / lv[p2])))
        after[r] = after.get(r, 0) + 1
    return lv, before, after


def _upsample(a, L):
    """双线性放大到 L×L（源为 PILOT_N×PILOT_N）。"""
    n = a.shape[0]
    if n == L:
        return a.copy()
    x = np.linspace(0, n - 1, L)
    x0 = np.floor(x).astype(int); x1 = np.minimum(x0 + 1, n - 1); fx = (x - x0)[:, None]
    tmp = a[x0] * (1 - fx) + a[x1] * fx
    fy = (x - x0)[:, None]
    return tmp[:, x0] * (1 - fy) + tmp[:, x1] * fy


def _prim_geom(model, mesh_name, node_name, prim_index):
    mi = next((i for i, mm in enumerate(model.meshes) if mm.name == mesh_name), None)
    if mi is None or prim_index >= len(model.meshes[mi].primitives):
        return None
    prim = model.meshes[mi].primitives[int(prim_index)]
    if prim.uvs is None or prim.indices is None:
        return None
    node = next((n for n in model.nodes if n.name == node_name and n.mesh == mi), None)
    world = node.world_matrix if node is not None else np.eye(4, dtype=np.float64)
    pos = np.asarray(prim.positions, dtype=np.float64)
    pos = (np.concatenate([pos, np.ones((pos.shape[0], 1))], 1) @ np.asarray(world).T)[:, :3]
    tris = np.asarray(prim.indices, dtype=np.int64).reshape(-1, 3)
    return pos[tris], np.asarray(prim.uvs, dtype=np.float64)[tris]


def _resample_line(line, out_n):
    """把一条边上的样本从 L 点线性重采样到 out_n 点（参数按 i/(L-1)）。"""
    a = np.asarray(line, dtype=np.float64).reshape(-1)
    if a.size == out_n:
        return a.copy()
    if a.size == 1:
        return np.full(out_n, a[0], dtype=np.float64)
    return np.interp(np.linspace(0.0, 1.0, int(out_n)),
                     np.linspace(0.0, 1.0, a.size), a)


def _quant_codes(vals, step=None):
    """浮点位移（米）-> 8 位码值 + 一个 Q16 步长（按该组 |d| 的最大值定）。"""
    v = np.asarray(vals, dtype=np.float64)
    if step is None:
        mx = float(np.max(np.abs(v))) if v.size else 0.0
        step = max(1, int(np.ceil(mx * 65536.0 / 127.0)))
    q = np.clip(np.rint(v * 65536.0 / np.asarray(step).astype(np.float64)).astype(np.int64)
                + 128, 0, 255).astype(np.uint8)
    return q, step


def _sample_col_q16(cols, lens, eid, t_q16):
    """一维边列的双线性采样（离线侧，与 `fill._sample_edge_col` 同一套权重）。"""
    t = np.clip(np.asarray(t_q16, np.int64), 0, 65535)
    le = np.asarray(lens, np.int64).reshape(-1)[eid]
    p = t * (le - 1)
    i0 = p >> 16
    i1 = np.minimum(i0 + 1, le - 1)
    f = p & 65535
    c0 = np.asarray(cols)[eid, i0].astype(np.int64)
    c1 = np.asarray(cols)[eid, i1].astype(np.int64)
    return (c0 * (65536 - f) + c1 * f) >> 16


def _write_edges_into_maps(res, edge_tab, cols, lens, estep, vdisp, vstep):
    """M2.45：把边列 / 顶点样本写回每片贴图的最外一圈，保证边界内侧连续。

    渲染器在边界顶点上读的是边列/顶点样本，片内一格之外读的是自己的贴图。
    两侧各自的烘焙值在公共边上有差（M2.43 实测 p95 0.5–4.4 mm，平均后一半的差
    会变成一条沿每条公共边的台阶），等级不同时 `_average_seams` 也不处理。
    这里把边列（钉 0 的边取 0）与角点样本写回贴图，使「边界顶点」与「边界内侧
    纹素」读到同一个值。全部按该片自己的 8 位步长量化；需要时把步长抬大一档。

    M2.58：位移贴图用**位移等级表**（`res.level_disp()`），与颜色/alpha 无关。
    边列长度本身也是两侧片位移等级的最大值（`_build_shared_edge_arrays`），所以
    相邻片位移等级不同时，等级低的那片只把边列重采样到自己那一圈纹素上。
    """
    from .dispedge import REASON_OK
    P = int(res.levels.shape[0])
    Ld = res.level_disp()
    peid = np.asarray(edge_tab["patch_edge_id"], np.int64)
    pflip = np.asarray(edge_tab["patch_edge_flip"], bool)
    ppin = np.asarray(edge_tab["patch_edge_pinned"], bool)
    pcorner = np.asarray(edge_tab["patch_corner_vid"], np.int64)
    n_written = 0
    for p in range(P):
        L = int(Ld[p])
        if L < 1:
            continue
        sides = [s for s in range(4) if peid[p, s] >= 0]
        if not sides:
            continue
        step = int(res.step_q16[p])
        d = ((np.asarray(res.disp[p], np.int64) - 128) * step).astype(np.float64) / 65536.0
        changed = False
        for s in range(4):
            # 该侧的两个角点下标（与 dispedge.SIDE_CORNERS 一致）
            ca, cb = ((0, 1), (3, 2), (0, 3), (1, 2))[s]
            if L == 1:
                continue
            i = np.arange(L, dtype=np.int64)
            t = (i * 65536 + (L - 1) // 2) // (L - 1)
            if ppin[p, s] or peid[p, s] < 0:
                val = np.zeros(L, dtype=np.float64)
            else:
                tc = 65536 - t if bool(pflip[p, s]) else t
                q = _sample_col_q16(cols, lens, np.full(L, peid[p, s], np.int64), tc)
                val = (q.astype(np.float64) - 128.0) * float(estep[peid[p, s]]) / 65536.0
            # 两端角点用顶点样本（与渲染器一致）
            for k, cidx in ((0, ca), (L - 1, cb)):
                vid = int(pcorner[p, cidx])
                val[k] = (float(vdisp[vid]) - 128.0) * float(vstep[vid]) / 65536.0
            if s == 0:
                d[:, 0] = val
            elif s == 1:
                d[:, -1] = val
            elif s == 2:
                d[0, :] = val
            else:
                d[-1, :] = val
            changed = True
        if not changed:
            continue
        mx = float(np.max(np.abs(d))) if d.size else 0.0
        need = max(1, int(np.ceil(mx * 65536.0 / 127.0)))
        if need > step:
            step = need
            res.step_q16[p] = step
        q = np.clip(np.rint(d * 65536.0 / step).astype(np.int64) + 128, 0, 255).astype(np.uint8)
        res.disp[p] = q
        res.max_disp_mm[p] = mx * 1000.0
        if bool(res.disp_const[p]) and bool(np.any(q != 128)):
            res.disp_const[p] = False
        n_written += 1
    res.stats["edge_maps_written"] = int(n_written)


def _build_shared_edge_arrays(edge_tab, levels, edge_lines, corner_val, need_edge):
    """M2.44：由两侧的边界线在米域平均出共享边列，由角点平均出逐顶点样本。

    M2.45 试过改成「只取属主一侧」（与 fill 的位置复制规则逐位自洽，避免两侧法线
    夹角造成 |d|·sin(θ)/2 的误差），实测反而略差（身体皮肤 0.5 边界残差中位
    0.49→0.55 mm），所以保留了平均。

    M2.58：`levels` 是**位移**等级表。一条共享边的列长度 = 两侧片位移等级的最大值
    （沿用 0.4.1 的规则；现在两侧的位移等级可以差得比颜色等级更多，所以这条规则
    更常生效）。等级低的一侧在 `_write_edges_into_maps` 里把同一列重采样进自己的
    边圈纹素，两边读到的边界位移仍然一致。
    """
    from .dispedge import REASON_OK
    E = int(edge_tab["edge_a"].shape[0])
    lens = np.ones(E, dtype=np.int32)
    for e, sides in enumerate(edge_tab["edge_sides"]):
        if int(edge_tab["edge_reason"][e]) != REASON_OK:
            continue
        lens[e] = max(int(levels[p]) for (p, _s, _f) in sides)
    Lmax = int(lens.max()) if E else 1
    cols = np.full((E, Lmax), 128, dtype=np.uint8)
    estep = np.ones(E, dtype=np.int32)
    for e, sides in enumerate(edge_tab["edge_sides"]):
        if int(edge_tab["edge_reason"][e]) != REASON_OK:
            continue
        L = int(lens[e])
        vals = []
        for (p, s, flip) in sides:
            line = edge_lines.get((p, s))
            if line is None:
                continue
            v = _resample_line(line, L)
            if flip:
                v = v[::-1]
            vals.append((p, v))
        if not vals:
            continue
        # 两侧平均（M2.44 的规则）。改成只取属主一侧（面片号最小）实测略差
        # 0.05–0.15 mm（身体皮肤 0.5 的边界残差中位 0.49→0.55），所以保留平均。
        m = np.mean(np.stack([v for _p, v in vals], axis=0), axis=0)
        q, st = _quant_codes(m)
        cols[e, :L] = q
        if L < Lmax:
            cols[e, L:] = q[-1]
        estep[e] = int(st)

    cv = np.asarray(edge_tab["patch_corner_vid"], dtype=np.int64)
    nV = int(cv.max()) + 1 if cv.size else 0
    vdisp = np.full(nV, 128, dtype=np.uint8)
    vstep = np.ones(nV, dtype=np.int32)
    if nV:
        num = np.zeros(nV, dtype=np.float64)
        cnt = np.zeros(nV, dtype=np.int64)
        owner = np.full(nV, -1, dtype=np.int64)
        for p in range(int(levels.size)):
            if not bool(need_edge[p]):
                continue
            for k in range(4):
                vid = int(cv[p, k])
                num[vid] += float(corner_val[p, k])
                cnt[vid] += 1
        ok = np.asarray(edge_tab["vert_ok"], dtype=bool) & (cnt > 0)
        if bool(ok.any()):
            vals = num[ok] / cnt[ok].astype(np.float64)
            st = np.maximum(1, np.ceil(np.abs(vals) * 65536.0 / 127.0)).astype(np.int64)
            q = np.clip(np.rint(vals * 65536.0 / st.astype(np.float64)).astype(np.int64)
                        + 128, 0, 255).astype(np.uint8)
            vdisp[ok] = q
            vstep[ok] = st.astype(np.int32)
    stats = {
        "edges": int(E),
        "edge_bytes": int(lens.sum()) + 4 * int(E),
        "vertex_bytes": int(nV) + 4 * int(nV),
        "edge_len_max": int(Lmax),
        "edge_len_p95": int(np.percentile(lens, 95)) if E else 0,
    }
    return cols, lens, estep, vdisp, vstep, stats


def _color_candidates(p, ui, u, c, offsets, comp_cache, color_mode, region_index):
    """该片取色用的原网格三角形（限制在本分量 / 本连通区域）。

    与 M2.49 之前的写法逐字相同，只是抽成函数，供 `base` 与 `displaced` 两条取色
    路径共用（两条路径的候选集合必须一样，否则对比的就不是「取色位置」）。
    """
    ct, cu, ctree = c["col_tris"], c["col_uv"], c["col_tree"]
    if COLOR_BY_COMPONENT and c["col_comp"] is not None and u.cage_comp is not None:
        pc = tuple(np.unique(np.asarray(u.cage_comp, dtype=np.int64)[
            np.asarray(u.quads, dtype=np.int64)[p - offsets[ui]]]).tolist())
        key = (ui, pc)
        if key not in comp_cache:
            msk = np.isin(c["col_comp"], pc)
            comp_cache[key] = ((ct[msk], cu[msk], cKDTree(ct[msk].mean(axis=1)))
                               if int(msk.sum()) >= 1 else None)
        if comp_cache[key] is not None:
            ct, cu, ctree = comp_cache[key]
    if color_mode == "region":
        regs = region_index.get(ui)
        reg = regs[p - offsets[ui]] if regs is not None else None
        if reg is not None and len(reg):
            ct = c["col_tris"][reg]
            cu = c["col_uv"][reg]
            ctree = cKDTree(ct.mean(axis=1))
    return ct, cu, ctree


def _tri_normals(tri_pos):
    """(T,3,3) 三角形 -> (T,3) 单位法线（叉积顺序无关，只用来判同向）。"""
    t = np.asarray(tri_pos, dtype=np.float64)
    if t.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64)
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)


def _encode_color_map(rgbf, L):
    """(L,L,3) 浮点颜色 -> (RGB565 (L,L) uint16, 是否常数色片)。与原来的编码逐位相同。"""
    rgbf = np.asarray(rgbf, dtype=np.float64)
    # 常数色片：片内每个通道的极差不超过 COLOR_CONST_RANGE 个灰度级。原来按标准差 < 2 判，
    # 脸颊这类缓慢渐变的片被压成一个颜色，相邻片之间差几级，看上去是一块块菱形色斑。
    rng_ = float(np.max(np.ptp(rgbf.reshape(-1, 3), axis=0))) if rgbf.size else 0.0
    is_const = rng_ <= COLOR_CONST_RANGE
    if is_const:
        rgbf = np.full_like(rgbf, rgbf.reshape(-1, 3).mean(axis=0))
    rgb8 = np.clip(np.rint(rgbf), 0, 255).astype(np.uint8)
    if is_const or int(L) < 4 or not COLOR_DITHER:
        out = rgb_to_565(rgb8.reshape(-1, 3)).reshape(int(L), int(L)).astype(np.uint16)
    else:
        # 抖动用未取整的 rgbf：先取整到 uint8 会丢掉「离哪一档更近」的小数位置。
        out = rgb_to_565_dither(rgbf.reshape(int(L), int(L), 3), int(L))
    return out, is_const


def displaced_color_points(C, L, disp_map, step, patch_id, disp_edge=None):
    """一片的颜色格点：未位移曲面点 S、渲染器法线 n、位移后的点 P = S + d·n。

    `disp_map` 是该片的 (L,L) 位移贴图（存储顺序），`step` 是它的 Q16 步长。
    `S` / `n` / `P` 都是 (L,L,3)，下标顺序与 `patch_grid_color_points` 相同。
    """
    L = int(L)
    S = patch_grid_color_points(C, L)
    nrm = patch_normal_color_points(C, L)
    i = np.arange(L, dtype=np.int64)
    tq = (i * 65536 + (L // 2)) // L          # 第 i 个纹素在参数 i/L 的 Q16 值
    uq = np.repeat(tq, L)
    vq = np.tile(tq, L)
    code, st = sample_disp_code(dense_row(disp_map, N_MAX), int(step), patch_id,
                                uq, vq, disp_edge)
    d_m = (code.astype(np.float64) - 128.0) * st.astype(np.float64) / 65536.0
    P = S.reshape(-1, 3) + d_m[:, None] * nrm.reshape(-1, 3)
    return S, nrm, P.reshape(L, L, 3)


def _bake_color_float(p, ui, u, c, C_all, L, offsets, comp_cache, color_mode,
                      region_index, return_alpha: bool = False):
    """一个面片的颜色格点（**未位移**曲面点上的最近点取色，float RGB）。

    与 M2.40 以来的内联代码逐位相同，只是把「取样」与「编码」拆开：
    M2.53 的 intrinsic 等级规则要拿最高等级的颜色当参考，先要 float。
    """
    # 格点按金模型的取样约定取参数 i/L（见 patch_grid_color_points）。
    S = patch_grid_color_points(C_all[p], int(L))
    ct, cu, ctree = _color_candidates(p, ui, u, c, offsets, comp_cache, color_mode,
                                      region_index)
    tw = c["tex"][0].shape[1] if c["tex"][0] is not None else 1
    uv = closest_uv(S.reshape(-1, 3), ct, cu, ctree, k=8,
                    inset=COLOR_UV_INSET_TEXELS / float(tw))
    rgb, a = _sample_tex(c["tex"], uv)
    rgb = rgb.reshape(int(L), int(L), 3).astype(np.float64)
    if return_alpha:
        return rgb, np.asarray(a, dtype=np.float64).reshape(int(L), int(L))
    return rgb


def _bake_base_color(p, ui, u, c, C_all, L, offsets, comp_cache, color_mode,
                     region_index, return_alpha: bool = False):
    """一个面片的颜色贴图（**未位移**曲面点上的最近点取色，M2.40 以来的做法）。

    返回 (RGB565 (L,L), 是否常数色片)；`return_alpha=True` 时再返回 8 位 alpha
    格点 (L,L)（M4.4：MASK / BLEND 材质的贴图 alpha）。OPAQUE 不调用这条。
    """
    out = _bake_color_float(p, ui, u, c, C_all, L, offsets, comp_cache,
                            color_mode, region_index, return_alpha=return_alpha)
    if return_alpha:
        rgbf, alpha = out
        cmap, is_const = _encode_color_map(rgbf, int(L))
        return cmap, is_const, np.clip(np.rint(alpha), 0, 255).astype(np.uint8)
    cmap, is_const = _encode_color_map(out, int(L))
    return cmap, is_const


def _bake_displaced_colors(res: BakeResult, units, patch_unit, offsets, ctx, C_all,
                           pending, only_units, comp_cache, color_mode, region_index,
                           edge_tab, verbose=False):
    """M2.50：在**位移后的曲面点** P = S(u,v) + d·n 上取色。

    位移 d 由定稿并量化后的贴图 / 边列 / 顶点样本按渲染器的整数公式重建
    （`sample_disp_code`，内部调用 `fill` 的取样函数）；方向用解析法线
    `patch_normal_color_points`（与金模型 `cross(∂/∂u, ∂/∂v)` 同向，即烘焙射线方向）。

    两条只用几何的保护（见 `closest_uv_checked`）：命中三角形必须与面片法线同向；
    距离超过 `COLOR_SAMPLE_MAX_MM` 的纹素计数。结果写进 `res.color`（存储顺序）。
    """
    P = int(res.levels.shape[0])
    de = disp_edge_payload(res) if edge_tab is not None else None
    n_tot = 0
    n_opp = 0
    n_sw = 0
    n_far = 0
    d_s = []          # 位移后点到原网格的距离（1/8 抽样）
    d_b = []          # 未位移曲面点（S）到原网格的距离（1/8 抽样，同口径对照）
    by_unit = {}
    ncache = {}
    for p in pending:
        L = int(res.levels[p])
        ui = int(patch_unit[p]); u = units[ui]; c = ctx[ui]
        if only_units is not None and u.safe_name not in only_units:
            color = np.full((L, L), rgb_to_565(np.array([[200, 200, 200]]))[0],
                            np.uint16)
            res.color[p] = to_storage_order(color)
            res.color_const[p] = True
            continue
        S, nrm, Pd = displaced_color_points(C_all[p], L, res.disp[p],
                                            int(res.step_q16[p]), p, de)
        pts = Pd.reshape(-1, 3)
        ct, cu, ctree = _color_candidates(p, ui, u, c, offsets, comp_cache,
                                          color_mode, region_index)
        key = (ui, id(ct))
        if color_mode == "region" or key not in ncache:
            ncache[key] = _tri_normals(ct)
        tw = c["tex"][0].shape[1] if c["tex"][0] is not None else 1
        uv, dist, info = closest_uv_checked(pts, ct, cu, ncache[key], ctree,
                                            nrm.reshape(-1, 3), k=8,
                                            inset=COLOR_UV_INSET_TEXELS / float(tw),
                                            max_mm=COLOR_SAMPLE_MAX_MM)
        n_tot += int(pts.shape[0])
        n_opp += int(info["n_opposite"])
        n_sw += int(info["n_switched"])
        n_far += int(info["n_far"])
        if (p % 8) == 0:
            d_s.append(dist[::8])
            _uvb, distb, _ib = closest_uv_checked(
                S.reshape(-1, 3)[::8], ct, cu, ncache[key], ctree,
                nrm.reshape(-1, 3)[::8], k=8,
                inset=COLOR_UV_INSET_TEXELS / float(tw), max_mm=None)
            d_b.append(distb)
        rgb, _a = _sample_tex(c["tex"], uv)
        cmap, is_const = _encode_color_map(rgb.astype(np.float64), L)
        res.color[p] = to_storage_order(cmap)
        res.color_const[p] = is_const
        st_u = by_unit.setdefault(u.safe_name,
                                  {"texels": 0, "opposite": 0, "switched": 0, "far": 0})
        st_u["texels"] += int(pts.shape[0])
        st_u["opposite"] += int(info["n_opposite"])
        st_u["switched"] += int(info["n_switched"])
        st_u["far"] += int(info["n_far"])
        if verbose and (p + 1) % 1000 == 0:
            print(f"[bake] color {p + 1}/{len(pending)} level {L}")
    res.stats["color_sample"] = {
        "mode": "displaced",
        "max_mm": float(COLOR_SAMPLE_MAX_MM),
        "texels": int(n_tot),
        "opposite_fallback": int(n_opp),
        "opposite_frac": (float(n_opp) / n_tot) if n_tot else 0.0,
        "face_switched": int(n_sw),
        "face_switched_frac": (float(n_sw) / n_tot) if n_tot else 0.0,
        "face_slack_mm": float(COLOR_SAMPLE_FACE_SLACK_MM),
        "far": int(n_far),
        "far_frac": (float(n_far) / n_tot) if n_tot else 0.0,
        "dist_patch_p50_mm": float(np.percentile(np.concatenate(d_s), 50) * 1000.0)
        if d_s else 0.0,
        "dist_patch_p95_mm": float(np.percentile(np.concatenate(d_s), 95) * 1000.0)
        if d_s else 0.0,
        "dist_base_p50_mm": float(np.percentile(np.concatenate(d_b), 50) * 1000.0)
        if d_b else 0.0,
        "dist_base_p95_mm": float(np.percentile(np.concatenate(d_b), 95) * 1000.0)
        if d_b else 0.0,
        "by_unit": by_unit,
    }


def _unit_uv_area_per_mm2(ctx):
    """每个单元的「uv 面积 / 三维面积」中位比例（只在 intrinsic 规则里用）。

    用于把一片的三维尺寸换算成它在原贴图上覆盖的纹素数上限。只用该单元自己的
    原三角形与 UV，不需要逐片查询。
    """
    out = {}
    for ui, c in ctx.items():
        ct = np.asarray(c["col_tris"], dtype=np.float64)
        cu = np.asarray(c["col_uv"], dtype=np.float64)
        if ct.shape[0] == 0 or cu.shape[0] == 0:
            out[ui] = 0.0
            continue
        a3 = 0.5 * np.linalg.norm(
            np.cross(ct[:, 1] - ct[:, 0], ct[:, 2] - ct[:, 0]), axis=1)
        e1 = cu[:, 1] - cu[:, 0]
        e2 = cu[:, 2] - cu[:, 0]
        auv = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
        m = a3 > 1e-12
        out[ui] = float(np.median(auv[m] / a3[m])) if bool(m.any()) else 0.0
    return out


def _color_from_ref(ref, L):
    """把最高等级的颜色参考图重采样到等级 L（降档箱式平均，升档双线性）。"""
    ref = np.asarray(ref)
    L0 = int(ref.shape[0])
    L = int(L)
    if L == L0:
        return ref.astype(np.float64)
    if L < L0:
        return _downsample(ref.astype(np.float64), L0 // L)
    from .levels import _bilinear_upsample
    return _bilinear_upsample(ref.astype(np.float64), L)


def _intrinsic_levels(units, patch_unit, offsets, ctx, C_all, levels,
                      only_units, comp_cache, color_mode, region_index, opts,
                      d16=None, hit16=None, verbose=False, dump_path=None):
    """M2.55/M2.58：每片两个等级——颜色内容自适应、位移内容自适应。

    - 颜色参考 = 该片在 `min(贴图纹素数上限, max_level)` 上烘出来的颜色。**不再**
      乘尺寸等级/密度：小而有细节的片（虹膜、睫毛、嘴唇）可以直接拿到 32。
    - 位移等级 = 该片的 16×16 试点位移场从高（16）往低试，取「重建误差 ≤ 全局
      毫米阈值」的最低档。平坦片落到 1–4，起伏片保留 8–16。
    - **M2.58 起两张表分开**：格式 0.5.0 允许位移与颜色用不同等级，不再取 max；
      颜色表过 `_smooth_levels`（只升不降），位移表不过（位移的边界连续性由共享
      边列保证，不需要相邻片同等级，抬高它只会白花字节）。
    - 颜色等级还有一个全局下限 `color_min_level`（默认 16，只对非常数色片）：
      内容判据的 1 个 RGB565 步在「渲染图对旧规则 2% 带」的口径下太松（M2.58 D1：
      1 896 片被降到 1–8 级，脸部 +2.9%、嘴部近景 +5.8%）。
    - `_smooth_levels` 抬高颜色等级后，颜色在**最终等级**上重烘（返回 `recolor`
      掩码），不再从低分辨率参考放大。
    - 全程只读该片自己的控制点、该片区域的贴图与试点场；不用零件名、类别名、
      可见性。位移等级允许随 `--disp-edge` 变（试点场不同），这是允许的：要求的
      不变性只是「改一个单元的笼，别的单元等级不变」。

    `d16` / `hit16` 是试点场（米 / 命中掩码），与 `bake_asset` 后面用的同一份；
    `None` 时（只做单元测试）退化为「位移等级 = 1」。

    返回 `(levels_color, ref, Lref, recolor, stats, levels_disp)`。
    """
    from .levels import (content_level, disp_content_level, next_pow2_level,
                         patch_arc_lengths, texel_cap_level)

    P = int(len(levels))
    max_level = int(opts.get("max_level", N_MAX))
    uv_ratio = _unit_uv_area_per_mm2(ctx)
    au, av = patch_arc_lengths(C_all)
    caps = np.zeros(P, dtype=np.int64)
    Lref = np.zeros(P, dtype=np.int64)
    Lcol = np.zeros(P, dtype=np.int64)
    Ldisp = np.ones(P, dtype=np.int64)
    ref = [None] * P
    for p in range(P):
        ui = int(patch_unit[p])
        u = units[ui]
        c = ctx[ui]
        if only_units is not None and u.safe_name not in only_units:
            Lref[p] = 1
            Lcol[p] = 1
            Ldisp[p] = 1
            continue
        tex = c["tex"][0]
        tw, th = (int(tex.shape[1]), int(tex.shape[0])) if tex is not None else (1, 1)
        caps[p] = int(texel_cap_level(au[p], av[p], uv_ratio.get(ui, 0.0), tw, th,
                                      max_level, opts.get("texel_slack", 4.0)))
        Lr = int(min(max(int(caps[p]), 1), max_level))
        Lref[p] = Lr
        rgbf = _bake_color_float(p, ui, u, c, C_all, Lr, offsets, comp_cache,
                                 color_mode, region_index)
        ref[p] = np.clip(np.rint(rgbf), 0, 255).astype(np.uint8)
        Lc = content_level(rgbf, opts["content_max"], opts["content_rms"])
        # M2.58：非「常数色」的片给一个全局颜色等级下限（见 levels.DEFAULTS 注释）。
        # 常数色片（片内每通道极差 ≤ COLOR_CONST_RANGE）只存 1 个颜色，不给下限。
        rng_ = float(np.max(np.ptp(rgbf.reshape(-1, 3), axis=0))) if rgbf.size else 0.0
        if rng_ > float(COLOR_CONST_RANGE):
            Lc = max(int(Lc), int(opts.get("color_min_level", 1)))
        Lcol[p] = int(Lc)
        if d16 is not None:
            d = np.asarray(d16[p], np.float64)
            if hit16 is not None and bool(np.any(hit16[p])):
                d = _fill_invalid(d, hit16[p])
            elif hit16 is not None:
                d = np.zeros_like(d)
            Ld = disp_content_level(
                d * 1000.0, opts["disp_max_mm"], opts["disp_rms_mm"],
                max_level=16, quantile=opts.get("disp_quantile", 95.0),
                max_factor=opts.get("disp_max_factor", 4.0))
        else:
            Ld = 1
        Ldisp[p] = int(min(Ld, max_level))
        if verbose and (p + 1) % 2000 == 0:
            print(f"[bake] intrinsic level {p + 1}/{P}")
    before = {int(k): int(v) for k, v in zip(*np.unique(Lcol, return_counts=True))}
    levels, ldiff_before, ldiff_after = _smooth_levels(np.array(Lcol, dtype=np.int64),
                                                       units, patch_unit, offsets)
    # 平滑把等级抬到参考等级以上：颜色要在最终等级上重烘（不要放大低分辨率参考）
    recolor = np.asarray(levels) > np.asarray(Lref)
    lref_hist = {int(k): int(v) for k, v in zip(*np.unique(Lref, return_counts=True))}
    cap_hist = {int(k): int(v) for k, v in zip(*np.unique(caps, return_counts=True))}
    col_hist = {int(k): int(v) for k, v in zip(*np.unique(Lcol, return_counts=True))}
    disp_hist = {int(k): int(v) for k, v in zip(*np.unique(Ldisp, return_counts=True))}
    final_hist = {int(k): int(v) for k, v in zip(*np.unique(levels, return_counts=True))}
    stats = {
        "rule": "intrinsic",
        "params": {k: opts[k] for k in ("content_max", "content_rms",
                                        "color_min_level",
                                        "disp_max_mm", "disp_rms_mm",
                                        "disp_quantile", "disp_max_factor",
                                        "max_level", "texel_slack")},
        "hist_before_smooth": before,
        "hist_reference": lref_hist,
        "hist_texel_cap": cap_hist,
        "hist_color": col_hist,
        "hist_disp": disp_hist,
        "hist_final": final_hist,
        "recolored_patches": int(recolor.sum()),
        "raised_by_disp": int((np.asarray(levels) > np.asarray(Lcol)).sum()),
        "disp_levels_are_separate": True,
        "level_diff_before": {str(k): int(v) for k, v in sorted(ldiff_before.items())},
        "level_diff_after": {str(k): int(v) for k, v in sorted(ldiff_after.items())},
    }
    if dump_path:
        # 诊断：逐片数组写到资产外面（避免把大数组塞进 META 改变字节数）。
        # d16_mm 是**填充后**的 16×16 试点位移场（mm），供离线重算别的阈值。
        if d16 is not None:
            _d16 = np.empty((P, PILOT_N, PILOT_N), np.float32)
            for p in range(P):
                d = np.asarray(d16[p], np.float64)
                if hit16 is not None and bool(np.any(hit16[p])):
                    d = _fill_invalid(d, hit16[p])
                elif hit16 is not None:
                    d = np.zeros_like(d)
                _d16[p] = d * 1000.0
        else:
            _d16 = np.zeros((P, PILOT_N, PILOT_N), np.float32)
        np.savez(str(dump_path), cap=caps, lref=Lref, lcol=Lcol, ldisp=Ldisp,
                 final=np.asarray(levels), recolor=recolor,
                 au=au, av=av, d16_mm=_d16)
    return levels, ref, Lref, recolor, stats, np.array(Ldisp, dtype=np.int64)


def _clamp_edge_rings(d, tol_mm: float):
    """M2.62：把一片位移贴图的最外一圈夹到「里面一圈」的 ±tol（逐点）。

    `d` 是内部格点 (v,u)，单位米。边界那一圈是共享边列/角点样本的唯一来源；
    实测手部边界圈的位移误差是片内的 6 倍（p95 0.90 对 0.13 mm），整片沿轮廓
    鼓包就来自这里，而边界值与内圈在同一参数上应该连续。
    """
    tol = float(tol_mm) * 1e-3
    d = np.array(d, dtype=np.float64, copy=True)
    for (oi, ii) in (((slice(None), 0), (slice(None), 1)),
                     ((slice(None), -1), (slice(None), -2)),
                     ((0, slice(None)), (1, slice(None))),
                     ((-1, slice(None)), (-2, slice(None)))):
        inner = d[ii]
        d[oi] = np.clip(d[oi], inner - tol, inner + tol)
    return d


def bake_asset(units, C_all, patch_unit, model, cap_mm=DISP_CAP_MM,
               levels=None, budget: int = 5000, verbose=True,
               only_units=None, shared_edges: bool = False,
               cap_mode=None, diag_rays: bool = False,
               color_mode: str = None, color_sample: str = None,
               level_rule: str = "view", level_opts: dict | None = None,
               cap_max_mm: float | None = None,
               same_face_hits: bool | None = None,
               edge_clamp_mm: float | None = None,
               hit_proj_tol_mm: float | None = None,
               proj_iters: int = 0) -> BakeResult:
    """烘焙整套资产。

    ``cap_max_mm``（M2.58）：每片位移射线搜索半径的**上限**（mm）。None = 用
    `DISP_CAP_MAX_MM`（16 mm，溟月面片弦误差 p95 ≈ 7 mm 定的），默认输出逐位不变。
    粗笼（例如 Spot 40–300 片）面片到原曲面的中位误差就有十几到二十 mm，16 mm 时
    射线大多打空、只能退回最近点投影，需要把它抬高（M2.57 的通用入口用 48）。

    ``same_face_hits``（M2.58）：`_ray_search` 的「命中面法线必须与射线同向」
    规则（M2.47 第 1 条）。None = 现状（共享边模式 True、其余 False）；False = 关掉
    这条规则（闭合网格 / 控制笼在曲面外侧时需要，M2.57 第 2 节第 9 条）。

    ``edge_clamp_mm``（M2.62）：共享边模式下，把每片最外一圈夹到「里面一圈」的
    取值范围 ±该容差。None = 不做（默认，输出逐位不变）。边界圈是边列/角点样本的
    唯一来源，实测它在贴近轮廓处的误差比片内大一个量级（0.90 对 0.13 mm p95），
    直接落成每个面片沿轮廓的一个小鼓包。
    """
    P = int(C_all.shape[0])
    names = unit_name_table(model)
    if color_mode is None:
        color_mode = COLOR_MODE
    if color_mode not in ("nearest", "region"):
        raise SystemExit(f"未知取色模式 {color_mode!r}（只能是 nearest 或 region）")
    if color_sample is None:
        color_sample = COLOR_SAMPLE
    if color_sample not in ("base", "displaced"):
        raise SystemExit(f"未知取色位置 {color_sample!r}（只能是 base 或 displaced）")
    if cap_mode is None:
        cap_mode = DISP_CAP_MODE
    per_patch = (str(cap_mode) == "patch")
    caps = {} if per_patch else _fit_caps(budget)
    offsets = np.cumsum([0] + [len(u.quads) for u in units])
    # M2.44：共享边表只依赖控制笼拓扑与 Bézier 控制点（不进资产，原型阶段
    # 由调用方在内存里传给渲染函数）。
    edge_tab = None
    if shared_edges:
        from .dispedge import build_edge_table
        voff = np.cumsum([0] + [int(np.asarray(u.vertices).shape[0]) for u in units])
        qg = np.concatenate([np.asarray(u.quads, dtype=np.int64) + voff[i]
                             for i, u in enumerate(units)], axis=0) if units else np.zeros((0, 4), np.int64)
        ce = None
        crease_l = []
        for i, u in enumerate(units):
            c = getattr(u, "crease_edges", None)
            if c is not None and len(c):
                crease_l.append(np.asarray(c, dtype=np.int64) + voff[i])
        crease = np.concatenate(crease_l, axis=0) if crease_l else None
        edge_tab = build_edge_table(qg, np.asarray(C_all).reshape(-1, 4, 4, 3),
                                    crease_edges=crease,
                                    n_vertices=int(voff[-1]) if len(voff) else 0)
    tex_cache = {}
    ctx = {}
    for ui, u in enumerate(units):
        tris = np.asarray(u.orig_tris, dtype=np.int64).reshape(-1, 3)
        ov = np.asarray(u.orig_vertices, dtype=np.float64)
        info = names.get(u.safe_name)
        if info is None:
            mesh_name = next((m.name for m in model.meshes if m.name in u.safe_name), "")
            node_name = ""
            prim_i = 0
        else:
            mesh_name, node_name, prim_i, _ = info
        mat = None
        mi = next((i for i, m in enumerate(model.meshes) if m.name == mesh_name), None)
        if mi is not None and prim_i < len(model.meshes[mi].primitives):
            mat = model.meshes[mi].primitives[prim_i].material
        tex = _material_texture(model, mat, tex_cache)
        alpha_mode = "OPAQUE"
        if mat is not None and 0 <= int(mat) < len(model.materials):
            alpha_mode = model.materials[int(mat)].alpha_mode
        tri_uv, matched = _prim_uv_tris(model, mesh_name, node_name, prim_i, ov, tris) \
            if tris.size else (np.zeros((0, 3, 2)), np.zeros(0, bool))
        tri_pos = ov[tris] if tris.size else np.zeros((0, 3, 3))
        tree = cKDTree(tri_pos.mean(axis=1)) if tris.size else cKDTree(np.zeros((1, 3)))
        # 颜色用的三角形：原网格精确匹配时用单元自己的三角形（正确分量）；
        # 否则（弦收缩重网格化单元）退回 primitive 网格的最近点。
        col_tris, col_uv, col_tree = tri_pos, tri_uv, tree
        if (matched.size == 0) or (float(matched.mean()) < 0.9):
            pg = _prim_geom(model, mesh_name, node_name, prim_i)
            if pg is not None:
                col_tris, col_uv = pg
                col_tree = cKDTree(col_tris.mean(axis=1))
        comp_ids = np.asarray(u.orig_comp, dtype=np.int64) if u.orig_comp is not None else None
        tri_comp = comp_ids[tris[:, 0]] if (comp_ids is not None and tris.size) else None
        col_comp = tri_comp if col_tris is tri_pos else None
        ctx[ui] = dict(tris=tri_pos, tree=tree, tri_uv=tri_uv, tex=tex,
                       tri_comp=tri_comp, uv_matched=matched,
                       opaque=(alpha_mode == "OPAQUE"),
                       col_tris=col_tris, col_uv=col_uv, col_tree=col_tree,
                       col_comp=col_comp)

    comp_cache = {}
    # M2.49 可选：沿原网格连通区域的取色（先建好每片的候选三角形区域）
    region_index = {}
    region_stats = None
    if color_mode == "region":
        from .colorregion import build_regions
        region_index, region_stats = build_regions(units, patch_unit, offsets,
                                                   C_all, ctx, verbose=verbose)
    # 试点 16x16：位移（后续放大到各等级）、无交点比例
    d16 = np.zeros((P, PILOT_N, PILOT_N))
    hit16 = np.zeros((P, PILOT_N, PILOT_N), dtype=bool)
    probe_cap = np.zeros(P)
    cap_patch = np.zeros(P)
    nohit = np.zeros(P)
    ray_miss = np.zeros(P)
    ray_cls = np.zeros((P, PILOT_N, PILOT_N), dtype=np.int8) if diag_rays else None
    ray_d16 = np.zeros((P, PILOT_N, PILOT_N), dtype=np.float32) if diag_rays else None
    # M2.46：烘焙的射线方向统一沿**金模型法线** `cross(∂/∂u, ∂/∂v)`
    # （`normal.normal_from_tangents`）。`patch_grid` 的 `cross(du, dv)` 与它相差
    # 180°，所以这里固定取 -1。M2.45 之前默认模式取 +1，与渲染侧
    # `d_q += d·n_z`（`d_q` 是深度 = −z）相互抵消，只对正对相机的面片成立；
    # 两边一起修正后（见 `fill.prepare`）位移沿真法线。
    dir_sign = -1.0
    validate_hits = bool(shared_edges)
    cap_hi = (float(DISP_CAP_MAX_MM) if cap_max_mm is None else float(cap_max_mm))
    sfh_patch = bool(shared_edges) if same_face_hits is None else bool(same_face_hits)
    sfh_unit = False if same_face_hits is None else bool(same_face_hits)
    for p in range(P):
        ui = int(patch_unit[p]); u = units[ui]; c = ctx[ui]
        if only_units is not None and u.safe_name not in only_units:
            nohit[p] = 1.0
            ray_miss[p] = 1.0
            continue
        q = np.asarray(u.quads, dtype=np.int64)[p - offsets[ui]]
        corners = np.asarray(u.vertices)[q]
        comps = (np.unique(np.asarray(u.cage_comp, dtype=np.int64)[q])
                 if u.cage_comp is not None else None)
        # 每片搜索半径由该片面片尺寸定（不按单元名冻结）；先按小半径找，没打到
        # 的点再按探测半径找一遍；仍打不到就用最近点投影当位移。
        if not per_patch:
            probe_cap[p] = cap_patch[p] = float(caps.get(u.safe_name, cap_mm))
            d, _rgb, _al, hit = bake_patch(C_all[p], PILOT_N, corners,
                                           c["tris"], c["tri_uv"], c["tex"], c["tri_comp"],
                                           comps, cap_mm=probe_cap[p], tree=c["tree"],
                                           dir_sign=dir_sign,
                                           validate_hits=validate_hits,
                                           same_face_hits=sfh_unit)
            d16[p] = d
            hit16[p] = hit
            ray_miss[p] = nohit[p] = 1.0 - float(hit.mean())
            continue
        probe_cap[p] = patch_probe_cap_mm(corners, hi=cap_hi)
        _diag = {} if diag_rays else None
        d, _rgb, _al, hit = bake_patch(C_all[p], PILOT_N, corners,
                                       c["tris"], c["tri_uv"], c["tex"], c["tri_comp"],
                                       comps, cap_mm=min(DISP_CAP_INITIAL_MM, probe_cap[p]),
                                       tree=c["tree"], cap_probe_mm=probe_cap[p],
                                       nohit_fallback=DISP_NOHIT_FALLBACK, diag=_diag,
                                       dir_sign=dir_sign, validate_hits=validate_hits,
                                       same_face_hits=sfh_patch,
                                       opp_cap_ratio=(DISP_OPP_CAP_RATIO if shared_edges else 0.0))
        if diag_rays:
            ray_cls[p] = _diag["cls"]
            ray_d16[p] = _diag["d_raw"]
        if proj_iters and shared_edges:
            # M2.62：把「位移后点落在原曲面上」迭代到位。第一段估计（射线/最近点投影）
            # 只是一阶量：笼面法线与该点到曲面的连线有夹角 θ 时，残差 = |cp-S|·sinθ，
            # 实测每片偏 0.2 mm（p50）到 0.74 mm（p95），整片一起偏 -> 轮廓上每片一个包。
            # 每迭代一次把残差沿法线补回去，二次收敛。
            _S, _du, _dv = patch_grid(C_all[p], PILOT_N)
            _n = float(dir_sign) * _unit_normals(_du, _dv).reshape(-1, 3)
            _pts = _S.reshape(-1, 3)
            _d = np.asarray(d, np.float64).reshape(-1).copy()
            for _it in range(int(proj_iters)):
                _P = _pts + _d[:, None] * _n
                _proj = _nohit_projection(_P, _n, c["tris"], comp_ids=c["tri_comp"],
                                          comps=comps, cap_mm=None)
                _d = _d + _proj
                if float(np.max(np.abs(_proj))) < 1e-5:
                    break
            d = _d.reshape(PILOT_N, PILOT_N)
        # 每片实际上限 = 该片位移绝对值的分位数（去 0.5% 的离群尖刺），夹到探测半径。
        # 8 位量化：step = max|d|/127，量化误差 ≤ max|d|/254（≤0.3 mm @ 64 mm），
        # 所以「上限」不是精度瓶颈，只是防离群/防打穿。
        finite = d[np.isfinite(d)]
        if finite.size:
            # d 是米，上限按 mm 夹
            cap_patch[p] = float(np.percentile(np.abs(finite), DISP_CAP_QUANTILE)) * 1000.0
        cap_patch[p] = float(np.clip(cap_patch[p], DISP_CAP_MIN_MM, probe_cap[p]))
        d = np.clip(d, -cap_patch[p] * 1e-3, cap_patch[p] * 1e-3)
        d16[p] = d
        hit16[p] = hit | bool(DISP_NOHIT_FALLBACK)
        ray_miss[p] = 1.0 - float(hit.mean())
        nohit[p] = ray_miss[p]
        if verbose and (p + 1) % 2000 == 0:
            print(f"[bake] pilot {p + 1}/{P}")

    if level_rule not in ("view", "intrinsic"):
        raise SystemExit(f"未知等级规则 {level_rule!r}（只能是 view 或 intrinsic）")
    if levels is None:
        area = screen_area_all(C_all)
        log2 = np.ceil(np.log2(np.maximum(np.sqrt(np.maximum(area, 0.0)), 1.0))).astype(np.int64)
        levels = (1 << np.clip(log2, 0, 6)).astype(np.int64)
    levels = np.clip(np.asarray(levels, dtype=np.int64), 1, N_MAX)
    intrinsic_ref = None
    intrinsic_recolor = None
    intrinsic_stats = None
    disp_levels = levels.copy()
    if level_rule == "intrinsic":
        # M2.55/M2.58：内容自适应。颜色参考图烘在 min(贴图纹素数上限, max_level) 上，
        # 位移等级由该片自己的 16×16 试点场从 16 往低试；平滑抬高颜色等级的片在
        # 最终等级上重烘颜色。两张等级表分开（0.5.0），不再取 max。
        from .levels import DEFAULTS as _LV_DEFAULTS
        opts = dict(_LV_DEFAULTS)
        opts.update(level_opts or {})
        import os as _os
        _dump = _os.environ.get("SRU_INTRINSIC_DUMP")
        levels, intrinsic_ref, _lref, intrinsic_recolor, intrinsic_stats, disp_levels = \
            _intrinsic_levels(
                units, patch_unit, offsets, ctx, C_all, levels, only_units,
                comp_cache, color_mode, region_index, opts, d16=d16, hit16=hit16,
                verbose=verbose, dump_path=(Path(_dump) if _dump else None))
        ldiff_before = {}
        ldiff_after = {}
    else:
        levels, ldiff_before, ldiff_after = _smooth_levels(levels, units, patch_unit, offsets)
        disp_levels = levels.copy()

    disp_l: List[np.ndarray] = []
    color_l: List[np.ndarray] = []
    color_pending: List[int] = []
    alpha_l: List[np.ndarray] = []
    step_q16 = np.zeros(P, dtype=np.int64)
    max_disp = np.zeros(P, dtype=np.float64)
    disp_const = np.zeros(P, dtype=bool)
    color_const = np.zeros(P, dtype=bool)
    alpha_const = np.ones(P, dtype=bool)
    coons_amp = []
    edge_vals = {}
    edge_lines = {}
    corner_val = np.zeros((P, 4), dtype=np.float64)
    need_edge = (np.any(edge_tab["patch_edge_id"] >= 0, axis=1)
                 if edge_tab is not None else np.zeros(P, dtype=bool))
    for p in range(P):
        L = int(levels[p])
        Ld = int(disp_levels[p])
        ui = int(patch_unit[p]); u = units[ui]; c = ctx[ui]
        d0 = d16[p]
        if hit16[p].any():
            d0 = _fill_invalid(d0, hit16[p])
        else:
            d0 = np.zeros_like(d0)
        d = _upsample(d0, Ld)
        if not shared_edges:
            d = _coons_subtract(d)[0]
        # Coons 修正可能把片内位移放大到原始位移以上（边界值与片心反号时最多 2 倍）。
        # 位移本来是为了贴回原曲面，超过该片自己的无上限法向距离就是纯噪声：夹回去。
        lim = cap_patch[p] * 1e-3
        if np.any(d0):
            lim = min(lim, float(np.max(np.abs(d0))))
        if per_patch:
            d = np.clip(d, -lim, lim)
        if shared_edges and edge_clamp_mm is not None and float(edge_clamp_mm) > 0.0 and Ld > 1:
            # M2.62：外一圈（边列/角点的来源）夹到「里面一圈」的取值范围。
            # 空手部实测：片内位移的误差 p95 0.13 mm，而边界 0.90 mm——射线在贴近
            # 轮廓处擦过曲面打到远处（61% 的试点纹素是 nohit 回退），边界那一圈
            # 的估计误差比内圈大一个量级。边界值必须与内圈连续，否则每片在轮廓上
            # 各自鼓起一个包。夹的是「不许比相邻内圈超出 tol」，不是压平。
            tol = float(edge_clamp_mm)
            d = _clamp_edge_rings(d, tol)
        coons_amp.append(float(np.max(np.abs(d))) / max(float(np.max(np.abs(d0))), 1e-12)
                         if np.any(d0) else 1.0)
        p2p = float(np.ptp(d)) * 1000.0
        if shared_edges:
            # 共享边模式下「整片常数位移」是有意义的（旧规则会把它全减掉），
            # 只有真正为 0 的片才压成常数片。
            if p2p < 0.005:
                d = np.zeros_like(d)
                disp_const[p] = True
        elif p2p < 0.05:
            d = np.zeros_like(d)
            disp_const[p] = True
        max_disp[p] = float(np.max(np.abs(d))) * 1000.0
        step_q = max(1, int(np.ceil(max_disp[p] * 1e-3 * 65536.0 / 127.0)))
        step_q16[p] = step_q
        qv = np.clip(np.rint(d * 65536.0 / step_q).astype(np.int64) + 128, 0, 255)
        if not shared_edges:
            qv[0, :] = 128; qv[-1, :] = 128; qv[:, 0] = 128; qv[:, -1] = 128
        disp_l.append(qv.astype(np.uint8))
        if shared_edges and bool(need_edge[p]):
            # d 是内部格点，下标是 [v, u]（patch_grid 的 S[v,u]；见 `to_storage_order`）。
            # M2.45 修正：侧槽位与金模型一致 —— u0 = u=0 那条边（沿 v），v0 = v=0（沿 u）。
            # 之前按 [u, v] 写，四条边整体错位（0↔2、1↔3），角点 1↔3 也交换了。
            edge_lines[(p, 0)] = d[:, 0].copy()
            edge_lines[(p, 1)] = d[:, -1].copy()
            edge_lines[(p, 2)] = d[0, :].copy()
            edge_lines[(p, 3)] = d[-1, :].copy()
            # 角点：c0=(u0,v0) c1=(u0,v1) c2=(u1,v1) c3=(u1,v0)
            corner_val[p, 0] = d[0, 0]
            corner_val[p, 1] = d[-1, 0]
            corner_val[p, 2] = d[-1, -1]
            corner_val[p, 3] = d[0, -1]
        if only_units is not None and u.safe_name not in only_units:
            color_const[p] = True
            color_l.append(np.full((L, L), rgb_to_565(np.array([[200, 200, 200]]))[0],
                                   np.uint16))
            alpha_l.append(np.full((L, L), 255, np.uint8))
            continue
        if color_sample == "displaced":
            # M2.50：颜色要等位移贴图 / 边列 / 顶点样本全部定稿并量化之后再烘
            # （见 `_bake_displaced_colors`），这里先占位。
            color_l.append(None)
            color_pending.append(p)
        else:
            if (intrinsic_recolor is not None and bool(intrinsic_recolor[p])):
                # M2.55：平滑把等级抬到参考等级以上 -> 在最终等级上重烘
                cmap, cc = _bake_base_color(p, ui, u, c, C_all, L, offsets, comp_cache,
                                            color_mode, region_index)
            elif intrinsic_ref is not None and intrinsic_ref[p] is not None:
                cmap, cc = _encode_color_map(_color_from_ref(intrinsic_ref[p], L), L)
            else:
                cmap, cc = _bake_base_color(p, ui, u, c, C_all, L, offsets, comp_cache,
                                            color_mode, region_index)
            color_const[p] = cc
            color_l.append(cmap)
        if c["opaque"]:
            alpha_l.append(np.full((L, L), 255, np.uint8))
        else:
            # M4.4：非 OPAQUE 的 alpha 来自贴图（此前只存了几何覆盖 mask，
            # 会把 MASK/BLEND 的镂空和透明度全丢掉）。片外的纹素仍按覆盖归零，
            # 保住面片边界。
            a16 = np.where(hit16[p], 255, 0).astype(np.float64)
            cov = np.clip(np.rint(_upsample(a16, L)), 0, 255)
            _cm, _cc, am = _bake_base_color(p, ui, u, c, C_all, L, offsets,
                                            comp_cache, color_mode,
                                            region_index, return_alpha=True)
            a = np.clip(np.rint(am * cov / 255.0), 0, 255).astype(np.uint8)
            if bool((a == 255).all()):
                alpha_const[p] = True
            else:
                alpha_const[p] = False
            alpha_l.append(a)
        if verbose and (p + 1) % 1000 == 0:
            print(f"[bake] {p + 1}/{P} level {L}")
    res = BakeResult(levels=levels, disp=disp_l, color=color_l, alpha=alpha_l,
                     step_q16=step_q16.astype(np.int32),
                     max_disp_mm=max_disp.astype(np.float32),
                     disp_const=disp_const, color_const=color_const,
                     alpha_const=alpha_const, nohit=nohit.astype(np.float32),
                     disp_cap_mm=cap_patch.astype(np.float32),
                     probe_cap_mm=probe_cap.astype(np.float32),
                     ray_miss=ray_miss.astype(np.float32),
                     disp_levels=np.asarray(disp_levels, dtype=np.int64))
    if diag_rays:
        res.ray_cls = ray_cls
        res.ray_d16 = ray_d16
    res.patch_cap_mm = cap_patch.astype(np.float32)
    if region_stats is not None:
        # 只有非默认模式才写进 META，保证默认（nearest）输出逐位不变。
        res.stats["color_mode"] = color_mode
        res.stats["color_region"] = region_stats
    if shared_edges and edge_tab is not None:
        cols, lens, estep, vdisp, vstep, est = _build_shared_edge_arrays(
            edge_tab, np.asarray(disp_levels), edge_lines, corner_val, need_edge)
        res.edge_table = edge_tab
        res.edge_cols = cols
        res.edge_len = lens
        res.edge_step_q16 = estep
        res.vert_disp = vdisp
        res.vert_step_q16 = vstep
        res.stats["disp_edge_stats"] = est
        res.stats["edge_reason"] = dict(edge_tab["stats"].get("reason", {}))
        _write_edges_into_maps(res, edge_tab, cols, lens, estep, vdisp, vstep)
    _average_seams(res, units, patch_unit, offsets, do_disp=not shared_edges)
    # 存储方向：金模型取样是 map[v, u]，其中 u 沿面片控制点的第一个下标、v 沿第二个下标
    # （实测：只沿第一个下标变化的平面片，frame.u 随之变化）。本模块内部的格点是按
    # 「第一个下标 = v、第二个下标 = u」排的（patch_grid 的 C[v,u]），与金模型正好对调，
    # 所以写出前统一转置。此前没有转置，颜色与位移在每片内部都是沿对角线镜像的。
    res.disp = [to_storage_order(x) for x in res.disp]
    res.color = [to_storage_order(x) for x in res.color]
    res.alpha = [to_storage_order(x) for x in res.alpha]
    if color_sample == "displaced":
        # 位移贴图到这里才是渲染时读到的样子（存储顺序 + 量化 + 边写回），
        # 颜色因此放到最后烘：每个纹素在它**渲染时会落到的三维点**上取色。
        _bake_displaced_colors(res, units, patch_unit, offsets, ctx, C_all,
                               color_pending, only_units, comp_cache, color_mode,
                               region_index, edge_tab, verbose=verbose)
    by_unit = {}
    for ui, u in enumerate(units):
        sel = np.asarray(patch_unit) == ui
        by_unit[u.safe_name] = {
            "patches": int(sel.sum()),
            "nohit_mean": float(nohit[sel].mean()) if sel.any() else 0.0,
            "bytes": int(res.bytes_by_patch()[sel].sum()) if sel.any() else 0,
            "category": u.category,
        }
    res.stats.update({
        "patches": P,
        "level_hist": {int(L): int((levels == L).sum()) for L in LEVELS},
        "bytes_total": res.total_bytes(),
        "bytes_full64": res.bytes_full64(),
        "disp_cap_mm": float(cap_mm),
        "disp_cap_rule": {
            "kind": "per-patch bbox diagonal x frac, clipped to quantile",
            "frac": float(DISP_CAP_DIAG_FRAC),
            "min_mm": float(DISP_CAP_MIN_MM), "max_mm": float(DISP_CAP_MAX_MM),
            "initial_mm": float(DISP_CAP_INITIAL_MM),
            "quantile": float(DISP_CAP_QUANTILE),
            "cap_p50_mm": float(np.median(probe_cap)) if P else 0.0,
            "cap_p95_mm": float(np.percentile(probe_cap, 95)) if P else 0.0,
            "cap_max_mm": float(probe_cap.max()) if P else 0.0,
        },
        "disp_cap_mode": DISP_CAP_MODE,
        "shared_edges": bool(shared_edges),
        "coons_subtract": (not shared_edges),
        "nohit_fallback": bool(DISP_NOHIT_FALLBACK) and per_patch,
        "coons_amp_p95": float(np.percentile(coons_amp, 95)) if coons_amp else 1.0,
        "coons_amp_max": float(np.max(coons_amp)) if coons_amp else 1.0,
        "ray_miss_frac_mean": float(ray_miss.mean()) if P else 0.0,
        "quant": {"disp_bits": DISP_BITS, "color": COLOR_FORMAT},
        "max_disp_mm": float(max_disp.max()) if P else 0.0,
        "p95_disp_mm": float(np.percentile(max_disp, 95)) if P else 0.0,
        "disp_const_patches": int(disp_const.sum()),
        "color_const_patches": int(color_const.sum()),
        "nohit_frac_mean": float(nohit.mean()) if P else 0.0,
        "nohit_entries": int((nohit > 0.5).sum()),
        "by_unit": by_unit,
        "level_diff_before": {str(k): int(v) for k, v in sorted(ldiff_before.items())},
        "level_diff_after": {str(k): int(v) for k, v in sorted(ldiff_after.items())},
        "uv_matched_ratio": float(np.mean([float(c["uv_matched"].mean())
                                           if c["uv_matched"].size else 1.0
                                           for c in ctx.values()])),
    })
    if not np.array_equal(np.asarray(levels), np.asarray(disp_levels)):
        # 0.5.0：位移等级表与颜色表不同。只在这种情况下写额外统计，
        # 保证默认 view 路径的 META 逐字节不变。
        _Ld = np.asarray(disp_levels, np.int64)
        res.stats["disp_level_hist"] = {int(L): int((_Ld == L).sum()) for L in LEVELS}
        res.stats["bytes_disp"] = int(
            np.where(np.asarray(res.disp_const, bool), 1, _Ld * _Ld).sum())
    if cap_max_mm is not None:
        # M2.58：粗笼把每片搜索半径上限抬起来（M2.57 的通用入口用 48 mm）。
        # 只在显式给参数时写，默认路径的 META 逐字节不变。
        res.stats["disp_cap_rule"]["max_mm"] = float(cap_max_mm)
        res.stats["disp_cap_max_mm"] = float(cap_max_mm)
    if same_face_hits is not None:
        res.stats["same_face_hits"] = bool(same_face_hits)
    if intrinsic_stats is not None:
        # 只在 intrinsic 规则下写，保证默认（view）资产逐位不变。
        res.stats["level_rule"] = "intrinsic"
        res.stats["intrinsic_levels"] = intrinsic_stats
    if color_sample == "displaced":
        # 位移贴图到这里才是渲染时读到的样子（存储顺序 + 量化 + 边写回），
        # 颜色因此放到最后烘：每个纹素在它**渲染时会落到的三维点**上取色。
        _bake_displaced_colors(res, units, patch_unit, offsets, ctx, C_all,
                               color_pending, only_units, comp_cache, color_mode,
                               region_index, edge_tab, verbose=verbose)
    return res


def disp_edge_payload(res: BakeResult):
    """M2.44：把共享边样本打包成 `golden.render_stencil(disp_edge=...)` 的输入。

    原型阶段不进资产（不升 .sru 版本），由调用方在内存里传；旧资产照常读取。
    """
    if getattr(res, "edge_table", None) is None:
        return None
    from .dispedge import pack_disp_edge
    return pack_disp_edge(res.edge_table, res.edge_cols, res.edge_len,
                          res.edge_step_q16, res.vert_disp, res.vert_step_q16)


def to_storage_order(grid):
    """内部格点 grid[i, j]（i 沿控制点第一个下标，j 沿第二个）-> 资产里的存储顺序 map[v, u]。

    金模型的 u 沿第一个下标、v 沿第二个，取样是 map[v, u]，所以存储 = 内部格点的转置。
    """
    return np.ascontiguousarray(np.asarray(grid).T)


# ---------------------------------------------------------------- 屏幕面积

def screen_area_all(C_all, presets=PRESETS, w=800, h=600):
    """三个镜头下每片控制点包围盒的像素面积，取最大。"""
    from ..raster import look_at

    P = int(C_all.shape[0])
    best = np.zeros(P, dtype=np.float64)
    pts = np.asarray(C_all, dtype=np.float64).reshape(P, -1, 3)
    for _name, (eye, target, fov) in presets.items():
        view = np.asarray(look_at(eye, target), dtype=np.float64)
        focal = 0.5 * h / np.tan(np.radians(fov) * 0.5)
        vh = np.concatenate([pts, np.ones((P, 16, 1))], axis=2) @ view.T
        d = -vh[..., 2]
        safe = np.where(d > 1e-6, d, 1e-6)
        x = w / 2.0 + focal * vh[..., 0] / safe
        y = h / 2.0 - focal * vh[..., 1] / safe
        front = (d > 1e-6).any(axis=1)
        bw = np.clip(x.max(axis=1) - x.min(axis=1), 0, w)
        bh = np.clip(y.max(axis=1) - y.min(axis=1), 0, h)
        best = np.maximum(best, np.where(front, bw * bh, 0.0))
    return best
