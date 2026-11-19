"""M4.2 阴影深度图：光源视角的深度通道 + 每像素可见性查询（全整数、批量向量化）。

这一段完全不碰 `golden` / `fill` / `stitch` / `normal` / `patch` 的可见性与填充：
光源通道就是「换一台相机再调一次 `golden.render_stencil`」，只取 `frame.depth`；
查询是相机 G-buffer（深度 + 八面体法线）上的逐像素整数运算。

## 光源相机：近似正交

任务要求「光源的正交相机」。`sru/golden.py` 的 `project()` **只支持透视投影**
（`px = w/2 + focal·x/d`），本轮不允许改它，所以光源相机是一台**长焦透视相机**：
沿光源方向放在 `D` 米外，焦距 `F = D / texel`，于是

    px = res/2 + F · X / (D + sw) ≈ res/2 + X / texel · (1 - sw/D)

`sw` 是点到视锥中心平面的光轴坐标（模型深度范围 ±0.9 m）。`D` 取 80 m 时
「透视视差」= `X·Δsw/D`，模型内最坏 0.9×0.9/80 ≈ 10 mm，头发投在额头上这种
近距离遮挡（X≈0.15 m、Δsw≈0.03 m）只有 0.06 mm。与真平行光的差是一个**整体
缩放后的位置偏移**，不是查询与阴影图之间的不一致：查询用同一个投影，所以
阴影图本身自洽；对查看器（three.js 的 DirectionalLight 是真正交）的差见结果文档
第 3 节实测。

`D` 取成 `texel` 的整数倍：`D_q12 = texel_q12 · N`，`F = N` 正好是整数，于是
`X = k·texel` 的点正好落在第 `k` 个纹素边界上（**纹素对齐**，没有累积舍入）。

## 视锥贴合与稳定性

1. 控制点的凸包包含整片面片（Bézier 在控制点凸包内）；位移沿法线最多 ±15 mm，
   所以包围盒再加 16 mm 余量（`margin_q12`）。
2. `texel_q12` 取 2 的幂，且满足 `res·texel ≥ extent + 15·texel`：留出 15 个纹素，
   让原点可以吸附到 16 纹素的粗网格上。
3. 原点 `u0 = floor(umin/(16·texel))·16·texel`。光源或模型小幅移动时 `texel`
   （包围盒只跨过一个 2 的幂区间时）和原点都**不变**，阴影边界不会抖动；
   跨区间时整张图按 2 的幂缩放，下一节「相邻帧边界抖动」有实测。

## 深度图的量化

`frame.depth` 是 Q16（`1 = 1/65536 m`，视线轴向距离）。阴影图存

    z16 = clip((d >> 4) - base_q12, 0, 65534)      # 1 LSB = 2^-12 m = 0.244 mm
    65535 = 该纹素没有几何

`base_q12` 是每帧常数（视锥近端的 Q12 深度，向下取整到 16）。查询用完全相同的
`base_q12`，所以两边逐位可比；16 位覆盖 16 m，模型的 1.8 m 深度范围只用了 1/9。

## 查询（每像素）

相机 G-buffer 只有 16 位深度 + 9+9 位八面体法线 + u/v/面片号，没有世界坐标，
所以要反投影：

    pos_view = ( (2px+1-w)·d/(2f), -(2py+1-h)·d/(2f), -d )     2 次乘法
    world    = R_cam^-1 · pos_view                             9 次乘法
    (su,sv,sw) = u·world, v·world, w·world                      9 次乘法
    d_l = sw + D                                                0
    px_l = res/2 + (su/texel)·(1 - sw/D)                        2 次乘法（见下）
    vis  = compare(d_l, map[px_l,py_l] + bias)                  9 次（PCF 3×3）

- **1/d 不需要除法单元**：光源是长焦，`1/(D+sw) = (1/D)(1 - sw/D + O((sw/D)²))`，
  二阶项 `(0.9/80)² ≈ 1.3e-4` 纹素，可以忽略。`1/D` 是每帧常数，
  `invD_q16 = round(2^16/D_q12)`，`corr_q16 = ((D - sw)·invD_q16) >> 16`。
  `su/texel` 里 `texel` 是 2 的幂，只有移位。和「用 `golden.reciprocal` 算精确
  1/d」的差异实测为 0 个纹素（见第 3 节）。
- 相机反投影的 `1/z` 复用 **G-buffer 已有的深度**：`d` 直接从 16 位深度左移得到，
  不做除法；`1/(2f)` 是每帧常数 Q16。
- 相机视图矩阵的逆用 **Q24** 定点（`Rinv_q24 = round(inv(view_q12)·2^24)`）。
  用 Q12 的话每坐标最多差 0.24 mm；Q24 把它压到 0.06 µm，和 G-buffer 的
  视图空间严格对应（`view_q12` 是渲染时真正用的那一份）。

## 偏移与滤波

- 斜率偏移：`bias_lsb = const_lsb + (tan(N·L) · texel_q12) >> 8`，`tan` 用 257 项
  Q8 表（`tan` 只依赖 `N·L`，表在模块导入时用浮点算一次，运行时不碰浮点）。
  一个纹素覆盖的斜面深度差最多 `texel·tanθ`，这项正好抵掉自阴影条纹。
- 常数偏移 `const_lsb`（1 LSB = 0.244 mm），给纹素内部的深度不连续兜底。
- PCF：3×3 或 2×2 百分比邻近滤波，取比较结果的整数平均（10 项覆盖率表，没有除法）。
  结果是 Q8 可见性 0..256（256 = 全亮），和 `sru/shade.py` 的 `shading` 同刻度。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core import golden
from ..core import xp as _xp

# ---- 定点常数 -------------------------------------------------------------

SHADOW_DEPTH_SHIFT = 4        # frame.depth (Q16) -> 阴影图 LSB = 2^-12 m
SHADOW_DEPTH_MAX = 65534      # 65535 = 空纹素
SHADOW_SNAP_TEXELS = 16       # 原点吸附到 16 纹素的粗网格
SHADOW_MARGIN_Q12 = 64        # 位移余量 16 mm
SHADOW_DIST_M = 80.0          # 光源相机到视锥中心的距离（长焦近似正交）
NORM_ONE = 1 << 14

# 默认偏移 / 滤波（收尾节：同源真值 + 查看器面积比选定）
DEFAULT_CONST_BIAS_LSB = 4    # 0.98 mm = 1024² 纹素的一半
DEFAULT_PCF = 2               # 2×2 双线性足迹（见下）
DEFAULT_BILINEAR = True       # 亚纹素权重；关掉退回「整数纹素 + 3×3 最近邻」


def _tan_lut() -> np.ndarray:
    """N·L (Q8, 0..256) -> tan(acos(c))，Q8，裁到 8.0。

    离线常数：模块导入时算一次，运行时只查表。
    """
    c = np.arange(257, dtype=np.float64) / 256.0
    t = np.sqrt(np.maximum(1.0 - c * c, 0.0)) / np.maximum(c, 1.0 / 512.0)
    return np.clip(np.rint(t * 256.0), 0, 8 * 256).astype(np.int64)


TAN_LUT = _tan_lut()

# 遮住的比例（0..taps*taps）-> Q8 可见性；查表代替除法
_VIS_TABLE = {
    1: (256, 0),
    4: tuple(int(np.rint(256.0 * (4 - c) / 4.0)) for c in range(5)),
    9: tuple(int(np.rint(256.0 * (9 - c) / 9.0)) for c in range(10)),
    25: tuple(int(np.rint(256.0 * (25 - c) / 25.0)) for c in range(26)),
}


def _normalize_q12(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n <= 0:
        raise ValueError("光方向不能为零")
    return np.rint(v / n * 4096.0).astype(np.int64)


@dataclass
class ShadowFrustum:
    """一台光源相机的全部常数（每帧由 `fit_light_camera` 生成）。

    所有坐标是 Q12 世界单位（1.0 = 4096）。`su = u·p - u0` 是光空间横向坐标，
    `sw = w·p` 是光轴坐标，`d_light = sw + dist_q12` 是到相机的轴向距离。
    """

    res: int
    texel_q12: int
    u_q12: np.ndarray       # (3,) 世界空间基
    v_q12: np.ndarray
    w_q12: np.ndarray       # 指向光源（单位向量）
    u0_q12: int
    v0_q12: int
    uc_q12: int             # 视锥中心（投影中心）
    vc_q12: int
    dist_q12: int           # D
    focal: int              # F = D/texel（整数）
    depth_base_q12: int
    cam: object             # golden.CameraI
    extent_q12: int
    view_q12: np.ndarray    # (4,4) world -> light view
    snap_shift: int

    # ---- 便捷量 ---------------------------------------------------------

    @property
    def inv_d_q48(self) -> int:
        """1/D 的 Q48 近似（1/d 的线性化用；相对误差 ~1/2^48·D，实测 0 纹素）。"""
        return int(round((1 << 48) / float(self.dist_q12)))

    @property
    def texel_shift(self) -> int:
        """su(Q12) -> su/texel 的移位；正数右移。"""
        return int(self.texel_q12).bit_length() - 1 - 8   # texel=2^k -> 8-k

    def as_dict(self) -> dict:
        return {
            "res": int(self.res), "texel_mm": self.texel_q12 * 1000.0 / 4096.0,
            "dist_m": self.dist_q12 / 4096.0, "focal": int(self.focal),
            "extent_m": self.extent_q12 / 4096.0,
            "depth_base_q12": int(self.depth_base_q12),
            "u": [int(x) for x in self.u_q12], "v": [int(x) for x in self.v_q12],
            "w": [int(x) for x in self.w_q12],
            "u0": int(self.u0_q12), "v0": int(self.v0_q12),
        }


def _look_basis(dir_q12: np.ndarray):
    """光方向 -> (u, v, w) 右手基，Q12。w 指向光源。"""
    w = np.asarray(dir_q12, dtype=np.int64)
    up = np.array([0, 4096, 0], dtype=np.int64)
    if abs(int(w[1])) > 4000:                      # 光几乎从正上/下方来
        up = np.array([0, 0, 4096], dtype=np.int64)
    u = np.cross(up, w)
    u = _normalize_q12(u.astype(np.float64) / 4096.0)
    v = _normalize_q12(np.cross(w.astype(np.float64) / 4096.0,
                                u.astype(np.float64) / 4096.0))
    return u, v, w


def fit_light_camera(ctrl_q12, light_dir, res: int,
                     margin_q12: int = SHADOW_MARGIN_Q12,
                     dist_m: float = SHADOW_DIST_M) -> ShadowFrustum:
    """控制点包围盒（加位移余量）-> 纹素对齐的正方形光源视锥。

    `light_dir` 是**世界空间、从表面指向光源**的单位向量（可以给浮点或 Q12）。
    """
    ctrl = np.asarray(ctrl_q12, dtype=np.int64).reshape(-1, 3)
    res = int(res)
    if res < 8:
        raise ValueError("阴影图分辨率太小")
    d = np.asarray(light_dir, dtype=np.float64)
    if np.max(np.abs(d)) > 8.0:                     # Q12 输入
        d = d / 4096.0
    w = _normalize_q12(d)
    u, v, w = _look_basis(w)

    su = (ctrl[:, 0] * u[0] + ctrl[:, 1] * u[1] + ctrl[:, 2] * u[2]) >> 12
    sv = (ctrl[:, 0] * v[0] + ctrl[:, 1] * v[1] + ctrl[:, 2] * v[2]) >> 12
    sw = (ctrl[:, 0] * w[0] + ctrl[:, 1] * w[1] + ctrl[:, 2] * w[2]) >> 12
    umin, umax = int(su.min()), int(su.max())
    vmin, vmax = int(sv.min()), int(sv.max())
    extent = max(umax - umin, vmax - vmin) + 2 * int(margin_q12)

    # 纹素大小：2 的幂，并且留出 15 个纹素给原点吸附粗网格
    need = extent * (1.0 + (SHADOW_SNAP_TEXELS - 1) / float(res))
    texel = 1
    while texel * res < need:
        texel *= 2
    snap = SHADOW_SNAP_TEXELS * texel
    cu = (umin - margin_q12) // snap
    cv = (vmin - margin_q12) // snap
    u0 = int(cu) * snap
    v0 = int(cv) * snap
    # 覆盖检查：吸附只能向外扩，仍必须盖住整块包围盒
    if (u0 + res * texel) < (umax + margin_q12) or (u0 > umin - margin_q12) \
            or (v0 + res * texel) < (vmax + margin_q12) or (v0 > vmin - margin_q12):
        u0 = int((umin - margin_q12) // texel) * texel
        v0 = int((vmin - margin_q12) // texel) * texel
        if (u0 + res * texel) < (umax + margin_q12) or (v0 + res * texel) < (vmax + margin_q12):
            raise AssertionError("光源视锥没有盖住包围盒")

    # 距离取 texel 的整数倍 -> 焦距是整数，纹素严格对齐
    n = max(4, int(round(dist_m * 4096.0 / texel)))
    dist_q12 = int(n * texel)
    focal = int(dist_q12 // texel)

    # 视锥近端（深度图基准）：沿光轴**最小**深度（离光源相机最近），向下取整到 16 LSB
    swmax = int(sw.max()) + margin_q12
    dmin_q16 = (dist_q12 - swmax) << 4
    depth_base_q12 = int(dmin_q16 >> SHADOW_DEPTH_SHIFT)
    depth_base_q12 = (depth_base_q12 // 16) * 16

    # 视锥中心（`golden.project` 把 x=0 投到画面中心，所以平移到中心而不是 min 角）
    uc = u0 + (res * texel) // 2
    vc = v0 + (res * texel) // 2

    # world -> light view（Q12）：行 = (u, v, +w)，平移 = (-u_c, -v_c, -dist)。
    # 光源相机在视锥中心沿 +w 方向的 `dist` 处，看向 -w，所以 z_view = w·p - dist、
    # 轴向距离 d = -z_view = dist - w·p（w·p 越大越靠近光源）。
    view = np.eye(4, dtype=np.int64)
    view[0, :3] = u
    view[1, :3] = v
    view[2, :3] = w
    view[0, 3] = -uc
    view[1, 3] = -vc
    view[2, 3] = -dist_q12

    cam = golden.CameraI(width=res, height=res, view=view, focal=focal,
                         near=int(round(0.01 * (1 << 12))), rate=16)
    return ShadowFrustum(res=res, texel_q12=int(texel), u_q12=u, v_q12=v,
                         w_q12=w, u0_q12=u0, v0_q12=v0, uc_q12=uc, vc_q12=vc,
                         dist_q12=dist_q12,
                         focal=focal, depth_base_q12=depth_base_q12, cam=cam,
                         extent_q12=int(extent), view_q12=view,
                         snap_shift=int(np.log2(snap)))


# ---- 光源通道：换一台相机再跑一次金模型 -----------------------------------


@dataclass
class LightDepth:
    """光源通道的输出：16 位深度图 + 统计。"""

    depth: np.ndarray       # (res,res) uint16，65535 = 空
    frustum: ShadowFrustum
    stats: dict

    def coverage(self) -> float:
        return float((self.depth != 0xFFFF).mean())


def render_light_depth(asset, ctrl_q12, frustum: ShadowFrustum, *,
                       disp_map=None, g_px: int = 16, chord_px: float | None = None,
                       stitch: bool = True, alpha_map=None,
                       alpha_threshold: int = 128,
                       normal_after_disp: str = "keep") -> LightDepth:
    """用金模型按光源相机再渲一遍，只取深度。

    `g_px` 是微四边形的目标间距（像素）：相机通道默认 4，光源通道用 16，
    即**每方向四分之一密度**（规范第 2 节的 `g`，1/4 线性密度 ⇒ 1/16 采样数）。
    `chord_px` 是叠在 `g_px` 上的**弦高准则**（光源视角的像素，Q4 内部转换）：
    每段微四边形边相对真实三次曲线的偏差不超过它。`g_px` 只能保证**平**面片
    的间距，一块 1×1 的弯曲发片在光源视角下会退化成四点平面，轮廓变成折线，
    投影到脸上就是一排齿；弦高准则按曲率补切，平的大片仍然 1×1。
    默认 `None`（不叠），与之前的输出逐位相同。
    `stitch` 是相邻子片公共边的缝合扇形开关（与相机通道同一套，默认开）。
    只调 `golden.render_stencil` 的参数，不改它的代码。
    """
    from ..asset.textures import render_kwargs

    kw = render_kwargs(asset, disp_map=disp_map, alpha_map=alpha_map,
                       alpha_threshold=alpha_threshold,
                       normal_after_disp=normal_after_disp)
    frame = golden.render_stencil(
        np.asarray(ctrl_q12, dtype=np.int64),
        asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
        asset.stencil_weights, frustum.cam,
        stencil_frac_bits=int(asset.stencil_frac_bits),
        double_sided=np.asarray(asset.patch_double_sided),
        flip=np.asarray(asset.patch_flip), visibility="microquad",
        g_px=int(g_px), chord_px=chord_px, fill_stitch=bool(stitch), **kw)
    depth_q12 = np.asarray(frame.depth, dtype=np.int64) >> SHADOW_DEPTH_SHIFT
    z = depth_q12 - int(frustum.depth_base_q12)
    z = np.where(np.asarray(frame.depth, dtype=np.int64) < 0, 0xFFFF,
                 np.clip(z, 0, SHADOW_DEPTH_MAX)).astype(np.uint16)
    stats = dict(frame.stats or {})
    stats["shadow_g_px"] = int(g_px)
    stats["shadow_chord_px_x100"] = (0 if chord_px is None
                                     else int(round(float(chord_px) * 100)))
    stats["shadow_stitch"] = bool(stitch)
    stats["shadow_res"] = int(frustum.res)
    stats["shadow_covered"] = int((z != 0xFFFF).sum())
    return LightDepth(depth=z, frustum=frustum, stats=stats)


# ---- 查询 -----------------------------------------------------------------


@dataclass
class ShadowParams:
    """偏移与滤波的默认值（第 3 节的折中曲线选定）。"""

    const_bias_lsb: int = DEFAULT_CONST_BIAS_LSB
    slope: bool = True
    pcf: int = DEFAULT_PCF            # 1 / 2 / 3 / 5
    bilinear: bool = DEFAULT_BILINEAR  # 2×2 双线性足迹（pcf=2 时生效）
    key_only: bool = True


def _pcf_offsets(pcf: int):
    if pcf <= 1:
        return [(0, 0)]
    if pcf == 2:
        return [(-1, -1), (0, -1), (-1, 0), (0, 0)]
    if pcf >= 5:
        return [(dx, dy) for dy in (-2, -1, 0, 1, 2) for dx in (-2, -1, 0, 1, 2)]
    return [(dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]


def camera_inverse_q24(view_q12) -> np.ndarray:
    """相机视图矩阵（Q12）的逆，Q24：把 pos_view(Q12) -> world(Q12)。"""
    v = np.asarray(view_q12, dtype=np.float64) / 4096.0
    inv = np.linalg.inv(v)
    return np.rint(inv * float(1 << 24)).astype(np.int64)


def world_position(frame, cam_q12):
    """相机 G-buffer -> 世界坐标（Q12）。返回 (pos, covered)。

    与 `query` 里的反投影是同一段代码（`query` 也调它），所以离线真值用的
    起点和阴影查询用的起点逐位相同。
    """
    xp = _xp.pick_arrs(frame.gbuffer)
    gb = xp.asarray(frame.gbuffer, dtype=xp.uint64)
    d = golden.unpack_gbuffer(gb)
    depth_q12 = xp.asarray(d["depth"], dtype=xp.int64)
    covered = xp.asarray(frame.depth != -1)
    h, w = depth_q12.shape
    px = xp.broadcast_to(xp.arange(w, dtype=xp.int64)[None, :], (h, w))
    py = xp.broadcast_to(xp.arange(h, dtype=xp.int64)[:, None], (h, w))
    focal = max(int(getattr(cam_q12, "focal", 1)), 1)
    inv2f_q16 = int(round((1 << 16) / (2.0 * focal)))
    dx = (2 * px + 1 - w) * depth_q12
    dy = -(2 * py + 1 - h) * depth_q12
    pos_view = xp.stack([
        xp.right_shift(dx * inv2f_q16, 16),
        xp.right_shift(dy * inv2f_q16, 16),
        -depth_q12], axis=-1)                      # Q12
    minv = xp.asarray(camera_inverse_q24(np.asarray(cam_q12.view)), dtype=xp.int64)
    tq = xp.asarray(np.asarray(cam_q12.view)[:3, 3], dtype=xp.int64)
    rel = pos_view - tq[None, None, :]
    pos = xp.stack([
        xp.right_shift(minv[r, 0] * rel[..., 0] + minv[r, 1] * rel[..., 1]
                       + minv[r, 2] * rel[..., 2], 24) for r in range(3)], axis=-1)
    return pos, covered


def query(frame, cam_q12, light: LightDepth, params: ShadowParams | None = None):
    """相机 G-buffer -> 每像素可见性（Q8，0..256）。

    返回 (vis_q8, hit) —— `hit` 是该像素是否落在阴影图内（调试用）。
    `frame.depth == -1` 的背景像素返回 256。
    """
    params = params or ShadowParams()
    fr = light.frustum
    xp = _xp.pick_arrs(frame.gbuffer)
    gb = xp.asarray(frame.gbuffer, dtype=xp.uint64)
    d = golden.unpack_gbuffer(gb)
    depth16 = xp.asarray(d["depth"], dtype=xp.int64)
    n9 = xp.asarray(d["normal"], dtype=xp.int64)
    covered = xp.asarray(frame.depth != -1)

    h, w = depth16.shape

    # --- 相机反投影：view 空间 -> 世界（Q24 逆矩阵，见 `world_position`） ---
    world, covered2 = world_position(frame, cam_q12)
    covered = covered & covered2

    # --- 世界 -> 光空间 ---
    uq = xp.asarray(fr.u_q12, dtype=xp.int64)
    vq = xp.asarray(fr.v_q12, dtype=xp.int64)
    wq = xp.asarray(fr.w_q12, dtype=xp.int64)
    su = xp.right_shift(world[..., 0] * uq[0] + world[..., 1] * uq[1]
                        + world[..., 2] * uq[2], 12) - int(fr.uc_q12)
    sv = xp.right_shift(world[..., 0] * vq[0] + world[..., 1] * vq[1]
                        + world[..., 2] * vq[2], 12) - int(fr.vc_q12)
    sw = xp.right_shift(world[..., 0] * wq[0] + world[..., 1] * wq[1]
                        + world[..., 2] * wq[2], 12)
    d_light = int(fr.dist_q12) - sw                     # Q12（到光源相机的轴向距离）

    # --- 投影（线性化 1/d，没有除法） ---
    shifts = fr.texel_shift
    def to_texel(a):
        return xp.left_shift(a, -shifts) if shifts < 0 else xp.right_shift(a, shifts)

    # px = res/2 + (su/texel)/(1 - sw/D)，一阶展开 1/(1-u) ≈ 1+u
    corr_q16 = xp.right_shift((int(fr.dist_q12) + sw) * fr.inv_d_q48, 32)
    cx = (fr.res << 7)                                   # (res/2) 的 Q8 纹素
    px_l = cx + xp.right_shift(to_texel(su) * corr_q16, 16)
    # 金模型的像素 y 随视图 y 减小（`py = h/2 - focal·y/d`），这里同样取负。
    py_l = cx - xp.right_shift(to_texel(sv) * corr_q16, 16)

    # --- 深度偏差：常数 + 法线相关的斜率 ---
    bias = xp.full((h, w), int(params.const_bias_lsb), dtype=xp.int64)
    if params.slope:
        # 与 `shade._shade_core` 同一套八面体解码 + 双面翻转 + 整数归一化（Q1.14）
        from .shade import _normalize_normals
        flip = n9[..., 2] < 0
        nn = xp.where(flip[..., None], -n9, n9)
        n_q14 = _normalize_normals(nn, xp)
        # N·L（Q16）：n 是 Q1.14、w 是 Q12，点积 Q26 右移 10 位 -> Q16
        dot_q16 = xp.right_shift(
            n_q14[..., 0] * wq[0] + n_q14[..., 1] * wq[1] + n_q14[..., 2] * wq[2], 10)
        ndl_q8 = xp.clip(xp.right_shift(dot_q16, 8), 0, 256)
        tan_q8 = xp.asarray(TAN_LUT, dtype=xp.int64)[ndl_q8]
        bias = bias + xp.right_shift(tan_q8 * int(fr.texel_q12), 8)

    # --- 滤波：2×2 双线性足迹（默认）或整数纹素 PCF ---
    zq = d_light - int(fr.depth_base_q12)                # 与阴影图同刻度
    dmap = xp.asarray(light.depth, dtype=xp.int64).reshape(-1)
    hit = xp.zeros((h, w), dtype=xp.bool_)
    if bool(params.bilinear) and int(params.pcf) == 2:
        # 以像素的连续纹素坐标为中心取 2×2 个纹素、按亚纹素位置加权（权重和
        # 恒为 256²，所以没有除法）。整数纹素 + 最近邻取样会在 1 个纹素的台阶
        # 上产生整块跳变；双线性权重把台阶摊到纹素内部，边界随亚纹素位置连续
        # 移动。代价 4 次比较 + 4 次乘法，比 3×3 的 9 次比较 + 查表还便宜。
        qx = px_l - 128
        qy = py_l - 128
        x0 = xp.right_shift(qx, 8)
        y0 = xp.right_shift(qy, 8)
        fx = qx & 255
        fy = qy & 255
        acc = xp.zeros((h, w), dtype=xp.int64)
        for gx, wx in ((0, 256 - fx), (1, fx)):
            for gy, wy in ((0, 256 - fy), (1, fy)):
                tx = x0 + gx
                ty = y0 + gy
                inside = (tx >= 0) & (tx < fr.res) & (ty >= 0) & (ty < fr.res)
                hit = hit | inside
                xi = xp.clip(tx, 0, fr.res - 1)
                yi = xp.clip(ty, 0, fr.res - 1)
                zmap = dmap[yi * fr.res + xi]
                occ = (zmap != 0xFFFF) & (zq > zmap + bias) & inside
                acc = acc + occ.astype(xp.int64) * (wx * wy)
        # 65536 = 256²；全亮时 (65536 - 0) >> 8 = 256
        vis = xp.right_shift(65536 - acc, 8)
    else:
        offs = _pcf_offsets(int(params.pcf))
        taps = len(offs)
        shadowed = xp.zeros((h, w), dtype=xp.int64)
        for ox, oy in offs:
            xi = xp.clip(px_l + ox * 256, 0, (fr.res - 1) * 256)
            yi = xp.clip(py_l + oy * 256, 0, (fr.res - 1) * 256)
            inside = ((px_l + ox * 256 >= 0) & (px_l + ox * 256 < fr.res * 256)
                      & (py_l + oy * 256 >= 0) & (py_l + oy * 256 < fr.res * 256))
            hit = hit | inside
            xi = xp.right_shift(xi, 8)
            yi = xp.right_shift(yi, 8)
            zmap = dmap[yi * fr.res + xi]
            occ = (zmap != 0xFFFF) & (zq > zmap + bias) & inside
            shadowed = shadowed + occ.astype(xp.int64)
        vis = xp.asarray(_VIS_TABLE[taps], dtype=xp.int64)[shadowed]

    vis = xp.where(covered, vis, xp.int64(256))
    return vis, hit


def to_u8(vis_q8) -> np.ndarray:
    """Q8 可见性 -> 8 位（0..255），只给画图和统计用。"""
    v = np.asarray(vis_q8, dtype=np.int64)
    return ((v * 255 + 128) >> 8).astype(np.uint8)
