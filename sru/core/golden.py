"""SRU 全定点金模型（M1.3）。

本模块是之后 RTL 对照的唯一入口。内部全部使用整数运算：视图变换、
面片设置（含 Bézier 转换、密度估计、拆分）、切分、倒数、像素坐标、
深度与 z-buffer 均为整数。
浮点只允许出现在 sru.core.quantize 与参考实现 sru.scene.raster 中；
本模块不 import sru.core.quantize。

约定（位宽与舍入见 docs/spec/fixed-point-v0.md）：
- 控制点与视图坐标：Q12（12 位小数），B 样条转换后带 36 的公共放大因子。
- 切分后截短的视图空间坐标：Q16。
- 深度：Q16 距离值，最近者胜；等深度时按 (patch_id, v, u) 升序裁决。
- 倒数单元：输入 Q16 正深度；输出尾数倒数 24 位 + 移位数 s。
- 像素坐标：4 位亚像素（SUBPIXEL_BITS）。
"""

from __future__ import annotations

import numpy as np

from . import patch
from . import normal as _normal
from . import xp as _xp

CTRL_FRAC_BITS = 12
VIEW_FRAC_BITS = 12
SUBPIXEL_BITS = 4

# 倒数单元硬件参数
RECIP_INPUT_MAX_BITS = 28
RECIP_MANTISSA_BITS = 24
RECIP_LUT_INDEX_BITS = 8
RECIP_LUT_ENTRY_BITS = 10
RECIP_NEWTON_ITERS = 2

# M1.3 密度与位宽参数
K_CAP = 4               # 每方向切分幂次上限（默认；实验可覆盖，位宽由 DICER_REG_BITS 保证）
K_SUM_CAP = 8           # ku + kv 上限
DICER_REG_BITS = 48     # 切分寄存器位宽常数（硬件上界）
BIT_WIDTH_LIMIT = DICER_REG_BITS
SPLIT_MAX_DEPTH = 8     # 拆分递归深度上限（每方向）
BSPLINE_SCALE = 36      # B 样条 -> Bézier 公共放大因子

MAX_K = K_CAP

# M1.3 密度估计默认方案（实验选定后更新）
DENSITY_MODE_DEFAULT = "maxadj"
# 点采样方式的安全系数：规范/计划书写 4（M1.7 发现 236ea9b 曾静默改成 3，M1.8 改回 4）。
DENSITY_SAFETY_DEFAULT = 4

# 可见性一级（M1.8）：point = 原点采样（对照），microquad = 微四边形填充 + 缝合
VISIBILITY_DEFAULT = "microquad"
MICROQUAD_G_PX_DEFAULT = 4      # 目标切分间距（像素）
MICROQUAD_DILATE_Q4_DEFAULT = 0 # 整体外扩（Q4，0 = 不外扩）
MICROQUAD_GRAZE_Q4_DEFAULT = 0  # 只对细窄四边形外扩（Q4）
MICROQUAD_GRAZE_RATIO_Q8_DEFAULT = 64

density_mode = DENSITY_MODE_DEFAULT
density_safety = DENSITY_SAFETY_DEFAULT
visibility = VISIBILITY_DEFAULT


class CameraI:
    """整数定点相机参数。rate 为 Q4 定点（真实 rate = rate/16）。"""
    def __init__(self, width, height, view, focal, near, rate=16):
        self.width = width
        self.height = height
        self.view = view
        self.focal = focal
        self.near = near
        self.rate = rate


class GoldenFrame:
    def __init__(self, color, depth, patch_id, u, v, stats,
                 normal=None, gbuffer=None, material=None,
                 ku=None, kv=None, visible=None,
                 sample_px=None, sample_pixel=None, sample_depth=None,
                 sample_patch=None, sample_u=None, sample_v=None,
                 sample_seq=None, u_true=None, v_true=None, color_bound=False):
        self.color = color
        self.depth = depth
        self.patch_id = patch_id
        self.u = u
        self.v = v
        self.stats = stats
        # 颜色模式（G-buffer 低 16 位是 RGB565）时为 True；参数模式为 False。
        self.color_bound = bool(color_bound)
        if normal is None:
            normal = np.zeros((0, 0, 3), dtype=np.int64)
        if gbuffer is None:
            gbuffer = np.zeros((0, 0), dtype=np.uint64)
        if material is None:
            material = np.zeros((0, 0), dtype=np.uint8)
        if ku is None:
            ku = np.zeros(0, dtype=np.int64)
        if kv is None:
            kv = np.zeros(0, dtype=np.int64)
        if visible is None:
            visible = np.zeros(0, dtype=bool)
        if sample_px is None:
            sample_px = np.zeros((0, 2), dtype=np.int64)
        if sample_pixel is None:
            sample_pixel = np.zeros(0, dtype=np.int64)
        if sample_depth is None:
            sample_depth = np.zeros(0, dtype=np.int64)
        if sample_patch is None:
            sample_patch = np.zeros(0, dtype=np.int64)
        if sample_u is None:
            sample_u = np.zeros(0, dtype=np.int64)
        if sample_v is None:
            sample_v = np.zeros(0, dtype=np.int64)
        if sample_seq is None:
            sample_seq = np.zeros(0, dtype=np.int64)
        if u_true is None:
            u_true = np.zeros((0, 0), dtype=np.int64)
        if v_true is None:
            v_true = np.zeros((0, 0), dtype=np.int64)
        self.normal = normal
        self.gbuffer = gbuffer
        self.material = material
        self.ku = ku
        self.kv = kv
        self.visible = visible
        self.sample_px = sample_px
        self.sample_pixel = sample_pixel
        self.sample_depth = sample_depth
        self.sample_patch = sample_patch
        self.sample_u = sample_u
        self.sample_v = sample_v
        self.sample_seq = sample_seq
        self.u_true = u_true
        self.v_true = v_true


def round_div(a, b):
    if np.isscalar(a):
        a = int(a)
        b = int(b)
        if b < 0:
            a = -a
            b = -b
        if a >= 0:
            return (a + (b // 2)) // b
        return -((-a + (b // 2)) // b)
    xp = _xp.pick_arrs(a)
    a = xp.asarray(a)
    b = int(b)
    if b < 0:
        a = -a
        b = -b
    sign = xp.sign(a).astype(xp.int64)
    mag = (xp.abs(a).astype(xp.int64) + (b // 2)) // b
    return (mag * sign).astype(xp.int64)


# ---- 倒数单元 LUT ----
RECIP_LUT = np.zeros(1 << RECIP_LUT_INDEX_BITS, dtype=np.int64)
for _i in range(1 << RECIP_LUT_INDEX_BITS):
    _m_lo = (1 << (RECIP_MANTISSA_BITS - 1)) + (_i << (RECIP_MANTISSA_BITS - RECIP_LUT_INDEX_BITS - 1))
    _m_mid = _m_lo + (1 << (RECIP_MANTISSA_BITS - RECIP_LUT_INDEX_BITS - 2))
    _num = 1 << (RECIP_MANTISSA_BITS - 1 + RECIP_LUT_ENTRY_BITS)
    RECIP_LUT[_i] = _num // _m_mid


def _bit_length_pos(x, xp):
    """正 int64 的位长（= floor(log2(x)) + 1，x=0 时为 0），全整数。

    原来的 `np.floor(np.log2(x))` 走浮点；这里用 6 次条件右移代替，
    对正整数与浮点版结果逐位相同（对数只用来定位尾数，不是舍入点）。
    """
    m = xp.asarray(x, dtype=xp.int64).copy()
    n = xp.zeros(m.shape, dtype=xp.int64)
    for shift in (32, 16, 8, 4, 2, 1):
        big = m >> shift
        pos = big > 0
        n = n + xp.where(pos, xp.int64(shift), xp.int64(0))
        m = xp.where(pos, big, m)
    return n + (m > 0).astype(xp.int64)


def reciprocal(d, xp=None):
    scalar = np.isscalar(d)
    if xp is None:
        xp = _xp.pick_arrs(d)
    arr = xp.asarray(d)
    shape = arr.shape
    flat = xp.asarray(arr.reshape(-1), dtype=xp.int64).copy()
    r_out = xp.zeros(flat.shape, dtype=xp.int64)
    s_out = xp.ones(flat.shape, dtype=xp.int64)

    pos = flat > 0
    if bool(xp.any(pos)):
        dd = flat[pos]
        inrange = dd < (1 << RECIP_INPUT_MAX_BITS)
        pos_idx = xp.nonzero(pos)[0]
        valid_idx = pos_idx[inrange]
        dv = dd[inrange]
        if int(dv.size):
            bl = _bit_length_pos(dv, xp)
            # guard for dv=1 (log2=0) etc.
            bl = xp.where(dv <= 0, xp.int64(0), bl)
            e_pos = bl - 1
            shift_down = e_pos - (RECIP_MANTISSA_BITS - 1)

            m = xp.zeros(dv.shape, dtype=xp.int64)
            pos_shift = shift_down >= 0
            m[pos_shift] = dv[pos_shift] >> shift_down[pos_shift]
            neg = ~pos_shift
            m[neg] = dv[neg] << (-shift_down[neg])

            idx = (m >> (RECIP_MANTISSA_BITS - RECIP_LUT_INDEX_BITS - 1)) & ((1 << RECIP_LUT_INDEX_BITS) - 1)
            lut = (_xp.device_const(RECIP_LUT, "recip_lut", RECIP_LUT)
                   if xp is not np else RECIP_LUT)
            r = lut[idx].astype(xp.int64) << (RECIP_MANTISSA_BITS - RECIP_LUT_ENTRY_BITS)

            for _ in range(RECIP_NEWTON_ITERS):
                u = (m * r) >> (RECIP_MANTISSA_BITS - 1)
                factor = (1 << (RECIP_MANTISSA_BITS + 1)) - u
                r = (r * factor) >> RECIP_MANTISSA_BITS

            s = (2 * RECIP_MANTISSA_BITS - 1) + shift_down
            r_out[valid_idx] = r
            s_out[valid_idx] = s

    r_out = r_out.reshape(shape)
    s_out = s_out.reshape(shape)
    if scalar:
        return int(_xp.asnumpy(r_out).item()), int(_xp.asnumpy(s_out).item())
    return r_out, s_out


def view_transform(ctrl_world_q, view_q) -> np.ndarray:
    view = np.asarray(view_q, dtype=np.int64)
    if _xp.is_gpu() and isinstance(ctrl_world_q, _xp.cp.ndarray):
        # 整数精确求和 + 整数「半到偶」舍入，避免依赖浮点除法/rint 的设备差异。
        # 除以 2^12 是精确的二进制缩放，舍入规则与 np.rint 相同。
        c = ctrl_world_q.astype(_xp.cp.int64)
        v = _xp.cp.asarray(view, dtype=_xp.cp.int64)
        acc = (c[..., 0:1] * v[0:3, 0] + c[..., 1:2] * v[0:3, 1]
               + c[..., 2:3] * v[0:3, 2])
        q = _xp.cp.floor_divide(acc, 1 << VIEW_FRAC_BITS)
        r = acc - q * (1 << VIEW_FRAC_BITS)
        twice = 2 * r
        inc = (twice > (1 << VIEW_FRAC_BITS)) | (
            (twice == (1 << VIEW_FRAC_BITS)) & ((q & 1) == 1))
        out = q + inc.astype(_xp.cp.int64) + v[0:3, 3]
        return _xp.cp.ascontiguousarray(out, dtype=_xp.cp.int64)
    ctrl = np.asarray(ctrl_world_q, dtype=np.int64)
    acc = ctrl @ view[:3, :3].T
    out = np.rint(np.divide(acc.astype('f8'), np.array(1 << VIEW_FRAC_BITS, dtype='f8'))).astype(np.int64) + view[:3, 3]
    return np.asarray(out, dtype=np.int64)


def _ceil_log2_int(x: int) -> int:
    x = int(x)
    if x <= 1:
        return 0
    return (x - 1).bit_length()


def _l1_step_vec(pc):
    diff_u = np.abs(pc[:, 1:, :, :] - pc[:, :-1, :, :])
    du = diff_u.sum(axis=-1).reshape(pc.shape[0], -1).max(axis=1)
    diff_v = np.abs(pc[:, :, 1:, :] - pc[:, :, :-1, :])
    dv = diff_v.sum(axis=-1).reshape(pc.shape[0], -1).max(axis=1)
    return du, dv


def project(x_q, y_q, d_q, cam):
    scalar = np.isscalar(x_q) and np.isscalar(y_q) and np.isscalar(d_q)
    xp = _xp.pick_arrs(x_q, y_q, d_q)
    x = xp.asarray(x_q, dtype=xp.int64)
    y = xp.asarray(y_q, dtype=xp.int64)
    d = xp.asarray(d_q, dtype=xp.int64)

    b = xp.broadcast(x, y, d)
    x = xp.ascontiguousarray(xp.broadcast_to(x, b.shape), dtype=xp.int64)
    y = xp.ascontiguousarray(xp.broadcast_to(y, b.shape), dtype=xp.int64)
    d = xp.ascontiguousarray(xp.broadcast_to(d, b.shape), dtype=xp.int64)

    w = int(cam.width)
    h = int(cam.height)
    focal = int(cam.focal)
    near = int(cam.near)
    F = SUBPIXEL_BITS

    r, s = reciprocal(d)

    valid = (d > 0) & (d < (1 << RECIP_INPUT_MAX_BITS)) & (d > (near << 4))

    one_s = xp.ones_like(s, dtype=xp.int64)
    half_x = xp.left_shift(one_s, s - 1)
    denom = xp.left_shift(one_s, s)
    term_x_num = focal * x * (1 << F) * r
    term_y_num = focal * y * (1 << F) * r
    term_x = xp.floor_divide(term_x_num + half_x, denom)
    term_y = xp.floor_divide(term_y_num + half_x, denom)

    center_x = (w // 2) << F
    center_y = (h // 2) << F
    px_sub = center_x + term_x
    py_sub = center_y - term_y

    px = xp.floor_divide(px_sub, 1 << F)
    py = xp.floor_divide(py_sub, 1 << F)
    valid = valid & (px >= 0) & (px < w) & (py >= 0) & (py < h)

    if scalar:
        return (int(_xp.asnumpy(px_sub).item()), int(_xp.asnumpy(py_sub).item()),
                bool(_xp.asnumpy(valid).item()))
    return px_sub, py_sub, valid


def _project_ctrl_points(pc, scale, cam, return_depth_valid=False):
    """投影 16 个 Bézier 控制点到屏幕，返回 (px_grid, py_grid, valid_grid) 形状 (M,4,4)。

    valid_grid 同时含「深度可投影」与「落在画面内」两个条件，用于取样与密度估计。
    return_depth_valid=True 时额外返回 depth_valid（只有深度条件），面片是否可
    继续处理的判据（`crossing`）应该用它：控制点落在画面外不应整片丢弃，
    逐采样点剔除即可（见 `_estimate_k_batch`）。
    """
    xp = _xp.pick_arrs(pc)
    pc = xp.asarray(pc)
    if pc.ndim == 3:
        pc = pc[None, ...]
    M = pc.shape[0]
    xs = (pc[..., 0].reshape(-1) << 4).astype(xp.int64)
    ys = (pc[..., 1].reshape(-1) << 4).astype(xp.int64)
    ds = ((-pc[..., 2]).reshape(-1) << 4).astype(xp.int64)
    cam_p = CameraI(
        width=int(cam.width), height=int(cam.height), view=np.asarray(cam.view),
        focal=int(cam.focal), near=int(cam.near) * int(scale), rate=int(cam.rate),
    )
    px_sub, py_sub, valid = project(xs, ys, ds, cam_p)
    pxg = (_xp.asnumpy(px_sub).reshape(M, 4, 4) // (1 << SUBPIXEL_BITS)).astype(np.int64)
    pyg = (_xp.asnumpy(py_sub).reshape(M, 4, 4) // (1 << SUBPIXEL_BITS)).astype(np.int64)
    validg = np.asarray(_xp.asnumpy(valid)).reshape(M, 4, 4).astype(bool)
    if not return_depth_valid:
        return pxg, pyg, validg
    depth_valid = ((_xp.asnumpy(ds) > 0) & (_xp.asnumpy(ds) < (1 << RECIP_INPUT_MAX_BITS))
                   & (_xp.asnumpy(ds) > (int(cam_p.near) << 4))).reshape(M, 4, 4)
    return pxg, pyg, validg, depth_valid


def _polyline_lengths(pxg, pyg, validg):
    # 返回 (poly_u, poly_v): 每方向控制多边形折线长度（max 度量，像素）
    # u 方向：4 条水平链（固定 v 索引），取最大
    poly_u = 0
    for b in range(4):
        L = 0
        for a in range(3):
            if validg[a, b] and validg[a + 1, b]:
                L += max(abs(int(pxg[a + 1, b] - pxg[a, b])),
                         abs(int(pyg[a + 1, b] - pyg[a, b])))
        if L > poly_u:
            poly_u = L
    poly_v = 0
    for a in range(4):
        L = 0
        for b in range(3):
            if validg[a, b] and validg[a, b + 1]:
                L += max(abs(int(pxg[a, b + 1] - pxg[a, b])),
                         abs(int(pyg[a, b + 1] - pyg[a, b])))
        if L > poly_v:
            poly_v = L
    return int(poly_u), int(poly_v)


def _estimate_k_single(pc, scale, cam, max_k=None, mode=None, safety=None):
    """对单片 Bézier 控制点估计 ku,kv，返回 (ku,kv,visible,crossing,maxdu,maxdv)。"""
    if mode is None:
        mode = DENSITY_MODE_DEFAULT
    if safety is None:
        safety = DENSITY_SAFETY_DEFAULT
    pxg, pyg, validg, depth_validg = _project_ctrl_points(
        np.asarray(pc)[None, ...], scale, cam, return_depth_valid=True)
    pxg = pxg[0]; pyg = pyg[0]; validg = validg[0]
    depth_validg = depth_validg[0]

    # 可见性/包围盒用可投影控制点（可能在画面外两侧）；密度估计仍只用画面内的点。
    dpx = np.clip(pxg[depth_validg], -65536, 65536)
    dpy = np.clip(pyg[depth_validg], -65536, 65536)
    if dpx.size == 0:
        return 0, 0, False, True, 0, 0
    if int(dpx.max()) < 0 or int(dpx.min()) >= int(cam.width) or int(dpy.max()) < 0 or int(dpy.min()) >= int(cam.height):
        return 0, 0, False, False, 0, 0

    # 只有「控制点无法投影」才算 crossing（越过近/远平面）；落在画面外的控制点
    # 不丢弃整片，逐采样点的 valid 掩码会剔除。
    crossing = bool((~depth_validg).any())
    vpx = pxg[validg]
    vpy = pyg[validg]
    if vpx.size == 0:
        # 控制点全在画面外但包围盒跨过画面：巨片覆盖整个画面，按最粗细分画。
        return 0, 0, True, crossing, 0, 0

    def max_adj(axis):
        best = 0
        if axis == 0:
            for i in range(3):
                for j in range(4):
                    if validg[i, j] and validg[i + 1, j]:
                        dx = int(pxg[i + 1, j] - pxg[i, j])
                        dy = int(pyg[i + 1, j] - pyg[i, j])
                        d = max(abs(dx), abs(dy))
                        if d > best:
                            best = d
        else:
            for i in range(4):
                for j in range(3):
                    if validg[i, j] and validg[i, j + 1]:
                        dx = int(pxg[i, j + 1] - pxg[i, j])
                        dy = int(pyg[i, j + 1] - pyg[i, j])
                        d = max(abs(dx), abs(dy))
                        if d > best:
                            best = d
        return best

    maxdu = max_adj(0)
    maxdv = max_adj(1)
    poly_u, poly_v = _polyline_lengths(pxg, pyg, validg)
    bbox_u = int(vpx.max() - vpx.min()) if vpx.size else 0
    bbox_v = int(vpy.max() - vpy.min()) if vpy.size else 0

    rate = int(cam.rate)  # Q4
    rate_real_num = rate  # /16

    def ceil_req(length, saf):
        if length < 1:
            length = 1
        return (int(saf) * int(length) * int(rate) + 15) // 16

    if mode == "maxadj":
        req_u = ceil_req(maxdu, safety)
        req_v = ceil_req(maxdv, safety)
    elif mode == "polyline":
        req_u = ceil_req(poly_u, safety)
        req_v = ceil_req(poly_v, safety)
    elif mode == "bbox":
        req_u = ceil_req(bbox_u, safety)
        req_v = ceil_req(bbox_v, safety)
    elif mode == "min":
        r1u = ceil_req(maxdu, 3)
        r1v = ceil_req(maxdv, 3)
        r2u = ceil_req(poly_u, 1)
        r2v = ceil_req(poly_v, 1)
        req_u = min(r1u, r2u)
        req_v = min(r1v, r2v)
    else:
        req_u = ceil_req(maxdu, safety)
        req_v = ceil_req(maxdv, safety)

    if req_u < 1:
        req_u = 1
    if req_v < 1:
        req_v = 1

    ku = _ceil_log2_int(req_u)
    kv = _ceil_log2_int(req_v)
    if max_k is not None:
        ku = min(ku, int(max_k))
        kv = min(kv, int(max_k))
    return int(ku), int(kv), True, crossing, int(maxdu), int(maxdv)


def _ceil_log2_arr(x):
    x = np.asarray(x, dtype=np.int64).ravel()
    out = np.zeros(x.shape, dtype=np.int64)
    for i in range(x.size):
        v = int(x[i])
        if v <= 1:
            out[i] = 0
        else:
            out[i] = (v - 1).bit_length()
    return out.reshape(-1)


def _estimate_k_batch(pc, scale, cam, max_k=None, mode=None, safety=None):
    """向量化版本：pc (M,4,4,3) -> ku,kv,visible,crossing,maxdu,maxdv 数组。"""
    if mode is None:
        mode = DENSITY_MODE_DEFAULT
    if safety is None:
        safety = DENSITY_SAFETY_DEFAULT
    pc = np.asarray(pc)
    if pc.ndim == 3:
        pc = pc[None, ...]
    M = pc.shape[0]
    if M == 0:
        return (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=bool), np.zeros(0, dtype=bool),
                np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))
    pxg, pyg, validg, depth_validg = _project_ctrl_points(
        pc, scale, cam, return_depth_valid=True)  # (M,4,4)
    valid_flat = validg.reshape(M, -1)
    dvalid_flat = depth_validg.reshape(M, -1)
    visible = dvalid_flat.any(axis=1)
    # crossing 只表示「有控制点无法投影」（越过近平面/远平面），这种片确实要整片丢弃：
    # 它的参数域里有一部分在眼睛后面。控制点落在画面外不算 crossing —— 那只是
    # 被画面边裁掉，逐采样点的 valid 掩码会处理（旧实现在这里整片丢弃，导致紧取景
    # 下贴边的刘海/嘴唇整块消失）。
    crossing = (~dvalid_flat).any(axis=1)

    # 可见性用「可投影控制点」的屏幕包围盒判断，不用「落在画面内」的点：
    # 覆盖整个画面的巨片（控制点全在画面外两侧）也必须算可见。
    px_all = np.clip(pxg.reshape(M, -1), -65536, 65536)
    py_all = np.clip(pyg.reshape(M, -1), -65536, 65536)
    vis_px_min = np.where(dvalid_flat, px_all, np.inf).min(axis=1)
    vis_px_max = np.where(dvalid_flat, px_all, -np.inf).max(axis=1)
    vis_py_min = np.where(dvalid_flat, py_all, np.inf).min(axis=1)
    vis_py_max = np.where(dvalid_flat, py_all, -np.inf).max(axis=1)
    out_of_screen = ((vis_px_max < 0) | (vis_px_min >= int(cam.width))
                     | (vis_py_max < 0) | (vis_py_min >= int(cam.height)))
    visible = visible & (~out_of_screen)

    px_flat = pxg.reshape(M, -1)
    py_flat = pyg.reshape(M, -1)
    px_min = np.where(valid_flat, px_flat, np.inf).min(axis=1)
    px_max = np.where(valid_flat, px_flat, -np.inf).max(axis=1)
    py_min = np.where(valid_flat, py_flat, np.inf).min(axis=1)
    py_max = np.where(valid_flat, py_flat, -np.inf).max(axis=1)

    # max adjacent (u)
    valid_u = validg[:, 1:, :] & validg[:, :-1, :]  # (M,3,4)
    dx_u = pxg[:, 1:, :] - pxg[:, :-1, :]
    dy_u = pyg[:, 1:, :] - pyg[:, :-1, :]
    met_u = np.maximum(np.abs(dx_u), np.abs(dy_u))
    met_u = np.where(valid_u, met_u, 0)
    maxdu = met_u.reshape(M, -1).max(axis=1)
    # (v)
    valid_v = validg[:, :, 1:] & validg[:, :, :-1]  # (M,4,3)
    dx_v = pxg[:, :, 1:] - pxg[:, :, :-1]
    dy_v = pyg[:, :, 1:] - pyg[:, :, :-1]
    met_v = np.maximum(np.abs(dx_v), np.abs(dy_v))
    met_v = np.where(valid_v, met_v, 0)
    maxdv = met_v.reshape(M, -1).max(axis=1)

    # polyline lengths (u): max over 4 rows
    # 逐行累加的三重循环对 int64 来说是精确求和，改成沿轴求和逐位不变，
    # 但把每层 _estimate_k_batch 的 numpy 调用从约 160 次降到 8 次。
    dx_u = np.abs(pxg[:, 1:, :] - pxg[:, :-1, :])
    dy_u = np.abs(pyg[:, 1:, :] - pyg[:, :-1, :])
    met_u = np.where(validg[:, 1:, :] & validg[:, :-1, :],
                     np.maximum(dx_u, dy_u), 0)
    row_len_u = met_u.sum(axis=1)           # (M,4)
    poly_u = row_len_u.max(axis=1)
    dx_v = np.abs(pxg[:, :, 1:] - pxg[:, :, :-1])
    dy_v = np.abs(pyg[:, :, 1:] - pyg[:, :, :-1])
    met_v = np.where(validg[:, :, 1:] & validg[:, :, :-1],
                     np.maximum(dx_v, dy_v), 0)
    col_len_v = met_v.sum(axis=2)           # (M,4)
    poly_v = col_len_v.max(axis=1)

    bbox_u = np.where(np.isfinite(px_min), (px_max - px_min), 0).astype(np.int64)
    bbox_v = np.where(np.isfinite(py_min), (py_max - py_min), 0).astype(np.int64)

    rate = int(cam.rate)

    def ceil_req_arr(length_arr, saf):
        L = np.asarray(length_arr, dtype=np.int64)
        L = np.where(L < 1, 1, L)
        return (int(saf) * L * int(rate) + 15) // 16

    if mode == "maxadj":
        req_u = ceil_req_arr(maxdu, safety)
        req_v = ceil_req_arr(maxdv, safety)
    elif mode == "polyline":
        req_u = ceil_req_arr(poly_u, safety)
        req_v = ceil_req_arr(poly_v, safety)
    elif mode == "bbox":
        req_u = ceil_req_arr(bbox_u, safety)
        req_v = ceil_req_arr(bbox_v, safety)
    elif mode == "min":
        r1u = ceil_req_arr(maxdu, 3)
        r1v = ceil_req_arr(maxdv, 3)
        r2u = ceil_req_arr(poly_u, 1)
        r2v = ceil_req_arr(poly_v, 1)
        req_u = np.minimum(r1u, r2u)
        req_v = np.minimum(r1v, r2v)
    else:
        req_u = ceil_req_arr(maxdu, safety)
        req_v = ceil_req_arr(maxdv, safety)

    req_u = np.where(req_u < 1, 1, req_u)
    req_v = np.where(req_v < 1, 1, req_v)

    ku = _ceil_log2_arr(req_u)
    kv = _ceil_log2_arr(req_v)
    if max_k is not None:
        ku = np.minimum(ku, int(max_k))
        kv = np.minimum(kv, int(max_k))

    ku = np.where(visible, ku, 0)
    kv = np.where(visible, kv, 0)
    maxdu = np.where(visible, maxdu, 0)
    maxdv = np.where(visible, maxdv, 0)
    return ku.astype(np.int64), kv.astype(np.int64), visible.astype(bool), crossing.astype(bool), maxdu.astype(np.int64), maxdv.astype(np.int64)


def _estimate_lengths_batch(pc, scale, cam):
    """只算 `_estimate_k_batch` 里的 maxdu/maxdv/visible/crossing（fill 的密度估计用）。

    与 `_estimate_k_batch(..., mode="maxadj", safety=1)` 的这四个返回值逐位相同：
    控制点投影、可见性包围盒、相邻控制点 L∞ 间距的算法原样照抄，只是跳过
    与结果无关的折线长度、包围盒尺寸、所需幂次与 log2 表（每帧调用次数只有
    「层数」量级，但输入是显卡上的整批控制点）。
    """
    xp = _xp.pick_arrs(pc)
    pc = xp.asarray(pc)
    if pc.ndim == 3:
        pc = pc[None, ...]
    M = pc.shape[0]
    if M == 0:
        return (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=bool), np.zeros(0, dtype=bool))
    pxg, pyg, validg, depth_validg = _project_ctrl_points(
        pc, scale, cam, return_depth_valid=True)  # (M,4,4) numpy
    valid_flat = validg.reshape(M, -1)
    dvalid_flat = depth_validg.reshape(M, -1)
    visible = dvalid_flat.any(axis=1)
    crossing = (~dvalid_flat).any(axis=1)

    px_all = np.clip(pxg.reshape(M, -1), -65536, 65536)
    py_all = np.clip(pyg.reshape(M, -1), -65536, 65536)
    vis_px_min = np.where(dvalid_flat, px_all, np.inf).min(axis=1)
    vis_px_max = np.where(dvalid_flat, px_all, -np.inf).max(axis=1)
    vis_py_min = np.where(dvalid_flat, py_all, np.inf).min(axis=1)
    vis_py_max = np.where(dvalid_flat, py_all, -np.inf).max(axis=1)
    out_of_screen = ((vis_px_max < 0) | (vis_px_min >= int(cam.width))
                     | (vis_py_max < 0) | (vis_py_min >= int(cam.height)))
    visible = visible & (~out_of_screen)

    valid_u = validg[:, 1:, :] & validg[:, :-1, :]  # (M,3,4)
    dx_u = pxg[:, 1:, :] - pxg[:, :-1, :]
    dy_u = pyg[:, 1:, :] - pyg[:, :-1, :]
    met_u = np.maximum(np.abs(dx_u), np.abs(dy_u))
    met_u = np.where(valid_u, met_u, 0)
    maxdu = met_u.reshape(M, -1).max(axis=1)

    valid_v = validg[:, :, 1:] & validg[:, :, :-1]  # (M,4,3)
    dx_v = pxg[:, :, 1:] - pxg[:, :, :-1]
    dy_v = pyg[:, :, 1:] - pyg[:, :, :-1]
    met_v = np.maximum(np.abs(dx_v), np.abs(dy_v))
    met_v = np.where(valid_v, met_v, 0)
    maxdv = met_v.reshape(M, -1).max(axis=1)

    maxdu = np.where(visible, maxdu, 0)
    maxdv = np.where(visible, maxdv, 0)
    return (maxdu.astype(np.int64), maxdv.astype(np.int64),
            visible.astype(bool), crossing.astype(bool))


def choose_k(ctrl_view_q, index, cam, max_k=MAX_K):
    ctrl_view_q = np.asarray(ctrl_view_q, dtype=np.int64)
    index = np.asarray(index)
    N = index.shape[0]
    ku_arr = np.zeros(N, dtype=np.int64)
    kv_arr = np.zeros(N, dtype=np.int64)
    visible = np.zeros(N, dtype=bool)
    for n in range(N):
        pc = ctrl_view_q[index[n]]
        kku, kkv, vis, _, _, _ = _estimate_k_single(pc, 1, cam, max_k)
        ku_arr[n] = kku
        kv_arr[n] = kkv
        visible[n] = vis
    return ku_arr, kv_arr, visible


def _render_integer(ctrl_table, patch_index, basis, camera, max_k=MAX_K, order=None, k_cap=None, split_max_depth=None, density_mode=None, density_safety=None,
                    cull_backface=False, cull_hiz=None, hiz_block=8, hiz_batch=32,
                    hiz_mode="oracle", hiz_level="quad", hiz_buckets=64,
                    double_sided=None, flip=None, visibility=None, g_px=None,
                    dilate_q4=None, graze_q4=None, graze_ratio_q8=None,
                    fill_stitch=True, attr_map=None, disp_map=None,
                    disp_step_q16=None, disp_zero=128, alpha_map=None,
                    alpha_threshold=128, alpha_test=None,
                    normal_after_disp="keep",
                    disp_edge=None, color_map=None, **kwargs):
    # 别名与 cull 选项解析
    if "cull" in kwargs and kwargs["cull"] is not None:
        c = kwargs["cull"]
        if isinstance(c, dict):
            cull_backface = bool(c.get("backface", cull_backface))
            cull_hiz = bool(c.get("hiz", cull_hiz))
        elif isinstance(c, (tuple, list)):
            if len(c) > 0:
                cull_backface = bool(c[0])
            if len(c) > 1:
                cull_hiz = bool(c[1])
    if "backface" in kwargs:
        cull_backface = bool(kwargs["backface"])
    if "hiz" in kwargs:
        cull_hiz = bool(kwargs["hiz"])
    if "hiz_block" in kwargs:
        hiz_block = int(kwargs["hiz_block"])
    if "block" in kwargs:
        hiz_block = int(kwargs["block"])
    if "hiz_batch" in kwargs:
        hiz_batch = int(kwargs["hiz_batch"])
    if "hiz_batch_size" in kwargs:
        hiz_batch = int(kwargs["hiz_batch_size"])
    if "batch" in kwargs:
        hiz_batch = int(kwargs["batch"])
    if "batch_size" in kwargs:
        hiz_batch = int(kwargs["batch_size"])
    if visibility is None:
        visibility = kwargs.pop("vis", None)
    if visibility is None:
        visibility = globals().get("visibility", VISIBILITY_DEFAULT)
    if visibility not in ("point", "microquad"):
        raise ValueError("未知可见性方式 %r" % (visibility,))
    if cull_hiz is None:
        cull_hiz = (visibility == "microquad")
    if visibility == "microquad":
        return _render_microquad(
            ctrl_table, patch_index, basis, camera, g_px=g_px,
            dilate_q4=dilate_q4, graze_q4=graze_q4,
            graze_ratio_q8=graze_ratio_q8, fill_stitch=fill_stitch,
            order=order, attr_map=attr_map, disp_map=disp_map,
            disp_step_q16=disp_step_q16, disp_zero=disp_zero,
            alpha_map=alpha_map, alpha_threshold=alpha_threshold,
            alpha_test=alpha_test,
            normal_after_disp=normal_after_disp, disp_edge=disp_edge,
            color_map=color_map,
            cull_backface=cull_backface, cull_hiz=cull_hiz,
            hiz_block=hiz_block, hiz_batch=hiz_batch,
            hiz_mode=hiz_mode, hiz_level=hiz_level, hiz_buckets=hiz_buckets)

    # 点采样路径不支持颜色绑定：传了也忽略（参数模式的字不变）。
    color_map = None

    import gc as _gc
    _gc.collect()
    try:
        patch.required_bits.cache_clear()
    except Exception:
        pass
    if k_cap is None:
        k_cap = K_CAP
    if split_max_depth is None:
        split_max_depth = SPLIT_MAX_DEPTH
    if density_mode is None:
        density_mode = globals().get("density_mode", DENSITY_MODE_DEFAULT)
    if density_safety is None:
        density_safety = globals().get("density_safety", DENSITY_SAFETY_DEFAULT)
    ctrl_table = np.asarray(_xp.asnumpy(ctrl_table))
    patch_index = np.asarray(patch_index)
    cam = camera
    h = int(cam.height)
    w = int(cam.width)
    F = SUBPIXEL_BITS

    ctrl_view_q = view_transform(ctrl_table, np.asarray(cam.view))
    N = patch_index.shape[0]
    if order is None:
        proc_order = np.arange(N)
    else:
        proc_order = np.asarray(order).ravel()

    scale0 = BSPLINE_SCALE if basis == "bspline" else 1

    # per-patch estimates (batch)
    if basis == "bspline":
        pc_all = patch.bspline_to_bezier_int(ctrl_view_q[patch_index] * BSPLINE_SCALE)
        sc = BSPLINE_SCALE
    else:
        pc_all = np.asarray(ctrl_view_q[patch_index], dtype=np.int64).copy()
        sc = 1
    kku0_arr, kkv0_arr, vis_arr, cross_arr, maxdu0_arr, maxdv0_arr = _estimate_k_batch(pc_all, sc, cam, None, mode=density_mode, safety=density_safety)

    discarded = 0
    undersampled = 0
    ku_orig = np.zeros(N, dtype=np.int64)
    kv_orig = np.zeros(N, dtype=np.int64)
    ku_orig[:] = kku0_arr
    kv_orig[:] = kkv0_arr

    # adjacent power diff edges (rough)
    adj_diff = 0
    edge_map = {}
    for n in range(N):
        idxp = patch_index[n].reshape(4, 4)
        edges = {
            "u0": tuple(idxp[0, :].tolist()),
            "u1": tuple(idxp[-1, :].tolist()),
            "v0": tuple(idxp[:, 0].tolist()),
            "v1": tuple(idxp[:, -1].tolist()),
        }
        for side, key in edges.items():
            edge_map.setdefault(key, []).append((n, side))
    for key, lst in edge_map.items():
        for a in range(len(lst)):
            for b in range(a + 1, len(lst)):
                na, _ = lst[a]
                nb, _ = lst[b]
                if ku_orig[na] != ku_orig[nb] or kv_orig[na] != kv_orig[nb]:
                    adj_diff += 1

    bitwidth_splits = 0

    # adaptive per-subpatch splitting (hierarchical, vectorized per layer)
    ready = []
    sub_counter = {}
    for n in proc_order:
        if not bool(vis_arr[n]) or bool(cross_arr[n]):
            discarded += 1
            continue
        pc0 = np.asarray(pc_all[n], dtype=np.int64)
        pending = [(pc0, 0, 0, 0, 0)]
        patch_undersampled = False
        while pending:
            pcs_arr = np.stack([p[0] for p in pending], axis=0).astype(np.int64)
            ku_need, kv_need, vis_p, cross_p, maxdu_p, maxdv_p = _estimate_k_batch(
                pcs_arr, sc, cam, None, mode=density_mode, safety=density_safety)
            next_pending = []
            for i, (pc_i, su_i, sv_i, iu_i, iv_i) in enumerate(pending):
                if not bool(vis_p[i]) or bool(cross_p[i]):
                    discarded += 1
                    continue
                ku_i = int(ku_need[i]); kv_i = int(kv_need[i])
                cmin = pc_i.reshape(-1, 3).min(axis=0)
                cmax = pc_i.reshape(-1, 3).max(axis=0)
                origin = ((cmin + cmax) // 2).astype(np.int64)
                rel = pc_i - origin[None, None, :]
                max_abs_rel = int(max(abs(int(rel.max())), abs(int(rel.min())))) if rel.size else 0

                ku_sub = min(ku_i, int(k_cap))
                kv_sub = min(kv_i, int(k_cap))
                if max_k is not None:
                    ku_sub = min(ku_sub, int(max_k))
                    kv_sub = min(kv_sub, int(max_k))
                if ku_sub < 1:
                    ku_sub = 1
                if kv_sub < 1:
                    kv_sub = 1

                bw = patch.required_bits(max_abs_rel, ku_sub, kv_sub, "bezier") if (ku_sub > 0 and kv_sub > 0) else 0
                bw_exceed = bool(bw > DICER_REG_BITS)

                split_u_density = bool(ku_i > int(k_cap) and su_i < int(split_max_depth))
                split_v_density = bool(kv_i > int(k_cap) and sv_i < int(split_max_depth))

                depth_limited_density = bool((ku_i > int(k_cap) and su_i >= int(split_max_depth)) or
                                              (kv_i > int(k_cap) and sv_i >= int(split_max_depth)))
                if depth_limited_density:
                    patch_undersampled = True

                extra_bw = bool(bw_exceed and not (ku_i > int(k_cap) or kv_i > int(k_cap)))
                split_u_bw = False
                split_v_bw = False
                if extra_bw:
                    if su_i < int(split_max_depth):
                        split_u_bw = True
                    elif sv_i < int(split_max_depth):
                        split_v_bw = True
                if bw_exceed and split_u_density and not split_v_density and sv_i < int(split_max_depth):
                    split_v_bw = True
                if bw_exceed and split_v_density and not split_u_density and su_i < int(split_max_depth):
                    split_u_bw = True

                if bw_exceed and not (split_u_density or split_v_density or split_u_bw or split_v_bw):
                    if su_i >= int(split_max_depth) and sv_i >= int(split_max_depth):
                        patch_undersampled = True

                split_u = bool(split_u_density or split_u_bw)
                split_v = bool(split_v_density or split_v_bw)

                if extra_bw and (split_u_bw or split_v_bw):
                    bitwidth_splits += int(split_u_bw) + int(split_v_bw)
                if bw_exceed and split_u_density and split_v_bw:
                    bitwidth_splits += 1
                if bw_exceed and split_v_density and split_u_bw:
                    bitwidth_splits += 1

                if not (split_u or split_v):
                    sid = sub_counter.get(int(n), 0)
                    sub_counter[int(n)] = sid + 1
                    ready.append({
                        "orig_id": int(n),
                        "sub_id": int(sid),
                        "pc": pc_i.copy(),
                        "sc": int(sc),
                        "ku": int(ku_sub),
                        "kv": int(kv_sub),
                        "su": int(su_i),
                        "sv": int(sv_i),
                        "iu": int(iu_i),
                        "iv": int(iv_i),
                    })
                    continue

                cur = [(pc_i, int(su_i), int(sv_i), int(iu_i), int(iv_i))]
                if split_u:
                    nxt = []
                    for pc_c, su_c, sv_c, iu_c, iv_c in cur:
                        l, r = patch.split_bezier_ctrl(pc_c, 0)
                        nxt.append((np.asarray(l, dtype=np.int64), su_c + 1, sv_c, iu_c * 2, iv_c))
                        nxt.append((np.asarray(r, dtype=np.int64), su_c + 1, sv_c, iu_c * 2 + 1, iv_c))
                    cur = nxt
                if split_v:
                    nxt = []
                    for pc_c, su_c, sv_c, iu_c, iv_c in cur:
                        l, r = patch.split_bezier_ctrl(pc_c, 1)
                        nxt.append((np.asarray(l, dtype=np.int64), su_c, sv_c + 1, iu_c, iv_c * 2))
                        nxt.append((np.asarray(r, dtype=np.int64), su_c, sv_c + 1, iu_c, iv_c * 2 + 1))
                    cur = nxt
                for (pc_c, su_c, sv_c, iu_c, iv_c) in cur:
                    next_pending.append((pc_c, su_c, sv_c, iu_c, iv_c))
            pending = next_pending
        if patch_undersampled:
            undersampled += 1

    all_pix = []
    all_depth = []
    all_patch = []
    all_u = []
    all_v = []
    all_uq = []
    all_vq = []
    all_pxsub = []
    all_pysub = []
    all_orig = []
    all_sub = []
    all_du = []
    all_ku = []
    all_kv = []
    all_us = []
    all_vs = []
    all_dv = []
    all_fs_q = []

    max_bits = 0
    subpatches_total = 0
    ku_hist = {}
    ku_hist_list = [0] * (int(k_cap) + 1)
    kv_hist_list = [0] * (int(k_cap) + 1)

    ku_out_list = []
    kv_out_list = []

    # ---- 背面剔除（子片层级）----
    double_sided_arr = None
    if double_sided is not None:
        double_sided_arr = np.asarray(double_sided).ravel().astype(bool)

    def _is_double_sided(orig_id):
        if double_sided_arr is None:
            return True
        if orig_id >= double_sided_arr.shape[0]:
            return True
        return bool(double_sided_arr[orig_id])

    cull_backface_count = 0
    cull_backface_samples = 0
    ready_bf = []
    for inf in ready:
        do_cull = False
        if cull_backface and (not _is_double_sided(inf["orig_id"])):
            pc = inf["pc"]
            sc_inf = inf["sc"]
            pxg, pyg, validg = _project_ctrl_points(pc[None, ...], sc_inf, cam)
            pxg = pxg[0]; pyg = pyg[0]; validg = validg[0]
            if bool(validg.all()):
                crosses = []
                for i in range(3):
                    for j in range(3):
                        eu_x = int(pxg[i + 1, j] - pxg[i, j])
                        eu_y = int(pyg[i + 1, j] - pyg[i, j])
                        ev_x = int(pxg[i, j + 1] - pxg[i, j])
                        ev_y = int(pyg[i, j + 1] - pyg[i, j])
                        crosses.append(eu_x * ev_y - eu_y * ev_x)
                crosses = np.asarray(crosses, dtype=np.int64)
                flip_flag = False
                if flip is not None:
                    fa = np.asarray(flip).ravel()
                    if inf["orig_id"] < fa.shape[0]:
                        flip_flag = bool(fa[inf["orig_id"]])
                if flip_flag:
                    cond = bool(np.all(crosses < 0))
                else:
                    cond = bool(np.all(crosses > 0))
                if crosses.size > 0 and cond:
                    do_cull = True
        if do_cull:
            cull_backface_count += 1
            cull_backface_samples += ((1 << int(inf["ku"])) + 1) * ((1 << int(inf["kv"])) + 1)
        else:
            ready_bf.append(inf)
    ready = ready_bf

    # ---- Hi-Z 状态 ----
    B = int(hiz_block)
    if B < 1:
        B = 8
    bh = (h + B - 1) // B
    bw = (w + B - 1) // B
    hiz_count = np.zeros((bh, bw), dtype=np.int64)
    hiz_max = np.zeros((bh, bw), dtype=np.int64)
    pixel_covered = np.zeros(h * w, dtype=bool)
    hiz_culled_count = 0
    hiz_culled_samples = 0

    def _hiz_cull(inf):
        if not cull_hiz:
            return False
        pc = inf["pc"]
        sc_inf = inf["sc"]
        ku = int(inf["ku"])
        kv = int(inf["kv"])
        try:
            pxg, pyg, validg = _project_ctrl_points(pc[None, ...], sc_inf, cam)
        except Exception:
            return False
        pxg = pxg[0]; pyg = pyg[0]; validg = validg[0]
        if not bool(validg.any()):
            return False
        v = validg.reshape(-1)
        pxs = pxg.reshape(-1)[v]
        pys = pyg.reshape(-1)[v]
        if pxs.size == 0:
            return False
        min_px = int(pxs.min()) - 1
        max_px = int(pxs.max()) + 1
        min_py = int(pys.min()) - 1
        max_py = int(pys.max()) + 1
        min_px = max(0, min_px)
        max_px = min(w - 1, max_px)
        min_py = max(0, min_py)
        max_py = min(h - 1, max_py)
        if min_px > max_px or min_py > max_py:
            return False
        bmin_x = min_px // B
        bmax_x = max_px // B
        bmin_y = min_py // B
        bmax_y = max_py // B
        block_max = None
        for by in range(bmin_y, bmax_y + 1):
            for bx in range(bmin_x, bmax_x + 1):
                if hiz_count[by, bx] != B * B:
                    return False
                val = int(hiz_max[by, bx])
                if block_max is None or val > block_max:
                    block_max = val
        if block_max is None:
            return False
        max_z = int(pc.reshape(-1, 3)[:, 2].max())
        min_d_q = int((-max_z * 16) // sc_inf)
        if min_d_q > block_max:
            return True
        return False

    # ---- 切分（可按批） ----
    all_pix = []
    all_depth = []
    all_patch = []
    all_u = []
    all_v = []
    all_uq = []
    all_vq = []
    all_pxsub = []
    all_pysub = []
    all_orig = []
    all_sub = []
    all_du = []
    all_ku = []
    all_kv = []
    all_us = []
    all_vs = []
    all_dv = []
    all_fs_q = []

    max_bits = 0
    subpatches_total = 0
    ku_hist = {}
    ku_hist_list = [0] * (int(k_cap) + 1)
    kv_hist_list = [0] * (int(k_cap) + 1)
    ku_out_list = []
    kv_out_list = []

    def dice_infos(infos):
        nonlocal discarded, subpatches_total, max_bits, bitwidth_splits, ku_out_list, kv_out_list
        if not infos:
            return
        groups_by_k = {}
        for inf in infos:
            groups_by_k.setdefault((int(inf["ku"]), int(inf["kv"])), []).append(inf)

        for (ku_g, kv_g), infos_g in groups_by_k.items():
            pcs = np.stack([inf["pc"] for inf in infos_g], axis=0).astype(np.int64)
            sc = infos_g[0]["sc"]
            orig_ids = np.array([inf["orig_id"] for inf in infos_g], dtype=np.int64)
            sub_ids = np.array([inf.get("sub_id", 0) for inf in infos_g], dtype=np.int64)
            iu_segs = np.array([inf.get("iu", 0) for inf in infos_g], dtype=np.int64)
            iv_segs = np.array([inf.get("iv", 0) for inf in infos_g], dtype=np.int64)
            su_segs = np.array([inf.get("su", 0) for inf in infos_g], dtype=np.int64)
            sv_segs = np.array([inf.get("sv", 0) for inf in infos_g], dtype=np.int64)
            Msub = pcs.shape[0]
            subpatches_total += Msub

            cur = pcs
            cur_ids = orig_ids.copy()
            cur_sub_ids = sub_ids.copy()

            ku_arr_sub = np.array([inf["ku"] for inf in infos_g], dtype=np.int64)
            kv_arr_sub = np.array([inf["kv"] for inf in infos_g], dtype=np.int64)

            keep = np.ones(Msub, dtype=bool)
            ku_b, kv_b, vis_b, cross_b, _, _ = _estimate_k_batch(cur, sc, cam, None, mode=density_mode, safety=density_safety)
            keep = vis_b & (~cross_b)
            if not keep.any():
                discarded += int(Msub)
                continue
            cur = cur[keep]
            cur_ids = cur_ids[keep]
            cur_sub_ids = cur_sub_ids[keep]
            ku_arr_sub = ku_arr_sub[keep]
            kv_arr_sub = kv_arr_sub[keep]
            iu_segs = iu_segs[keep]
            iv_segs = iv_segs[keep]
            su_segs = su_segs[keep]
            sv_segs = sv_segs[keep]
            Msub = cur.shape[0]
            subpatches_total -= int((~keep).sum())

            sub_groups = {}
            for i in range(Msub):
                sub_groups.setdefault((int(ku_arr_sub[i]), int(kv_arr_sub[i])), []).append(i)

            for (ku_g2, kv_g2), idxs in sub_groups.items():
                idxs = np.asarray(idxs, dtype=np.int64)
                cur_g = cur[idxs]
                ids_g = cur_ids[idxs]
                sub_ids_g = cur_sub_ids[idxs]
                iu_g = iu_segs[idxs]
                iv_g = iv_segs[idxs]
                su_g = su_segs[idxs]
                sv_g = sv_segs[idxs]
                Mg = cur_g.shape[0]

                cmin = cur_g.reshape(cur_g.shape[0], -1, 3).min(axis=1)
                cmax = cur_g.reshape(cur_g.shape[0], -1, 3).max(axis=1)
                origin = ((cmin + cmax) // 2).astype(np.int64)
                rel = cur_g - origin[:, None, None, :]

                max_abs_rel = int(max(abs(int(rel.max())), abs(int(rel.min())))) if rel.size else 0
                bound = patch.required_bits(max_abs_rel, ku_g2, kv_g2, "bezier")
                if bound > max_bits:
                    max_bits = bound

                pts_i, du_i, dv_i = patch.dice_with_tangents(rel.astype(np.int64), ku_g2, kv_g2, basis="bezier")
                fs = patch.fd_scale(ku_g2, kv_g2)
                m_count, nv1, nu1, _ = pts_i.shape
                spp = nv1 * nu1
                pts_flat = pts_i.reshape(m_count, spp, 3).astype(np.int64)
                pts_flat = pts_flat + (origin[:, None, :] * int(fs)).astype(np.int64)
                du_flat_raw = du_i.reshape(m_count, spp, 3).astype(np.int64)
                dv_flat_raw = dv_i.reshape(m_count, spp, 3).astype(np.int64)

                patch_ids = np.repeat(ids_g, spp)
                sub_ids_flat = np.repeat(sub_ids_g, spp)

                vs_one = np.repeat(np.arange(nv1, dtype=np.int64), nu1)
                us_one = np.tile(np.arange(nu1, dtype=np.int64), nv1)
                vs_grid = np.tile(vs_one, m_count)
                us_grid = np.tile(us_one, m_count)

                iu_rep = np.repeat(iu_g.astype(np.int64), spp)
                iv_rep = np.repeat(iv_g.astype(np.int64), spp)
                su_rep = np.repeat(su_g.astype(np.int64), spp)
                sv_rep = np.repeat(sv_g.astype(np.int64), spp)
                nu_i = int(1 << int(ku_g2))
                nv_i = int(1 << int(kv_g2))
                u_num = iu_rep * nu_i + us_grid.astype(np.int64)
                u_den = (1 << su_rep) * nu_i
                v_num = iv_rep * nv_i + vs_grid.astype(np.int64)
                v_den = (1 << sv_rep) * nv_i
                u_q16 = (u_num * (1 << 16) + (u_den // 2)) // u_den
                v_q16 = (v_num * (1 << 16) + (v_den // 2)) // v_den
                u_q8 = np.clip((u_num * 256 + (u_den // 2)) // u_den, 0, 255).astype(np.int64)
                v_q8 = np.clip((v_num * 256 + (v_den // 2)) // v_den, 0, 255).astype(np.int64)

                x_raw = pts_flat[:, :, 0].ravel()
                y_raw = pts_flat[:, :, 1].ravel()
                z_raw = pts_flat[:, :, 2].ravel()

                fs_q = (fs >> 4) * sc
                if fs_q < 1:
                    fs_q = 1
                x_q = np.rint(np.divide(x_raw.astype('f8'), np.array(fs_q, dtype='f8'))).astype(np.int64)
                y_q = np.rint(np.divide(y_raw.astype('f8'), np.array(fs_q, dtype='f8'))).astype(np.int64)
                d_raw = -z_raw
                d_q = np.rint(np.divide(d_raw.astype('f8'), np.array(fs_q, dtype='f8'))).astype(np.int64)

                _ = su_rep
                _ = sv_rep

                px_sub, py_sub, valid = project(x_q, y_q, d_q, cam)

                px = np.floor_divide(px_sub, 1 << F)
                py = np.floor_divide(py_sub, 1 << F)

                discarded += int((~np.asarray(valid)).sum())

                vld = np.asarray(valid).astype(bool).ravel()
                all_pix.append((py * w + px)[vld])
                all_depth.append(d_q[vld])
                all_patch.append(patch_ids[vld])
                all_u.append(u_q8[vld])
                all_v.append(v_q8[vld])
                all_uq.append(u_q16[vld])
                all_vq.append(v_q16[vld])
                all_pxsub.append(np.asarray(px_sub)[vld])
                all_pysub.append(np.asarray(py_sub)[vld])
                all_orig.append(patch_ids[vld].copy())
                all_sub.append(sub_ids_flat[vld])
                all_du.append(du_flat_raw.reshape(-1, 3)[vld].copy())
                all_dv.append(dv_flat_raw.reshape(-1, 3)[vld].copy())
                all_us.append(us_grid[vld].copy())
                all_vs.append(vs_grid[vld].copy())
                all_ku.append(np.full(int(vld.sum()), int(ku_g2), dtype=np.int64))
                all_kv.append(np.full(int(vld.sum()), int(kv_g2), dtype=np.int64))
                all_fs_q.append(np.full(int(vld.sum()), int(fs_q), dtype=np.int64))

                if cull_hiz:
                    px_arr = np.asarray(px).ravel()
                    py_arr = np.asarray(py).ravel()
                    d_arr = np.asarray(d_q).ravel()
                    vld_arr = np.asarray(vld).ravel().astype(bool)
                    if bool(vld_arr.any()):
                        np.maximum.at(hiz_max, (py_arr[vld_arr] // B, px_arr[vld_arr] // B), d_arr[vld_arr])
                        pix_vld = py_arr[vld_arr] * w + px_arr[vld_arr]
                        uniq_pix, uniq_idx = np.unique(pix_vld, return_index=True)
                        newly = ~pixel_covered[uniq_pix]
                        if bool(newly.any()):
                            pixel_covered[uniq_pix[newly]] = True
                            by_new = py_arr[vld_arr][uniq_idx][newly] // B
                            bx_new = px_arr[vld_arr][uniq_idx][newly] // B
                            np.add.at(hiz_count, (by_new, bx_new), 1)

                ku_hist[f"{ku_g2},{kv_g2}"] = ku_hist.get(f"{ku_g2},{kv_g2}", 0) + m_count

                ku_hist_list[ku_g2] += Mg if ku_g2 <= k_cap else 0
                kv_hist_list[kv_g2] += Mg if kv_g2 <= k_cap else 0

                ku_out_list += [ku_g2] * Mg
                kv_out_list += [kv_g2] * Mg

    if cull_hiz:
        for _start in range(0, len(ready), max(1, int(hiz_batch))):
            _batch = ready[_start:_start + max(1, int(hiz_batch))]
            _kept = []
            for _inf in _batch:
                if _hiz_cull(_inf):
                    hiz_culled_count += 1
                    hiz_culled_samples += ((1 << int(_inf["ku"])) + 1) * ((1 << int(_inf["kv"])) + 1)
                else:
                    _kept.append(_inf)
            dice_infos(_kept)
    else:
        dice_infos(ready)

    # stats additions for culling
    cull_total = cull_backface_count + hiz_culled_count
    samples_saved = cull_backface_samples + hiz_culled_samples
    total_samples_est = (all_pix and sum(a.shape[0] for a in all_pix)) or 0
    total_samples_est = total_samples_est + samples_saved
    if total_samples_est > 0:
        saved_ratio_x100 = int(samples_saved * 100 // total_samples_est)
    else:
        saved_ratio_x100 = 0
    hiz_table_bits = int(bh * bw * 40) if cull_hiz else 0
    if all_pix:
        pix_arr = np.concatenate(all_pix).astype(np.int64)
        depth_arr = np.concatenate(all_depth).astype(np.int64)
        patch_arr = np.concatenate(all_patch).astype(np.int64)
        u_arr = np.concatenate(all_u).astype(np.int64)
        v_arr = np.concatenate(all_v).astype(np.int64)
        if all_uq:
            uq_arr = np.concatenate(all_uq).astype(np.int64)
            vq_arr = np.concatenate(all_vq).astype(np.int64)
        else:
            uq_arr = np.zeros(0, dtype=np.int64)
            vq_arr = np.zeros(0, dtype=np.int64)
        pxsub_arr = np.concatenate(all_pxsub).astype(np.int64)
        pysub_arr = np.concatenate(all_pysub).astype(np.int64)
        orig_arr = np.concatenate(all_orig).astype(np.int64)
        sub_arr = np.concatenate(all_sub).astype(np.int64)
        if all_du:
            du_arr = np.concatenate(all_du).astype(np.int64)
            dv_arr = np.concatenate(all_dv).astype(np.int64)
            fsq_arr = np.concatenate(all_fs_q).astype(np.int64)
            ku_arr_samples = np.concatenate(all_ku).astype(np.int64) if all_ku else np.zeros(0,dtype=np.int64)
            kv_arr_samples = np.concatenate(all_kv).astype(np.int64) if all_kv else np.zeros(0,dtype=np.int64)
            us_arr_samples = np.concatenate(all_us).astype(np.int64) if all_us else np.zeros(0,dtype=np.int64)
            vs_arr_samples = np.concatenate(all_vs).astype(np.int64) if all_vs else np.zeros(0,dtype=np.int64)
        else:
            du_arr = np.zeros((0, 3), dtype=np.int64)
            dv_arr = np.zeros((0, 3), dtype=np.int64)
            fsq_arr = np.zeros(0, dtype=np.int64)
    else:
        pix_arr = np.array([], dtype=np.int64)
        depth_arr = np.array([], dtype=np.int64)
        patch_arr = np.array([], dtype=np.int64)
        u_arr = np.array([], dtype=np.int64)
        v_arr = np.array([], dtype=np.int64)
        uq_arr = np.array([], dtype=np.int64)
        vq_arr = np.array([], dtype=np.int64)
        pxsub_arr = np.array([], dtype=np.int64)
        pysub_arr = np.array([], dtype=np.int64)
        orig_arr = np.array([], dtype=np.int64)
        sub_arr = np.array([], dtype=np.int64)
        du_arr = np.zeros((0, 3), dtype=np.int64)
        dv_arr = np.zeros((0, 3), dtype=np.int64)
        fsq_arr = np.array([], dtype=np.int64)
        ku_arr_samples = np.zeros(0, dtype=np.int64)
        kv_arr_samples = np.zeros(0, dtype=np.int64)
        us_arr_samples = np.zeros(0, dtype=np.int64)
        vs_arr_samples = np.zeros(0, dtype=np.int64)

    depth_flat = np.full(h * w, -1, dtype=np.int64)
    u_true_flat = np.zeros(h * w, dtype=np.int64)
    v_true_flat = np.zeros(h * w, dtype=np.int64)
    patch_flat = np.full(h * w, -1, dtype=np.int64)
    u_flat = np.full(h * w, -1, dtype=np.int64)
    v_flat = np.full(h * w, -1, dtype=np.int64)
    normal_flat = np.zeros((h * w, 3), dtype=np.int64)

    # 发射序号：patch 提交顺序 -> 子片遍历顺序 -> 行 v -> 列 u
    if pix_arr.size > 0:
        seq_arr = np.empty(pix_arr.shape[0], dtype=np.int64)
        order_seq = np.lexsort((u_arr, v_arr, sub_arr, orig_arr))
        seq_arr[order_seq] = np.arange(pix_arr.shape[0], dtype=np.int64)
    else:
        seq_arr = np.zeros(0, dtype=np.int64)

    if pix_arr.size > 0:
        sort_order = np.lexsort((seq_arr, depth_arr, pix_arr))
        pix_s = pix_arr[sort_order]
        depth_s = depth_arr[sort_order]
        patch_s = patch_arr[sort_order]
        u_s = u_arr[sort_order]
        v_s = v_arr[sort_order]
        uq_s = uq_arr[sort_order]
        vq_s = vq_arr[sort_order]
        sub_s = sub_arr[sort_order]
        du_s = du_arr[sort_order]
        dv_s = dv_arr[sort_order]
        ku_s = ku_arr_samples[sort_order] if ku_arr_samples.size else ku_arr_samples
        kv_s = kv_arr_samples[sort_order] if kv_arr_samples.size else kv_arr_samples
        us_s = us_arr_samples[sort_order] if us_arr_samples.size else us_arr_samples
        vs_s = vs_arr_samples[sort_order] if vs_arr_samples.size else vs_arr_samples
        fs_s = fsq_arr[sort_order]
        seq_s = seq_arr[sort_order]
        uniq, first = np.unique(pix_s, return_index=True)
        depth_flat[uniq] = depth_s[first]
        patch_flat[uniq] = patch_s[first]
        u_flat[uniq] = u_s[first]
        v_flat[uniq] = v_s[first]
        u_true_flat[uniq] = uq_s[first]
        v_true_flat[uniq] = vq_s[first]
        patch_win = patch_s[first].astype(np.int64)
        uq_win = uq_s[first]
        vq_win = vq_s[first]
        nv = np.zeros((uniq.shape[0], 3), dtype=np.int64)
        M6 = patch.BEZIER_M6
        for pid in np.unique(patch_win):
            msk = patch_win == pid
            if not msk.any():
                continue
            ctrl_p = ctrl_view_q[patch_index[int(pid)]]
            if basis == "bspline":
                pc = patch.bspline_to_bezier_int(ctrl_p * BSPLINE_SCALE)
            else:
                pc = np.asarray(ctrl_p, dtype=np.int64).copy()
            C = np.einsum("ia,abc,jb->ijc", M6, pc.astype('f8'), M6).astype('f8')  # (4,4,3)
            uqs = uq_win[msk]
            vqs = vq_win[msk]
            U = np.divide(uqs.astype('f8'), np.array(1 << 16, dtype='f8'))
            V = np.divide(vqs.astype('f8'), np.array(1 << 16, dtype='f8'))
            M = U.shape[0]
            # unique v for B_i(v)
            uniqV, invV = np.unique(vqs, return_inverse=True)
            Vu = np.divide(uniqV.astype('f8'), np.array(1 << 16, dtype='f8'))
            # B_i(v) = sum_j i*C[i,j]*v^j  (i=1..3)
            B1 = np.zeros((uniqV.shape[0], 3), dtype='f8')
            B2 = np.zeros((uniqV.shape[0], 3), dtype='f8')
            B3 = np.zeros((uniqV.shape[0], 3), dtype='f8')
            for j in range(4):
                B1 = B1 + (1 * C[1, j])[None, :] * (Vu ** j)[:, None]
                B2 = B2 + (2 * C[2, j])[None, :] * (Vu ** j)[:, None]
                B3 = B3 + (3 * C[3, j])[None, :] * (Vu ** j)[:, None]
            # du = B1(v) + u*B2(v) + u^2*B3(v)
            du = B1[invV] + U[:, None] * B2[invV] + (U * U)[:, None] * B3[invV]

            # unique u for A_j(u)
            uniqU, invU = np.unique(uqs, return_inverse=True)
            Uu = np.divide(uniqU.astype('f8'), np.array(1 << 16, dtype='f8'))
            A1 = np.zeros((uniqU.shape[0], 3), dtype='f8')
            A2 = np.zeros((uniqU.shape[0], 3), dtype='f8')
            A3 = np.zeros((uniqU.shape[0], 3), dtype='f8')
            for i in range(4):
                A1 = A1 + (1 * C[i, 1])[None, :] * (Uu ** i)[:, None]
                A2 = A2 + (2 * C[i, 2])[None, :] * (Uu ** i)[:, None]
                A3 = A3 + (3 * C[i, 3])[None, :] * (Uu ** i)[:, None]
            # dv = A1(u) + v*A2(u) + v^2*A3(u)
            dv = A1[invU] + V[:, None] * A2[invU] + (V * V)[:, None] * A3[invU]

            cross = np.cross(du, dv)
            mag = np.sqrt(np.sum(cross * cross, axis=1, keepdims=True))
            mag = np.where(mag == 0, np.array(1, dtype='f8'), mag)
            nrm = np.divide(cross, mag)
            nv[msk, :] = np.rint(np.multiply(nrm, (1 << 14))).astype(np.int64)
        normal_flat[uniq, :] = nv.astype(np.int64)

    covered = depth_flat != -1
    color_flat = np.zeros((h * w, 3), dtype=np.uint8)
    if bool(covered.any()):
        ds = depth_flat[depth_flat != -1]
        dmin = int(ds.min())
        dmax = int(ds.max())
        span = dmax - dmin
        if span <= 0:
            span = 1
        nz = depth_flat != -1
        vals = 255 - ((depth_flat[nz] - dmin) * 255) // span
        color_flat[nz, 0] = vals.astype(np.uint8)
        color_flat[nz, 1] = vals.astype(np.uint8)
        color_flat[nz, 2] = vals.astype(np.uint8)
    color = color_flat.reshape(h, w, 3)

    n_covered = int(covered.sum())
    n_samples = int(pix_arr.size)
    if n_covered > 0:
        spcp_x100 = (n_samples * 100) // n_covered
    else:
        spcp_x100 = 0

    ku_arr_out = np.asarray(ku_out_list, dtype=np.int64) if ku_out_list else np.zeros(0, dtype=np.int64)
    kv_arr_out = np.asarray(kv_out_list, dtype=np.int64) if kv_out_list else np.zeros(0, dtype=np.int64)
    visible_out = np.ones(len(ku_out_list), dtype=bool)

    stats = {
        "patches": int(N),
        "patches_visible": int((vis_arr & (~cross_arr)).sum()) if vis_arr.size else 0,
        "subpatches": int(subpatches_total),
        "samples": n_samples,
        "covered_pixels": n_covered,
        "samples_per_covered_pixel_x100": spcp_x100,
        "dicer_bits": int(max_bits),
        "k_max": int(max([max(ku_out_list + [0]), max(kv_out_list + [0])])) if (ku_out_list or kv_out_list) else 0,
        "discarded": int(discarded),
        "adjacent_power_diff_edges": int(adj_diff),
        "hole_pixels_from_power_diff_edges": 0,
        "bitwidth_splits": int(bitwidth_splits),
        "max_split_edge_deviation_px": 0,
        "k_histogram": ku_hist,
        "ku_histogram": ku_hist_list,
        "kv_histogram": kv_hist_list,
        "undersampled_patches": int(undersampled),
        "backface_culled_subpatches": int(cull_backface_count),
        "hiz_culled_subpatches": int(hiz_culled_count),
        "culled_subpatches": int(cull_backface_count + hiz_culled_count),
        "backface_culled_samples": int(cull_backface_samples),
        "hiz_culled_samples": int(hiz_culled_samples),
        "culled_samples": int(cull_backface_samples + hiz_culled_samples),
        "samples_saved_ratio_x100": int(saved_ratio_x100),
        "hiz_table_bits": int(hiz_table_bits),
    }

    # 发射顺序排序后的采样记录
    if pix_arr.size > 0:
        so = np.argsort(seq_arr)
        sample_px = np.zeros((len(pix_arr), 2), dtype=np.int64)
        sample_px[:, 0] = pxsub_arr[so]
        sample_px[:, 1] = pysub_arr[so]
        sample_pixel_arr = (np.floor_divide(pysub_arr[so], 1 << SUBPIXEL_BITS) * w +
                            np.floor_divide(pxsub_arr[so], 1 << SUBPIXEL_BITS)).astype(np.int64)
        sample_depth_arr = depth_arr[so].copy()
        sample_patch_arr = patch_arr[so].copy() if False else orig_arr[so].copy()
        sample_u_arr = uq_arr[so].copy()
        sample_v_arr = vq_arr[so].copy()
        # (no sample_normal)
        sample_seq_arr = seq_arr[so].copy()
    else:
        sample_px = np.zeros((0, 2), dtype=np.int64)
        sample_pixel_arr = np.zeros(0, dtype=np.int64)
        sample_depth_arr = np.zeros(0, dtype=np.int64)
        sample_patch_arr = np.zeros(0, dtype=np.int64)
        sample_u_arr = np.zeros(0, dtype=np.int64)
        sample_v_arr = np.zeros(0, dtype=np.int64)
        pass
        sample_seq_arr = np.zeros(0, dtype=np.int64)

    normal_img = normal_flat.reshape(h, w, 3).astype(np.int64)

    # G-buffer 打包（64 位）
    gbuffer_flat = _pack_gbuffer(
        depth_flat, normal_flat, patch_flat, u_flat, v_flat, h, w,
    )
    gbuffer_img = gbuffer_flat.reshape(h, w).astype(np.uint64)

    # 材质编号（当前全部 0）
    material_img = np.zeros((h, w), dtype=np.uint8)

    # 延迟着色
    color_flat = _shade_flat(normal_flat, h, w, (depth_flat != -1))
    color = color_flat.reshape(h, w, 3).astype(np.uint8)

    import gc as _gc
    _gc.collect()
    import gc as _gc2
    _gc2.collect()
    return GoldenFrame(
        color=color,
        depth=depth_flat.reshape(h, w),
        patch_id=patch_flat.reshape(h, w),
        u=u_flat.reshape(h, w),
        v=v_flat.reshape(h, w),
        normal=normal_img,
        gbuffer=gbuffer_img,
        material=material_img,
        stats=stats,
        ku=ku_arr_out,
        kv=kv_arr_out,
        visible=visible_out,
        sample_px=sample_px,
        sample_pixel=sample_pixel_arr,
        sample_depth=sample_depth_arr,
        sample_patch=sample_patch_arr,
        sample_u=sample_u_arr,
        sample_v=sample_v_arr,
        sample_seq=sample_seq_arr,
        u_true=u_true_flat.reshape(h, w),
        v_true=v_true_flat.reshape(h, w),
    )


def depth_bucket_ids(ctrl_table, patch_index, camera, buckets: int = 64):
    """每片的深度桶（最近深度 = 控制点最大 -z 的等宽量化）。与 depth_bucket_order 同源。"""
    ctrl = np.asarray(ctrl_table, dtype=np.int64)
    idx = np.asarray(patch_index)
    view = view_transform(ctrl, np.asarray(camera.view))
    z = -view[idx].reshape(idx.shape[0], -1, 3)[..., 2]
    if z.size == 0:
        return np.zeros(0, dtype=np.int64)
    dmin = z.max(axis=1)
    lo = max(int(dmin.min()), 1)
    hi = max(int(dmin.max()), lo + 1)
    nb = max(int(buckets), 1)
    step = max((hi - lo + nb - 1) // nb, 1)
    return ((dmin - lo) // step).astype(np.int64)


def depth_bucket_order(ctrl_table, patch_index, camera, buckets: int = 64):
    """按（最近深度桶, 面片号）排序的面片提交顺序（M1.8，整数、确定）。

    最近深度 = 该片视图空间控制点的最大 -z（Q12）。深度按 64（或 256）个等宽桶量化，
    **同桶按面片号升序**——于是即使多个面片深度相同，提交顺序也是确定的，
    金模型与 RTL 只要用同一个桶数就逐位一致。分桶可以在面片设置阶段用
    一次计数排序（O(N+桶数)）实现，不需要比较器网络。
    """
    ctrl = np.asarray(ctrl_table, dtype=np.int64)
    idx = np.asarray(patch_index)
    view = view_transform(ctrl, np.asarray(camera.view))
    z = -view[idx].reshape(idx.shape[0], -1, 3)[..., 2]
    if z.size == 0:
        return np.zeros(0, dtype=np.int64)
    dmin = z.max(axis=1)
    lo = max(int(dmin.min()), 1)
    hi = max(int(dmin.max()), lo + 1)
    nb = max(int(buckets), 1)
    step = max((hi - lo + nb - 1) // nb, 1)
    b = (dmin - lo) // step
    n = idx.shape[0]
    return np.lexsort((np.arange(n, dtype=np.int64), b)).astype(np.int64)


def frame_cycles(stats, normal_mode: str = "interp", culled_quad_cost: int = 0):
    """一帧的周期模型（M1.9 定稿；整数）。

    周期 = 顶点 × 1 + (四边形 + 缝合四边形) × 12 + 写入 × (2 或 1)
    被 Hi-Z 剔除的四边形按 `culled_quad_cost` 计（默认 0 = 完全免费；保守建议 2 拍：
    包围盒/深度比较的流水线占用，见 m1_9 结果文档第 2d 节）。
    normal_mode="flat" 时写入按 1 拍/像素（法线取最近角点，不做插值+归一化）。

    这是旧的纸面模型（不含前端属主复制、Hi-Z、多路队列与贴图装载）；按 RTL
    实测定标的帧时间估算见 `sru.core.cycle_model.estimate`。
    """
    v = int(stats.get("samples", stats.get("vertices", 0)))
    q = int(stats.get("quads", 0)) + int(stats.get("seam_quads", 0))
    w = int(stats.get("writes", 0))
    pix = 1 if normal_mode == "flat" else 2
    culled = int(stats.get("hiz_culled_quads", 0))
    return int(v + 12 * q + pix * w + int(culled_quad_cost) * culled)


def _render_microquad(ctrl_table, patch_index, basis, camera, g_px=None,
                      dilate_q4=None, graze_q4=None, graze_ratio_q8=None,
                      fill_stitch=True, order=None, attr_map=None,
                      chord_px=None, cull_backface=False, cull_hiz=False,
                      hiz_block=8, hiz_batch=32, disp_map=None,
                      disp_step_q16=None, disp_zero=128, alpha_map=None,
                      alpha_threshold=128, alpha_test=None,
                      normal_after_disp="keep",
                      disp_edge=None, color_map=None,
                      hiz_mode="oracle", hiz_level="quad", hiz_buckets=64):
    """可见性一级 = 微四边形填充 + 缝合（M1.8）。

    g_px 目标切分间距（像素，默认 4）；dilate_q4 整体外扩（Q4，默认 0）；
    graze_q4 / graze_ratio_q8 只对细窄四边形外扩（默认关）；fill_stitch 是否缝合
    （默认开）；attr_map 可选的逐面片参数域标量场 (P,S,S)，在四边形内插值后
    `< 0` 的像素不写入（裁剪距离的接口）。
    color_map 给定时走**颜色模式**：填充阶段按片段 (patch_id, u8, v8) 采样 RGB565
    写进 G-buffer 低 16 位（`fill.prepare(color_map=...)`），帧的 `color_bound=True`。

    返回的 GoldenFrame 与点采样方式同构：depth/patch_id/u/v/normal/gbuffer/color
    来自 `sru.core.fill`；u_true/v_true 取插值后的 u/v（像素中心处的参数）；
    sample_pixel 是发射顺序的写入像素流（M1.5 的命中率统计用）。
    """
    from . import fill as _fill
    if g_px is None:
        g_px = globals().get("microquad_g_px", MICROQUAD_G_PX_DEFAULT)
    g_q4 = int(g_px) * 16 if isinstance(g_px, int) else int(round(g_px * 16))
    if g_q4 < 1:
        raise ValueError("g_px 必须 > 0")
    if dilate_q4 is None:
        dilate_q4 = MICROQUAD_DILATE_Q4_DEFAULT
    if graze_q4 is None:
        graze_q4 = MICROQUAD_GRAZE_Q4_DEFAULT
    if graze_ratio_q8 is None:
        graze_ratio_q8 = MICROQUAD_GRAZE_RATIO_Q8_DEFAULT

    chord_q4 = 0
    if chord_px is not None and chord_px > 0:
        chord_q4 = int(round(chord_px * 16)) if not isinstance(chord_px, int) else chord_px * 16
    prep = _fill.prepare(ctrl_table, patch_index, basis, camera,
                         _fill.density_from_g(g_q4, chord_q4), order=order,
                         attr_map=attr_map, disp_map=disp_map,
                         disp_step_q16=disp_step_q16, disp_zero=int(disp_zero),
                         alpha_map=alpha_map,
                         alpha_threshold=int(alpha_threshold),
                         alpha_test=alpha_test,
                         normal_after_disp=normal_after_disp,
                         disp_edge=disp_edge, color_map=color_map)
    stitch_info = {}
    if fill_stitch:
        stitch_info = _fill.stitch_prepared(prep)
    frame = _fill.render_prepared(prep, rule="exact_interp",
                                  normal_mode="interp",
                                  dilate_q4=int(dilate_q4),
                                  grazing_q4=int(graze_q4),
                                  grazing_ratio_q8=int(graze_ratio_q8),
                                  clip=(attr_map is not None or alpha_map is not None),
                                  hiz_block=(int(hiz_block) if cull_hiz else 0),
                                  hiz_mode=str(hiz_mode), hiz_level=str(hiz_level),
                                  hiz_buckets=int(hiz_buckets))
    h, w = int(camera.height), int(camera.width)
    stats = dict(frame.stats)
    stats.update({
        "visibility": "microquad",
        "fill_rule": "exact_interp",
        "g_px_x100": (int(g_q4) * 100) // 16,
        "g_q4": int(g_q4),
        "dilate_q4": int(dilate_q4),
        "graze_q4": int(graze_q4),
        "graze_ratio_q8": int(graze_ratio_q8),
        "stitched": bool(fill_stitch),
        "samples": int(prep.n_vertices),
        "samples_per_covered_pixel_x100": int(
            stats.get("vertices_per_covered_pixel_x100", 0)),
        "patches": int(np.asarray(prep.accepted).size),
        "patches_visible": int(np.asarray(prep.accepted).sum()),
        "discarded": int(prep.stats.get("discarded", 0)),
        "adjacent_power_diff_edges": int(prep.stats.get(
            "adjacent_power_diff_edges", 0)),
        "bitwidth_splits": 0,
        "max_split_edge_deviation_px": 0,
        "seam_triangles": int(stitch_info.get("triangles", 0)),
        "seam_interfaces": int(stitch_info.get("interfaces", 0)),
        "backface_culled_subpatches": 0,
        "hiz_culled_subpatches": 0,
        "culled_subpatches": 0,
        "culled_samples": 0,
        "samples_saved_ratio_x100": 0,
        "hiz_table_bits": 0,
    })
    u_true = frame.u_q16 if frame.u_q16 is not None else np.zeros((h, w), dtype=np.int64)
    v_true = frame.v_q16 if frame.v_q16 is not None else np.zeros((h, w), dtype=np.int64)
    emit = np.asarray(getattr(frame, "emit_pixels", np.zeros(0)), dtype=np.int64)
    # M1.5 口径的同像素连续命中统计（微面元的写入流）
    from . import zbuffer as _zb
    hits = _zb.pixel_hit_stats(emit)
    # 命中率是给报告用的统计量（测试对照），用 Q16 定点存，避免在 golden 里引入浮点
    stats["hit_rate_lag1_q16"] = int(hits["hit_rate_lag1"] * 65536)
    stats["hit_rate_lag2_q16"] = int(hits["hit_rate_lag2"] * 65536)
    stats["hit_rate_lag8_q16"] = int(hits["hit_rate_lag8"] * 65536)
    stats["longest_run"] = int(hits["longest_run"])
    return GoldenFrame(
        color=np.asarray(frame.color, dtype=np.uint8),
        depth=np.asarray(frame.depth, dtype=np.int64),
        patch_id=np.asarray(frame.patch_id, dtype=np.int64),
        u=np.asarray(frame.u_q16, dtype=np.int64),
        v=np.asarray(frame.v_q16, dtype=np.int64),
        normal=np.asarray(frame.normal, dtype=np.int64),
        gbuffer=np.asarray(frame.gbuffer, dtype=np.uint64),
        material=np.zeros((h, w), dtype=np.uint8),
        stats=stats,
        u_true=np.asarray(u_true, dtype=np.int64),
        v_true=np.asarray(v_true, dtype=np.int64),
        sample_pixel=emit,
        color_bound=bool(getattr(frame, "color_bound", False)),
    )


def render(ctrl_table, patch_index, basis, camera, max_k=MAX_K, order=None, k_cap=None, split_max_depth=None, density_mode=None, density_safety=None,
          cull_backface=False, cull_hiz=None, hiz_block=8, hiz_batch=32,
          double_sided=None, flip=None, visibility=None, g_px=None,
          dilate_q4=None, graze_q4=None, graze_ratio_q8=None, fill_stitch=True,
          attr_map=None, chord_px=None, disp_map=None, disp_step_q16=None,
          disp_zero=128, alpha_map=None, alpha_threshold=128, alpha_test=None,
          normal_after_disp="keep", disp_edge=None, color_map=None, **kwargs):
    return _render_integer(ctrl_table, patch_index, basis, camera, max_k=max_k, order=order, k_cap=k_cap, split_max_depth=split_max_depth,
                           density_mode=density_mode, density_safety=density_safety,
                           cull_backface=cull_backface, cull_hiz=cull_hiz, hiz_block=hiz_block, hiz_batch=hiz_batch,
                           double_sided=double_sided, flip=flip,
                           visibility=visibility, g_px=g_px, dilate_q4=dilate_q4,
                           graze_q4=graze_q4, graze_ratio_q8=graze_ratio_q8,
                           fill_stitch=fill_stitch, attr_map=attr_map,
                           chord_px=chord_px, disp_map=disp_map,
                           disp_step_q16=disp_step_q16, disp_zero=disp_zero,
                           alpha_map=alpha_map, alpha_threshold=alpha_threshold,
                           alpha_test=alpha_test,
                           normal_after_disp=normal_after_disp, disp_edge=disp_edge,
                           color_map=color_map,
                           **kwargs)
# ---- M2.4 模板设置（控制笼 -> 每片 16 个 Bézier 控制点） ----

_TERMS_CACHE: dict = {}
_TERMS_CACHE_MAX = 4


def build_stencil_terms(patch_neighbors, patch_row_template, patch_row_local,
                        stencil_weights):
    """把（邻域索引、行模板、行局部索引）整理成向量化数组。

    返回 (term_idx (P,16,K), term_w (P,16,K), K)：
    - term_idx 是每个 Bézier 控制点第 j 项对应的全局笼顶点索引；
    - term_w 是 Q14 整数权重；
    - 不足 K 的位置权重为 0、索引为 0。
    本函数只做整数整理，不含浮点。

    结果只取决于资产里的这四张模板表（与相机、控制点无关），所以按这四个
    对象的身份缓存：一帧一次的 0.83 s 整理降到 0。缓存同时持有这四个对象，
    并且逐个校验身份，避免 id 被回收复用后误命中。
    """
    key = (id(patch_neighbors), id(patch_row_template), id(patch_row_local),
           id(stencil_weights))
    hit = _TERMS_CACHE.get(key)
    if (hit is not None and hit[0] is patch_neighbors
            and hit[1] is patch_row_template and hit[2] is patch_row_local
            and hit[3] is stencil_weights):
        return hit[4], hit[5], hit[6]
    P = int(np.asarray(patch_row_template).shape[0])
    Kmax = 0
    for rows in patch_row_local:
        for a in rows:
            Kmax = max(Kmax, int(len(a)))
    term_idx = np.zeros((P, 16, Kmax), dtype=np.int64)
    term_w = np.zeros((P, 16, Kmax), dtype=np.int64)
    for p in range(P):
        neigh = np.asarray(patch_neighbors[p], dtype=np.int64).reshape(-1)
        for k in range(16):
            rid = int(patch_row_template[p, k])
            loc = np.asarray(patch_row_local[p][k], dtype=np.int64).reshape(-1)
            w = np.asarray(stencil_weights[rid], dtype=np.int64).reshape(-1)
            n = int(min(len(loc), len(w)))
            if n:
                term_idx[p, k, :n] = neigh[loc[:n]]
                term_w[p, k, :n] = w[:n]
    if len(_TERMS_CACHE) >= _TERMS_CACHE_MAX:
        _TERMS_CACHE.pop(next(iter(_TERMS_CACHE)))
    _TERMS_CACHE[key] = (patch_neighbors, patch_row_template, patch_row_local,
                         stencil_weights, term_idx, term_w, int(Kmax))
    return term_idx, term_w, int(Kmax)


def apply_stencils(ctrl_q, term_idx, term_w, frac_bits=14):
    """定点模板：笼顶点 Q12 -> 每片 16 个 Q12 Bézier 控制点。

    乘加用 int64 精确求和，最后只做一次 round_div(2^frac_bits)。
    GPU 后端时模板表只上传一次、结果留在显卡上（下一步的视图变换与
    控制点 gather 直接在卡上做）。
    """
    if not _xp.is_gpu():
        ctrl_q = np.asarray(ctrl_q, dtype=np.int64)
        vals = ctrl_q[np.asarray(term_idx, dtype=np.int64)]  # (P,16,K,3)
        acc = (vals * np.asarray(term_w, dtype=np.int64)[..., None]).sum(axis=2)
        return round_div(acc, 1 << int(frac_bits))
    cp = _xp.cp
    ti = _xp.device_const(term_idx, "stencil_idx", np.asarray(term_idx, dtype=np.int64))
    tw = _xp.device_const(term_w, "stencil_w", np.asarray(term_w, dtype=np.int64))
    vals = cp.asarray(ctrl_q, dtype=cp.int64)[ti]  # (P,16,K,3)
    acc = (vals * tw[..., None]).sum(axis=2)
    return cp.ascontiguousarray(round_div(acc, 1 << int(frac_bits)))


def render_stencil(ctrl_q, patch_neighbors, patch_row_template, patch_row_local,
                   stencil_weights, camera, stencil_frac_bits=14,
                   max_k=MAX_K, order=None, k_cap=None, split_max_depth=None,
                   density_mode=None, density_safety=None,
                   cull_backface=False, cull_hiz=None, hiz_block=8, hiz_batch=32,
                   double_sided=None, flip=None, visibility=None, g_px=None,
                   dilate_q4=None, graze_q4=None, graze_ratio_q8=None,
                   fill_stitch=True, attr_map=None, chord_px=None,
                   disp_map=None, disp_step_q16=None, disp_zero=128,
                   alpha_map=None, alpha_threshold=128, alpha_test=None,
                   normal_after_disp="keep", disp_edge=None, color_map=None,
                   **kwargs):
    """M2.4：模板设置 -> 现有的拆分/切分/投影/z-buffer/法线/G-buffer。"""
    term_idx, term_w, Kmax = build_stencil_terms(
        patch_neighbors, patch_row_template, patch_row_local, stencil_weights)
    C = apply_stencils(ctrl_q, term_idx, term_w, frac_bits=stencil_frac_bits)
    P = int(C.shape[0])
    index = np.arange(P * 16, dtype=np.int64).reshape(P, 4, 4)
    frame = _render_integer(C.reshape(P * 16, 3), index, "bezier", camera, max_k=max_k, order=order,
                            k_cap=k_cap, split_max_depth=split_max_depth,
                            density_mode=density_mode, density_safety=density_safety,
                            cull_backface=cull_backface, cull_hiz=cull_hiz,
                            hiz_block=hiz_block, hiz_batch=hiz_batch,
                            double_sided=double_sided, flip=flip,
                            visibility=visibility, g_px=g_px, dilate_q4=dilate_q4,
                            graze_q4=graze_q4, graze_ratio_q8=graze_ratio_q8,
                            fill_stitch=fill_stitch, attr_map=attr_map,
                           chord_px=chord_px, disp_map=disp_map,
                           disp_step_q16=disp_step_q16, disp_zero=disp_zero,
                           alpha_map=alpha_map, alpha_threshold=alpha_threshold,
                           alpha_test=alpha_test,
                           normal_after_disp=normal_after_disp, disp_edge=disp_edge,
                           color_map=color_map,
                           **kwargs)
    macs = int(np.count_nonzero(term_w)) * 3  # 每个 Bézier 控制点 3 个坐标
    frame.stats["stencil_macs"] = int(np.count_nonzero(term_w)) * 3
    frame.stats["stencil_terms"] = int(np.count_nonzero(term_w))
    frame.stats["stencil_kmax"] = int(Kmax)
    # 峰值乘法器估计：每拍 16×Kmax 个乘法中的 Kmax 个并行项
    frame.stats["stencil_multipliers_est"] = int(16 * Kmax * 3)
    return frame


# ---- M1.4 G-buffer 打包与着色 ----

def _pack_gbuffer(depth_flat, normal_flat, patch_flat, u_flat, v_flat, h, w,
                  rgb565=None):
    """G-buffer 打包（64 位，规范 0.2.0）。

    低 16 位有两种模式：`rgb565=None` 时是参数模式 `(u8 << 8) | v8`；
    给定时是颜色模式 `(r5 << 11) | (g6 << 5) | b5`（`rgb565` 与 `depth_flat`
    同形，或只覆盖已覆盖像素）。其余 48 位两种模式相同。
    """
    xp = _xp.module_of(depth_flat)
    depth_flat = xp.asarray(depth_flat)
    normal_flat = xp.asarray(normal_flat)
    patch_flat = xp.asarray(patch_flat)
    u_flat = xp.asarray(u_flat)
    v_flat = xp.asarray(v_flat)
    N = depth_flat.shape[0]
    out = xp.zeros(N, dtype=xp.uint64)
    cov = depth_flat != -1
    if not bool(xp.any(cov)):
        return out
    depths = depth_flat[cov].astype(xp.int64)
    gdepth = xp.clip(depths >> 4, 0, (1 << 16) - 1).astype(xp.uint64)
    tx, ty = _normal.oct_encode(normal_flat[cov, 0], normal_flat[cov, 1], normal_flat[cov, 2])
    tx = (tx.astype(xp.int64) & 0x1FF).astype(xp.uint64)
    ty = (ty.astype(xp.int64) & 0x1FF).astype(xp.uint64)
    normal_field = tx | (ty << 9)   # 18 位
    patches = xp.clip(patch_flat[cov].astype(xp.int64), 0, (1 << 14) - 1).astype(xp.uint64)
    if rgb565 is None:
        us = xp.clip(u_flat[cov].astype(xp.int64), 0, (1 << 8) - 1).astype(xp.uint64)
        vs = xp.clip(v_flat[cov].astype(xp.int64), 0, (1 << 8) - 1).astype(xp.uint64)
        low = (us << 8) | vs
    else:
        rgb = xp.asarray(rgb565).reshape(-1)
        if int(rgb.shape[0]) == N:
            rgb = rgb[cov]
        low = (rgb.astype(xp.int64) & 0xFFFF).astype(xp.uint64)
    vals = (
        (gdepth << 48)
        | (normal_field << 30)
        | (patches << 16)
        | low
    )
    out[cov] = vals
    return out


def unpack_gbuffer(word):
    """64 位 G-buffer 字 -> 字段。

    低 16 位同时给出两种模式：`"rgb565"` 是低 16 位原样（颜色模式才有意义），
    `"u"`、`"v"` 仍是按参数模式拆出来的两个 8 位（颜色模式下没有意义）。
    """
    xp = _xp.module_of(word)
    word = xp.asarray(word, dtype=xp.uint64)
    scalar = (word.ndim == 0)
    w = word.reshape(-1)
    depth = ((w >> 48) & 0xFFFF).astype(xp.int64)
    normal_field = ((w >> 30) & ((1 << 18) - 1)).astype(xp.int64)
    tx = (normal_field & 0x1FF).astype(xp.int64)
    tx = xp.where(tx >= 256, tx - 512, tx)
    ty = ((normal_field >> 9) & 0x1FF).astype(xp.int64)
    ty = xp.where(ty >= 256, ty - 512, ty)
    material = xp.zeros_like(depth)
    patch_id = ((w >> 16) & 0x3FFF).astype(xp.int64)
    u = ((w >> 8) & 0xFF).astype(xp.int64)
    v = (w & 0xFF).astype(xp.int64)
    rgb565 = (w & 0xFFFF).astype(xp.int64)
    dec = _normal.oct_decode(tx.reshape(-1), ty.reshape(-1))
    dec = dec.reshape(-1, 3)
    if scalar:
        return {
            "depth": int(np.asarray(_xp.asnumpy(depth)).reshape(-1)[0]),
            "tx": int(np.asarray(_xp.asnumpy(tx)).reshape(-1)[0]),
            "ty": int(np.asarray(_xp.asnumpy(ty)).reshape(-1)[0]),
            "normal": _xp.asnumpy(dec.reshape(3)),
            "material": int(np.asarray(_xp.asnumpy(material)).reshape(-1)[0]),
            "patch_id": int(np.asarray(_xp.asnumpy(patch_id)).reshape(-1)[0]),
            "u": int(np.asarray(_xp.asnumpy(u)).reshape(-1)[0]),
            "v": int(np.asarray(_xp.asnumpy(v)).reshape(-1)[0]),
            "rgb565": int(np.asarray(_xp.asnumpy(rgb565)).reshape(-1)[0]),
        }
    return {
        "depth": depth.reshape(word.shape),
        "tx": tx.reshape(word.shape),
        "ty": ty.reshape(word.shape),
        "normal": dec.reshape(*word.shape, 3),
        "material": material.reshape(word.shape),
        "patch_id": patch_id.reshape(word.shape),
        "u": u.reshape(word.shape),
        "v": v.reshape(word.shape),
        "rgb565": rgb565.reshape(word.shape),
    }


def _shade_flat(normal_flat, h, w, covered):
    xp = _xp.module_of(normal_flat)
    normal_flat = xp.asarray(normal_flat)
    covered = xp.asarray(covered)
    N = normal_flat.shape[0]
    light = xp.asarray([0, 0, 1 << 14], dtype=xp.int64)
    amb = 24
    diff_scale = 231
    out = xp.zeros((N, 3), dtype=xp.uint8)
    if not bool(xp.any(covered)):
        return out
    n = normal_flat[covered].astype(xp.int64).copy()
    flip = n[:, 2] < 0
    n[flip] = -n[flip]
    dot = n[:, 0] * light[0] + n[:, 1] * light[1] + n[:, 2] * light[2]
    dot = xp.clip(dot, 0, None)
    lambert = amb + (diff_scale * dot) // (1 << 28)
    lambert = xp.clip(lambert, 0, 255).astype(xp.uint8)
    out[covered, 0] = lambert
    out[covered, 1] = lambert
    out[covered, 2] = lambert
    return out


# ---- M2.5 延迟着色：按 G-buffer 的面片号 + u8/v8 读位移/颜色/alpha 贴图 ----

def sample_patch_map_q8(map_arr, patch_id, u8, v8, channels=None, tag="map"):
    """整数双线性采样 (P,S,S)。

    u8/v8 是 G-buffer 里的 8 位参数；S 为 2 的幂时每个纹素对应 256/S 个刻度，
    亚纹素权重取 `(u8 * S) & 255`。边界钳制。patch_id < 0（未覆盖）返回 0。

    贴图不随帧变化：GPU 后端用 `xp.device_const` 上传一次后常住显存。
    输入在显卡上时返回值也在显卡上；numpy 输入照旧返回 numpy。
    """
    xp = _xp.module_of(patch_id)
    m = np.asarray(map_arr, dtype=np.int64)
    if xp is not np:
        m = _xp.device_const(map_arr, tag, m)
    else:
        m = xp.asarray(m)
    pid = xp.asarray(patch_id, dtype=xp.int64)
    S = int(m.shape[1])
    if m.ndim != 3 or S < 2 or int(m.shape[2]) != S:
        raise ValueError("map_arr 必须是 (P,S,S)")
    pu = xp.clip(xp.asarray(u8, dtype=xp.int64), 0, 255) * S
    pv = xp.clip(xp.asarray(v8, dtype=xp.int64), 0, 255) * S
    iu0 = xp.clip(pu >> 8, 0, S - 1)
    iv0 = xp.clip(pv >> 8, 0, S - 1)
    fu = pu & 255
    fv = pv & 255
    iu1 = xp.clip(iu0 + 1, 0, S - 1)
    iv1 = xp.clip(iv0 + 1, 0, S - 1)
    pp = xp.clip(pid, 0, m.shape[0] - 1)
    a00 = m[pp, iv0, iu0]
    a10 = m[pp, iv0, iu1]
    a01 = m[pp, iv1, iu0]
    a11 = m[pp, iv1, iu1]
    top = a00 * (256 - fu) + a10 * fu
    bot = a01 * (256 - fu) + a11 * fu
    out = (top * (256 - fv) + bot * fv) >> 16
    res = xp.where(pid >= 0, out, 0)
    return res if xp is not np else _xp.asnumpy(res)


def sample_patch_map_565(map_arr, patch_id, u8, v8, tag="color_map"):
    """RGB565 的小数采样：按通道插值，避免打包整数的进位串色。

    返回 (r5, g6, b5) 三个整数数组（0..31 / 0..63 / 0..31）。
    后端同 `sample_patch_map_q8`：贴图 GPU 上只传一次，numpy 输入返回 numpy。
    """
    xp = _xp.module_of(patch_id)
    m = np.asarray(map_arr, dtype=np.int64)
    if xp is not np:
        m = _xp.device_const(map_arr, tag, m)
    else:
        m = xp.asarray(m)
    S = int(m.shape[1])
    if m.ndim != 3 or S < 2 or int(m.shape[2]) != S:
        raise ValueError("map_arr 必须是 (P,S,S)")
    pid = xp.asarray(patch_id, dtype=xp.int64)
    pu = xp.clip(xp.asarray(u8, dtype=xp.int64), 0, 255) * S
    pv = xp.clip(xp.asarray(v8, dtype=xp.int64), 0, 255) * S
    iu0 = xp.clip(pu >> 8, 0, S - 1)
    iv0 = xp.clip(pv >> 8, 0, S - 1)
    fu = pu & 255
    fv = pv & 255
    iu1 = xp.clip(iu0 + 1, 0, S - 1)
    iv1 = xp.clip(iv0 + 1, 0, S - 1)
    pp = xp.clip(pid, 0, m.shape[0] - 1)
    a00 = m[pp, iv0, iu0]
    a10 = m[pp, iv0, iu1]
    a01 = m[pp, iv1, iu0]
    a11 = m[pp, iv1, iu1]
    out = []
    for shift, mask in ((11, 31), (5, 63), (0, 31)):
        c00 = (a00 >> shift) & mask
        c10 = (a10 >> shift) & mask
        c01 = (a01 >> shift) & mask
        c11 = (a11 >> shift) & mask
        top = c00 * (256 - fu) + c10 * fu
        bot = c01 * (256 - fu) + c11 * fu
        c = (top * (256 - fv) + bot * fv) >> 16
        res = xp.where(pid >= 0, c, 0)
        out.append(res if xp is not np else _xp.asnumpy(res))
    return out[0], out[1], out[2]


def unpack_rgb565(vals):
    """RGB565 -> (…,3) uint8。"""
    v = np.asarray(vals, dtype=np.int64)
    r = (v >> 11) & 31
    g = (v >> 5) & 63
    b = v & 31
    return np.stack([(r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)],
                    axis=-1).astype(np.uint8)


def deferred_color(frame, color_map=None, alpha_map=None, alpha_threshold=128,
                   light_dir=None, ambient=24, diffuse=231, two_sided=True):
    """延迟着色：G-buffer -> 颜色。

    color_map 为 (P,S,S) 的 RGB565 整数；None 时用 Lambert 灰阶。
    alpha_map 给定时按像素 (u8,v8) 读 alpha，`< alpha_threshold` 的像素丢弃
    （返回的 keep 为 False）。这是「逐像素读」的对照做法；「逐顶点读后插值」
    由 fill 的裁剪标量接口实现（逐顶点 alpha 进填充单元）。
    返回 (rgb (H,W,3) uint8, keep (H,W) bool)。

    GPU 后端：G-buffer 与法线上传一次，颜色贴图常住显存，整段在卡上算完
    再取回 rgb/keep（结果与 CPU 逐位相同）。
    """
    pid_np = np.asarray(frame.patch_id, dtype=np.int64)
    h, w = pid_np.shape
    if _xp.is_gpu() and h * w >= _xp.MIN_ELEMS:
        return _deferred_color_gpu(frame, color_map, alpha_map, alpha_threshold,
                                   light_dir, ambient, diffuse, two_sided)
    pid = pid_np
    depth = np.asarray(frame.depth, dtype=np.int64)
    cov = (depth != -1) & (pid >= 0)
    gb = np.asarray(frame.gbuffer, dtype=np.uint64)
    d = unpack_gbuffer(gb)
    color_bound = bool(getattr(frame, "color_bound", False))
    if color_bound:
        # 颜色模式：低 16 位就是 RGB565（填充阶段采样好的）；u8/v8 从帧的 Q16
        # 参数按参数模式的同一公式重算，只给 alpha 贴图用。
        rgb565 = np.asarray(d["rgb565"], dtype=np.int64)
        r5 = (rgb565 >> 11) & 31
        g6 = (rgb565 >> 5) & 63
        b5 = rgb565 & 31
        u8 = np.clip((np.asarray(frame.u, dtype=np.int64) * 256 + (1 << 15)) >> 16,
                     0, 255)
        v8 = np.clip((np.asarray(frame.v, dtype=np.int64) * 256 + (1 << 15)) >> 16,
                     0, 255)
    else:
        u8 = np.asarray(d["u"], dtype=np.int64)
        v8 = np.asarray(d["v"], dtype=np.int64)
    # 法线 Lambert 项（与 shade() 同一公式）
    normals = np.asarray(frame.normal, dtype=np.int64)
    flat = normals.reshape(-1, 3).copy()
    if two_sided:
        flip = flat[:, 2] < 0
        flat[flip] = -flat[flip]
    if light_dir is None:
        light_dir = (0, 0, 1 << 14)
    ld = tuple(int(x) for x in light_dir)
    dot = flat[:, 0] * ld[0] + flat[:, 1] * ld[1] + flat[:, 2] * ld[2]
    dot = np.clip(dot, 0, None)
    lam = ambient + (diffuse * dot) // (1 << 28)
    lam = np.clip(lam, 0, 255).astype(np.int64).reshape(h, w)
    if color_map is not None:
        if not color_bound:
            r5, g6, b5 = sample_patch_map_565(color_map, pid, u8, v8)
        r8 = (r5 << 3) | (r5 >> 2)
        g8 = (g6 << 2) | (g6 >> 4)
        b8 = (b5 << 3) | (b5 >> 2)
        rgb = np.stack([r8, g8, b8], axis=-1).astype(np.int64)
        rgb = (rgb * lam[..., None]) // 255
    else:
        rgb = np.repeat(lam[..., None], 3, axis=2)
    keep = cov.copy()
    if alpha_map is not None:
        av = sample_patch_map_q8(alpha_map, pid, u8, v8)
        keep &= av >= int(alpha_threshold)
    out = np.zeros((h, w, 3), dtype=np.uint8)
    out[keep] = np.clip(rgb[keep], 0, 255).astype(np.uint8)
    return out, keep


def _deferred_color_gpu(frame, color_map, alpha_map, alpha_threshold,
                        light_dir, ambient, diffuse, two_sided):
    cp = _xp.cp
    pid = cp.asarray(np.asarray(frame.patch_id, dtype=np.int64))
    depth = cp.asarray(np.asarray(frame.depth, dtype=np.int64))
    h, w = pid.shape
    cov = (depth != -1) & (pid >= 0)
    gb = cp.asarray(np.asarray(frame.gbuffer, dtype=np.uint64))
    d = unpack_gbuffer(gb)
    color_bound = bool(getattr(frame, "color_bound", False))
    if color_bound:
        rgb565 = d["rgb565"]
        r5 = (rgb565 >> 11) & 31
        g6 = (rgb565 >> 5) & 63
        b5 = rgb565 & 31
        u8 = cp.clip((cp.asarray(np.asarray(frame.u, dtype=np.int64)) * 256
                      + (1 << 15)) >> 16, 0, 255)
        v8 = cp.clip((cp.asarray(np.asarray(frame.v, dtype=np.int64)) * 256
                      + (1 << 15)) >> 16, 0, 255)
    else:
        u8 = d["u"]
        v8 = d["v"]
    normals = cp.asarray(np.asarray(frame.normal, dtype=np.int64))
    flat = normals.reshape(-1, 3).copy()
    if two_sided:
        flip = flat[:, 2] < 0
        flat[flip] = -flat[flip]
    if light_dir is None:
        light_dir = (0, 0, 1 << 14)
    ld = tuple(int(x) for x in light_dir)
    dot = flat[:, 0] * ld[0] + flat[:, 1] * ld[1] + flat[:, 2] * ld[2]
    dot = cp.clip(dot, 0, None)
    lam = ambient + (diffuse * dot) // (1 << 28)
    lam = cp.clip(lam, 0, 255).astype(cp.int64).reshape(h, w)
    if color_map is not None:
        if not color_bound:
            r5, g6, b5 = sample_patch_map_565(color_map, pid, u8, v8)
        r8 = (r5 << 3) | (r5 >> 2)
        g8 = (g6 << 2) | (g6 >> 4)
        b8 = (b5 << 3) | (b5 >> 2)
        rgb = cp.stack([r8, g8, b8], axis=-1).astype(cp.int64)
        rgb = (rgb * lam[..., None]) // 255
    else:
        rgb = cp.repeat(lam[..., None], 3, axis=2)
    keep = cov.copy()
    if alpha_map is not None:
        av = sample_patch_map_q8(alpha_map, pid, u8, v8)
        keep &= av >= int(alpha_threshold)
    out = cp.zeros((h, w, 3), dtype=cp.uint8)
    out[keep] = cp.clip(rgb[keep], 0, 255).astype(cp.uint8)
    return cp.asnumpy(out), cp.asnumpy(keep)

