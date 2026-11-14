"""SRU 全定点金模型（M1.2 返修二轮）。

本模块是之后 RTL 对照的唯一入口。内部全部使用整数运算：视图变换、
面片设置、切分、倒数、像素坐标、深度与 z-buffer 均为整数。
浮点只允许出现在 sru.quantize 与参考实现 sru.raster 中；
本模块不 import sru.quantize。

约定（位宽与舍入见 docs/spec/fixed-point-v0.md）：
- 控制点与视图坐标：Q12（12 位小数）。
- 切分后截短的视图空间坐标：Q16（由 fd_scale 右移 4 位带舍入得到）。
- 深度：Q16 距离值，最近者胜；等深度时按 (patch_id, v, u) 升序裁决。
- 倒数单元：输入 Q16 正深度；输出尾数倒数 24 位 + 移位数 s，
  1/d ≈ r / 2^s（LUT 2^8 项 + 2 次牛顿迭代）。
- 像素坐标：4 位亚像素（SUBPIXEL_BITS）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import patch


CTRL_FRAC_BITS = 12
VIEW_FRAC_BITS = 12
SUBPIXEL_BITS = 4

# 倒数单元硬件参数
RECIP_INPUT_MAX_BITS = 28   # 输入深度最大位宽，超出丢弃并计数
RECIP_MANTISSA_BITS = 24   # 归一化尾数位宽（表示 [1, 2)）
RECIP_LUT_INDEX_BITS = 8    # LUT 索引位宽（2^8 项）
RECIP_LUT_ENTRY_BITS = 10   # LUT 表项位宽
RECIP_NEWTON_ITERS = 2      # 牛顿迭代次数

MAX_K = 6


@dataclass
class CameraI:
    """整数定点相机参数。"""

    width: int
    height: int
    view: np.ndarray
    focal: int
    near: int
    rate: int = 2


@dataclass
class GoldenFrame:
    color: np.ndarray
    depth: np.ndarray
    patch_id: np.ndarray
    u: np.ndarray
    v: np.ndarray
    stats: dict
    ku: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    kv: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    visible: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    sample_px: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.int64))
    sample_depth: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    sample_patch: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    sample_u: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    sample_v: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))


def round_div(a, b):
    """整数除法，四舍五入到最近（b 可正可负；数组输入返回数组）。"""
    if np.isscalar(a):
        a = int(a)
        b = int(b)
        if b < 0:
            a = -a
            b = -b
        if a >= 0:
            return (a + (b // 2)) // b
        return -((-a + (b // 2)) // b)
    a = np.asarray(a)
    b = int(b)
    if b < 0:
        a = -a
        b = -b
    sign = np.sign(a).astype(np.int64)
    mag = (np.abs(a).astype(np.int64) + (b // 2)) // b
    return (mag * sign).astype(np.int64)


# ---- 倒数单元 LUT（模块加载时由纯整数公式生成） ----
# 表项 i 对应尾数区间 [2^23 + i*2^15, 2^23 + (i+1)*2^15) 的中点 m_mid；
# r0 = round(2^(23+10) / m_mid) = round(2^33 / m_mid)，纯整数、无浮点。
RECIP_LUT = np.zeros(1 << RECIP_LUT_INDEX_BITS, dtype=np.int64)
for _i in range(1 << RECIP_LUT_INDEX_BITS):
    _m_lo = (1 << (RECIP_MANTISSA_BITS - 1)) + (_i << (RECIP_MANTISSA_BITS - RECIP_LUT_INDEX_BITS - 1))
    _m_mid = _m_lo + (1 << (RECIP_MANTISSA_BITS - RECIP_LUT_INDEX_BITS - 2))
    _num = 1 << (RECIP_MANTISSA_BITS - 1 + RECIP_LUT_ENTRY_BITS)
    RECIP_LUT[_i] = _num // _m_mid


def reciprocal(d):
    """倒数单元：LUT (2^8) + 2 次牛顿迭代的位精确整数实现。

    输入 d：正的 Q16 深度，位宽不超过 RECIP_INPUT_MAX_BITS (28)；
    超出范围的输入返回 (0, 1)。

    输出 (r, s)：r 为尾数倒数（RECIP_MANTISSA_BITS=24 位），s 为移位数，
    使得 1/d ≈ r / 2^s。支持标量与数组。
    """
    scalar = np.isscalar(d)
    arr = np.asarray(d)
    shape = arr.shape
    flat = arr.reshape(-1).astype(np.int64).copy()
    r_out = np.zeros(flat.shape, dtype=np.int64)
    s_out = np.ones(flat.shape, dtype=np.int64)

    pos = flat > 0
    if pos.any():
        dd = flat[pos]
        inrange = dd < (1 << RECIP_INPUT_MAX_BITS)
        pos_idx = np.nonzero(pos)[0]
        valid_idx = pos_idx[inrange]
        dv = dd[inrange]
        if dv.size:
            # 整数 bit_length（向量化，无浮点）
            bl = np.zeros(dv.shape, dtype=np.int64)
            for _b in range(RECIP_INPUT_MAX_BITS):
                bl = np.where(dv >= (1 << _b), _b + 1, bl)
            e_pos = bl - 1
            shift_down = e_pos - (RECIP_MANTISSA_BITS - 1)  # E

            m = np.zeros(dv.shape, dtype=np.int64)
            pos_shift = shift_down >= 0
            m[pos_shift] = dv[pos_shift] >> shift_down[pos_shift]
            neg = ~pos_shift
            m[neg] = dv[neg] << (-shift_down[neg])

            idx = (m >> (RECIP_MANTISSA_BITS - RECIP_LUT_INDEX_BITS - 1)) & ((1 << RECIP_LUT_INDEX_BITS) - 1)
            r = RECIP_LUT[idx].astype(np.int64) << (RECIP_MANTISSA_BITS - RECIP_LUT_ENTRY_BITS)

            # 牛顿迭代 2 次：r <- r * (2 - m*r / 2^23) / 2^24
            # 乘法 1：m * r 为 24x24 -> 48 位；乘法 2：r * factor 为 24x25 -> 49 位；均在 int64 内。
            for _ in range(RECIP_NEWTON_ITERS):
                u = (m * r) >> (RECIP_MANTISSA_BITS - 1)
                factor = (1 << (RECIP_MANTISSA_BITS + 1)) - u
                r = (r * factor) >> RECIP_MANTISSA_BITS

            # 1/d = r / 2^s，s = 24 (尾数倒数) + 23 (尾数小数位) + E
            s = (2 * RECIP_MANTISSA_BITS - 1) + shift_down
            r_out[valid_idx] = r
            s_out[valid_idx] = s

    r_out = r_out.reshape(shape)
    s_out = s_out.reshape(shape)
    if scalar:
        return int(r_out.item()), int(s_out.item())
    return r_out, s_out


def view_transform(ctrl_world_q, view_q) -> np.ndarray:
    """定点视图变换：世界坐标 Q12 -> 视图坐标 Q12，乘加后按 Q12 舍入。"""
    ctrl = np.asarray(ctrl_world_q, dtype=np.int64)
    view = np.asarray(view_q, dtype=np.int64)
    acc = ctrl @ view[:3, :3].T
    out = round_div(acc, 1 << VIEW_FRAC_BITS) + view[:3, 3]
    return np.asarray(out, dtype=np.int64)


def _ceil_log2(x: int) -> int:
    if x <= 1:
        return 0
    return (x - 1).bit_length()


def _l1_step_vec(pc):
    """pc: (N,4,4,3) int -> (du, dv) 各 (N,)。"""
    diff_u = np.abs(pc[:, 1:, :, :] - pc[:, :-1, :, :])  # (N,3,4,3)
    du = diff_u.sum(axis=-1).reshape(pc.shape[0], -1).max(axis=1)
    diff_v = np.abs(pc[:, :, 1:, :] - pc[:, :, :-1, :])  # (N,4,3,3)
    dv = diff_v.sum(axis=-1).reshape(pc.shape[0], -1).max(axis=1)
    return du, dv


def _ceil_log2_arr(x):
    arr = np.asarray(x)
    flat = arr.ravel()
    out = np.array(
        [(int(v) - 1).bit_length() if int(v) > 1 else 0 for v in flat],
        dtype=np.int64,
    )
    return out.reshape(arr.shape)


def choose_k(ctrl_view_q, index, cam, max_k: int = MAX_K):
    """整数面片设置：剔除与切分幂次选择（向量化）。"""
    ctrl_view_q = np.asarray(ctrl_view_q, dtype=np.int64)
    index = np.asarray(index)
    pc = ctrl_view_q[index]  # (N,4,4,3)
    N = index.shape[0]

    zs = -pc[..., 2]  # (N,4,4)
    zmin = zs.reshape(N, -1).min(axis=1)
    xs = np.abs(pc[..., 0]).reshape(N, -1).max(axis=1)
    ys = np.abs(pc[..., 1]).reshape(N, -1).max(axis=1)

    visible = zmin > int(cam.near)
    zmin_safe = np.where(visible, zmin, 1)

    du, dv = _l1_step_vec(pc)

    sx = (xs << VIEW_FRAC_BITS) // zmin_safe
    sy = (ys << VIEW_FRAC_BITS) // zmin_safe
    L = (1 << VIEW_FRAC_BITS) + sx + sy
    denom = (1 << VIEW_FRAC_BITS) * zmin_safe
    focal = int(cam.focal)
    rate = int(cam.rate)

    metric_u = (du * focal * L * rate + denom - 1) // denom
    metric_v = (dv * focal * L * rate + denom - 1) // denom

    ku = _ceil_log2_arr(metric_u)
    kv = _ceil_log2_arr(metric_v)
    ku = np.clip(ku, 0, max_k)
    kv = np.clip(kv, 0, max_k)
    ku = np.where(visible, ku, 0)
    kv = np.where(visible, kv, 0)
    return ku.astype(np.int64), kv.astype(np.int64), visible.astype(bool)


def project(x_q, y_q, d_q, cam):
    """倒数单元投影：由 Q16 定点视图坐标得到亚像素坐标。

    返回 (px_sub, py_sub, valid)。px_sub/py_sub 为 4 位亚像素整数坐标；
    valid 为布尔数组，表示深度范围、近平面、屏幕范围均有效。
    支持标量与数组。
    """
    scalar = np.isscalar(x_q) and np.isscalar(y_q) and np.isscalar(d_q)
    x = np.asarray(x_q, dtype=np.int64)
    y = np.asarray(y_q, dtype=np.int64)
    d = np.asarray(d_q, dtype=np.int64)

    b = np.broadcast(x, y, d)
    x = np.broadcast_to(x, b.shape).astype(np.int64).copy()
    y = np.broadcast_to(y, b.shape).astype(np.int64).copy()
    d = np.broadcast_to(d, b.shape).astype(np.int64).copy()

    w = int(cam.width)
    h = int(cam.height)
    focal = int(cam.focal)
    near = int(cam.near)
    F = SUBPIXEL_BITS

    r, s = reciprocal(d)

    # 近平面：d_q (Q16) > near (Q12) << 4
    valid = (d > 0) & (d < (1 << RECIP_INPUT_MAX_BITS)) & (d > (near << 4))

    # 亚像素坐标（round half，向下取整舍入）
    half_x = np.left_shift(np.ones_like(s, dtype=np.int64), s - 1)
    denom = np.left_shift(np.ones_like(s, dtype=np.int64), s)
    term_x_num = focal * x * (1 << F) * r
    term_y_num = focal * y * (1 << F) * r
    term_x = np.floor_divide(term_x_num + half_x, denom)
    term_y = np.floor_divide(term_y_num + half_x, denom)

    center_x = (w // 2) << F
    center_y = (h // 2) << F
    px_sub = center_x + term_x
    py_sub = center_y - term_y

    px = np.floor_divide(px_sub, 1 << F)
    py = np.floor_divide(py_sub, 1 << F)
    valid = valid & (px >= 0) & (px < w) & (py >= 0) & (py < h)

    # 无效样本的倒数置零不影响（valid 已排除）
    if scalar:
        return int(px_sub.item()), int(py_sub.item()), bool(valid.item())
    return px_sub, py_sub, valid


def _render_integer(ctrl_table, patch_index, basis, camera, max_k=MAX_K, order=None):
    ctrl_table = np.asarray(ctrl_table)
    patch_index = np.asarray(patch_index)
    cam = camera

    h = int(cam.height)
    w = int(cam.width)
    F = SUBPIXEL_BITS

    ctrl_view_q = view_transform(ctrl_table, np.asarray(cam.view))
    ku_arr, kv_arr, visible = choose_k(ctrl_view_q, patch_index, cam, max_k)
    ku_arr = np.minimum(ku_arr, max_k)
    kv_arr = np.minimum(kv_arr, max_k)

    N = patch_index.shape[0]
    if order is None:
        order = np.arange(N)
    order = np.asarray(order).ravel()

    groups = {}
    for n in order:
        n = int(n)
        if n < 0 or n >= N:
            continue
        if not bool(visible[n]):
            continue
        groups.setdefault((int(ku_arr[n]), int(kv_arr[n])), []).append(n)

    all_pix = []
    all_depth = []
    all_patch = []
    all_u = []
    all_v = []
    all_pxsub = []
    all_pysub = []

    max_bits = 0
    ctrl_max = int(np.max(np.abs(ctrl_table))) if ctrl_table.size else 0

    discarded = 0

    for (ku, kv), idxs in groups.items():
        idxs = np.asarray(idxs, dtype=np.int64)
        sel_indices = idxs
        q_ctrl = ctrl_view_q[patch_index[sel_indices]]  # (M,4,4,3)
        pts_i = patch.dice(q_ctrl, ku, kv, basis=basis)  # (M,nv+1,nu+1,3)
        fs = patch.fd_scale(ku, kv)
        max_bits = max(max_bits, patch.required_bits(ctrl_max, ku, kv, basis))

        m_count, nv1, nu1, _ = pts_i.shape
        spp = nv1 * nu1
        pts_flat = pts_i.reshape(m_count, spp, 3)

        patch_ids = np.repeat(sel_indices, spp)

        vs_one = np.repeat(np.arange(nv1, dtype=np.int64), nu1)
        us_one = np.tile(np.arange(nu1, dtype=np.int64), nv1)
        vs_grid = np.tile(vs_one, m_count)
        us_grid = np.tile(us_one, m_count)

        x_raw = pts_flat[:, :, 0].ravel()
        y_raw = pts_flat[:, :, 1].ravel()
        z_raw = pts_flat[:, :, 2].ravel()

        # 截短到 Q16 视图空间定点（fs 右移 4 位，带舍入）
        fs_q = fs >> 4
        if fs_q < 1:
            fs_q = 1
        x_q = round_div(x_raw, fs_q)
        y_q = round_div(y_raw, fs_q)
        d_raw = -z_raw
        d_q = round_div(d_raw, fs_q)

        # 倒数单元投影
        px_sub, py_sub, valid = project(x_q, y_q, d_q, cam)

        px = np.floor_divide(px_sub, 1 << F)
        py = np.floor_divide(py_sub, 1 << F)

        discarded += int((~valid).sum())

        all_pix.append((py * w + px)[valid])
        all_depth.append(d_q[valid])
        all_patch.append(patch_ids[valid])
        all_u.append(us_grid[valid])
        all_v.append(vs_grid[valid])
        all_pxsub.append(px_sub[valid])
        all_pysub.append(py_sub[valid])

    if all_pix:
        pix_arr = np.concatenate(all_pix).astype(np.int64)
        depth_arr = np.concatenate(all_depth).astype(np.int64)
        patch_arr = np.concatenate(all_patch).astype(np.int64)
        u_arr = np.concatenate(all_u).astype(np.int64)
        v_arr = np.concatenate(all_v).astype(np.int64)
        pxsub_arr = np.concatenate(all_pxsub).astype(np.int64)
        pysub_arr = np.concatenate(all_pysub).astype(np.int64)
    else:
        pix_arr = np.array([], dtype=np.int64)
        depth_arr = np.array([], dtype=np.int64)
        patch_arr = np.array([], dtype=np.int64)
        u_arr = np.array([], dtype=np.int64)
        v_arr = np.array([], dtype=np.int64)
        pxsub_arr = np.array([], dtype=np.int64)
        pysub_arr = np.array([], dtype=np.int64)

    depth_flat = np.full(h * w, -1, dtype=np.int64)
    patch_flat = np.full(h * w, -1, dtype=np.int64)
    u_flat = np.full(h * w, -1, dtype=np.int64)
    v_flat = np.full(h * w, -1, dtype=np.int64)

    if pix_arr.size > 0:
        sort_order = np.lexsort((u_arr, v_arr, patch_arr, depth_arr, pix_arr))
        pix_s = pix_arr[sort_order]
        depth_s = depth_arr[sort_order]
        patch_s = patch_arr[sort_order]
        u_s = u_arr[sort_order]
        v_s = v_arr[sort_order]
        uniq, first = np.unique(pix_s, return_index=True)
        depth_flat[uniq] = depth_s[first]
        patch_flat[uniq] = patch_s[first]
        u_flat[uniq] = u_s[first]
        v_flat[uniq] = v_s[first]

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
        spcp = n_samples // n_covered
        spcp_x100 = (n_samples * 100) // n_covered
    else:
        spcp = 0
        spcp_x100 = 0

    stats = {
        "patches": int(patch_index.shape[0]),
        "patches_visible": int(visible.sum()),
        "samples": n_samples,
        "covered_pixels": n_covered,
        "samples_per_covered_pixel": spcp,
        "samples_per_covered_pixel_x100": spcp_x100,
        "dicer_bits": max_bits,
        "k_max": int(max(ku_arr[visible].max(), kv_arr[visible].max())) if bool(visible.any()) else 0,
        "discarded": discarded,
    }

    sample_px = np.zeros((len(pix_arr), 2), dtype=np.int64)
    if len(pix_arr) > 0:
        sample_px[:, 0] = pxsub_arr
        sample_px[:, 1] = pysub_arr

    return GoldenFrame(
        color=color,
        depth=depth_flat.reshape(h, w),
        patch_id=patch_flat.reshape(h, w),
        u=u_flat.reshape(h, w),
        v=v_flat.reshape(h, w),
        stats=stats,
        ku=ku_arr,
        kv=kv_arr,
        visible=visible,
        sample_px=sample_px,
        sample_depth=depth_arr.copy() if depth_arr.size else np.zeros(0, dtype=np.int64),
        sample_patch=patch_arr.copy() if patch_arr.size else np.zeros(0, dtype=np.int64),
        sample_u=u_arr.copy() if u_arr.size else np.zeros(0, dtype=np.int64),
        sample_v=v_arr.copy() if v_arr.size else np.zeros(0, dtype=np.int64),
    )


def render(ctrl_table, patch_index, basis, camera, max_k=MAX_K, order=None):
    return _render_integer(ctrl_table, patch_index, basis, camera, max_k=max_k, order=order)