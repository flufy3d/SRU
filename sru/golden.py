"""SRU 全定点金模型（M1.2 返修）。

本模块是之后 RTL 对照的唯一入口。内部全部使用整数运算：视图变换、
面片设置、切分、倒数、像素坐标、深度与 z-buffer 均为整数。
浮点只允许出现在 sru.quantize 与参考实现 sru.raster 中；
本模块不 import sru.quantize。

约定（位宽与舍入见 docs/spec/fixed-point-v0.md）：
- 控制点与视图坐标：Q12（12 位小数）。
- 切分后截短的视图空间坐标：Q16（由 fd_scale 右移 4 位带舍入得到）。
- 倒数单元输出：Q40（40 位小数），软件模型使用正确舍入。
- 像素坐标：4 位亚像素（SUBPIXEL_BITS）。
- 深度：Q12 距离值，最近者胜；等深度时按 (patch_id, v, u) 升序裁决。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import patch


CTRL_FRAC_BITS = 12
VIEW_FRAC_BITS = 12
SUBPIXEL_BITS = 4
RECIP_FRAC = 40

# 倒数单元硬件参数
RECIP_MANTISSA_BITS = 14   # 归一化尾数位宽
RECIP_LUT_BITS = 8         # 查找表项数 = 2^8
RECIP_NEWTON_ITERS = 2     # 牛顿迭代次数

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


def reciprocal(d, k: int = RECIP_FRAC):
    """倒数单元：返回 round(2^k / d) 的整数（软件金模型使用精确舍入作为 RTL 对照基准）。

    硬件实现采用 LUT + 牛顿迭代，其误差上界见 docs/spec/fixed-point-v0.md；
    软件模型取正确舍入结果，作为硬件实现的对照基准。
    输入 d 为正的定点深度；支持标量与数组。
    """
    arr = np.asarray(d)
    scalar = (arr.ndim == 0)
    flat = arr.reshape(-1).astype(np.int64).copy()
    res = np.zeros(flat.shape, dtype=np.int64)
    p = flat > 0
    if p.any():
        ap = flat[p]
        res[p] = ((1 << k) + (ap // 2)) // ap
    out = res.reshape(arr.shape).astype(np.int64)
    if scalar:
        return int(out.item()) if out.size else 0
    return out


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
    x = np.asarray(x).ravel()
    out = np.zeros(x.shape, dtype=np.int64)
    for i, v in enumerate(x):
        v = int(v)
        if v <= 1:
            out[i] = 0
        else:
            out[i] = (v - 1).bit_length()
    return out.reshape(np.asarray(x).shape)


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


def _render_integer(ctrl_table, patch_index, basis, camera, rate=2, max_k=MAX_K, order=None):
    ctrl_table = np.asarray(ctrl_table)
    patch_index = np.asarray(patch_index)
    cam = camera
    rate = int(round(rate))
    if cam.rate != rate:
        cam.rate = rate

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

    for (ku, kv), idxs in groups.items():
        idxs = np.asarray(idxs, dtype=np.int64)
        sel_indices = idxs
        q_ctrl = ctrl_view_q[patch_index[sel_indices]]  # (M,4,4,3)
        pts_i = patch.dice(q_ctrl, ku, kv, basis=basis)  # (M,nv+1,nu+1,3)
        fs = patch.fd_scale(ku, kv)
        max_bits = max(max_bits, patch.required_bits(ctrl_max, ku, kv))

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

        term_x = (int(cam.focal) * x_q * (1 << F) + (d_q // 2)) // d_q
        term_y = (int(cam.focal) * y_q * (1 << F) + (d_q // 2)) // d_q

        px_sub = ((w // 2) << F) + term_x
        py_sub = ((h // 2) << F) - term_y

        px = px_sub >> F
        py = py_sub >> F

        valid = (
            (d_raw > 0)
            & (d_q > (int(cam.near) << 4))
            & (px >= 0)
            & (px < w)
            & (py >= 0)
            & (py < h)
        )

        all_pix.append(np.asarray(px, dtype=np.int64)[valid] * 0 + (py * w + px)[valid] if False else (py * w + px)[valid])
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


def render(ctrl_table, patch_index, basis, camera, rate=2, max_k=MAX_K, order=None, **kwargs):
    if order is None:
        for key, val in kwargs.items():
            if "order" in key.lower():
                order = val
                break
    return _render_integer(ctrl_table, patch_index, basis, camera, rate=rate, max_k=max_k, order=order)
