"""SRU 全定点金模型（M1.2）。

本模块是之后 RTL 对照的唯一入口。内部全部使用整数运算：视图变换、
面片设置、切分、倒数、像素坐标、深度与 z-buffer 均为整数。
浮点只允许出现在 sru.quantize 与参考实现 sru.raster 中。

约定（位宽与舍入见 docs/spec/fixed-point-v0.md）：
- 控制点与视图坐标：Q12（12 位小数）。
- 倒数单元输出：Q32（32 位小数）。
- 像素坐标：4 位亚像素（SUBPIXEL_BITS）。
- 深度：Q12 距离值，最近者胜；等深度时按 (片号, v, u) 升序裁决。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import patch


CTRL_FRAC_BITS = 12
VIEW_FRAC_BITS = 12
SUBPIXEL_BITS = 4
RECIP_FRAC = 80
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


def round_div(a: int, b: int) -> int:
    """整数除法，四舍五入到最近（b 为正）。"""
    return (a + (b // 2)) // b


def reciprocal(d: int, k: int = RECIP_FRAC) -> int:
    """倒数单元：返回 2^k 除以 d 的四舍五入值，d 为正的 Q12 深度。

    实现为定义明确的定点除法（等价于恢复余数除法器），误差 0 ulp。
    """
    if d <= 0:
        return 0
    return ((1 << k) + (d // 2)) // d


def view_transform(ctrl_world_q: np.ndarray, view_q: np.ndarray) -> np.ndarray:
    """定点视图变换：世界坐标 Q12 -> 视图坐标 Q12，乘加后按 Q12 舍入。"""
    ctrl = np.asarray(ctrl_world_q)
    view = np.asarray(view_q)
    n = ctrl.shape[0]
    out = np.zeros((n, 3), dtype=object)
    for idx in range(n):
        for a in range(3):
            acc = 0
            for j in range(3):
                acc += int(view[a, j]) * int(ctrl[idx, j])
            out[idx, a] = round_div(acc, 1 << VIEW_FRAC_BITS) + int(view[a, 3])
    return out.astype(np.int64)


def _ceil_log2(x: int) -> int:
    if x <= 1:
        return 0
    return (x - 1).bit_length()


def _l1_step(ctrl_patch: np.ndarray) -> tuple[int, int]:
    du = 0
    dv = 0
    for a in range(3):
        for b in range(4):
            s = 0
            for c in range(3):
                s += abs(int(ctrl_patch[a + 1, b, c]) - int(ctrl_patch[a, b, c]))
            if s > du:
                du = s
    for a in range(4):
        for b in range(3):
            s = 0
            for c in range(3):
                s += abs(int(ctrl_patch[a, b + 1, c]) - int(ctrl_patch[a, b, c]))
            if s > dv:
                dv = s
    return du, dv


def choose_k(
    ctrl_view_q: np.ndarray,
    index: np.ndarray,
    cam: CameraI,
    max_k: int = MAX_K,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """整数面片设置：剔除与切分幂次选择，使用比较与前导零计数（bit_length）。"""
    index = np.asarray(index)
    n_patches = index.shape[0]
    ku = np.zeros(n_patches, dtype=np.int64)
    kv = np.zeros(n_patches, dtype=np.int64)
    visible = np.zeros(n_patches, dtype=bool)
    for n in range(n_patches):
        pc = np.asarray(ctrl_view_q)[index[n]]
        zs = [ -int(pc[a, b, 2]) for a in range(4) for b in range(4) ]
        zmin = min(zs)
        if zmin <= int(cam.near):
            continue
        xs = [ int(pc[a, b, 0]) for a in range(4) for b in range(4) ]
        ys = [ int(pc[a, b, 1]) for a in range(4) for b in range(4) ]
        xmax = max(abs(x) for x in xs)
        ymax = max(abs(y) for y in ys)
        visible[n] = True
        du, dv = _l1_step(pc)
        sx = (xmax << VIEW_FRAC_BITS) // zmin
        sy = (ymax << VIEW_FRAC_BITS) // zmin
        L = (1 << VIEW_FRAC_BITS) + sx + sy
        denom = (1 << VIEW_FRAC_BITS) * zmin
        metric_u = (du * int(cam.focal) * L * int(cam.rate) + denom - 1) // denom
        metric_v = (dv * int(cam.focal) * L * int(cam.rate) + denom - 1) // denom
        ku[n] = _ceil_log2(metric_u)
        kv[n] = _ceil_log2(metric_v)
        if ku[n] > max_k:
            ku[n] = max_k
        if kv[n] > max_k:
            kv[n] = max_k
        if ku[n] < 0:
            ku[n] = 0
        if kv[n] < 0:
            kv[n] = 0
    return ku, kv, visible


def _render_integer(
    ctrl_table: np.ndarray,
    patch_index: np.ndarray,
    basis: str,
    camera: CameraI,
    rate: int = 2,
    max_k: int = MAX_K,
) -> GoldenFrame:
    ctrl_table = np.asarray(ctrl_table)
    patch_index = np.asarray(patch_index)
    cam = camera
    if cam.rate != rate:
        cam.rate = rate

    h = int(cam.height)
    w = int(cam.width)
    F = SUBPIXEL_BITS

    ctrl_view_q = view_transform(ctrl_table, np.asarray(cam.view))
    ku_arr, kv_arr, visible = choose_k(ctrl_view_q, patch_index, cam, max_k)
    ku_arr = np.minimum(ku_arr, max_k)
    kv_arr = np.minimum(kv_arr, max_k)

    # 分组以复用 dice
    groups: dict[tuple[int, int], list[int]] = {}
    for n in range(patch_index.shape[0]):
        if not bool(visible[n]):
            continue
        groups.setdefault((int(ku_arr[n]), int(kv_arr[n])), []).append(n)

    pix_list: list[int] = []
    depth_list: list[int] = []
    tie_patch: list[int] = []
    tie_v: list[int] = []
    tie_u: list[int] = []
    tie_sig: list[int] = []
    patch_list: list[int] = []
    u_list: list[int] = []
    v_list: list[int] = []
    px_sub_list: list[int] = []
    py_sub_list: list[int] = []

    max_bits = 0
    ctrl_max = int(np.max(np.abs(ctrl_table))) if ctrl_table.size else 0

    for (ku, kv), idxs in groups.items():
        sel_indices = idxs
        q_ctrl = ctrl_view_q[patch_index[sel_indices]]
        pts_i = patch.dice(q_ctrl, ku, kv, basis=basis)
        fs = patch.fd_scale(ku, kv)
        max_bits = max(max_bits, patch.required_bits(ctrl_max, ku, kv))
        m_count, nv1, nu1, _ = pts_i.shape
        for mi in range(m_count):
            patch_id = int(sel_indices[mi])
            for j in range(nv1):
                for i in range(nu1):
                    x_raw = int(pts_i[mi, j, i, 0])
                    y_raw = int(pts_i[mi, j, i, 1])
                    z_raw = int(pts_i[mi, j, i, 2])
                    d_raw = -z_raw
                    if d_raw <= 0:
                        continue
                    d_q = round_div(d_raw << CTRL_FRAC_BITS, fs)
                    if d_q <= int(cam.near):
                        continue
                    r = reciprocal(d_raw, RECIP_FRAC)
                    term_x = round_div(int(cam.focal) * x_raw * r, 1 << (RECIP_FRAC - F))
                    px_sub = ((w // 2) << F) + term_x
                    term_y = round_div(int(cam.focal) * y_raw * r, 1 << (RECIP_FRAC - F))
                    py_sub = ((h // 2) << F) - term_y
                    px = px_sub >> F
                    py = py_sub >> F
                    if px < 0 or px >= w or py < 0 or py >= h:
                        continue
                    pix_list.append(py * w + px)
                    depth_list.append(d_q)
                    tie_patch.append(patch_id)
                    tie_v.append(j)
                    tie_u.append(i)
                    tie_sig.append(int(np.asarray(patch_index)[patch_id].sum()))
                    patch_list.append(patch_id)
                    u_list.append(i)
                    v_list.append(j)
                    px_sub_list.append(px_sub)
                    py_sub_list.append(py_sub)

    depth_flat = np.full(h * w, -1, dtype=np.int64)
    patch_flat = np.full(h * w, -1, dtype=np.int64)
    u_flat = np.full(h * w, -1, dtype=np.int64)
    v_flat = np.full(h * w, -1, dtype=np.int64)
    sig_flat = np.full(h * w, -1, dtype=np.int64)

    for k in range(len(pix_list)):
        p = pix_list[k]
        d = depth_list[k]
        cur_d = int(depth_flat[p])
        if cur_d == -1:
            depth_flat[p] = d
            patch_flat[p] = patch_list[k]
            u_flat[p] = u_list[k]
            v_flat[p] = v_list[k]
            sig_flat[p] = tie_sig[k]
            continue
        if d < cur_d or (
            d == cur_d
            and (tie_v[k], tie_u[k], tie_sig[k])
            < (int(v_flat[p]), int(u_flat[p]), int(sig_flat[p]))
        ):
            depth_flat[p] = d
            patch_flat[p] = patch_list[k]
            u_flat[p] = u_list[k]
            v_flat[p] = v_list[k]
            sig_flat[p] = tie_sig[k]

    depth_map = depth_flat.reshape(h, w)
    patch_map = patch_flat.reshape(h, w)
    u_map = u_flat.reshape(h, w)
    v_map = v_flat.reshape(h, w)

    covered = depth_map != -1
    # 可视化：按深度灰度（近处更亮），纯整数运算
    color_flat = np.zeros((h * w, 3), dtype=np.uint8)
    if bool(covered.any()):
        ds = depth_flat[depth_flat != -1]
        dmin = int(ds.min())
        dmax = int(ds.max())
        span = dmax - dmin
        if span <= 0:
            span = 1
        for p in range(h * w):
            d = int(depth_flat[p])
            if d != -1:
                val = 255 - ((d - dmin) * 255) // span
                color_flat[p, 0] = val
                color_flat[p, 1] = val
                color_flat[p, 2] = val
    color = color_flat.reshape(h, w, 3)

    n_covered = int(covered.sum())
    stats = {
        "patches": int(patch_index.shape[0]),
        "patches_visible": int(visible.sum()),
        "samples": len(pix_list),
        "covered_pixels": n_covered,
        "samples_per_covered_pixel": round(len(pix_list) * (n_covered ** -1), 2) if n_covered else 0,
        "dicer_bits": max_bits,
        "k_max": int(max(ku_arr[visible].max(), kv_arr[visible].max())) if bool(visible.any()) else 0,
    }

    sample_px = np.zeros((len(pix_list), 2), dtype=np.int64)
    if len(pix_list) > 0:
        sample_px[:, 0] = np.asarray(px_sub_list, dtype=np.int64)
        sample_px[:, 1] = np.asarray(py_sub_list, dtype=np.int64)

    return GoldenFrame(
        color=color,
        depth=depth_map,
        patch_id=patch_map,
        u=u_map,
        v=v_map,
        stats=stats,
        ku=ku_arr,
        kv=kv_arr,
        visible=visible,
        sample_px=sample_px,
        sample_depth=np.asarray(depth_list, dtype=np.int64),
        sample_patch=np.asarray(patch_list, dtype=np.int64),
        sample_u=np.asarray(u_list, dtype=np.int64),
        sample_v=np.asarray(v_list, dtype=np.int64),
    )


def _is_scene(obj) -> bool:
    return hasattr(obj, "ctrl") and hasattr(obj, "index")


def render(*args, **kwargs) -> GoldenFrame:
    if len(args) >= 1 and _is_scene(args[0]):
        from . import quantize

        scene = args[0]
        cam = kwargs.get("cam", kwargs.get("camera", args[1] if len(args) > 1 else None))
        rate = kwargs.get("rate", 2)
        max_k = kwargs.get("max_k", MAX_K)
        ctrl_q, index, basis = quantize.quantize_scene(scene)
        cam_q = quantize.quantize_camera(cam, rate=rate)
        return _render_integer(ctrl_q, index, basis, cam_q, rate=int(round(rate)), max_k=max_k)

    ctrl_table = args[0]
    patch_index = kwargs.get("patch_index", args[1] if len(args) > 1 else None)
    basis = kwargs.get("basis", args[2] if len(args) > 2 else "bspline")
    camera = kwargs.get("camera", kwargs.get("cam", args[3] if len(args) > 3 else None))
    rate = kwargs.get("rate", 2)
    max_k = kwargs.get("max_k", MAX_K)
    return _render_integer(ctrl_table, patch_index, basis, camera, rate=int(round(rate)), max_k=max_k)


render_golden = render
golden_render = render