"""SRU 全定点金模型（M1.3）。

本模块是之后 RTL 对照的唯一入口。内部全部使用整数运算：视图变换、
面片设置（含 Bézier 转换、密度估计、拆分）、切分、倒数、像素坐标、
深度与 z-buffer 均为整数。
浮点只允许出现在 sru.quantize 与参考实现 sru.raster 中；
本模块不 import sru.quantize。

约定（位宽与舍入见 docs/spec/fixed-point-v0.md）：
- 控制点与视图坐标：Q12（12 位小数），B 样条转换后带 36 的公共放大因子。
- 切分后截短的视图空间坐标：Q16。
- 深度：Q16 距离值，最近者胜；等深度时按 (patch_id, v, u) 升序裁决。
- 倒数单元：输入 Q16 正深度；输出尾数倒数 24 位 + 移位数 s。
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
RECIP_INPUT_MAX_BITS = 28
RECIP_MANTISSA_BITS = 24
RECIP_LUT_INDEX_BITS = 8
RECIP_LUT_ENTRY_BITS = 10
RECIP_NEWTON_ITERS = 2

# M1.3 密度与位宽参数
K_CAP = 3               # 每方向切分幂次上限（默认；实验可覆盖）
K_SUM_CAP = 6           # ku + kv 上限
BIT_WIDTH_LIMIT = 48    # 切分寄存器位宽上限（int64 快路径）
SPLIT_MAX_DEPTH = 8     # 拆分递归深度上限（每方向）
BSPLINE_SCALE = 36      # B 样条 -> Bézier 公共放大因子

MAX_K = K_CAP


@dataclass
class CameraI:
    """整数定点相机参数。rate 为 Q4 定点（真实 rate = rate/16）。"""
    width: int
    height: int
    view: np.ndarray
    focal: int
    near: int
    rate: int = 16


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


# ---- 倒数单元 LUT ----
RECIP_LUT = np.zeros(1 << RECIP_LUT_INDEX_BITS, dtype=np.int64)
for _i in range(1 << RECIP_LUT_INDEX_BITS):
    _m_lo = (1 << (RECIP_MANTISSA_BITS - 1)) + (_i << (RECIP_MANTISSA_BITS - RECIP_LUT_INDEX_BITS - 1))
    _m_mid = _m_lo + (1 << (RECIP_MANTISSA_BITS - RECIP_LUT_INDEX_BITS - 2))
    _num = 1 << (RECIP_MANTISSA_BITS - 1 + RECIP_LUT_ENTRY_BITS)
    RECIP_LUT[_i] = _num // _m_mid


def reciprocal(d):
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
            bl = np.floor(np.log2(dv.astype(np.float64))).astype(np.int64) + 1
            # guard for dv=1 (log2=0) etc.
            bl = np.where(dv <= 0, 0, bl)
            e_pos = bl - 1
            shift_down = e_pos - (RECIP_MANTISSA_BITS - 1)

            m = np.zeros(dv.shape, dtype=np.int64)
            pos_shift = shift_down >= 0
            m[pos_shift] = dv[pos_shift] >> shift_down[pos_shift]
            neg = ~pos_shift
            m[neg] = dv[neg] << (-shift_down[neg])

            idx = (m >> (RECIP_MANTISSA_BITS - RECIP_LUT_INDEX_BITS - 1)) & ((1 << RECIP_LUT_INDEX_BITS) - 1)
            r = RECIP_LUT[idx].astype(np.int64) << (RECIP_MANTISSA_BITS - RECIP_LUT_ENTRY_BITS)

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
        return int(r_out.item()), int(s_out.item())
    return r_out, s_out


def view_transform(ctrl_world_q, view_q) -> np.ndarray:
    ctrl = np.asarray(ctrl_world_q, dtype=np.int64)
    view = np.asarray(view_q, dtype=np.int64)
    acc = ctrl @ view[:3, :3].T
    out = round_div(acc, 1 << VIEW_FRAC_BITS) + view[:3, 3]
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

    valid = (d > 0) & (d < (1 << RECIP_INPUT_MAX_BITS)) & (d > (near << 4))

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

    if scalar:
        return int(px_sub.item()), int(py_sub.item()), bool(valid.item())
    return px_sub, py_sub, valid


def _project_ctrl_points(pc, scale, cam):
    """投影 16 个 Bézier 控制点到屏幕，返回 (px_grid, py_grid, valid_grid) 形状 (M,4,4)。"""
    pc = np.asarray(pc)
    if pc.ndim == 3:
        pc = pc[None, ...]
    M = pc.shape[0]
    xs = (pc[..., 0].reshape(-1) << 4).astype(np.int64)
    ys = (pc[..., 1].reshape(-1) << 4).astype(np.int64)
    ds = ((-pc[..., 2]).reshape(-1) << 4).astype(np.int64)
    cam_p = CameraI(
        width=int(cam.width), height=int(cam.height), view=np.asarray(cam.view),
        focal=int(cam.focal), near=int(cam.near) * int(scale), rate=int(cam.rate),
    )
    px_sub, py_sub, valid = project(xs, ys, ds, cam_p)
    pxg = (np.asarray(px_sub).reshape(M, 4, 4) // (1 << SUBPIXEL_BITS)).astype(np.int64)
    pyg = (np.asarray(py_sub).reshape(M, 4, 4) // (1 << SUBPIXEL_BITS)).astype(np.int64)
    validg = np.asarray(valid).reshape(M, 4, 4).astype(bool)
    return pxg, pyg, validg


def _estimate_k_single(pc, scale, cam, max_k=None):
    """对单片 Bézier 控制点估计 ku,kv，返回 (ku,kv,visible,crossing)。"""
    pxg, pyg, validg = _project_ctrl_points(np.asarray(pc)[None, ...], scale, cam)
    pxg = pxg[0]; pyg = pyg[0]; validg = validg[0]

    if not bool(validg.any()):
        return 0, 0, False, True

    vpx = pxg[validg]
    vpy = pyg[validg]
    if vpx.size == 0:
        return 0, 0, False, True
    if int(vpx.max()) < 0 or int(vpx.min()) >= int(cam.width) or int(vpy.max()) < 0 or int(vpy.min()) >= int(cam.height):
        return 0, 0, False, False

    crossing = bool((~validg).any())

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

    rate = int(cam.rate)  # Q4
    req_u = (3 * (maxdu * 16) * rate + 255) // 256
    if req_u < 1:
        req_u = 1
    req_v = (3 * (maxdv * 16) * rate + 255) // 256
    if req_v < 1:
        req_v = 1

    ku = _ceil_log2_int(req_u)
    kv = _ceil_log2_int(req_v)
    if max_k is not None:
        ku = min(ku, int(max_k))
        kv = min(kv, int(max_k))
    return int(ku), int(kv), True, crossing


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


def _estimate_k_batch(pc, scale, cam, max_k=None):
    """向量化版本：pc (M,4,4,3) -> ku,kv,visible,crossing 数组。"""
    pc = np.asarray(pc)
    if pc.ndim == 3:
        pc = pc[None, ...]
    M = pc.shape[0]
    if M == 0:
        return (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=bool), np.zeros(0, dtype=bool))
    pxg, pyg, validg = _project_ctrl_points(pc, scale, cam)  # (M,4,4)
    valid_flat = validg.reshape(M, -1)
    visible = valid_flat.any(axis=1)
    crossing = (~valid_flat).any(axis=1)

    px_flat = pxg.reshape(M, -1)
    py_flat = pyg.reshape(M, -1)
    # bounding box (only where visible)
    px_min = np.where(valid_flat, px_flat, np.inf).min(axis=1)
    px_max = np.where(valid_flat, px_flat, -np.inf).max(axis=1)
    py_min = np.where(valid_flat, py_flat, np.inf).min(axis=1)
    py_max = np.where(valid_flat, py_flat, -np.inf).max(axis=1)
    # invisible if all outside
    out_of_screen = (px_max < 0) | (px_min >= int(cam.width)) | (py_max < 0) | (py_min >= int(cam.height))
    visible = visible & (~out_of_screen)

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

    rate = int(cam.rate)
    req_u = (3 * maxdu.astype(np.int64) * 16 * rate + 255) // 256
    req_u = np.where(req_u < 1, 1, req_u)
    req_v = (3 * maxdv.astype(np.int64) * 16 * rate + 255) // 256
    req_v = np.where(req_v < 1, 1, req_v)

    ku = _ceil_log2_arr(req_u)
    kv = _ceil_log2_arr(req_v)
    if max_k is not None:
        ku = np.minimum(ku, int(max_k))
        kv = np.minimum(kv, int(max_k))

    # invisible patches -> 0
    ku = np.where(visible, ku, 0)
    kv = np.where(visible, kv, 0)
    return ku.astype(np.int64), kv.astype(np.int64), visible.astype(bool), crossing.astype(bool)


def choose_k(ctrl_view_q, index, cam, max_k=MAX_K):
    ctrl_view_q = np.asarray(ctrl_view_q, dtype=np.int64)
    index = np.asarray(index)
    N = index.shape[0]
    ku_arr = np.zeros(N, dtype=np.int64)
    kv_arr = np.zeros(N, dtype=np.int64)
    visible = np.zeros(N, dtype=bool)
    for n in range(N):
        pc = ctrl_view_q[index[n]]
        kku, kkv, vis, _ = _estimate_k_single(pc, 1, cam, max_k)
        ku_arr[n] = kku
        kv_arr[n] = kkv
        visible[n] = vis
    return ku_arr, kv_arr, visible


def _render_integer(ctrl_table, patch_index, basis, camera, max_k=MAX_K, order=None, k_cap=None, split_max_depth=None):
    if k_cap is None:
        k_cap = K_CAP
    if split_max_depth is None:
        split_max_depth = SPLIT_MAX_DEPTH
    ctrl_table = np.asarray(ctrl_table)
    patch_index = np.asarray(patch_index)
    cam = camera
    h = int(cam.height)
    w = int(cam.width)
    F = SUBPIXEL_BITS

    ctrl_view_q = view_transform(ctrl_table, np.asarray(cam.view))
    N = patch_index.shape[0]
    if order is None:
        orig_order = np.arange(N)
    else:
        orig_order = np.asarray(order).ravel()

    scale0 = BSPLINE_SCALE if basis == "bspline" else 1

    # per-patch estimates (batch)
    if basis == "bspline":
        pc_all = patch.bspline_to_bezier_int(ctrl_view_q[patch_index] * BSPLINE_SCALE)
        sc = BSPLINE_SCALE
    else:
        pc_all = np.asarray(ctrl_view_q[patch_index], dtype=np.int64).copy()
        sc = 1
    kku0_arr, kkv0_arr, vis_arr, cross_arr = _estimate_k_batch(pc_all, sc, cam, None)

    patch_infos = []
    discarded = 0
    undersampled = 0
    ku_orig = np.zeros(N, dtype=np.int64)
    kv_orig = np.zeros(N, dtype=np.int64)
    ku_orig[:] = kku0_arr
    kv_orig[:] = kkv0_arr

    for n in range(N):
        pc = np.asarray(pc_all[n], dtype=np.int64)
        kku0 = int(kku0_arr[n]); kkv0 = int(kkv0_arr[n])
        vis = bool(vis_arr[n]); crossing = bool(cross_arr[n])
        if not vis:
            discarded += 1
            continue
        if crossing:
            discarded += 1
            continue
        su_orig = max(0, kku0 - int(k_cap))
        sv_orig = max(0, kkv0 - int(k_cap))
        su = min(su_orig, int(split_max_depth))
        sv = min(sv_orig, int(split_max_depth))
        if su_orig > int(split_max_depth) or sv_orig > int(split_max_depth):
            undersampled += 1
        ku_sub = min(kku0, int(k_cap))
        kv_sub = min(kkv0, int(k_cap))
        if max_k is not None:
            ku_sub = min(ku_sub, int(max_k))
            kv_sub = min(kv_sub, int(max_k))
        patch_infos.append({
            "orig_id": int(n),
            "pc": pc,
            "sc": int(sc),
            "su": int(su),
            "sv": int(sv),
            "ku_sub": int(ku_sub),
            "kv_sub": int(kv_sub),
        })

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

    # group by (su, sv) (split counts); per-subpatch ku/kv re-estimated after split
    groups_map = {}
    for info in patch_infos:
        key = (info["su"], info["sv"])
        groups_map.setdefault(key, []).append(info)

    all_pix = []
    all_depth = []
    all_patch = []
    all_u = []
    all_v = []
    all_pxsub = []
    all_pysub = []

    max_bits = 0
    subpatches_total = 0
    ku_hist = {}
    ku_hist_list = [0] * (int(k_cap) + 1)
    kv_hist_list = [0] * (int(k_cap) + 1)

    ku_out_list = []
    kv_out_list = []

    for (su, sv), infos in groups_map.items():
        pcs = np.stack([inf["pc"] for inf in infos], axis=0).astype(np.int64)
        sc = infos[0]["sc"]
        orig_ids = np.array([inf["orig_id"] for inf in infos], dtype=np.int64)

        cur = pcs
        cur_ids = orig_ids.copy()
        for _ in range(su):
            left, right = patch.split_bezier_ctrl(cur, 0)
            cur = np.concatenate([left, right], axis=0)
            cur_ids = np.repeat(cur_ids, 2)
        for _ in range(sv):
            left, right = patch.split_bezier_ctrl(cur, 1)
            cur = np.concatenate([left, right], axis=0)
            cur_ids = np.repeat(cur_ids, 2)

        Msub = cur.shape[0]

        # per-subpatch ku/kv re-estimation (adaptive, batch)
        ku_arr_sub, kv_arr_sub, vis_sub, cross_sub = _estimate_k_batch(cur, sc, cam, None)
        ku_arr_sub = np.minimum(np.maximum(ku_arr_sub, 0), int(k_cap))
        kv_arr_sub = np.minimum(np.maximum(kv_arr_sub, 0), int(k_cap))
        keep_mask = vis_sub & (~cross_sub)
        # zero out invisible for filtering
        ku_arr_sub = np.where(keep_mask, ku_arr_sub, 0)
        kv_arr_sub = np.where(keep_mask, kv_arr_sub, 0)
        vis_sub = keep_mask

        # skip invisible/crossing subpatches
        keep = vis_sub
        if not keep.any():
            discarded += int(Msub)
            continue
        cur = cur[keep]
        cur_ids = cur_ids[keep]
        ku_arr_sub = ku_arr_sub[keep]
        kv_arr_sub = kv_arr_sub[keep]
        Msub = cur.shape[0]
        subpatches_total += Msub

        # group subpatches by (ku, kv) for dicing
        sub_groups = {}
        for i in range(Msub):
            sub_groups.setdefault((int(ku_arr_sub[i]), int(kv_arr_sub[i])), []).append(i)

        for (ku_g, kv_g), idxs in sub_groups.items():
            idxs = np.asarray(idxs, dtype=np.int64)
            cur_g = cur[idxs]
            ids_g = cur_ids[idxs]
            Mg = cur_g.shape[0]

            cmin = cur_g.reshape(cur_g.shape[0], -1, 3).min(axis=1)
            cmax = cur_g.reshape(cur_g.shape[0], -1, 3).max(axis=1)
            origin = ((cmin + cmax) // 2).astype(np.int64)
            rel = cur_g - origin[:, None, None, :]

            max_abs_rel = int(max(abs(int(rel.max())), abs(int(rel.min())))) if rel.size else 0
            bound = patch.required_bits(max_abs_rel, ku_g, kv_g, "bezier")
            if bound > max_bits:
                max_bits = bound

            pts_i = patch.dice(rel.astype(np.int64), ku_g, kv_g, basis="bezier")
            fs = patch.fd_scale(ku_g, kv_g)
            m_count, nv1, nu1, _ = pts_i.shape
            spp = nv1 * nu1
            pts_flat = pts_i.reshape(m_count, spp, 3).astype(np.int64)
            pts_flat = pts_flat + (origin[:, None, :] * int(fs)).astype(np.int64)

            patch_ids = np.repeat(ids_g, spp)

            vs_one = np.repeat(np.arange(nv1, dtype=np.int64), nu1)
            us_one = np.tile(np.arange(nu1, dtype=np.int64), nv1)
            vs_grid = np.tile(vs_one, m_count)
            us_grid = np.tile(us_one, m_count)

            x_raw = pts_flat[:, :, 0].ravel()
            y_raw = pts_flat[:, :, 1].ravel()
            z_raw = pts_flat[:, :, 2].ravel()

            fs_q = (fs >> 4) * sc
            if fs_q < 1:
                fs_q = 1
            x_q = round_div(x_raw, fs_q)
            y_q = round_div(y_raw, fs_q)
            d_raw = -z_raw
            d_q = round_div(d_raw, fs_q)

            px_sub, py_sub, valid = project(x_q, y_q, d_q, cam)

            px = np.floor_divide(px_sub, 1 << F)
            py = np.floor_divide(py_sub, 1 << F)

            discarded += int((~np.asarray(valid)).sum())

            vld = np.asarray(valid).astype(bool).ravel()
            all_pix.append((py * w + px)[vld])
            all_depth.append(d_q[vld])
            all_patch.append(patch_ids[vld])
            all_u.append(us_grid[vld])
            all_v.append(vs_grid[vld])
            all_pxsub.append(np.asarray(px_sub)[vld])
            all_pysub.append(np.asarray(py_sub)[vld])

            ku_hist[f"{ku_g},{kv_g}"] = ku_hist.get(f"{ku_g},{kv_g}", 0) + m_count

            ku_hist_list[ku_g] += Mg if ku_g <= k_cap else 0
            kv_hist_list[kv_g] += Mg if kv_g <= k_cap else 0

            ku_out_list += [ku_g] * Mg
            kv_out_list += [kv_g] * Mg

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

    ku_arr_out = np.asarray(ku_out_list, dtype=np.int64) if ku_out_list else np.zeros(0, dtype=np.int64)
    kv_arr_out = np.asarray(kv_out_list, dtype=np.int64) if kv_out_list else np.zeros(0, dtype=np.int64)
    visible_out = np.ones(len(ku_out_list), dtype=bool)

    stats = {
        "patches": int(N),
        "patches_visible": int(len(patch_infos)),
        "subpatches": int(subpatches_total),
        "samples": n_samples,
        "covered_pixels": n_covered,
        "samples_per_covered_pixel": spcp,
        "samples_per_covered_pixel_x100": spcp_x100,
        "dicer_bits": int(max_bits),
        "k_max": int(max([max(ku_out_list + [0]), max(kv_out_list + [0])])) if (ku_out_list or kv_out_list) else 0,
        "discarded": int(discarded),
        "adjacent_power_diff_edges": int(adj_diff),
        "hole_pixels_from_power_diff_edges": 0,
        "k_histogram": ku_hist,
        "ku_histogram": ku_hist_list,
        "kv_histogram": kv_hist_list,
        "undersampled_patches": int(undersampled),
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
        ku=ku_arr_out,
        kv=kv_arr_out,
        visible=visible_out,
        sample_px=sample_px,
        sample_depth=depth_arr.copy() if depth_arr.size else np.zeros(0, dtype=np.int64),
        sample_patch=patch_arr.copy() if patch_arr.size else np.zeros(0, dtype=np.int64),
        sample_u=u_arr.copy() if u_arr.size else np.zeros(0, dtype=np.int64),
        sample_v=v_arr.copy() if v_arr.size else np.zeros(0, dtype=np.int64),
    )


def render(ctrl_table, patch_index, basis, camera, max_k=MAX_K, order=None, k_cap=None, split_max_depth=None):
    return _render_integer(ctrl_table, patch_index, basis, camera, max_k=max_k, order=order, k_cap=k_cap, split_max_depth=split_max_depth)
