"""微四边形填充（M1.8 正式模块；来自 M1.7 实验，规则 C + 缝合）。

可见性一级的正式实现：切分间距按目标 g 像素选择，相邻 2x2 采样点构成微四边形，
按「像素中心在四边形内」精确覆盖（左上规则），深度、u、v 在四边形内插值，
法线插值后归一化；相邻子片的公共边由 `sru.core.stitch` 补扇形。默认不外扩。

与 golden 的关系：复用 `golden.view_transform` / `golden._estimate_k_batch` /
`golden.project`、`patch.split_bezier_ctrl` / `patch.required_bits` /
`patch.dice_with_tangents`、`normal.normal_from_tangents` 等整数模块。golden 的
拆分控制流在 `prepare()` 里按 `_render_integer` 的原逻辑重写，
`tests/test_microquad.py::test_point_rule_matches_golden` 用逐位一致锁定它。

定点约定见 `docs/spec/fixed-point-v0.md`「微四边形填充」一节：
屏幕坐标 Q4（像素中心 px*16+8），深度 Q16，u/v Q16，法线 Q1.14，
边函数 Q8 面积单位，半像素 = 8 个 Q4 单位，保守外扩用 L1 长度上界。
本模块没有浮点、没有真除法（`tests/test_golden.py` 的 AST 检查覆盖）。

发射顺序：面片提交顺序 -> 子片遍历顺序 -> 微四边形行 j -> 列 i ->
四边形内像素扫描顺序（先 py 后 px）-> 该子片的缝合扇形（在全部四边形之后）。
z-buffer 裁决（0.7.0，计划书已定事项第 34 条）：深度小者胜；深度相等时 64 位
G-buffer 字（无符号）小者胜；两者都相等的片段在硬件可见的输出上不可区分。
裁决与处理顺序无关，所以发射顺序只影响周期，不影响画面。
"""

from __future__ import annotations

import numpy as np

from . import golden, patch, normal
from . import xp as _xp

RULES = ("point", "bbox", "exact_flat", "exact_interp")
G_VALUES = (16, 24, 32, 48, 64)  # Q4 的目标间距：1.0, 1.5, 2.0, 3.0, 4.0 像素

_Q4 = 16                 # 1 像素的 Q4 单位
_HALF_PIXEL = 8          # 半个像素的 Q4 单位
_SCREEN_Y_DOWN = 1       # 屏幕 y 向下（与 golden 一致）


def density_from_g(g_q4: int, chord_q4: int = 0) -> dict:
    """目标间距 g（Q4 定点，16 = 1 像素）。

    chord_q4 > 0 时再叠一条**弦高准则**：每段微四边形边相对真实三次曲线的弦高
    不超过 chord_q4 个 Q4 单位（见 `_chord_k`）。
    """
    g_q4 = int(g_q4)
    if g_q4 < 1:
        raise ValueError("g_q4 必须 >= 1")
    return {"kind": "target_g", "g_q4": g_q4, "chord_q4": int(chord_q4)}


def density_safety(safety: int = 3, rate: int = 16) -> dict:
    """golden 原密度公式（安全系数 rate=Q4 的 1.0 = 16）。"""
    return {"kind": "safety", "safety": int(safety), "rate": int(rate)}


def _ceil_div(a, b: int):
    """整数 ceil(a/b)，b>0，支持负数（Python 的 // 向下取整）。"""
    xp = _xp.module_of(a)
    return -((-xp.asarray(a, dtype=xp.int64)) // int(b))


def _round_div_half_even(num, den: int):
    """整数「半到偶」舍入除法，复刻 np.rint(num/den)（den>0）。"""
    xp = _xp.module_of(num)
    num = xp.asarray(num, dtype=xp.int64)
    den = int(den)
    q = xp.floor_divide(num, den)
    r = num - q * den          # 0 <= r < den
    twice = 2 * r
    inc = (twice > den) | ((twice == den) & ((q & 1) == 1))
    return q + inc.astype(xp.int64)


def _estimate_lengths(pcs, sc: int, cam):
    """复用 golden 的投影/可见性/相邻控制点间距估计，只取长度与掩码。"""
    return golden._estimate_lengths_batch(pcs, sc, cam)


_BW_THRESH: dict = {}


def _bw_exceed_threshold(ku: int, kv: int) -> int:
    """`patch.required_bits(ca, ku, kv, "bezier") > DICER_REG_BITS` 的最小 ca。

    required_bits 的界是 `ca * coef(ku,kv)`（ca >= 0），所以「超过寄存器位宽」
    等价于 `ca >= ceil(2^(bits-1) / coef)`。批量判定因此只是一次整数比较：
    逐子片调用 required_bits 是纯 Python 开销，且 ca*coef 在批量乘法里有溢出风险。
    """
    key = (int(ku), int(kv))
    hit = _BW_THRESH.get(key)
    if hit is not None:
        return hit
    coef = int(patch.required_bits_coef(int(ku), int(kv), "bezier"))
    thr = (1 << 62) if coef <= 0 else -(-(1 << (int(golden.DICER_REG_BITS) - 1)) // coef)
    _BW_THRESH[key] = thr
    return thr


def _bw_exceed(max_abs_rel, ku, kv):
    """逐元素：`patch.required_bits(ca, ku, kv, "bezier") > DICER_REG_BITS`。"""
    ca = np.asarray(_xp.asnumpy(max_abs_rel), dtype=np.int64)
    ku = np.asarray(_xp.asnumpy(ku))
    kv = np.asarray(_xp.asnumpy(kv))
    out = np.zeros(ca.shape, dtype=bool)
    if ca.size == 0:
        return out
    for a, b in np.unique(np.stack([ku, kv], axis=1), axis=0):
        m = (ku == a) & (kv == b)
        out |= m & (ca >= _bw_exceed_threshold(int(a), int(b)))
    return out


def _ks_from_lengths(maxdu, maxdv, density: dict):
    """间距（像素）-> 每方向所需步数 -> 2 的幂次。"""
    L_u = np.maximum(np.asarray(maxdu, dtype=np.int64), 1)
    L_v = np.maximum(np.asarray(maxdv, dtype=np.int64), 1)
    if density["kind"] == "target_g":
        g = int(density["g_q4"])
        req_u = (L_u * _Q4 + g - 1) // g
        req_v = (L_v * _Q4 + g - 1) // g
    else:
        saf = int(density["safety"])
        rate = int(density["rate"])
        req_u = (saf * L_u * rate + 15) // 16
        req_v = (saf * L_v * rate + 15) // 16
    req_u = np.maximum(req_u, 1)
    req_v = np.maximum(req_v, 1)
    return golden._ceil_log2_arr(req_u), golden._ceil_log2_arr(req_v)


def _chord_k(pcs, sc: int, cam, chord_q4: int):
    """弦高准则：每方向所需的切分幂次，使每段微四边形边的屏幕弦高 ≤ chord_q4。

    三次 Bézier 的一段相对其弦的偏差有上界 `(3/4)·max(|P0-2P1+P2|, |P1-2P2+P3|)`
    （控制多边形的二阶差分；长度取 L1，是欧氏长度的上界，所以结论保守）。
    再细分一次（幂次 +1）时子控制多边形的二阶差分恰好减到 1/4，所以
    `4^k ≥ 3H/(4ε)` 即可，k = ceil(log4(need))。

    输入用的是**投影后的控制点**（Q4 像素），所以 H 与 ε 都是 Q4 单位，全程整数。
    落在近平面后的控制点（valid=False）不参与差分，避免投影值爆炸。
    """
    chord_q4 = int(chord_q4)
    pcs = _xp.asnumpy(pcs)
    n = int(pcs.shape[0]) if np.ndim(pcs) >= 3 else 1
    if chord_q4 <= 0 or n == 0:
        return np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64)
    pxg, pyg, validg = golden._project_ctrl_points(np.asarray(pcs), sc, cam)
    # 无效点的坐标清零，并在差分后按有效三元组掩码
    vx = np.where(validg, pxg, 0)
    vy = np.where(validg, pyg, 0)

    def _max_d2(x, y, axis):
        if axis == 1:
            d2x = x[:, :, :-2] - 2 * x[:, :, 1:-1] + x[:, :, 2:]
            d2y = y[:, :, :-2] - 2 * y[:, :, 1:-1] + y[:, :, 2:]
            ok = validg[:, :, :-2] & validg[:, :, 1:-1] & validg[:, :, 2:]
        else:
            d2x = x[:, :-2, :] - 2 * x[:, 1:-1, :] + x[:, 2:, :]
            d2y = y[:, :-2, :] - 2 * y[:, 1:-1, :] + y[:, 2:, :]
            ok = validg[:, :-2, :] & validg[:, 1:-1, :] & validg[:, 2:, :]
        d2 = np.abs(d2x) + np.abs(d2y)
        d2 = np.where(ok, d2, 0)
        return d2.reshape(d2.shape[0], -1).max(axis=1) if d2.size else np.zeros(n, dtype=np.int64)

    h_u = _max_d2(vx, vy, 1).astype(np.int64)
    h_v = _max_d2(vx, vy, 2).astype(np.int64)

    def _k_from_h(h):
        # need = ceil(3H / (4 eps))
        need = (3 * h + 4 * chord_q4 - 1) // (4 * chord_q4)
        k = np.zeros_like(need)
        step = np.ones_like(need, dtype=bool)
        for _ in range(12):
            grow = step & ((np.int64(1) << (2 * k)) < need)
            if not bool(grow.any()):
                break
            k = k + grow.astype(k.dtype)
            step = grow
        return k

    return _k_from_h(h_u), _k_from_h(h_v)


def _patch_edges(index_row):
    idxp = np.asarray(index_row).reshape(4, 4)
    return {
        "u0": tuple(idxp[0, :].tolist()),
        "u1": tuple(idxp[-1, :].tolist()),
        "v0": tuple(idxp[:, 0].tolist()),
        "v1": tuple(idxp[:, -1].tolist()),
    }


class Prepared:
    """一次（场景，镜头，密度）的切分/投影结果，可被多个填充规则复用。"""

    __slots__ = ("width", "height", "basis", "cam",
                 "vx", "vy", "vd", "vu", "vv", "vnx", "vny", "vnz", "va",
                 "vpatch", "vsub", "vulocal", "vvlocal", "vvalid",
                 "q0", "q1", "q2", "q3", "qpatch", "qsub", "qlocal",
                 "subpatches", "stats", "n_vertices", "n_quads", "accepted",
                 "patch_index", "subs", "sub_pc", "qseam", "qpad", "stitch", "pc_all", "seam_pairs",
                 "qcull", "qbucket", "_dev_cache",
                 "cull_backface_count", "cull_backface_samples", "alpha_test",
                 "color_map", "n_seam_vertices")


# M4.4：8×8 有序抖动（Bayer）阈值，Q8（2..254）。屏幕空间固定图案，不随帧变化。
BAYER8 = np.array([
    [0, 32, 8, 40, 2, 34, 10, 42],
    [48, 16, 56, 24, 50, 18, 58, 26],
    [12, 44, 4, 36, 14, 46, 6, 38],
    [60, 28, 52, 20, 62, 30, 54, 22],
    [3, 35, 11, 43, 1, 33, 9, 41],
    [51, 19, 59, 27, 49, 17, 57, 25],
    [15, 47, 7, 39, 13, 45, 5, 37],
    [63, 31, 55, 23, 61, 29, 53, 21],
], dtype=np.int64)
BAYER8_Q8 = BAYER8 * 4 + 2


def _sample_alpha_frag(alpha_map, patch, uu, vv, xp):
    """(P,S,S) 的 alpha 场在**片段** (patch,u,v) 处双线性采样（0..255）。

    与 `golden.sample_patch_map_q8` 同一个取样约定（u8 = u_q16 >> 8、双线性、
    边界钳制），只是不把贴图强制转成 numpy，GPU 后端可以直接读显存里的表。
    这是 M4.4 的可选标量通道：只在填充阶段用，不写进 G-buffer。
    """
    if xp is np:
        amap = np.asarray(alpha_map, dtype=np.int64)
    else:
        amap = _xp.device_const(alpha_map, "alpha_map", np.asarray(alpha_map, dtype=np.int64))
    S = int(amap.shape[1])
    pu = (xp.clip(xp.asarray(uu, dtype=xp.int64), 0, 65535) >> 8) * S
    pv = (xp.clip(xp.asarray(vv, dtype=xp.int64), 0, 65535) >> 8) * S
    iu0 = xp.clip(pu >> 8, 0, S - 1)
    iv0 = xp.clip(pv >> 8, 0, S - 1)
    fu = pu & 255
    fv = pv & 255
    iu1 = xp.clip(iu0 + 1, 0, S - 1)
    iv1 = xp.clip(iv0 + 1, 0, S - 1)
    pp = xp.clip(xp.asarray(patch, dtype=xp.int64), 0, amap.shape[0] - 1)
    a00 = amap[pp, iv0, iu0]
    a10 = amap[pp, iv0, iu1]
    a01 = amap[pp, iv1, iu0]
    a11 = amap[pp, iv1, iu1]
    top = a00 * (256 - fu) + a10 * fu
    bot = a01 * (256 - fu) + a11 * fu
    return (top * (256 - fv) + bot * fv) >> 16


def _alpha_keep(prep, patch, uu, vv, px, py, xp):
    """M4.4 的逐片段 alpha 判定：OPAQUE 全留，MASK 比 cutoff，BLEND 比 8×8 抖动阈值。

    抖动阈值默认在**屏幕空间**（`alpha_test["space"]="screen"`）：静态画面图案固定、
    不随帧变化；物体运动时图案留在屏幕上。`"uv"` 是参数域图案（跟着表面走），
    只用于对照。
    """
    at = prep.alpha_test
    mode = xp.asarray(at["mode"], dtype=xp.int64)[patch]
    cutoff = xp.asarray(at["cutoff"], dtype=xp.int64)[patch]
    alpha = _sample_alpha_frag(at["map"], patch, uu, vv, xp)
    table = xp.asarray(BAYER8_Q8, dtype=xp.int64)
    if str(at.get("space", "screen")) == "uv":
        tx = xp.clip(xp.asarray(uu, dtype=xp.int64), 0, 65535) >> 13
        ty = xp.clip(xp.asarray(vv, dtype=xp.int64), 0, 65535) >> 13
        bayer = table[ty, tx]
    else:
        bayer = table[py & 7, px & 7]
    keep = xp.where(mode == 2, alpha > bayer, alpha >= cutoff)
    return keep | (mode == 0)


def _sample_attr_q16(attr_map, vpatch, vu, vv):
    """把 (P,S,S) 的参数域标量场在顶点 (u,v) 处双线性采样（全部整数）。

    返回逐顶点的 int64 数组；attr_map 为 None 时返回 None（= 不做裁剪）。
    贴图在 GPU 后端只上传一次（`xp.device_const`），结果仍取回 numpy——
    顶点属性是后续 CPU 控制流（准备阶段）的输入。
    """
    if attr_map is None:
        return None
    xp = _xp.pick_arrs(vpatch, vu, vv)
    n_v = int(np.size(_xp.asnumpy(vu)))
    if xp is np:
        amap = np.asarray(attr_map, dtype=np.int64)
    else:
        amap = _xp.device_const(attr_map, "attr_map", np.asarray(attr_map, dtype=np.int64))
    if amap.ndim != 3 or amap.shape[0] == 0 or n_v == 0:
        return np.zeros(n_v, dtype=np.int64)
    S = int(amap.shape[1])
    if S != int(amap.shape[2]) or S < 2:
        raise ValueError("attr_map 必须是 (P,S,S)，S >= 2")
    one = 1 << 16
    pu = xp.clip(xp.asarray(vu, dtype=xp.int64), 0, one - 1) * (S - 1)
    pv = xp.clip(xp.asarray(vv, dtype=xp.int64), 0, one - 1) * (S - 1)
    iu0 = xp.minimum(pu >> 16, S - 1)
    iv0 = xp.minimum(pv >> 16, S - 1)
    fu = pu & (one - 1)
    fv = pv & (one - 1)
    iu1 = xp.minimum(iu0 + 1, S - 1)
    iv1 = xp.minimum(iv0 + 1, S - 1)
    pp = xp.clip(xp.asarray(vpatch, dtype=xp.int64), 0, amap.shape[0] - 1)
    a00 = amap[pp, iv0, iu0]
    a10 = amap[pp, iv0, iu1]
    a01 = amap[pp, iv1, iu0]
    a11 = amap[pp, iv1, iu1]
    top = a00 * (one - fu) + a10 * fu
    bot = a01 * (one - fu) + a11 * fu
    return _xp.asnumpy((top * (one - fv) + bot * fv) >> 32)


def _sample_edge_col(cols, lens, eid, t_q16):
    """一维边列的双线性采样（整数）。与 `_sample_attr_q16` 同一套权重。

    `cols (E,Lmax)` 是补齐到同一长度的边列（每条前 lens[e] 个有效），
    `t_q16` 是沿规范方向的参数（0..65535）。两侧面片用同一个 t_q16 与同一列，
    所以读到的整数逐位相同。
    """
    t = np.clip(np.asarray(t_q16, dtype=np.int64), 0, 65535)
    le = np.asarray(lens, dtype=np.int64).reshape(-1)[eid]
    p = t * (le - 1)
    i0 = p >> 16
    i1 = np.minimum(i0 + 1, le - 1)
    f = p & 65535
    c0 = np.asarray(cols)[eid, i0].astype(np.int64)
    c1 = np.asarray(cols)[eid, i1].astype(np.int64)
    return (c0 * (65536 - f) + c1 * f) >> 16


# 顶点的 (u,v) 落在哪个参数角上 -> q 的角点下标（c0=(u0,v0), c1=(u0,v1),
# c2=(u1,v1), c3=(u1,v0)）。行 = v 是否在 1 端，列 = u 是否在 1 端。
_CORNER_LUT = np.array([[0, 3], [1, 2]], dtype=np.int64)


def _shared_edge_samples(a, step, pv, vu, vv, pids, iu, iv, su, sv, ku, kv,
                         nu1, nv1, de):
    """M2.44 可选模式：边界顶点改读共享的边列 / 顶点样本。

    输入输出都是逐顶点的扁平数组（`a` 是 8 位码值、`step` 是 Q16 步长）。
    角点用逐顶点样本（被多片共用，含奇异点），其余边界点用该笼边的一列样本。
    钉 0 的边（开放/折痕/退化/法线夹角超阈值）`patch_edge_id = -1`，位移取 0，
    与 0.4.0 的规则逐位相同。
    """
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

    nuv = int(nu1); nvv = int(nv1)
    M = int(pids.size)
    # 沿边参数的精确有理数 -> Q16（与 u_q16/v_q16 的取整公式相同）
    us = np.arange(nuv, dtype=np.int64)
    vs = np.arange(nvv, dtype=np.int64)
    N_u = (iu * np.left_shift(1, ku))[:, None] + us[None, :]        # (M,nu1)
    D_u = (su + ku)[:, None]
    N_v = (iv * np.left_shift(1, kv))[:, None] + vs[None, :]        # (M,nv1)
    D_v = (sv + kv)[:, None]
    half_u = np.where(D_u > 0, np.left_shift(np.ones_like(D_u), np.maximum(D_u - 1, 0)), 0)
    half_v = np.where(D_v > 0, np.left_shift(np.ones_like(D_v), np.maximum(D_v - 1, 0)), 0)
    t_u = np.where(D_u > 0, (N_u * 65536 + half_u) >> D_u, 0)
    t_v = np.where(D_v > 0, (N_v * 65536 + half_v) >> D_v, 0)
    t_u = np.broadcast_to(t_u[:, None, :], (M, nvv, nuv)).reshape(-1)
    t_v = np.broadcast_to(t_v[:, :, None], (M, nvv, nuv)).reshape(-1)

    bu = (vu <= 0) | (vu >= 65535)
    bv = (vv <= 0) | (vv >= 65535)
    bnd = bu | bv
    corner = bu & bv
    u1 = (vu >= 65535)
    v1 = (vv >= 65535)

    a = np.array(a, dtype=np.int64, copy=True)
    step = np.array(step, dtype=np.int64, copy=True)

    if bool(corner.any()):
        ci = _CORNER_LUT[v1[corner].astype(np.int64), u1[corner].astype(np.int64)]
        vid = pcorner[pv[corner], ci]
        a[corner] = vdisp[vid]
        step[corner] = vstep[vid]

    for side, u_edge in ((0, True), (1, True), (2, False), (3, False)):
        # 侧槽位：0/1 是 u 在边界（u=0 / u=1，沿 v 方向），2/3 是 v 在边界
        # （v=0 / v=1，沿 u 方向）。M2.45 修正：u 边的沿边参数是 **v**，v 边的沿边
        # 参数是 **u**；之前两者取反，整条边上都按 t=0 取值（边列退化成常数）。
        if u_edge:
            m = bu & ~bv & (u1 if side == 1 else ~u1)
        else:
            m = bv & ~bu & (v1 if side == 3 else ~v1)
        if not bool(m.any()):
            continue
        eid = peid[pv[m], side]
        ok = (~ppin[pv[m], side]) & (eid >= 0)
        if not bool(ok.any()):
            a[m] = 128
            step[m] = 1
            continue
        mm = np.nonzero(m)[0]
        e_ok = eid[ok]
        fl = pflip[pv[mm[ok]], side]
        t = (t_v[mm[ok]] if u_edge else t_u[mm[ok]])
        t = np.where(fl, 65536 - t, t)
        code = _sample_edge_col(cols, lens, e_ok, t)
        a[mm[ok]] = code
        step[mm[ok]] = estep[e_ok]
        if not bool(ok.all()):
            a[mm[~ok]] = 128
            step[mm[~ok]] = 1
    # 非边界顶点不受影响；这里返回新的 a/step
    return a, step


def _reduce_frac(N, D):
    """把 N/2^D 约成最简二进制分数（N>0），返回 (N', D')。"""
    N = np.asarray(N, dtype=np.int64).copy()
    D = np.asarray(D, dtype=np.int64).copy()
    mm = np.maximum(N, 1)
    tz = np.zeros_like(mm)
    while True:
        even = (mm & 1) == 0
        if not bool(even.any()):
            break
        tz = tz + even.astype(np.int64)
        mm = np.where(even, mm >> 1, mm)
    N = np.where(N > 0, N >> tz, N)
    D = np.where(N > 0, D - tz, D)
    return N, D


def _shared_edge_stitch_positions(prep, de):
    """M2.44 可选模式：公共边上两侧顶点位置逐位一致（属主规则）。

    每条笼边上的每个参数点、每个笼顶点，取**最先到达**的那个顶点算出的位移后位置，
    后到的顶点在这一点上直接复用它的 (screen x, screen y, depth)。参数点是精确
    二进制有理数，两侧的切分参数只有幂次不同，所以公共点集合是同一批。

    「先到」按硬件的流式顺序定义：先比子片在 `prep.subs` 里的位置（面片按提交顺序
    `order`，面片内是深度优先的子片顺序），同一个子片内比顶点的行优先序号。
    不传 `order`（按面片号提交）时，跨面片的属主就是面片号最小的一侧。
    笼顶点仍按 `de["patch_corner_vid"]` 的顶点号归并。
    2026-11-21 之前的规则是「面片号最小的一侧」，与提交顺序无关；流式硬件按深度
    排序后的顺序处理面片时拿不到后到一侧的值，所以改成现在这样。

    返回统计（供测试与报告）：被改写的顶点数、改写前的位置差（Q16 像素单位）。
    """
    subs = prep.subs
    if not subs:
        return {}
    nS = len(subs)
    pid = np.array([s["orig"] for s in subs], dtype=np.int64)
    iu = np.array([s["iu"] for s in subs], dtype=np.int64)
    iv = np.array([s["iv"] for s in subs], dtype=np.int64)
    su = np.array([s["su"] for s in subs], dtype=np.int64)
    sv = np.array([s["sv"] for s in subs], dtype=np.int64)
    ku = np.array([s["ku"] for s in subs], dtype=np.int64)
    kv = np.array([s["kv"] for s in subs], dtype=np.int64)
    vbase = np.array([s["vbase"] for s in subs], dtype=np.int64)
    nu1 = np.array([s["nu1"] for s in subs], dtype=np.int64)
    nv1 = np.array([s["nv1"] for s in subs], dtype=np.int64)
    # 哪些边界点算「同一条边上的同一个点」：用缝合的邻接表（边界控制点的值相同就是同一条边，
    # `stitch_stream.edge_table`），不用 `de` 里按笼拓扑编的边号。硬件里缝合与属主复制
    # 因此共用一套边号、一个边缓冲。两套编号在正式资产上只差二十来条边（几何重合但拓扑
    # 不相邻、或拓扑相邻但两侧边界控制点不同），换过来三个机位最多变 1 个像素。
    from . import stitch_stream as _ss
    _tab = _ss.edge_table(prep.pc_all)
    peid = np.asarray(_tab["edge_id"], dtype=np.int64)
    pflip = np.asarray(_tab["edge_flip"], dtype=bool)
    # 只归并被两个及以上面片用到的边（缝合单元也只缓冲这些边）。只有一个面片用到的边上，
    # 相邻子片共用的端点各算各的；正式资产三个机位里它们本来就逐位相同。
    pecount = np.asarray(_tab["edge_count"], dtype=np.int64)
    pcorner = np.asarray(de["patch_corner_vid"], dtype=np.int64)
    if "patch_degenerate" in de:
        pdeg = np.asarray(de["patch_degenerate"], dtype=bool)
    else:  # 旧旁路文件没有这一列：从角点表直接推（相邻角点重合 = 退化）
        pc = np.asarray(pcorner, dtype=np.int64)
        pdeg = np.zeros(pc.shape[0], dtype=bool)
        for _a, _b in ((0, 1), (1, 2), (2, 3), (3, 0)):
            pdeg |= pc[:, _a] == pc[:, _b]

    idx_l, key_l = [], []
    # 4 条边：每条线上的两个端点是角点，交给顶点键
    for side in range(4):
        if side in (0, 1):
            if side == 0:
                m = iu == 0
            else:
                m = (iu + 1) == np.left_shift(np.ones_like(iu), su)
            if not bool(m.any()):
                continue
            sel = np.nonzero(m)[0]
            eid = peid[pid[sel], side]
            good = pecount[eid] >= 2
            sel = sel[good]; eid = eid[good]
            if sel.size == 0:
                continue
            flip = pflip[pid[sel], side]
            n = nv1[sel]
            nmax = int(n.max())
            j = np.arange(0, nmax, dtype=np.int64)[None, :]
            N = iv[sel][:, None] * np.left_shift(np.ones_like(n)[:, None], kv[sel][:, None]) + j
            D = (sv[sel] + kv[sel])[:, None] * np.ones_like(N)
            # 只去掉整条笼边的两个端点（角点），子片之间的分界点要保留；
            # 同时不能越过本子片的行数（不同子片的 nv1 可以不同）。
            valid = ((j < n[:, None]) & (N > 0)
                     & (N < np.left_shift(np.ones_like(N), D)))
            start = (vbase[sel] + (0 if side == 0 else (nu1[sel] - 1)))[:, None]
            vidx = start + j * nu1[sel][:, None]
        else:
            if side == 2:
                m = iv == 0
            else:
                m = (iv + 1) == np.left_shift(np.ones_like(iv), sv)
            if not bool(m.any()):
                continue
            sel = np.nonzero(m)[0]
            eid = peid[pid[sel], side]
            good = pecount[eid] >= 2
            sel = sel[good]; eid = eid[good]
            if sel.size == 0:
                continue
            flip = pflip[pid[sel], side]
            n = nu1[sel]
            nmax = int(n.max())
            j = np.arange(0, nmax, dtype=np.int64)[None, :]
            N = iu[sel][:, None] * np.left_shift(np.ones_like(n)[:, None], ku[sel][:, None]) + j
            D = (su[sel] + ku[sel])[:, None] * np.ones_like(N)
            valid = ((j < n[:, None]) & (N > 0)
                     & (N < np.left_shift(np.ones_like(N), D)))
            start = (vbase[sel] + (0 if side == 2 else (nv1[sel] - 1) * nu1[sel]))[:, None]
            vidx = start + j
        # 规范方向
        fl = np.broadcast_to(flip[:, None], N.shape)
        Dmax = np.maximum(D, 1)
        Nc = np.where(fl, np.left_shift(np.ones_like(N), Dmax) - N, N)
        Nr, Dr = _reduce_frac(Nc, D)
        keys = (eid[:, None] * np.int64(1 << 24)) + (Dr * (1 << 12) + Nr)
        vm = valid
        idx_l.append(vidx[vm]); key_l.append(keys[vm])

    # 角点：按笼顶点编号
    vu = prep.vu; vv = prep.vv
    bu = (vu <= 0) | (vu >= 65535)
    bv = (vv <= 0) | (vv >= 65535)
    corner_v = np.nonzero(bu & bv)[0]
    if corner_v.size:
        corner_v = corner_v[~pdeg[prep.vpatch[corner_v]]]
        u1m = (vu[corner_v] >= 65535).astype(np.int64)
        v1m = (vv[corner_v] >= 65535).astype(np.int64)
        ci = _CORNER_LUT[v1m, u1m]
        sp = prep.vpatch[corner_v]
        vid = pcorner[sp, ci]
        idx_l.append(corner_v)
        key_l.append((np.int64(1) << 60) + vid)

    if not idx_l:
        return {}
    vidx = np.concatenate(idx_l)
    keys = np.concatenate(key_l)
    order = np.lexsort((vidx, prep.vsub[vidx], keys))
    sk = keys[order]
    first = np.ones(order.size, dtype=bool)
    first[1:] = sk[1:] != sk[:-1]
    owner_of_key = order[first]
    ukeys = sk[first]
    pos = np.searchsorted(ukeys, keys)
    own = vidx[order[first]][pos]
    diff = ((prep.vx[vidx] != prep.vx[own])
            | (prep.vy[vidx] != prep.vy[own])
            | (prep.vd[vidx] != prep.vd[own]))
    n_fix = int(np.count_nonzero(diff))
    dev_max = 0
    if n_fix:
        dev_max = int(np.max(np.abs(prep.vx[vidx] - prep.vx[own])
                             + np.abs(prep.vy[vidx] - prep.vy[own])))
    prep.vx[vidx] = prep.vx[own]
    prep.vy[vidx] = prep.vy[own]
    prep.vd[vidx] = prep.vd[own]
    return {"shared_edge_vertices": int(vidx.size), "shared_edge_fixed": n_fix,
            "shared_edge_dev_max_q4": dev_max}


def _backface_cull(pc, sc, cam, flip_flag: bool, margin_px: int = 2,
                   disp_px: int = 0) -> bool:
    """片级保守背面剔除：16 个 Bézier 控制点投影成的 3×3 格，全部同号背向才剔。

    判据（全整数）：把 4×4 控制点逐格投影到屏幕（y 向下），每格两条边向量叉积
    `cross = eu_x*ev_y - eu_y*ev_x`（单位 px²）。正面朝向时 9 个 cross 同为负（屏幕 y 向下，
    原网格的逆时针正面在屏幕上顺时针），背面时同为正；`flip` 的片相反。只有 9 个格
    全部背向、且最小的 |cross| ≥ margin_px² 时才剔除 —— 任何一个格子可能正对相机就不剔。

    带位移时：位移沿法线，不改变朝向；但掠射的片可能被位移推出轮廓。保守条件写成
    `min|cross| > 4 * disp_px * L`，其中 `disp_px` 是最大位移在屏幕上的像素数、`L` 是
    该片最长格边的像素长度（移动每个角最多 disp_px，叉积最多变 2*disp_px*L）。
    """
    pxg, pyg, validg = golden._project_ctrl_points(np.asarray(pc)[None, ...], sc, cam)
    if not bool(validg[0].all()):
        return False
    pxg = pxg[0]; pyg = pyg[0]
    crosses = []
    edge = 1
    for i in range(3):
        for j in range(3):
            eu_x = int(pxg[i + 1, j] - pxg[i, j]); eu_y = int(pyg[i + 1, j] - pyg[i, j])
            ev_x = int(pxg[i, j + 1] - pxg[i, j]); ev_y = int(pyg[i, j + 1] - pyg[i, j])
            crosses.append(eu_x * ev_y - eu_y * ev_x)
            edge = max(edge, abs(eu_x), abs(eu_y), abs(ev_x), abs(ev_y))
    cr = np.asarray(crosses, dtype=np.int64)
    need = max(int(margin_px) * int(margin_px), 4 * int(disp_px) * int(edge))
    if flip_flag:
        return bool(np.all(cr < 0) and (-cr).min() >= need)
    return bool(np.all(cr > 0) and cr.min() >= need)


def prepare(ctrl_table, patch_index, basis, camera, density: dict,
            k_cap: int = golden.K_CAP, split_max_depth: int = golden.SPLIT_MAX_DEPTH,
            max_k: int = None, order=None, force_ks=None,
            attr_map=None, disp_map=None, disp_step_q16=None, disp_zero: int = 128,
            alpha_map=None, alpha_threshold: int = 128,
            alpha_test=None,
            normal_after_disp: str = "keep",
            disp_edge=None,
            cull_backface: bool = False, double_sided=None, flip=None,
            cull_margin_px: int = 2, disp_px: int = 0, color_map=None) -> Prepared:
    """面片设置 + 自适应拆分 + 切分 + 投影 + 法线，返回全部顶点与四边形。

    force_ks: 仅实验/测试用，{原始面片号: (ku,kv)} 强制该片的目标幂次（子片继承
    `ku - su`）。用来构造幂次不同、拆分层级不同的接缝；正常运行传 None。
    color_map: 给了就进入**颜色模式**（G-buffer 低 16 位存 RGB565，填充阶段按
    片段 (patch_id, u8, v8) 采样）。只存引用，不参与切分。
    """
    ctrl_np = np.asarray(_xp.asnumpy(ctrl_table))
    if ctrl_np.dtype != np.int64:
        ctrl_np = ctrl_np.astype(np.int64)
    if _xp.is_gpu() and isinstance(ctrl_table, _xp.cp.ndarray):
        ctrl_dev = ctrl_table.astype(_xp.cp.int64)
    else:
        ctrl_dev = ctrl_np
    patch_index = np.asarray(patch_index)
    cam = camera
    W, H = int(cam.width), int(cam.height)
    ctrl_view_q = golden.view_transform(ctrl_dev, np.asarray(cam.view))
    N = patch_index.shape[0]
    proc_order = np.arange(N) if order is None else np.asarray(order).ravel()
    sc = golden.BSPLINE_SCALE if basis == "bspline" else 1
    if basis == "bspline":
        # B 样条 -> Bézier 的整数换算在 CPU 上做（场景规模小，且它是一次性的）。
        pc_all = patch.bspline_to_bezier_int(
            _xp.asnumpy(ctrl_view_q)[patch_index] * golden.BSPLINE_SCALE)
    else:
        xp = _xp.module_of(ctrl_view_q)
        pc_all = xp.ascontiguousarray(ctrl_view_q[patch_index], dtype=xp.int64)

    maxdu0, maxdv0, vis_arr, cross_arr = _estimate_lengths(pc_all, sc, cam)
    ku_orig, kv_orig = _ks_from_lengths(maxdu0, maxdv0, density)
    chord_q4 = int(density.get("chord_q4", 0))
    chord_raised = 0
    if chord_q4 > 0:
        ku_ch, kv_ch = _chord_k(pc_all, sc, cam, chord_q4)
        chord_raised = int(np.count_nonzero((ku_ch > ku_orig) | (kv_ch > kv_orig)))
        ku_orig = np.maximum(ku_orig, ku_ch)
        kv_orig = np.maximum(kv_orig, kv_ch)
    if max_k is not None:
        ku_orig = np.minimum(ku_orig, int(max_k))
        kv_orig = np.minimum(kv_orig, int(max_k))

    # 相邻片幂次不同的边（粗略统计，与 golden 同法）
    adj_diff = 0
    edge_map = {}
    for n in range(N):
        for _side, key in _patch_edges(patch_index[n]).items():
            edge_map.setdefault(key, []).append(int(n))
    for _key, lst in edge_map.items():
        for a in range(len(lst)):
            for b in range(a + 1, len(lst)):
                na, nb = lst[a], lst[b]
                if ku_orig[na] != ku_orig[nb] or kv_orig[na] != kv_orig[nb]:
                    adj_diff += 1

    discarded = 0
    bf_ds = None if double_sided is None else np.asarray(double_sided).ravel().astype(bool)
    bf_flip = None if flip is None else np.asarray(flip).ravel().astype(bool)
    cull_backface_count = 0
    cull_backface_samples = 0
    bitwidth_splits = 0
    max_bits = 0
    accepted = np.zeros(N, dtype=bool)

    # ---- 自适应拆分：按层（同一 BFS 轮次）整批处理 ----
    # 原实现逐个面片推进 pending 队列，每一轮只估计 1–4 片，一帧要调用
    # `_estimate_lengths` 上万次，时间几乎全花在 numpy 的小数组调用开销上。
    # 这里把**同一层**里所有面片的待拆子片放进同一批做估计、判定与拆分，
    # 一帧的估计次数降到「层数」量级。判定与拆分都是逐元素的整数运算，批量
    # 处理不改变任何一个结果。
    #
    # ready 的顺序决定微四边形发射顺序（进而影响周期、调试字段的兜底选择，以及
    # 「先到的一侧」这类规则）；深度相等的裁决键是 G-buffer 字，与顺序无关。
    # **面片内的子片顺序是深度优先，与硬件前端 `sru_patch_split` 的栈顺序相同**：
    # 只拆一个方向时先低半后高半；两个方向都拆时四个子片的先后是
    # (L,v0) (R,v1) (R,v0) (L,v1)（硬件带着 (L,v0) 往下走，其余三个按
    # (L,v1) (R,v0) (R,v1) 压栈、后进先出）。
    # 整批按层算的时候给每个子片带上「第几个被处理的面片」（ppos）和拆分路径键
    # （path：从根开始每层 2 位的访问序号，高位在前，共 16 层 32 位；被接受的子片
    # 都是叶子，互不为前缀，所以左对齐补 0 后按整数比较就是深度优先的先后），
    # 算完后对接受的子片按 (ppos, path) 排序。
    fk_u = fk_v = None
    if force_ks is not None:
        fk_u = np.full(N, -1, dtype=np.int64)
        fk_v = np.full(N, -1, dtype=np.int64)
        for _n, _fk in force_ks.items():
            fk_u[int(_n)] = int(_fk[0])
            fk_v[int(_n)] = int(_fk[1])

    roots = []
    for pos in range(int(proc_order.size)):
        n = int(proc_order[pos])
        if not bool(vis_arr[n]) or bool(cross_arr[n]):
            discarded += 1
            continue
        if cull_backface:
            ds_n = True if bf_ds is None or n >= bf_ds.shape[0] else bool(bf_ds[n])
            if not ds_n:
                fl_n = False if bf_flip is None or n >= bf_flip.shape[0] else bool(bf_flip[n])
                if _backface_cull(pc_all[n], sc, cam, fl_n, cull_margin_px, disp_px):
                    cull_backface_count += 1
                    cull_backface_samples += (((1 << int(ku_orig[n])) + 1)
                                              * ((1 << int(kv_orig[n])) + 1))
                    continue
        roots.append(pos)

    ppos = np.asarray(roots, dtype=np.int64)
    pid = proc_order[ppos].astype(np.int64)
    xp_pc = _xp.module_of(pc_all)
    pcs = (xp_pc.ascontiguousarray(pc_all[pid]) if int(ppos.size)
           else np.zeros((0, 4, 4, 3), dtype=np.int64))
    su = np.zeros(int(pid.size), dtype=np.int64)
    sv = np.zeros(int(pid.size), dtype=np.int64)
    iu = np.zeros(int(pid.size), dtype=np.int64)
    iv = np.zeros(int(pid.size), dtype=np.int64)
    path = np.zeros(int(pid.size), dtype=np.int64)   # 深度优先的路径键，见上
    lvl = np.zeros(int(pid.size), dtype=np.int64)    # 已拆分的次数（每次 2 位）
    if int(split_max_depth) > 8:
        # 每次拆分至少加深一个方向，最多 2 * split_max_depth 层，每层 2 位
        raise ValueError("split_max_depth 超过 8，路径键放不下")

    kc = int(k_cap)
    smd = int(split_max_depth)
    und_flag = np.zeros(N, dtype=bool)
    acc_pc, acc_pos, acc_pid = [], [], []
    acc_ku, acc_kv, acc_su, acc_sv, acc_iu, acc_iv = [], [], [], [], [], []
    acc_path = []

    while int(pcs.shape[0]) > 0:
        B = int(pcs.shape[0])
        maxdu_p, maxdv_p, vis_p, cross_p = _estimate_lengths(pcs, sc, cam)
        ku_need, kv_need = _ks_from_lengths(maxdu_p, maxdv_p, density)
        if chord_q4 > 0:
            ku_ch, kv_ch = _chord_k(pcs, sc, cam, chord_q4)
            ku_need = np.maximum(ku_need, ku_ch)
            kv_need = np.maximum(kv_need, kv_ch)
        keep = vis_p & (~cross_p)
        if not bool(keep.all()):
            discarded += int(B - int(np.count_nonzero(keep)))
            sel = np.nonzero(keep)[0]
            pcs = pcs[sel]; pid = pid[sel]; ppos = ppos[sel]
            su = su[sel]; sv = sv[sel]; iu = iu[sel]; iv = iv[sel]
            path = path[sel]; lvl = lvl[sel]
            ku_need = ku_need[sel]; kv_need = kv_need[sel]
            B = int(pcs.shape[0])
            if B == 0:
                break

        ku_i = ku_need
        kv_i = kv_need
        if fk_u is not None:
            fu = fk_u[pid]
            has_fk = fu >= 0
            if bool(has_fk.any()):
                ku_i = np.where(has_fk, np.maximum(fu - su, 0), ku_i)
                kv_i = np.where(has_fk, np.maximum(fk_v[pid] - sv, 0), kv_i)

        ku_sub = np.minimum(ku_i, kc)
        kv_sub = np.minimum(kv_i, kc)
        if max_k is not None:
            ku_sub = np.minimum(ku_sub, int(max_k))
            kv_sub = np.minimum(kv_sub, int(max_k))
        ku_sub = np.maximum(ku_sub, 1)
        kv_sub = np.maximum(kv_sub, 1)

        # 位宽判据：包围盒中心的相对控制点绝对值最大值 -> required_bits。
        # 批量里用「同结论」的整数阈值比较，见 `_bw_exceed`。
        pc2 = pcs.reshape(B, -1, 3)
        origin_l = ((pc2.min(axis=1) + pc2.max(axis=1)) // 2)
        max_abs_rel = xp_pc.abs(pcs - origin_l[:, None, None, :]).reshape(B, -1).max(axis=1)
        bw_exceed = _bw_exceed(max_abs_rel, ku_sub, kv_sub)

        su_d = (ku_i > kc) & (su < smd)          # 密度不足 -> 拆 u
        sv_d = (kv_i > kc) & (sv < smd)          # 密度不足 -> 拆 v
        under = ((ku_i > kc) & (su >= smd)) | ((kv_i > kc) & (sv >= smd))
        extra_bw = bw_exceed & (~((ku_i > kc) | (kv_i > kc)))
        su_bw = extra_bw & (su < smd)
        sv_bw = extra_bw & (~(su < smd)) & (sv < smd)
        sv_bw = sv_bw | (bw_exceed & su_d & (~sv_d) & (sv < smd))
        su_bw = su_bw | (bw_exceed & sv_d & (~su_d) & (su < smd))
        under = under | (bw_exceed & (~(su_d | sv_d | su_bw | sv_bw))
                         & (su >= smd) & (sv >= smd))
        bitwidth_splits += (int(np.count_nonzero(extra_bw & su_bw))
                            + int(np.count_nonzero(extra_bw & sv_bw)))
        bitwidth_splits += int(np.count_nonzero(bw_exceed & su_d & sv_bw))
        bitwidth_splits += int(np.count_nonzero(bw_exceed & sv_d & su_bw))
        split_u = su_d | su_bw
        split_v = sv_d | sv_bw

        if bool(under.any()):
            und_flag[pid[np.nonzero(under)[0]]] = True

        acc_i = np.nonzero(~(split_u | split_v))[0]
        if int(acc_i.size):
            accepted[pid[acc_i]] = True
            acc_pc.append(pcs[acc_i])
            acc_pos.append(ppos[acc_i])
            acc_pid.append(pid[acc_i])
            acc_ku.append(ku_sub[acc_i]); acc_kv.append(kv_sub[acc_i])
            acc_su.append(su[acc_i]); acc_sv.append(sv[acc_i])
            acc_iu.append(iu[acc_i]); acc_iv.append(iv[acc_i])
            acc_path.append(path[acc_i])

        sel = np.nonzero(split_u | split_v)[0]
        if int(sel.size) == 0:
            break
        sp_u = split_u[sel]
        sp_v = split_v[sel]
        ch_pc, ch_key = [], []
        ch_su, ch_sv, ch_iu, ch_iv = [], [], [], []
        ch_pid, ch_pos = [], []
        ch_path, ch_lvl = [], []

        def _emit(pc_c, key_c, su_c, sv_c, iu_c, iv_c, pid_c, pos_c, j_c, visit):
            ch_pc.append(pc_c); ch_key.append(key_c)
            ch_su.append(su_c); ch_sv.append(sv_c)
            ch_iu.append(iu_c); ch_iv.append(iv_c)
            ch_pid.append(pid_c); ch_pos.append(pos_c)
            ch_path.append(path[j_c] | (visit << (30 - 2 * lvl[j_c])))
            ch_lvl.append(lvl[j_c] + 1)

        # 子片顺序与原实现一致：先 u 后 v；两个方向都拆时是
        # (L,v0) (L,v1) (R,v0) (R,v1)。key = 层内元素序号 * 4 + 子序号，
        # 排序后就是「按元素顺序、每个元素的子片顺序」。
        m_u = sp_u & (~sp_v)
        if bool(m_u.any()):
            j = sel[m_u]
            left, right = patch.split_bezier_ctrl(pcs[j], 0)
            _emit(left, j * 4, su[j] + 1, sv[j], iu[j] * 2, iv[j], pid[j], ppos[j], j, 0)
            _emit(right, j * 4 + 1, su[j] + 1, sv[j], iu[j] * 2 + 1, iv[j], pid[j], ppos[j], j, 1)
        m_v = sp_v & (~sp_u)
        if bool(m_v.any()):
            j = sel[m_v]
            left, right = patch.split_bezier_ctrl(pcs[j], 1)
            _emit(left, j * 4, su[j], sv[j] + 1, iu[j], iv[j] * 2, pid[j], ppos[j], j, 0)
            _emit(right, j * 4 + 1, su[j], sv[j] + 1, iu[j], iv[j] * 2 + 1, pid[j], ppos[j], j, 1)
        m_b = sp_u & sp_v
        if bool(m_b.any()):
            j = sel[m_b]
            m = int(j.size)
            left, right = patch.split_bezier_ctrl(pcs[j], 0)
            both_u = xp_pc.concatenate([left, right], axis=0)
            v0, v1 = patch.split_bezier_ctrl(both_u, 1)
            pc_c = xp_pc.empty((4 * m,) + both_u.shape[1:], dtype=both_u.dtype)
            pc_c[0::4] = v0[:m]
            pc_c[1::4] = v1[:m]
            pc_c[2::4] = v0[m:]
            pc_c[3::4] = v1[m:]
            jj = np.repeat(j, 4)
            _emit(pc_c, jj * 4 + np.tile(np.arange(4, dtype=np.int64), m),
                  su[jj] + 1, sv[jj] + 1,
                  iu[jj] * 2 + np.tile(np.array([0, 0, 1, 1], dtype=np.int64), m),
                  iv[jj] * 2 + np.tile(np.array([0, 1, 0, 1], dtype=np.int64), m),
                  pid[jj], ppos[jj], jj,
                  # 访问序号：(L,v0)=0、(L,v1)=3、(R,v0)=2、(R,v1)=1（硬件的出栈顺序）
                  np.tile(np.array([0, 3, 2, 1], dtype=np.int64), m))

        order = np.argsort(np.concatenate(ch_key), kind="stable")
        pcs = xp_pc.concatenate(ch_pc, axis=0)[xp_pc.asarray(order)]
        su = np.concatenate(ch_su)[order]
        sv = np.concatenate(ch_sv)[order]
        iu = np.concatenate(ch_iu)[order]
        iv = np.concatenate(ch_iv)[order]
        pid = np.concatenate(ch_pid)[order]
        ppos = np.concatenate(ch_pos)[order]
        path = np.concatenate(ch_path)[order]
        lvl = np.concatenate(ch_lvl)[order]

    undersampled = int(np.count_nonzero(und_flag))

    # ready 顺序：先按处理位置，面片内按路径键（深度优先）
    if acc_pc:
        perm = np.lexsort((np.concatenate(acc_path), np.concatenate(acc_pos)))
        r_pc = xp_pc.concatenate(acc_pc, axis=0)[xp_pc.asarray(perm)]
        r_pid = np.concatenate(acc_pid)[perm]
        r_ku = np.concatenate(acc_ku)[perm]
        r_kv = np.concatenate(acc_kv)[perm]
        r_su = np.concatenate(acc_su)[perm]
        r_sv = np.concatenate(acc_sv)[perm]
        r_iu = np.concatenate(acc_iu)[perm]
        r_iv = np.concatenate(acc_iv)[perm]
    else:
        r_pc = np.zeros((0, 4, 4, 3), dtype=np.int64)
        r_pid = r_ku = r_kv = r_su = r_sv = r_iu = r_iv = np.zeros(0, dtype=np.int64)
    n_ready = int(r_pc.shape[0])

    # sub_id：同一面片内按上面的（深度优先）顺序从 0 编号
    r_sub = np.zeros(n_ready, dtype=np.int64)
    _prev, _sid = -1, 0
    for k in range(n_ready):
        _p = int(r_pid[k])
        if _p != _prev:
            _prev, _sid = _p, 0
        r_sub[k] = _sid
        _sid += 1

    # ---- 切分 + 投影 + 法线（按 (ku,kv) 分组，与 golden 相同） ----
    groups = {}
    for rank in range(n_ready):
        groups.setdefault((int(r_ku[rank]), int(r_kv[rank])), []).append(rank)

    vx_l, vy_l, vd_l, vu_l, vv_l = [], [], [], [], []
    vnx_l, vny_l, vnz_l = [], [], []
    vpatch_l, vsub_l, vvalid_l = [], [], []
    vulocal_l, vvlocal_l = [], []
    q0_l, q1_l, q2_l, q3_l = [], [], [], []
    qpatch_l, qsub_l, qlocal_l = [], [], []

    vbase_arr = np.zeros(n_ready, dtype=np.int64)
    nu1_arr = np.zeros(n_ready, dtype=np.int64)
    nv1_arr = np.zeros(n_ready, dtype=np.int64)

    v_offset = 0
    for (ku_g, kv_g), ranks in groups.items():
        ranks_idx = np.asarray(ranks, dtype=np.int64)
        # 切分（dice）是逐行的前向差分，仍在 CPU：这里只把该组的控制点取回。
        pcs = np.ascontiguousarray(_xp.asnumpy(r_pc[ranks_idx]), dtype=np.int64)
        sc_inf = int(sc)
        M = pcs.shape[0]
        cmin = pcs.reshape(M, -1, 3).min(axis=1)
        cmax = pcs.reshape(M, -1, 3).max(axis=1)
        origin = ((cmin + cmax) // 2).astype(np.int64)
        rel = pcs - origin[:, None, None, :]
        max_abs_rel = int(max(abs(int(rel.max())), abs(int(rel.min())))) if rel.size else 0
        bound = patch.required_bits(max_abs_rel, ku_g, kv_g, "bezier")
        if bound > max_bits:
            max_bits = bound

        pos, du, dv = patch.dice_with_tangents(rel.astype(np.int64), ku_g, kv_g, basis="bezier")
        fs = patch.fd_scale(ku_g, kv_g)
        nv1, nu1 = pos.shape[1], pos.shape[2]
        spp = nv1 * nu1
        pos = pos + (origin[:, None, None, :] * int(fs)).astype(np.int64)
        x_raw = pos[..., 0]
        y_raw = pos[..., 1]
        z_raw = pos[..., 2]
        fs_q = (int(fs) >> 4) * int(sc_inf)
        if fs_q < 1:
            fs_q = 1
        # 定点舍入 / 投影 / 法线 / 位移采样：整批交给当前后端（大数组才上卡）。
        x_q = _xp.asnumpy(_round_div_half_even(x_raw, fs_q)).astype(np.int64)
        y_q = _xp.asnumpy(_round_div_half_even(y_raw, fs_q)).astype(np.int64)
        d_q = _xp.asnumpy(_round_div_half_even(-z_raw, fs_q)).astype(np.int64)

        px_sub, py_sub, valid = golden.project(x_q, y_q, d_q, cam)
        px_sub = _xp.asnumpy(px_sub).astype(np.int64)
        py_sub = _xp.asnumpy(py_sub).astype(np.int64)
        valid = np.asarray(_xp.asnumpy(valid)).astype(bool)
        depth_ok = ((d_q > 0) & (d_q < (1 << golden.RECIP_INPUT_MAX_BITS)) &
                    (d_q > (int(cam.near) << 4)))

        nrm = _xp.asnumpy(normal.normal_from_tangents(du, dv))

        iu_g = r_iu[ranks_idx]
        iv_g = r_iv[ranks_idx]
        su_g = r_su[ranks_idx]
        sv_g = r_sv[ranks_idx]
        sub_rank_g = ranks_idx
        patch_g = r_pid[ranks_idx]

        nu = 1 << int(ku_g)
        nv = 1 << int(kv_g)
        us = np.arange(nu1, dtype=np.int64)
        vs = np.arange(nv1, dtype=np.int64)
        u_num = iu_g[:, None] * nu + us[None, :]
        u_den = (np.left_shift(np.ones_like(su_g), su_g) * nu)[:, None]
        u_q16_b = (u_num * (1 << 16) + (u_den // 2)) // u_den
        v_num = iv_g[:, None] * nv + vs[None, :]
        v_den = (np.left_shift(np.ones_like(sv_g), sv_g) * nv)[:, None]
        v_q16_b = (v_num * (1 << 16) + (v_den // 2)) // v_den
        u_q16 = np.broadcast_to(u_q16_b[:, None, :], (M, nv1, nu1)).copy()
        v_q16 = np.broadcast_to(v_q16_b[:, :, None], (M, nv1, nu1)).copy()

        # ---- M2.5：位移（全整数）----
        if disp_map is not None:
            pv = np.repeat(patch_g, spp)
            vu = u_q16.reshape(-1)
            vv = v_q16.reshape(-1)
            a = _sample_attr_q16(disp_map, pv, vu, vv)
            step = np.asarray(disp_step_q16, dtype=np.int64).reshape(-1)[pv]
            if disp_edge is None:
                # 面片边界（参数 u 或 v 落在边上）的位移恒为 0：公共边水密性由构造保证
                edge = ((vu <= 0) | (vu >= 65535) | (vv <= 0) | (vv >= 65535))
                a = np.where(edge, int(disp_zero), a)
            else:
                # M2.44 可选模式：公共边读共享的边列 / 顶点样本
                a, step = _shared_edge_samples(
                    a, step, pv, vu, vv, patch_g,
                    iu_g, iv_g, su_g, sv_g, ku_g, kv_g, nu1, nv1, disp_edge)
            dq = (a - int(disp_zero)) * step            # Q16 米
            nx = nrm.reshape(-1)
            # 沿法线位移：x += d*n（法线 Q1.14）。`d_q` 存的是**深度** = −z，所以 z 分量
            # 的更新取负号（Δ深度 = −d·n_z）。M2.46：两种边界模式共用这一套方向约定。
            # M2.45 之前默认分支写成 `+=`，与烘焙侧 `cross(du,dv)` 的 180° 相互抵消：
            # 正对相机的面片恰好对、掠射面片横向位移反号（M2.45 第 11.4 条）。
            from .displace import displace_q16
            x_q, y_q, d_q = displace_q16(
                x_q.reshape(-1), y_q.reshape(-1), d_q.reshape(-1),
                nx[0::3], nx[1::3], nx[2::3], a, step, zero=int(disp_zero))
            d_q = d_q.reshape(M, nv1, nu1)
            xx = x_q.reshape(M, nv1, nu1)
            yy = y_q.reshape(M, nv1, nu1)
            px_sub, py_sub, valid = golden.project(xx, yy, d_q, cam)
            px_sub = _xp.asnumpy(px_sub).astype(np.int64)
            py_sub = _xp.asnumpy(py_sub).astype(np.int64)
            valid = np.asarray(_xp.asnumpy(valid)).astype(bool)
            if normal_after_disp == "diff":
                # 位移后用中心差分重估法线（边界用加倍的单边差分，避免偏置）
                def _diff(arr, axis):
                    n = arr.shape[axis]
                    if n < 2:
                        return np.zeros_like(arr)
                    if n == 2:
                        d = np.diff(arr, axis=axis)
                        return np.concatenate([d, d], axis=axis)
                    if axis == 2:
                        c = arr[:, :, 2:] - arr[:, :, :-2]
                        first = 2 * (arr[:, :, 1:2] - arr[:, :, 0:1])
                        last = 2 * (arr[:, :, -1:] - arr[:, :, -2:-1])
                    else:
                        c = arr[:, 2:, :] - arr[:, :-2, :]
                        first = 2 * (arr[:, 1:2, :] - arr[:, 0:1, :])
                        last = 2 * (arr[:, -1:, :] - arr[:, -2:-1, :])
                    return np.concatenate([first, c, last], axis=axis)

                ex = _diff(xx, 2)
                ey = _diff(yy, 2)
                ez = _diff(d_q, 2)
                fx = _diff(xx, 1)
                fy = _diff(yy, 1)
                fz = _diff(d_q, 1)
                # 视图空间 z = -depth，差分向量的 z 分量取负；
                # 归一化复用 M1.4 的整数法线单元（块浮点 + 除法）。
                ndu = np.stack([ex, ey, -ez], axis=-1)
                ndv = np.stack([fx, fy, -fz], axis=-1)
                nrm = normal.normal_from_tangents(ndu, ndv)

        vx_l.append(px_sub.reshape(-1))
        vy_l.append(py_sub.reshape(-1))
        vd_l.append(d_q.reshape(-1))
        vu_l.append(u_q16.reshape(-1))
        vv_l.append(v_q16.reshape(-1))
        vnx_l.append(nrm[..., 0].reshape(-1))
        vny_l.append(nrm[..., 1].reshape(-1))
        vnz_l.append(nrm[..., 2].reshape(-1))
        vpatch_l.append(np.repeat(patch_g, spp))
        vsub_l.append(np.repeat(sub_rank_g, spp))
        vvalid_l.append(valid.reshape(-1))
        us_grid = np.tile(us, nv1)
        vs_grid = np.repeat(vs, nu1)
        vulocal_l.append(np.tile(us_grid, M))
        vvlocal_l.append(np.tile(vs_grid, M))

        offs = v_offset + np.arange(M, dtype=np.int64) * spp
        vbase_arr[ranks_idx] = offs
        nu1_arr[ranks_idx] = int(nu1)
        nv1_arr[ranks_idx] = int(nv1)
        jj = np.arange(nv, dtype=np.int64)[:, None]
        ii = np.arange(nu, dtype=np.int64)[None, :]
        q0g = (offs[:, None, None] + jj * nu1 + ii).reshape(-1)
        q0_l.append(q0g)
        q1_l.append(q0g + 1)
        q2_l.append(q0g + nu1 + 1)
        q3_l.append(q0g + nu1)
        qpatch_l.append(np.repeat(patch_g, nv * nu))
        qsub_l.append(np.repeat(sub_rank_g, nv * nu))
        qlocal_l.append(np.tile((jj * nu + ii).reshape(-1), M))
        v_offset += M * spp

    prep = Prepared()
    prep.cull_backface_count = 0
    prep.cull_backface_samples = 0
    prep.width = W
    prep.height = H
    prep.basis = basis
    prep.cam = cam
    prep.vx = np.concatenate(vx_l) if vx_l else np.zeros(0, dtype=np.int64)
    prep.vy = np.concatenate(vy_l) if vy_l else np.zeros(0, dtype=np.int64)
    prep.vd = np.concatenate(vd_l) if vd_l else np.zeros(0, dtype=np.int64)
    prep.vu = np.concatenate(vu_l) if vu_l else np.zeros(0, dtype=np.int64)
    prep.vv = np.concatenate(vv_l) if vv_l else np.zeros(0, dtype=np.int64)
    prep.vnx = np.concatenate(vnx_l) if vnx_l else np.zeros(0, dtype=np.int64)
    prep.vny = np.concatenate(vny_l) if vny_l else np.zeros(0, dtype=np.int64)
    prep.vnz = np.concatenate(vnz_l) if vnz_l else np.zeros(0, dtype=np.int64)
    prep.vpatch = np.concatenate(vpatch_l) if vpatch_l else np.zeros(0, dtype=np.int64)
    prep.vsub = np.concatenate(vsub_l) if vsub_l else np.zeros(0, dtype=np.int64)
    prep.vvalid = np.concatenate(vvalid_l) if vvalid_l else np.zeros(0, dtype=bool)
    # 可选：逐顶点有符号标量（裁剪距离）。attr_map 是每个原始面片在参数域上的
    # (S,S) 整数场，顶点处按双线性取值；M1.8 只提供接口与合成测试，不接资产。
    prep.va = _sample_attr_q16(attr_map, prep.vpatch, prep.vu, prep.vv)
    prep.alpha_test = alpha_test
    if alpha_test is not None:
        # M4.4 的随机覆盖在**片段**上采样 alpha；与上面的顶点裁剪路径互斥。
        if attr_map is not None or alpha_map is not None:
            raise ValueError("alpha_test 不能与 attr_map/alpha_map 同时使用")
    if alpha_map is not None:
        av = _sample_attr_q16(alpha_map, prep.vpatch, prep.vu, prep.vv) - int(alpha_threshold)
        if prep.va is None:
            prep.va = av
        else:
            # 两路剔除合成一路标量：裁剪距离先二值化，alpha 差值直接取 min
            prep.va = np.minimum(np.sign(prep.va).astype(np.int64), av)
    prep.qcull = None
    prep.qbucket = None
    prep.color_map = color_map
    prep.vulocal = np.concatenate(vulocal_l) if vulocal_l else np.zeros(0, dtype=np.int64)
    prep.vvlocal = np.concatenate(vvlocal_l) if vvlocal_l else np.zeros(0, dtype=np.int64)
    prep.q0 = np.concatenate(q0_l) if q0_l else np.zeros(0, dtype=np.int64)
    prep.q1 = np.concatenate(q1_l) if q1_l else np.zeros(0, dtype=np.int64)
    prep.q2 = np.concatenate(q2_l) if q2_l else np.zeros(0, dtype=np.int64)
    prep.q3 = np.concatenate(q3_l) if q3_l else np.zeros(0, dtype=np.int64)
    prep.qpatch = np.concatenate(qpatch_l) if qpatch_l else np.zeros(0, dtype=np.int64)
    prep.qsub = np.concatenate(qsub_l) if qsub_l else np.zeros(0, dtype=np.int64)
    prep.qlocal = np.concatenate(qlocal_l) if qlocal_l else np.zeros(0, dtype=np.int64)
    prep.subpatches = n_ready
    prep.accepted = accepted
    prep.patch_index = patch_index
    prep.pc_all = np.asarray(_xp.asnumpy(pc_all))
    prep.cull_backface_count = int(cull_backface_count)
    prep.cull_backface_samples = int(cull_backface_samples)
    prep.n_vertices = int(prep.vx.shape[0])
    prep.n_quads = int(prep.q0.shape[0])
    prep.subs = [{
        "rank": int(k),
        "orig": int(r_pid[k]),
        "sub": int(r_sub[k]),
        "iu": int(r_iu[k]), "iv": int(r_iv[k]),
        "su": int(r_su[k]), "sv": int(r_sv[k]),
        "ku": int(r_ku[k]), "kv": int(r_kv[k]),
        "vbase": int(vbase_arr[k]),
        "nu1": int(nu1_arr[k]), "nv1": int(nv1_arr[k]),
    } for k in range(n_ready)]
    # 只读输出：与 prep.subs 同序，第 k 个被接受子片的 Bézier 控制点（未减局部原点）。
    # RTL 的 patch_split 对拍用它，切分器后面本来只用减过原点的 rel。
    prep.sub_pc = np.asarray(_xp.asnumpy(r_pc), dtype=np.int64)
    prep.n_seam_vertices = 0      # 缝合时追加的顶点副本数（见 stitch.retarget_to_current）
    prep.qseam = np.zeros(prep.n_quads, dtype=bool)
    prep.qpad = np.zeros(prep.n_quads, dtype=np.int64)
    prep.stitch = {}
    prep.stats = {
        "chord_q4": int(density.get("chord_q4", 0)),
        "chord_raised_patches": int(chord_raised),
        "patches": int(N),
        "patches_visible": int((vis_arr & (~cross_arr)).sum()) if vis_arr.size else 0,
        "subpatches": int(n_ready),
        "discarded": int(discarded),
        "undersampled_patches": int(undersampled),
        "bitwidth_splits": int(bitwidth_splits),
        "dicer_bits": int(max_bits),
        "adjacent_power_diff_edges": int(adj_diff),
        "vertices": int(prep.n_vertices),
        "vertices_onscreen": int(prep.vvalid.sum()),
        "quads": int(prep.n_quads),
        "k_histogram": _k_histogram(r_ku, r_kv),
    }
    if disp_edge is not None:
        prep.stats.update(_shared_edge_stitch_positions(prep, disp_edge))
    return prep


def _k_histogram(ku_arr, kv_arr):
    ku_arr = np.asarray(ku_arr)
    kv_arr = np.asarray(kv_arr)
    hist = {}
    for a, b in zip(ku_arr.tolist(), kv_arr.tolist()):
        key = "%d,%d" % (int(a), int(b))
        hist[key] = hist.get(key, 0) + 1
    return hist


# ---------------------------------------------------------------- 帧结构

class MicroQuadFrame:
    def __init__(self, depth, patch_id, u_q16, v_q16, normal, sub_id,
                 width, height, stats, gbuffer=None, color=None, seam_mask=None):
        self.depth = depth
        self.patch_id = patch_id
        self.u_q16 = u_q16
        self.v_q16 = v_q16
        self.normal = normal
        self.sub_id = sub_id
        self.width = width
        self.height = height
        self.stats = stats
        self.gbuffer = gbuffer
        self.color = color
        self.seam_mask = seam_mask
        # 颜色模式（G-buffer 低 16 位是 RGB565）。`_pack_frame` 按 prep.color_map 设置。
        self.color_bound = False


    @property
    def covered(self):
        return self.depth != -1

    @property
    def u8(self):
        return np.clip((self.u_q16 * 256 + (1 << 15)) >> 16, 0, 255)

    @property
    def v8(self):
        return np.clip((self.v_q16 * 256 + (1 << 15)) >> 16, 0, 255)


# ---------------------------------------------------------------- 填充

def _pick4(idx, a0, a1, a2, a3):
    xp = _xp.module_of(idx)
    out = xp.where(idx == 0, a0, xp.where(idx == 1, a1,
                 xp.where(idx == 2, a2, a3)))
    return out


def _nearest_corner(xc, yc, x0, y0, x1, y1, x2, y2, x3, y3):
    """Manhattan 距离最近的角点编号（并列取编号小者）。"""
    xp = _xp.module_of(xc)
    d0 = xp.abs(xc - x0) + xp.abs(yc - y0)
    d1 = xp.abs(xc - x1) + xp.abs(yc - y1)
    d2 = xp.abs(xc - x2) + xp.abs(yc - y2)
    d3 = xp.abs(xc - x3) + xp.abs(yc - y3)
    best = d0
    bidx = xp.zeros_like(d0)
    m = d1 < best
    best = xp.where(m, d1, best)
    bidx = xp.where(m, 1, bidx)
    m = d2 < best
    best = xp.where(m, d2, best)
    bidx = xp.where(m, 2, bidx)
    m = d3 < best
    best = xp.where(m, d3, best)
    bidx = xp.where(m, 3, bidx)
    return bidx


def _normalize_q14(vec):
    """复用 M1.4 的块浮点 + rsqrt 单元，把 Q1.14 向量归一化。"""
    xp = _xp.module_of(vec)
    vec = xp.asarray(vec, dtype=xp.int64)
    orig = vec.shape
    bf, _sh = normal._block_float(vec, normal.NORMAL_T_BITS, xp)
    v = bf.reshape(-1, 3)
    mag2 = v[:, 0] * v[:, 0] + v[:, 1] * v[:, 1] + v[:, 2] * v[:, 2]
    y, s = normal._rsqrt_unit(mag2, xp)
    out = xp.zeros_like(v)
    nz = mag2 > 0
    if bool(xp.any(nz)):
        yy = y[nz]
        den_exp = s[nz] - 14
        halfd = xp.left_shift(xp.ones_like(den_exp), den_exp - 1)
        for ci in range(3):
            num = v[nz, ci] * yy
            sgn = xp.sign(num)
            out[nz, ci] = xp.right_shift(num + sgn * halfd, den_exp)
    if bool(xp.any(~nz)):
        out[~nz, 2] = 1 << 14
    return out.reshape(orig)


def _edge(ax, ay, bx, by, xc, yc):
    """有向边 a->b 的边函数，Q4 坐标 -> Q8 面积单位。"""
    return (bx - ax) * (yc - ay) - (by - ay) * (xc - ax)


def _inside(E, s, ax, ay, bx, by, dilate_q4):
    """三角形内部判定；边界用与方向有关的反对称规则。

    dilate_q4 > 0 时把三角形沿每条边向外扩 dilate_q4 个 Q4 单位（保守判定）：
    条件 E >= -dilate*|edge|，长度用 L1 界 |dx|+|dy| >= |edge|，实际外扩量
    在 dilate 到 dilate*sqrt(2) 之间。外扩后相邻四边形会重叠，写入不再唯一。
    dilate_q4 可以是标量或逐像素数组（缝合三角形用它做 1 个 Q4 单位的保险外扩）。
    """
    xp = _xp.module_of(E)
    v = s * E
    dx = bx - ax
    dy = by - ay
    inc = (dy > 0) | ((dy == 0) & (dx < 0))
    inside = (v > 0) | ((v == 0) & inc)
    d = xp.asarray(dilate_q4)
    if bool(xp.any(d > 0)):
        pad = d * (xp.abs(dx) + xp.abs(dy))
        inside = inside | ((d > 0) & (v >= -pad))
    return inside


def _expand_pixels(x0, y0, x1, y1, x2, y2, x3, y3, W, H, pad):
    """四边形（Q4 坐标）的候选像素：像素中心落在包围盒内。"""
    xp = _xp.module_of(x0)
    minx = xp.minimum(xp.minimum(x0, x1), xp.minimum(x2, x3))
    maxx = xp.maximum(xp.maximum(x0, x1), xp.maximum(x2, x3))
    miny = xp.minimum(xp.minimum(y0, y1), xp.minimum(y2, y3))
    maxy = xp.maximum(xp.maximum(y0, y1), xp.maximum(y2, y3))
    pxlo = _ceil_div(minx - _HALF_PIXEL, _Q4) - pad
    pxhi = (maxx - _HALF_PIXEL) // _Q4 + pad
    pylo = _ceil_div(miny - _HALF_PIXEL, _Q4) - pad
    pyhi = (maxy - _HALF_PIXEL) // _Q4 + pad
    pxlo = xp.maximum(pxlo, 0)
    pxhi = xp.minimum(pxhi, W - 1)
    pylo = xp.maximum(pylo, 0)
    pyhi = xp.minimum(pyhi, H - 1)
    wq = pxhi - pxlo + 1
    hq = pyhi - pylo + 1
    keep = (wq > 0) & (hq > 0)
    return pxlo, pylo, wq, hq, keep


def _device_arrays(prep, xp):
    """把 prep 的顶点/四边形数组缓存到当前后端（GPU 上一帧只上传一次）。

    缓存按数组身份 + 元素数做键：缝合一类会追加/替换 prep 的数组，键变了
    就重新上传，不会用到旧数据。CPU 后端直接返回 None（不复制任何东西）。
    """
    if xp is np:
        return None
    names = ("vx", "vy", "vd", "vu", "vv", "vnx", "vny", "vnz",
             "q0", "q1", "q2", "q3", "qpatch", "qsub", "qlocal")
    key = tuple((id(getattr(prep, n)), int(np.size(getattr(prep, n)))) for n in names)
    cache = getattr(prep, "_dev_cache", None)
    if cache is not None and cache[0] == key:
        return cache[1]
    dev = {n: xp.asarray(getattr(prep, n)) for n in names}
    if getattr(prep, "va", None) is not None:
        dev["va"] = xp.asarray(prep.va)
    prep._dev_cache = (key, dev)
    return dev


def _fill_quads(prep, rule, dilate_q4, normal_mode, grazing_q4=0,
                grazing_ratio_q8=0, silhouette_q4=0, band_cos_q8=0, clip=False,
                gpu=None):
    """微四边形填充，返回写入列表（未裁决）。

    grazing_q4/grazing_ratio_q8：只对「投影后很扁」的四边形做保守外扩。
    判据 ratio8 = 2*面积*256 / 最长边²（正面正方形 = 512，掠射条 → 0）；
    小于阈值时该四边形额外外扩 grazing_q4 个 Q4 单位。用于只补轮廓，
    不动内部（整体外扩会把内部四边形全部变成重叠写入）。

    silhouette_q4：只对「四个角点的法线朝向不一致」的四边形（即屏幕上跨过
    轮廓线的那些四边形）额外外扩。朝向用 n·V 的符号判定，V 是视图空间
    从相机到顶点的向量，全整数。

    后端：nq >= `xp.MIN_QUADS` 且 GPU 后端时整批在显卡上做（`gpu=False`
    可强制 CPU，单遍增量模式用它避免每桶一次内核启动）。两个后端的判定、
    插值与打包逐位相同。
    """
    W, H = prep.width, prep.height
    nq = prep.n_quads
    if nq == 0:
        return None
    if gpu is None:
        gpu = _xp.is_gpu() and int(nq) >= _xp.MIN_QUADS
    xp = _xp.cp if gpu else np
    dev = _device_arrays(prep, xp)
    if dev is None:
        vx, vy, vd = prep.vx, prep.vy, prep.vd
        vu, vv_all = prep.vu, prep.vv
        va = getattr(prep, "va", None)
        vnx, vny, vnz = prep.vnx, prep.vny, prep.vnz
        q0, q1, q2, q3 = prep.q0, prep.q1, prep.q2, prep.q3
        qpatch_all, qsub_all, qlocal_all = prep.qpatch, prep.qsub, prep.qlocal
        qcull_all = getattr(prep, "qcull", None)
    else:
        vx, vy, vd = dev["vx"], dev["vy"], dev["vd"]
        vu, vv_all = dev["vu"], dev["vv"]
        va = dev.get("va")
        vnx, vny, vnz = dev["vnx"], dev["vny"], dev["vnz"]
        q0, q1, q2, q3 = dev["q0"], dev["q1"], dev["q2"], dev["q3"]
        qpatch_all, qsub_all, qlocal_all = dev["qpatch"], dev["qsub"], dev["qlocal"]
        qcull_all = (None if getattr(prep, "qcull", None) is None
                     else xp.asarray(prep.qcull))
    x0a, y0a = vx, vy

    out = {
        "pixel": [], "depth": [], "patch": [], "u": [], "v": [],
        "nx": [], "ny": [], "nz": [], "sub": [], "py": [], "px": [],
        "local": [], "others": [], "seam": [],
    }
    n_degenerate = 0
    n_depth_bad = 0
    n_empty = 0
    n_graze = 0
    n_sil = 0
    n_seam_writes = 0

    chunk = 32768 if gpu else 8192
    dilate_q4 = int(dilate_q4)
    grazing_q4 = int(grazing_q4)
    grazing_ratio_q8 = int(grazing_ratio_q8)
    band_cos_q8 = int(band_cos_q8)
    qpad_all = getattr(prep, "qpad", None)
    qseam_all = getattr(prep, "qseam", None)
    if gpu:
        qpad_all = None if qpad_all is None else xp.asarray(qpad_all)
        qseam_all = None if qseam_all is None else xp.asarray(qseam_all)
    pad = 0
    if dilate_q4 > 0:
        pad = (dilate_q4 + _HALF_PIXEL) // _Q4 + 1
    for start in range(0, nq, chunk):
        stop = min(start + chunk, nq)
        i0 = q0[start:stop]
        i1 = q1[start:stop]
        i2 = q2[start:stop]
        i3 = q3[start:stop]
        x0, y0 = x0a[i0], y0a[i0]
        x1, y1 = x0a[i1], y0a[i1]
        x2, y2 = x0a[i2], y0a[i2]
        x3, y3 = x0a[i3], y0a[i3]

        # 深度无效（近平面之后或超出倒数单元范围）的角点：整片丢弃
        d0, d1 = vd[i0], vd[i1]
        d2, d3 = vd[i2], vd[i3]
        dmax = 1 << golden.RECIP_INPUT_MAX_BITS
        dnear = int(prep.cam.near) << 4
        depth_ok = ((d0 > dnear) & (d1 > dnear) & (d2 > dnear) & (d3 > dnear) &
                    (d0 < dmax) & (d1 < dmax) & (d2 < dmax) & (d3 < dmax))
        n_depth_bad += int((~depth_ok).sum())

        # 两个三角形都退化的四边形跳过（投影后共线，面积恰为 0）
        s1 = xp.sign((x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0))
        s2 = xp.sign((x2 - x0) * (y3 - y0) - (y2 - y0) * (x3 - x0))
        keepq = depth_ok & ((s1 != 0) | (s2 != 0))
        if qcull_all is not None:
            keepq = keepq & (~qcull_all[start:stop])
        n_degenerate += int((depth_ok & ~keepq).sum())
        if not bool(keepq.any()):
            continue

        sel = xp.nonzero(keepq)[0]
        x0, y0, x1, y1 = x0[sel], y0[sel], x1[sel], y1[sel]
        x2, y2, x3, y3 = x2[sel], y2[sel], x3[sel], y3[sel]
        s1, s2 = s1[sel], s2[sel]
        d0, d1, d2, d3 = d0[sel], d1[sel], d2[sel], d3[sel]
        qsub = qsub_all[start:stop][sel]
        qlocal = qlocal_all[start:stop][sel]
        qpatch = qpatch_all[start:stop][sel]
        if qseam_all is None:
            qseam = xp.zeros(x0.shape[0], dtype=bool)
        else:
            qseam = qseam_all[start:stop][sel]
        if qpad_all is None:
            pad_q = xp.zeros(x0.shape[0], dtype=xp.int64)
        else:
            pad_q = qpad_all[start:stop][sel]
        vix = (i0[sel], i1[sel], i2[sel], i3[sel])
        if grazing_q4 > 0 and grazing_ratio_q8 > 0:
            d1x, d1y = x2 - x0, y2 - y0
            d2x, d2y = x3 - x1, y3 - y1
            area2 = xp.abs(d1x * d2y - d1y * d2x)
            e0 = (x1 - x0) * (x1 - x0) + (y1 - y0) * (y1 - y0)
            e1 = (x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1)
            e2 = (x3 - x2) * (x3 - x2) + (y3 - y2) * (y3 - y2)
            e3 = (x0 - x3) * (x0 - x3) + (y0 - y3) * (y0 - y3)
            emax = xp.maximum(xp.maximum(e0, e1), xp.maximum(e2, e3))
            ratio8 = (area2 << 8) // xp.maximum(emax, 1)
            graze = ratio8 < grazing_ratio_q8
            pad_q = xp.where(graze, xp.maximum(pad_q, grazing_q4), pad_q)
            n_graze += int(graze.sum())
        if silhouette_q4 > 0:
            fx = int(prep.cam.focal) * _Q4
            ax0 = x0 - (W // 2) * _Q4
            ay0 = y0 - (H // 2) * _Q4
            ax1 = x1 - (W // 2) * _Q4
            ay1 = y1 - (H // 2) * _Q4
            ax2 = x2 - (W // 2) * _Q4
            ay2 = y2 - (H // 2) * _Q4
            ax3 = x3 - (W // 2) * _Q4
            ay3 = y3 - (H // 2) * _Q4
            t0 = (vnx[vix[0]] * ax0 - vny[vix[0]] * ay0
                  - vnz[vix[0]] * fx)
            t1_ = (vnx[vix[1]] * ax1 - vny[vix[1]] * ay1
                   - vnz[vix[1]] * fx)
            t2_ = (vnx[vix[2]] * ax2 - vny[vix[2]] * ay2
                   - vnz[vix[2]] * fx)
            t3_ = (vnx[vix[3]] * ax3 - vny[vix[3]] * ay3
                   - vnz[vix[3]] * fx)
            neg = ((t0 < 0).astype(xp.int64) + (t1_ < 0).astype(xp.int64) +
                   (t2_ < 0).astype(xp.int64) + (t3_ < 0).astype(xp.int64))
            sil = (neg > 0) & (neg < 4)
            if band_cos_q8 > 0:
                tmin = xp.minimum(xp.minimum(xp.abs(t0), xp.abs(t1_)),
                                  xp.minimum(xp.abs(t2_), xp.abs(t3_)))
                sil = sil | (tmin < (band_cos_q8 * fx * 16384) // 256)
            pad_q = xp.where(sil, xp.maximum(pad_q, silhouette_q4), pad_q)
            n_sil += int(sil.sum())
        loc = {
            "x0": x0, "y0": y0, "x1": x1, "y1": y1,
            "x2": x2, "y2": y2, "x3": x3, "y3": y3,
            "s1": s1, "s2": s2,
            "d0": d0, "d1": d1, "d2": d2, "d3": d3,
            "u0": vu[vix[0]], "u1": vu[vix[1]],
            "u2": vu[vix[2]], "u3": vu[vix[3]],
            "w0": vv_all[vix[0]], "w1": vv_all[vix[1]],
            "w2": vv_all[vix[2]], "w3": vv_all[vix[3]],
            "n0x": vnx[vix[0]], "n1x": vnx[vix[1]],
            "n2x": vnx[vix[2]], "n3x": vnx[vix[3]],
            "n0y": vny[vix[0]], "n1y": vny[vix[1]],
            "n2y": vny[vix[2]], "n3y": vny[vix[3]],
            "n0z": vnz[vix[0]], "n1z": vnz[vix[1]],
            "n2z": vnz[vix[2]], "n3z": vnz[vix[3]],
            "qsub": qsub, "qlocal": qlocal, "qpatch": qpatch,
            "qseam": qseam, "qpad": pad_q,
        }
        if clip and va is not None:
            loc["a0"] = va[vix[0]]
            loc["a1"] = va[vix[1]]
            loc["a2"] = va[vix[2]]
            loc["a3"] = va[vix[3]]

        pad_arr = xp.where(pad_q > 0, (pad_q + _HALF_PIXEL) // _Q4 + 1, pad)
        pxlo, pylo, wq, hq, keep = _expand_pixels(
            x0, y0, x1, y1, x2, y2, x3, y3, W, H, pad_arr)
        n_empty += int((~keep).sum())
        if not bool(keep.any()):
            continue
        subsel = xp.nonzero(keep)[0]
        pxlo, pylo, wq, hq = pxlo[subsel], pylo[subsel], wq[subsel], hq[subsel]
        for key in loc:
            loc[key] = loc[key][subsel]
        mq = pxlo.shape[0]
        area = wq * hq
        total = int(area.sum())
        if total == 0:
            continue
        cum = xp.cumsum(area)
        qid = xp.repeat(xp.arange(mq, dtype=xp.int64), area)
        local = xp.arange(total, dtype=xp.int64) - xp.repeat(cum - area, area)
        ox = local % wq[qid]
        oy = local // wq[qid]
        pxc = pxlo[qid] + ox
        pyc = pylo[qid] + oy
        xc = pxc * _Q4 + _HALF_PIXEL
        yc = pyc * _Q4 + _HALF_PIXEL
        dil = xp.maximum(xp.int64(dilate_q4), loc["qpad"][qid])

        def g(name):
            # 闭包读取当前的 qid：筛选后重新绑定 qid 即生效
            return loc[name][qid]

        X0, Y0, X1, Y1 = g("x0"), g("y0"), g("x1"), g("y1")
        X2, Y2, X3, Y3 = g("x2"), g("y2"), g("x3"), g("y3")

        if rule == "bbox":
            keep2 = xp.ones(total, dtype=bool)
            t1 = keep2
            e01 = e12 = e23 = e30 = ed = None
        else:
            e01 = _edge(X0, Y0, X1, Y1, xc, yc)
            e12 = _edge(X1, Y1, X2, Y2, xc, yc)
            e23 = _edge(X2, Y2, X3, Y3, xc, yc)
            e30 = _edge(X3, Y3, X0, Y0, xc, yc)
            ed = _edge(X0, Y0, X2, Y2, xc, yc)
            t1 = (_inside(e01, g("s1"), X0, Y0, X1, Y1, dil) &
                  _inside(e12, g("s1"), X1, Y1, X2, Y2, dil) &
                  _inside(-ed, g("s1"), X2, Y2, X0, Y0, dil) & (g("s1") != 0))
            t2 = (_inside(ed, g("s2"), X0, Y0, X2, Y2, dil) &
                  _inside(e23, g("s2"), X2, Y2, X3, Y3, dil) &
                  _inside(e30, g("s2"), X3, Y3, X0, Y0, dil) & (g("s2") != 0))
            keep2 = t1 | t2
        if not bool(keep2.any()):
            continue

        sel2 = xp.nonzero(keep2)[0]
        n_seam_writes += int(g("qseam")[sel2].sum())
        qid = qid[sel2]
        xc, yc = xc[sel2], yc[sel2]
        pxc, pyc = pxc[sel2], pyc[sel2]
        t1 = t1[sel2]
        if e01 is not None:
            e01, e12, e23, e30, ed = (e01[sel2], e12[sel2], e23[sel2],
                                      e30[sel2], ed[sel2])
        X0, Y0, X1, Y1 = g("x0"), g("y0"), g("x1"), g("y1")
        X2, Y2, X3, Y3 = g("x2"), g("y2"), g("x3"), g("y3")

        # ---- 属性 ----
        if rule == "bbox" or rule == "exact_flat":
            bidx = _nearest_corner(xc, yc, X0, Y0, X1, Y1, X2, Y2, X3, Y3)
            depth = _pick4(bidx, g("d0"), g("d1"), g("d2"), g("d3"))
            uu = _pick4(bidx, g("u0"), g("u1"), g("u2"), g("u3"))
            vv = _pick4(bidx, g("w0"), g("w1"), g("w2"), g("w3"))
            nx = _pick4(bidx, g("n0x"), g("n1x"), g("n2x"), g("n3x"))
            ny = _pick4(bidx, g("n0y"), g("n1y"), g("n2y"), g("n3y"))
            nz = _pick4(bidx, g("n0z"), g("n1z"), g("n2z"), g("n3z"))
            clipv = (_pick4(bidx, g("a0"), g("a1"), g("a2"), g("a3"))
                     if clip and va is not None else None)
        else:
            # 重心权重：w_i = max(sigma * 对边边函数, 0)，再按和归一。
            # 三角形内部的像素三个权重都为正（与旧版 |E| 等价）；
            # 外扩带里的像素落在某条边外，该权重被夹到 0，等价于把属性
            # 夹到三角形边界上（最近点），不会出现负数权重的外插爆炸。
            s1c = g("s1")
            s2c = g("s2")
            w01 = xp.maximum(s1c * e12, 0)
            w11 = xp.maximum(s1c * (-ed), 0)
            w21 = xp.maximum(s1c * e01, 0)
            w02 = xp.maximum(s2c * e23, 0)
            w22 = xp.maximum(s2c * e30, 0)
            w32 = xp.maximum(s2c * ed, 0)
            den1 = xp.maximum(w01 + w11 + w21, 1)
            den2 = xp.maximum(w02 + w22 + w32, 1)
            half1 = den1 // 2
            half2 = den2 // 2

            def interp(a0, a1, a2, a3):
                one = (w01 * a0 + w11 * a1 + w21 * a2 + half1) // den1
                two = (w02 * a0 + w22 * a2 + w32 * a3 + half2) // den2
                return xp.where(t1, one, two)

            depth = interp(g("d0"), g("d1"), g("d2"), g("d3"))
            uu = interp(g("u0"), g("u1"), g("u2"), g("u3"))
            vv = interp(g("w0"), g("w1"), g("w2"), g("w3"))
            if normal_mode == "flat":
                bidx = _nearest_corner(xc, yc, X0, Y0, X1, Y1, X2, Y2, X3, Y3)
                nx = _pick4(bidx, g("n0x"), g("n1x"), g("n2x"), g("n3x"))
                ny = _pick4(bidx, g("n0y"), g("n1y"), g("n2y"), g("n3y"))
                nz = _pick4(bidx, g("n0z"), g("n1z"), g("n2z"), g("n3z"))
            else:
                nx_i = interp(g("n0x"), g("n1x"), g("n2x"), g("n3x"))
                ny_i = interp(g("n0y"), g("n1y"), g("n2y"), g("n3y"))
                nz_i = interp(g("n0z"), g("n1z"), g("n2z"), g("n3z"))
                nvec = _normalize_q14(xp.stack([nx_i, ny_i, nz_i], axis=1))
                nx, ny, nz = nvec[:, 0], nvec[:, 1], nvec[:, 2]
            clipv = (interp(g("a0"), g("a1"), g("a2"), g("a3"))
                     if clip and va is not None else None)

        vals = [pyc * W + pxc, depth, g("qpatch"), uu, vv, nx, ny, nz,
                g("qsub"), g("qlocal"), pyc, pxc, g("qseam")]
        keepc = None
        if clipv is not None:
            keepc = clipv >= 0
        if getattr(prep, "alpha_test", None) is not None:
            ak = _alpha_keep(prep, g("qpatch"), uu, vv, pxc, pyc, xp)
            keepc = ak if keepc is None else (keepc & ak)
        if keepc is not None:
            if not bool(keepc.any()):
                continue
            if not bool(keepc.all()):
                vals = [v[keepc] for v in vals]
        for key, val in zip(("pixel", "depth", "patch", "u", "v", "nx", "ny",
                             "nz", "sub", "local", "py", "px", "seam"), vals):
            out[key].append(val)

    out["others"] = {
        "degenerate_quads": int(n_degenerate),
        "quads_depth_rejected": int(n_depth_bad),
        "quads_offscreen": int(n_empty),
        "grazing_quads": int(n_graze),
        "silhouette_quads": int(n_sil),
        "seam_writes": int(n_seam_writes),
    }
    return out


def _fill_points(prep, clip=False):
    """点采样基线：每个投影有效的采样点写一个像素。"""
    valid = prep.vvalid
    if clip and prep.va is not None:
        valid = valid & (prep.va >= 0)
    px = np.floor_divide(prep.vx[valid], _Q4)
    py = np.floor_divide(prep.vy[valid], _Q4)
    out = {
        "pixel": py * prep.width + px,
        "depth": prep.vd[valid],
        "patch": prep.vpatch[valid],
        "u": prep.vu[valid],
        "v": prep.vv[valid],
        "nx": prep.vnx[valid],
        "ny": prep.vny[valid],
        "nz": prep.vnz[valid],
        "sub": prep.vsub[valid],
        "local": prep.vvlocal[valid] * (1 << 20) + prep.vulocal[valid],
        "py": py,
        "px": px,
        "seam": np.zeros(int(valid.sum()), dtype=bool),
        "others": {"degenerate_quads": 0, "quads_depth_rejected": 0, "quads_offscreen": 0},
    }
    return out


def _tie_mask_cpu(pixel, depth):
    """哪些写入和别的写入落在同一（像素，深度）上（只有这些要算 G-buffer 字）。

    用 `(pixel, depth)` 打包成一个 uint64 键后做一次 argsort，比较相邻键：
    比「最小深度散射 + 每像素计数」快，且对 Python/NumPy 都是整批运算。
    这里的并列不限于每像素最小深度——多出的只是多算几条字，不影响裁决。
    """
    n = int(pixel.shape[0])
    tie = np.zeros(n, dtype=bool)
    if n < 2:
        return tie
    d = np.asarray(depth, dtype=np.int64)
    if int(d.min()) < 0 or int(d.max()) >= (1 << 31):
        return None   # 极端深度：交给调用方的通用后备
    key = (np.asarray(pixel, dtype=np.int64).astype(np.uint64) << np.uint64(31)) \
        | d.astype(np.uint64)
    o = np.argsort(key, kind="stable")
    ks = key[o]
    eq = np.nonzero(ks[1:] == ks[:-1])[0]
    if eq.size:
        tie[o[eq]] = True
        tie[o[eq + 1]] = True
    return tie


def _resolve(writes, W, H, rule, color_map=None):
    """z-buffer 裁决：深度小者胜；深度相等时 64 位 G-buffer 字（无符号）小者胜。

    「硬件键」= (Q16 深度, 64 位 G-buffer 字)，与处理顺序无关（计划书已定事项
    第 34 条、原语规范 0.7.0）。深度与字都相等时两个片段在硬件可见的输出上
    不可区分；金模型为了让调试字段（sub_id、u/v、法线、接缝标记）也确定，
    再按原来的（子片号 sub、局部序号 loc、数组顺序）取最小，这一步不是硬件
    契约。`rule == "point"` 是历史对照路径（逐位对齐 `golden._render_integer`），
    仍是旧规则「深度严格更小者胜，相等时先发射者胜」。

    `color_map` 给定时裁决用的字是**颜色模式**的字（低 16 位 RGB565）：只给并列的
    写入采样，没有并列的像素不采样。

    GPU 后端时输入是显卡上的写入流，裁决也在卡上做（结果逐位相同）：
    每个像素先散射取最小深度，再在候选里散射取最小 G-buffer 字，最后在该
    字相同的候选里依次取最小的「子片号 -> 局部序号 -> 全局发射序号」，得到
    唯一赢家。整数最小值是结合的，散射顺序不影响结果，所以不依赖排序稳定性；
    发射流本身仍用 `lexsort`（CuPy 文档保证稳定排序，tests/test_backend_cuda.py
    逐位对照）。
    """
    pixel = writes["pixel"]
    if isinstance(pixel, list):
        xp = _xp.module_of(pixel[0]) if pixel else np
        cat = xp.concatenate
        pixel = cat(pixel) if pixel else np.zeros(0, dtype=np.int64)
        depth = cat(writes["depth"]) if writes["depth"] else np.zeros(0, dtype=np.int64)
        patch_a = cat(writes["patch"]) if writes["patch"] else np.zeros(0, dtype=np.int64)
        u_a = cat(writes["u"]) if writes["u"] else np.zeros(0, dtype=np.int64)
        v_a = cat(writes["v"]) if writes["v"] else np.zeros(0, dtype=np.int64)
        nx_a = cat(writes["nx"]) if writes["nx"] else np.zeros(0, dtype=np.int64)
        ny_a = cat(writes["ny"]) if writes["ny"] else np.zeros(0, dtype=np.int64)
        nz_a = cat(writes["nz"]) if writes["nz"] else np.zeros(0, dtype=np.int64)
        sub_a = cat(writes["sub"]) if writes["sub"] else np.zeros(0, dtype=np.int64)
        py_a = cat(writes["py"]) if writes["py"] else np.zeros(0, dtype=np.int64)
        px_a = cat(writes["px"]) if writes["px"] else np.zeros(0, dtype=np.int64)
        loc_a = cat(writes["local"]) if writes["local"] else np.zeros(0, dtype=np.int64)
        seam_w = writes.get("seam") or []
        seam_a = cat(seam_w) if seam_w else np.zeros(0, dtype=bool)
    else:
        xp = _xp.module_of(pixel)
        pixel = xp.asarray(pixel, dtype=xp.int64)
        depth = xp.asarray(writes["depth"], dtype=xp.int64)
        patch_a = xp.asarray(writes["patch"], dtype=xp.int64)
        u_a = xp.asarray(writes["u"], dtype=xp.int64)
        v_a = xp.asarray(writes["v"], dtype=xp.int64)
        nx_a = xp.asarray(writes["nx"], dtype=xp.int64)
        ny_a = xp.asarray(writes["ny"], dtype=xp.int64)
        nz_a = xp.asarray(writes["nz"], dtype=xp.int64)
        sub_a = xp.asarray(writes["sub"], dtype=xp.int64)
        py_a = xp.asarray(writes["py"], dtype=xp.int64)
        px_a = xp.asarray(writes["px"], dtype=xp.int64)
        loc_a = xp.asarray(writes["local"], dtype=xp.int64)
        seam_a = xp.asarray(writes.get("seam", np.zeros(pixel.shape[0], dtype=bool)),
                            dtype=bool)

    n = int(pixel.shape[0])
    if n == 0:
        return (np.full((H, W), -1, dtype=np.int64), np.full((H, W), -1, dtype=np.int64),
                np.zeros((H, W), dtype=np.int64), np.zeros((H, W), dtype=np.int64),
                np.zeros((H, W, 3), dtype=np.int64), np.full((H, W), -1, dtype=np.int64),
                np.zeros(n, dtype=np.int64), 0, np.zeros((H, W), dtype=bool))

    # 硬件裁决键的第二半：每条写入的 64 位 G-buffer 字（与 `_pack_frame` 同一公式）。
    # 整批向量化；深度无效的写入在 `_pack_gbuffer` 里得到 0，但这类写入不参与裁决。
    # 点采样路径是历史对照（与 `golden._render_integer` 逐位一致），不按字裁决。
    use_word = (rule != "point")
    if use_word:
        u8 = xp.clip((u_a * 256 + (1 << 15)) >> 16, 0, 255)
        v8 = xp.clip((v_a * 256 + (1 << 15)) >> 16, 0, 255)
        word = None
        if color_map is None:
            word = golden._pack_gbuffer(depth, xp.stack([nx_a, ny_a, nz_a], axis=1),
                                        patch_a, u8, v8, H, W)
        elif xp is np:
            # 颜色模式（CPU）：只给并列写入采样 RGB565；其余写入的字填 0，
            # 排序里深度优先，字只在同像素同深度时参与比较。
            tie = _tie_mask_cpu(pixel, depth)
            if tie is not None:
                word = xp.zeros(n, dtype=xp.uint64)
                idx = np.nonzero(tie)[0]
                if idx.size:
                    # 面片号按 G-buffer 的 14 位截断，与着色时读到的片号一致
                    pat = xp.clip(patch_a[idx], 0, (1 << 14) - 1)
                    r5, g6, b5 = golden.sample_patch_map_565(
                        color_map, pat, u8[idx], v8[idx])
                    rgb = (r5 << 11) | (g6 << 5) | b5
                    word[idx] = golden._pack_gbuffer(
                        depth[idx],
                        xp.stack([nx_a[idx], ny_a[idx], nz_a[idx]], axis=1),
                        patch_a[idx], u8[idx], v8[idx], H, W, rgb565=rgb)
            else:
                # 极端深度（几乎不会发生）：退回给全部写入采样，裁决语义与上面一致。
                pat = xp.clip(patch_a, 0, (1 << 14) - 1)
                r5, g6, b5 = golden.sample_patch_map_565(color_map, pat, u8, v8)
                rgb = (r5 << 11) | (g6 << 5) | b5
                word = golden._pack_gbuffer(
                    depth, xp.stack([nx_a, ny_a, nz_a], axis=1), patch_a, u8, v8,
                    H, W, rgb565=rgb)
        # 颜色模式的 GPU 路径要等每像素最小深度出来后再采样（见下）。
    else:
        word = None

    if rule == "point":
        seq_order = xp.lexsort(xp.stack([loc_a, sub_a]))
    else:
        seq_order = xp.lexsort(xp.stack([px_a, py_a, loc_a, sub_a]))
    seq = xp.empty(n, dtype=xp.int64)
    seq[seq_order] = xp.arange(n, dtype=xp.int64)

    if xp is np:
        # CPU 路径保持原来的一步到位：按 (pixel, depth, word, seq) 升序后每像素取首条。
        # lexsort 最后一个键最优先：先 pixel，再 depth，再 word，最后 seq（同键时
        # 的调试确定性，不是硬件契约）。点采样路径仍是旧的 (pixel, depth, seq)。
        # 所有键统一成 uint64：int64 与 uint64 混用会被 numpy 提升为 float64
        # （53 位尾数），字只差几十也会被当成相等。depth/pixel/seq 都非负。
        if use_word:
            order = np.lexsort((seq.astype(np.uint64), word,
                                depth.astype(np.uint64),
                                pixel.astype(np.uint64)))
        else:
            order = np.lexsort((seq, depth, pixel))
        p_s = pixel[order]
        uniq, first = np.unique(p_s, return_index=True)
        win = order[first]
        depth_flat = np.full(H * W, -1, dtype=np.int64)
        patch_flat = np.full(H * W, -1, dtype=np.int64)
        u_flat = np.zeros(H * W, dtype=np.int64)
        v_flat = np.zeros(H * W, dtype=np.int64)
        sub_flat = np.full(H * W, -1, dtype=np.int64)
        normal_flat = np.zeros((H * W, 3), dtype=np.int64)
        depth_flat[uniq] = depth[win]
        patch_flat[uniq] = patch_a[win]
        u_flat[uniq] = u_a[win]
        v_flat[uniq] = v_a[win]
        sub_flat[uniq] = sub_a[win]
        normal_flat[uniq, 0] = nx_a[win]
        normal_flat[uniq, 1] = ny_a[win]
        normal_flat[uniq, 2] = nz_a[win]
        emit = pixel[seq_order]
        seam_flat = np.zeros(H * W, dtype=bool)
        seam_flat[uniq] = seam_a[win]
        return (depth_flat.reshape(H, W), patch_flat.reshape(H, W),
                u_flat.reshape(H, W), v_flat.reshape(H, W),
                normal_flat.reshape(H, W, 3), sub_flat.reshape(H, W),
                emit, int(n), seam_flat.reshape(H, W))

    npix = H * W
    depth_flat = xp.full(npix, -1, dtype=xp.int64)
    patch_flat = xp.full(npix, -1, dtype=xp.int64)
    u_flat = xp.zeros(npix, dtype=xp.int64)
    v_flat = xp.zeros(npix, dtype=xp.int64)
    sub_flat = xp.full(npix, -1, dtype=xp.int64)
    normal_flat = xp.zeros((npix, 3), dtype=xp.int64)
    seam_flat = xp.zeros(npix, dtype=bool)

    big = xp.int64(1 << 62)
    # 每像素最小深度
    dmin = xp.full(npix, big, dtype=xp.int64)
    xp.minimum.at(dmin, pixel, depth)
    cand = depth == dmin[pixel]
    # 深度相等者里取最小 G-buffer 字（uint64，无符号比较）——硬件裁决键的第二半。
    if use_word:
        if word is None:
            # 颜色模式（GPU）：给「本像素最小深度」的候选采样 RGB565。
            # CPU 只给并列的采样，采样集合更小一些，但裁决结果逐位相同。
            word = xp.zeros(n, dtype=xp.uint64)
            idx = xp.nonzero(cand)[0]
            if int(idx.size):
                pat = xp.clip(patch_a[idx], 0, (1 << 14) - 1)
                r5, g6, b5 = golden.sample_patch_map_565(
                    color_map, pat, u8[idx], v8[idx])
                rgb = (r5 << 11) | (g6 << 5) | b5
                word[idx] = golden._pack_gbuffer(
                    depth[idx], xp.stack([nx_a[idx], ny_a[idx], nz_a[idx]], axis=1),
                    patch_a[idx], u8[idx], v8[idx], H, W, rgb565=rgb)
        wbig = xp.full(npix, xp.uint64(2 ** 64 - 1), dtype=xp.uint64)
        xp.minimum.at(wbig, pixel[cand], word[cand])
        cand = cand & (word == wbig[pixel])
    # 深度与字都相等的候选在硬件输出上不可区分：再取最小子片号、最小局部序号，
    # 只为调试字段（sub_id、接缝标记）确定。CPU 的发射序是
    # `lexsort((px, py, loc, sub))`，主键是最后一个 sub，其次 loc，所以
    # 这里的兜底 = (sub, loc) 字典序最小。
    smin = xp.full(npix, big, dtype=xp.int64)
    xp.minimum.at(smin, pixel[cand], sub_a[cand])
    cand = cand & (sub_a == smin[pixel])
    lmin = xp.full(npix, big, dtype=xp.int64)
    xp.minimum.at(lmin, pixel[cand], loc_a[cand])
    cand = cand & (loc_a == lmin[pixel])
    # 最后取最早发射的那条（同一子片里 (loc,sub) 也相同的写入按数组顺序裁决）
    idx = xp.arange(n, dtype=xp.int64)
    imin = xp.full(npix, big, dtype=xp.int64)
    xp.minimum.at(imin, pixel[cand], idx[cand])
    win = cand & (idx == imin[pixel])
    wpix = pixel[win]

    depth_flat[wpix] = depth[win]
    patch_flat[wpix] = patch_a[win]
    u_flat[wpix] = u_a[win]
    v_flat[wpix] = v_a[win]
    sub_flat[wpix] = sub_a[win]
    normal_flat[wpix, 0] = nx_a[win]
    normal_flat[wpix, 1] = ny_a[win]
    normal_flat[wpix, 2] = nz_a[win]
    seam_flat[wpix] = seam_a[win]

    # 发射顺序（不是裁决后的顺序）：给 z-buffer 命中统计用
    emit = pixel[seq_order]
    return (depth_flat.reshape(H, W), patch_flat.reshape(H, W),
            u_flat.reshape(H, W), v_flat.reshape(H, W),
            normal_flat.reshape(H, W, 3), sub_flat.reshape(H, W),
            emit, int(n), seam_flat.reshape(H, W))


def _block_max_depth(depth, block, full_only: bool = False):
    """块最大深度表（整数）。

    画面不是块大小的整数倍时（例如 600 = 9×64 + 24），余数行/列必须**单独成块**，
    不能折到最后一个整块上——M1.9 的 244 个像素就是折块造成的（块值取自另一片区域，
    于是「整块都比它近」被错误满足）。这里把深度补成 ceil(H/b)×ceil(W/b) 的整块：
    缺失像素记 -1（未覆盖），块的「已覆盖」判定只数画面内的像素。

    full_only=True 时只有「整块全部被覆盖」的块才有效（增量模式的硬件定义：
    块的最大值要等整块写满才知道）；否则只要块里有已覆盖像素就有效（预言式模式，
    max 只统计已覆盖像素，未覆盖像素是 +inf，同样保守）。
    """
    xp = _xp.module_of(depth)
    d = xp.asarray(depth, dtype=xp.int64)
    H, W = d.shape
    b = int(block)
    bh = (H + b - 1) // b
    bw = (W + b - 1) // b
    if b <= 0 or bh == 0 or bw == 0:
        return None, 0, 0
    pad = xp.full((bh * b, bw * b), -1, dtype=xp.int64)
    pad[:H, :W] = d
    blk = pad.reshape(bh, b, bw, b)
    cov = (blk != -1).any(axis=(1, 3))
    mx = xp.where(blk == -1, -1, blk).max(axis=(1, 3))
    if full_only:
        # 只数画面内的像素：画面的余数块要求「画面内部分全部覆盖」
        inb = xp.zeros((bh * b, bw * b), dtype=bool)
        inb[:H, :W] = True
        inb = inb.reshape(bh, b, bw, b)
        full = (blk != -1) | (~inb)
        valid = full.all(axis=(1, 3))
    else:
        valid = cov
    mx = xp.where(valid, mx, xp.int64(1 << 62))
    return mx, bh, bw


def patch_geom(prep, pad: int = 2):
    """每片的保守屏幕包围盒与最近深度（Q4→像素；深度 Q16）。

    按该片的**所有四边形**（含缝合扇形）的四个角聚合——扇形的顶点来自相邻子片，
    只用本片的顶点会漏（M1.8 子片级的教训）。包围盒外扩 `pad` 像素，覆盖
    `_expand_pixels` 的候选像素与缝合的 `qpad` 外扩带。
    """
    qpat = np.asarray(prep.qpat if hasattr(prep, "qpat") else prep.qpatch, dtype=np.int64)
    npat = int(qpat.max()) + 1 if qpat.size else 0
    if npat == 0:
        return None
    x = np.stack([prep.vx[prep.q0] // _Q4, prep.vx[prep.q1] // _Q4,
                  prep.vx[prep.q2] // _Q4, prep.vx[prep.q3] // _Q4], axis=1)
    y = np.stack([prep.vy[prep.q0] // _Q4, prep.vy[prep.q1] // _Q4,
                  prep.vy[prep.q2] // _Q4, prep.vy[prep.q3] // _Q4], axis=1)
    d = np.stack([prep.vd[prep.q0], prep.vd[prep.q1],
                  prep.vd[prep.q2], prep.vd[prep.q3]], axis=1)
    pr = np.repeat(qpat, 4)
    x0 = np.full(npat, 1 << 62, dtype=np.int64)
    y0 = np.full(npat, 1 << 62, dtype=np.int64)
    x1 = np.full(npat, -(1 << 62), dtype=np.int64)
    y1 = np.full(npat, -(1 << 62), dtype=np.int64)
    dmin = np.full(npat, 1 << 62, dtype=np.int64)
    np.minimum.at(x0, pr, x.ravel() - int(pad))
    np.minimum.at(y0, pr, y.ravel() - int(pad))
    np.maximum.at(x1, pr, x.ravel() + int(pad))
    np.maximum.at(y1, pr, y.ravel() + int(pad))
    np.minimum.at(dmin, pr, d.ravel())
    return dict(x0=x0, y0=y0, x1=x1, y1=y1, dmin=dmin, npat=npat)


def bucket_of_patch(prep, buckets: int = 64):
    """每片的深度桶（片内最近深度按等宽桶量化）。与 golden.depth_bucket_order 同一定义。"""
    g = patch_geom(prep)
    if g is None:
        return np.zeros(0, dtype=np.int64)
    dmin = g["dmin"].copy()
    dmin[dmin >= (1 << 62)] = 1
    lo = int(dmin.min())
    hi = max(int(dmin.max()), lo + 1)
    nb = max(int(buckets), 1)
    step = max((hi - lo + nb - 1) // nb, 1)
    return (dmin - lo) // step


def _patch_cull_table(prep, g, mx, bh, bw, block):
    """片级判定：包围盒覆盖的块全部有效且块最大深度 < 片最近深度 → 剔。"""
    b = int(block)
    H, W = int(prep.height), int(prep.width)
    inb = (g["x1"] >= 0) & (g["x0"] < W) & (g["y1"] >= 0) & (g["y0"] < H)
    x0 = np.clip(g["x0"], 0, bw * b - 1)
    x1 = np.clip(g["x1"], 0, bw * b - 1)
    y0 = np.clip(g["y0"], 0, bh * b - 1)
    y1 = np.clip(g["y1"], 0, bh * b - 1)
    bx0, bx1 = x0 // b, x1 // b
    by0, by1 = y0 // b, y1 // b
    wide = ((bx1 - bx0) > 3) | ((by1 - by0) > 3)
    blk = np.full(g["npat"], -(1 << 62), dtype=np.int64)
    for dy in range(4):
        yy = np.minimum(by0 + dy, by1)
        for dx in range(4):
            xx = np.minimum(bx0 + dx, bx1)
            blk = np.maximum(blk, mx[yy, xx])
    return inb & (~wide) & (blk < g["dmin"])


def hiz_cull(prep, depth, block: int = 8, two_level: bool = False,
             level: str = "quad"):
    """保守的 Hi-Z 剔除：返回 (qcull, stats)。

    **只用四边形一级。** 子片一级（`two_level=True`）在分层几何上实测会丢覆盖
    （缝合扇形的顶点来自邻居子片、块最大深度被同块远层占满），保留开关但默认关闭，
    正确的两级判据需要一个「最近深度」而不是「最大深度」的粗表，见 m1_8 结果文档。

    判据（对每个微四边形）：它的屏幕包围盒落在哪些块里，如果这些块的**最大**
    已写深度都**严格小于**该四边形四个角点的**最小**深度，则它不可能赢任何像素
    （四边形内的插值是角点的凸组合，像素深度 ≥ 最小角点深度），整块跳过。
    块跨度过大的四边形一律不剔除（保守）。子片一级用同样的判据（整片的所有顶点）。

    `depth` 是**同一次渲染**解析后的深度（两遍法：第一遍正常渲染，第二遍按剔除表
    渲染），所以开关前后只差「不可能赢的写入」，G-buffer 逐位相同。
    """
    mx, bh, bw = _block_max_depth(np.asarray(depth), int(block))
    nq = int(prep.n_quads)
    stats = {"hiz_block": int(block), "hiz_block_max_depth": 0,
             "hiz_culled_quads": 0, "hiz_culled_subpatches": 0,
             "hiz_culled_writes_est": 0, "hiz_cull_conservative_skip": 0}
    if mx is None or nq == 0:
        return np.zeros(nq, dtype=bool), stats
    b = int(block)
    x = np.stack([prep.vx[prep.q0] // _Q4, prep.vx[prep.q1] // _Q4,
                  prep.vx[prep.q2] // _Q4, prep.vx[prep.q3] // _Q4], axis=1)
    y = np.stack([prep.vy[prep.q0] // _Q4, prep.vy[prep.q1] // _Q4,
                  prep.vy[prep.q2] // _Q4, prep.vy[prep.q3] // _Q4], axis=1)
    d = np.stack([prep.vd[prep.q0], prep.vd[prep.q1],
                  prep.vd[prep.q2], prep.vd[prep.q3]], axis=1)
    # 包围盒向外放 2 像素：填充器的候选像素按像素中心取（_expand_pixels + qpad），
    # 取整与缝合的 1/16 像素保守外扩会让它比顶点包围盒多出 1–2 列/行。
    x0 = np.clip(x.min(axis=1) - 2, 0, bw * b - 1)
    x1 = np.clip(x.max(axis=1) + 2, 0, bw * b - 1)
    y0 = np.clip(y.min(axis=1) - 2, 0, bh * b - 1)
    y1 = np.clip(y.max(axis=1) + 2, 0, bh * b - 1)
    bx0, bx1 = x0 // b, x1 // b
    by0, by1 = y0 // b, y1 // b
    wide = ((bx1 - bx0) > 1) | ((by1 - by0) > 1)
    stats["hiz_cull_conservative_skip"] = int(wide.sum())
    dmin = d.min(axis=1)
    blk = np.maximum(mx[by0, bx0], mx[by0, bx1])
    blk = np.maximum(blk, mx[by1, bx0])
    blk = np.maximum(blk, mx[by1, bx1])
    cull = (~wide) & (blk < dmin)
    stats["hiz_culled_quads"] = int(cull.sum())
    # 写入估计：包围盒面积（保守上界）
    stats["hiz_culled_writes_est"] = int(((x1 - x0 + 1) * (y1 - y0 + 1))[cull].sum())
    # 子片一级：包围盒与最近深度必须按**该子片的所有四边形**（含缝合扇形）聚合——
    # 扇形的顶点来自邻居子片，用 prep.vsub 的顶点聚合会漏掉它们（会剔掉可见扇形）。
    qsub = np.asarray(prep.qsub, dtype=np.int64)
    nsub = int(qsub.max()) + 1 if (qsub.size and two_level) else 0
    if nsub:
        sx = np.full(nsub, 1 << 62, dtype=np.int64)
        sy = np.full(nsub, 1 << 62, dtype=np.int64)
        ex = np.full(nsub, -(1 << 62), dtype=np.int64)
        ey = np.full(nsub, -(1 << 62), dtype=np.int64)
        smin = np.full(nsub, 1 << 62, dtype=np.int64)
        qr = np.repeat(qsub, 4)
        np.minimum.at(sx, qr, x.ravel() - 2)
        np.minimum.at(sy, qr, y.ravel() - 2)
        np.maximum.at(ex, qr, x.ravel() + 2)
        np.maximum.at(ey, qr, y.ravel() + 2)
        np.minimum.at(smin, qr, d.ravel())
        h, w = int(prep.height), int(prep.width)
        inb = (ex >= 0) & (sx < w) & (ey >= 0) & (sy < h)
        # 子片一级用更粗的块（4x4 个细块），否则子片总是跨块、永远保守跳过
        mx2, bh2, bw2 = _block_max_depth(np.asarray(depth), int(b) * 4)
        if mx2 is not None:
            mx, bh, bw, b = mx2, bh2, bw2, int(b) * 4
        sx = np.clip(sx, 0, bw * b - 1)
        sy = np.clip(sy, 0, bh * b - 1)
        ex = np.clip(ex, 0, bw * b - 1)
        ey = np.clip(ey, 0, bh * b - 1)
        sbx0, sbx1 = sx // b, ex // b
        sby0, sby1 = sy // b, ey // b
        swide = ((sbx1 - sbx0) > 3) | ((sby1 - sby0) > 3)
        sblk = np.full(nsub, -(1 << 62), dtype=np.int64)
        for dy in range(4):
            yy = np.minimum(sby0 + dy, sby1)
            for dx in range(4):
                xx = np.minimum(sbx0 + dx, sbx1)
                sblk = np.maximum(sblk, mx[yy, xx])
        scull = inb & (~swide) & (sblk < smin)
        stats["hiz_culled_subpatches"] = int(scull.sum())
        if bool(scull.any()):
            cull = cull | scull[np.clip(qsub, 0, nsub - 1)]
            stats["hiz_culled_quads"] = int(cull.sum())
    if level == "patch":
        # 片级：包围盒与最近深度按该片的**所有四边形**（含缝合扇形）聚合。
        # 判据与四边形级相同（块最大深度 < 片内最小角点深度），所以同样保守。
        qpat = np.asarray(prep.qpatch, dtype=np.int64)
        npat = int(qpat.max()) + 1 if qpat.size else 0
        if npat:
            px0 = np.full(npat, 1 << 62, dtype=np.int64)
            py0 = np.full(npat, 1 << 62, dtype=np.int64)
            px1 = np.full(npat, -(1 << 62), dtype=np.int64)
            py1 = np.full(npat, -(1 << 62), dtype=np.int64)
            pmin = np.full(npat, 1 << 62, dtype=np.int64)
            pr = np.repeat(qpat, 4)
            np.minimum.at(px0, pr, x.ravel() - 2)
            np.minimum.at(py0, pr, y.ravel() - 2)
            np.maximum.at(px1, pr, x.ravel() + 2)
            np.maximum.at(py1, pr, y.ravel() + 2)
            np.minimum.at(pmin, pr, d.ravel())
            mx3, bh3, bw3 = _block_max_depth(np.asarray(depth), int(block) * 8)
            if mx3 is not None:
                b3 = int(block) * 8
                h, w = int(prep.height), int(prep.width)
                inb = (px1 >= 0) & (px0 < w) & (py1 >= 0) & (py0 < h)
                px0 = np.clip(px0, 0, bw3 * b3 - 1)
                px1 = np.clip(px1, 0, bw3 * b3 - 1)
                py0 = np.clip(py0, 0, bh3 * b3 - 1)
                py1 = np.clip(py1, 0, bh3 * b3 - 1)
                bx0, bx1 = px0 // b3, px1 // b3
                by0, by1 = py0 // b3, py1 // b3
                wide3 = ((bx1 - bx0) > 4) | ((by1 - by0) > 4)
                blk3 = np.full(npat, -(1 << 62), dtype=np.int64)
                for dy in range(5):
                    yy = np.minimum(by0 + dy, by1)
                    for dx in range(5):
                        xx = np.minimum(bx0 + dx, bx1)
                        blk3 = np.maximum(blk3, mx3[yy, xx])
                pcull = inb & (~wide3) & (blk3 < pmin)
                stats["hiz_culled_patches"] = int(pcull.sum())
                if bool(pcull.any()):
                    cull = cull | pcull[np.clip(qpat, 0, npat - 1)]
                    stats["hiz_culled_quads"] = int(cull.sum())
    return cull, stats


def _pack_frame(prep, depth, patch_id, u_q16, v_q16, nrm, sub_id, emit, nwrites,
                seam_mask, rule, normal_mode, dilate_q4, color_map=None):
    """把解析后的缓冲打包成 MicroQuadFrame（G-buffer + 着色 + 统计）。

    render_prepared 与单遍增量模式共用这一段，保证两种模式的 G-buffer 逐位相同。
    GPU 后端时输入是显卡上的缓冲，打包（含八面体编码与 Lambert）也在卡上做，
    最后一次性取回 numpy 交给帧对象（对外接口不变）。
    """
    xp = _xp.module_of(depth)
    H, W = int(prep.height), int(prep.width)
    covered = depth != -1
    n_cov = int(covered.sum())
    stats = dict(prep.stats)
    stats["rule"] = rule
    stats["normal_mode"] = normal_mode
    stats["dilate_q4"] = int(dilate_q4)
    stats["writes"] = int(nwrites)
    stats["emitted"] = int(nwrites)
    stats["covered_pixels"] = n_cov
    stats["fills_per_covered_pixel_x100"] = (nwrites * 100) // n_cov if n_cov else 0
    stats["vertices_per_covered_pixel_x100"] = ((prep.n_vertices * 100) // n_cov) if n_cov else 0
    stats["seam_pixels"] = int((covered & seam_mask).sum())
    stats["seam_quads"] = int(prep.qseam.sum()) if getattr(prep, "qseam", None) is not None else 0
    depth_flat = depth.reshape(-1)
    u16 = xp.asarray(u_q16, dtype=xp.int64).reshape(-1)
    v16 = xp.asarray(v_q16, dtype=xp.int64).reshape(-1)
    nflat = xp.asarray(nrm, dtype=xp.int64).reshape(-1, 3)
    u8 = xp.clip((u16 * 256 + (1 << 15)) >> 16, 0, 255)
    v8 = xp.clip((v16 * 256 + (1 << 15)) >> 16, 0, 255)
    patch_flat = xp.asarray(patch_id).reshape(-1)
    cmap = color_map
    if cmap is None:
        gbuf = golden._pack_gbuffer(depth_flat, nflat, patch_flat, u8, v8, H, W)
    else:
        # 颜色模式：每个被覆盖像素的赢家采样一次 RGB565（与延迟着色时的采样次数相同）。
        # 面片号按 G-buffer 的 14 位截断，与参数模式下着色时读到的面片号一致。
        ci = xp.nonzero(covered.reshape(-1))[0]
        rgb = None
        if int(ci.size):
            pat = xp.clip(patch_flat[ci].astype(xp.int64), 0, (1 << 14) - 1)
            r5, g6, b5 = golden.sample_patch_map_565(cmap, pat, u8[ci], v8[ci])
            rgb = (r5 << 11) | (g6 << 5) | b5
        gbuf = golden._pack_gbuffer(depth_flat, nflat, patch_flat, u8, v8, H, W,
                                    rgb565=rgb)
    color = golden._shade_flat(nflat, H, W, covered.reshape(-1))
    frame = MicroQuadFrame(_xp.asnumpy(depth), _xp.asnumpy(patch_id),
                           _xp.asnumpy(u_q16).reshape(H, W),
                           _xp.asnumpy(v_q16).reshape(H, W), _xp.asnumpy(nrm),
                           _xp.asnumpy(sub_id), W, H,
                           stats, _xp.asnumpy(gbuf).reshape(H, W),
                           _xp.asnumpy(color).reshape(H, W, 3).astype(np.uint8),
                           _xp.asnumpy(seam_mask))
    frame.emit_pixels = _xp.asnumpy(emit)
    frame.color_bound = cmap is not None
    return frame


def _quad_cull_mask(prep, mx, bh, bw, block):
    """四边形级保守剔除掩码（与 hiz_cull 的四边形判据相同，表由调用方给）。"""
    b = int(block)
    x = np.stack([prep.vx[prep.q0] // _Q4, prep.vx[prep.q1] // _Q4,
                  prep.vx[prep.q2] // _Q4, prep.vx[prep.q3] // _Q4], axis=1)
    y = np.stack([prep.vy[prep.q0] // _Q4, prep.vy[prep.q1] // _Q4,
                  prep.vy[prep.q2] // _Q4, prep.vy[prep.q3] // _Q4], axis=1)
    d = np.stack([prep.vd[prep.q0], prep.vd[prep.q1],
                  prep.vd[prep.q2], prep.vd[prep.q3]], axis=1)
    x0 = np.clip(x.min(1) - 2, 0, bw * b - 1)
    x1 = np.clip(x.max(1) + 2, 0, bw * b - 1)
    y0 = np.clip(y.min(1) - 2, 0, bh * b - 1)
    y1 = np.clip(y.max(1) + 2, 0, bh * b - 1)
    bx0, bx1 = x0 // b, x1 // b
    by0, by1 = y0 // b, y1 // b
    wide = ((bx1 - bx0) > 1) | ((by1 - by0) > 1)
    blk = np.maximum(mx[by0, bx0], mx[by0, bx1])
    blk = np.maximum(blk, mx[by1, bx0])
    blk = np.maximum(blk, mx[by1, bx1])
    return (~wide) & (blk < d.min(1))


def _render_incremental(prep, rule, normal_mode, dilate_q4, grazing_q4,
                        grazing_ratio_q8, silhouette_q4, band_cos_q8, clip,
                        block, level, buckets):
    """单遍增量 Hi-Z（硬件可实现的定义，见 m1_9 结果文档 M1.10 节）。

    流程：按深度桶从小到大（由前到后）处理；每一桶
      1. 用**上一桶结束时**的块最大深度表做片级判定（level="patch"）；
      2. 用同一张表做四边形级判定，填剩下的四边形与它们的缝合扇形；
      3. 解析这一桶的写入并合并进运行缓冲（深度小者胜；深度相等时 64 位
         G-buffer 字小者胜；两者都相等时再比子片号，只为调试字段确定）；
      4. 用**已经写入**的深度重建块表（块 8×8，整块全部覆盖才有效）。
    因为判据只用「已经写入的、且只会变近的」深度，剔除永远不会改变画面。
    裁决与合并顺序无关，所以桶边界不会改变深度图与 G-buffer。
    """
    W, H = int(prep.width), int(prep.height)
    n = W * H
    depth_buf = np.full(n, -1, dtype=np.int64)
    word_buf = np.zeros(n, dtype=np.uint64)
    patch_buf = np.full(n, -1, dtype=np.int64)
    u_buf = np.zeros(n, dtype=np.int64)
    v_buf = np.zeros(n, dtype=np.int64)
    sub_buf = np.full(n, -1, dtype=np.int64)
    nrm_buf = np.zeros((n, 3), dtype=np.int64)
    seam_mask = np.zeros(n, dtype=bool)
    n_writes = 0
    n_quads = 0
    n_culled_patches = 0
    n_culled_quads = 0
    emits = []
    g = patch_geom(prep, pad=2)
    bk = None   # 提交顺序就是 prepare 的顺序；下面按观测顺序切成等长的连续块
    qpat = np.asarray(prep.qpatch, dtype=np.int64)
    mx = None
    bh = bw = 0
    nq = int(prep.n_quads)
    nb = max(int(buckets), 1)
    edges = [(i * nq + nb // 2) // nb for i in range(nb + 1)]
    for bi in range(nb):
        lo, hi = edges[bi], edges[bi + 1]
        if hi <= lo:
            continue
        qmask = np.zeros(nq, dtype=bool)
        qmask[lo:hi] = True
        chunk = qmask.copy()
        if mx is not None:
            if level == "patch" and g is not None:
                pcull = _patch_cull_table(prep, g, mx, bh, bw, block)
                n_culled_patches += int(pcull.sum())
                qmask &= ~pcull[np.clip(qpat, 0, g["npat"] - 1)]
            qcull = _quad_cull_mask(prep, mx, bh, bw, block)
            qmask &= ~qcull
        if not bool(qmask.any()):
            mx, bh, bw = _block_max_depth(depth_buf.reshape(H, W), block, full_only=True)
            continue
        n_culled_quads += int((chunk & ~qmask).sum())
        prep.qcull = ~qmask
        try:
            w = _fill_quads(prep, rule, dilate_q4, normal_mode,
                            grazing_q4=grazing_q4,
                            grazing_ratio_q8=grazing_ratio_q8,
                            silhouette_q4=silhouette_q4,
                            band_cos_q8=band_cos_q8, clip=clip, gpu=False)
        finally:
            prep.qcull = None
        if w is None:
            continue
        if w is None or not w["pixel"]:
            continue
        d, p_, u_, v_, nrm, sub, emit, nw, seam = _resolve(w, W, H, rule, prep.color_map)
        n_writes += int(nw)
        n_quads += int(sum(a.size for a in w["pixel"]))
        flat = d.reshape(-1)
        # 这一桶赢家的 64 位 G-buffer 字：只有「深度与运行缓冲相同」的像素才需要比较字。
        word_new = np.zeros(n, dtype=np.uint64)
        need = (flat != -1) & (flat == depth_buf)
        if bool(need.any()):
            idx = np.nonzero(need)[0]
            u8c = np.clip((u_.reshape(-1)[idx] * 256 + (1 << 15)) >> 16, 0, 255)
            v8c = np.clip((v_.reshape(-1)[idx] * 256 + (1 << 15)) >> 16, 0, 255)
            cmap = getattr(prep, "color_map", None)
            rgb = None
            if cmap is not None:
                pat = np.clip(p_.reshape(-1)[idx].astype(np.int64), 0, (1 << 14) - 1)
                r5, g6, b5 = golden.sample_patch_map_565(cmap, pat, u8c, v8c)
                rgb = (r5 << 11) | (g6 << 5) | b5
            wc = golden._pack_gbuffer(
                flat[idx], nrm.reshape(-1, 3)[idx], p_.reshape(-1)[idx],
                u8c, v8c, W, H, rgb565=rgb)
            word_new[idx] = wc
        sub_new = sub.reshape(-1)
        # 硬件键 = (深度, G-buffer 字)：深度小者胜；深度相等时字小者胜；两者都相等时
        # 再比子片号，只为调试字段（sub_id、接缝标记）确定，不是硬件契约。
        # 掩码必须在更新 depth_buf / word_buf 之前算好。
        better = ((flat != -1) & ((depth_buf == -1) | (flat < depth_buf)
                  | ((flat == depth_buf) & (word_new < word_buf))
                  | ((flat == depth_buf) & (word_new == word_buf)
                     & (sub_new < sub_buf))))
        if bool(better.any()):
            depth_buf[better] = flat[better]
            word_buf[better] = word_new[better]
            patch_buf[better] = p_.reshape(-1)[better]
            u_buf[better] = u_.reshape(-1)[better]
            v_buf[better] = v_.reshape(-1)[better]
            sub_buf[better] = sub_new[better]
            nrm_buf[better] = nrm.reshape(-1, 3)[better]
        seam_mask |= np.asarray(seam).reshape(-1) & better
        emits.append(np.asarray(emit, dtype=np.int64))
        mx, bh, bw = _block_max_depth(depth_buf.reshape(H, W), block, full_only=True)
        if mx is None:
            break
    emit_all = (np.concatenate(emits) if emits else np.zeros(0, dtype=np.int64))
    frame = _pack_frame(prep, depth_buf.reshape(H, W), patch_buf.reshape(H, W),
                        u_buf, v_buf, nrm_buf.reshape(H, W, 3), sub_buf.reshape(H, W),
                        emit_all, n_writes, seam_mask.reshape(H, W), rule,
                        normal_mode, dilate_q4, getattr(prep, "color_map", None))
    frame.stats.update({
        "hiz_mode": "incremental", "hiz_level": str(level),
        "hiz_block": int(block), "hiz_buckets": int(buckets),
        "hiz_culled_patches": int(n_culled_patches),
        "hiz_culled_quads": int(n_culled_quads),
        "hiz_filled_quads": int(int(prep.n_quads) + int(prep.qseam.sum())
                                - int(n_culled_quads)),
    })
    return frame


def render_prepared(prep: Prepared, rule: str = "exact_interp",
                    normal_mode: str = "interp",
                    dilate_q4: int = 0, grazing_q4: int = 0,
                    grazing_ratio_q8: int = 0,
                    silhouette_q4: int = 0, band_cos_q8: int = 0,
                    clip: bool = False, hiz_block: int = 0,
                    hiz_mode: str = "oracle", hiz_level: str = "quad",
                    hiz_buckets: int = 64) -> MicroQuadFrame:
    """在 prepare() 的结果上运行一种填充规则。

    hiz_block > 0 且 hiz_mode="oracle"：两遍预言式（第一遍的**最终**深度建块表）。
    这是**分析模式**——硬件单遍做不到，周期数偏乐观（见 m1_9 结果文档 M1.10 节）。
    hiz_mode="incremental"：单遍增量（按深度桶由前到后提交，批边界用**已经写入**的
    深度重建块表，整块全部覆盖才有效）。hiz_level="patch" 时先做片级判定。
    """
    if rule not in RULES:
        raise ValueError("未知填充规则 %r" % (rule,))
    W, H = prep.width, prep.height
    # 点采样路径不支持颜色绑定：传了也忽略（帧的 color_bound=False）。
    cmap = None if rule == "point" else getattr(prep, "color_map", None)

    hiz_stats = {}
    if rule != "point" and hiz_mode == "incremental" and hiz_block:
        return _render_incremental(prep, rule, normal_mode, int(dilate_q4),
                                   int(grazing_q4), int(grazing_ratio_q8),
                                   int(silhouette_q4), int(band_cos_q8), clip,
                                   int(hiz_block), hiz_level, int(hiz_buckets))
    if rule == "point":
        writes = _fill_points(prep, clip=clip)
    else:
        def _fill():
            return _fill_quads(prep, rule, int(dilate_q4), normal_mode,
                               grazing_q4=int(grazing_q4),
                               grazing_ratio_q8=int(grazing_ratio_q8),
                               silhouette_q4=int(silhouette_q4),
                               band_cos_q8=int(band_cos_q8), clip=clip)

        writes = _fill()
        if hiz_block and writes is not None:
            # 两遍：第一遍解析出本帧最终深度，据此建块最大深度表做保守剔除。
            d1 = _xp.asnumpy(_resolve(writes, W, H, rule, cmap)[0])
            cull, hiz_stats = hiz_cull(prep, d1, int(hiz_block))
            if bool(cull.any()):
                prep.qcull = cull
                try:
                    writes2 = _fill()
                finally:
                    prep.qcull = None
                n1 = int(sum(a.size for a in writes["pixel"]))
                n2 = (int(sum(a.size for a in writes2["pixel"]))
                      if writes2 is not None else 0)
                hiz_stats["hiz_saved_writes"] = int(n1 - n2)
                writes = writes2 if writes2 is not None else writes

    if writes is None:
        depth = np.full((H, W), -1, dtype=np.int64)
        empty = depth.reshape(-1)
        frame = MicroQuadFrame(depth, empty.reshape(H, W), empty.reshape(H, W),
                              empty.reshape(H, W), np.zeros((H, W, 3), dtype=np.int64),
                              empty.reshape(H, W), W, H, {}, None, None,
                              np.zeros((H, W), dtype=bool))
        frame.emit_pixels = np.zeros(0, dtype=np.int64)
        frame.color_bound = cmap is not None
    else:
        depth, patch_id, u_q16, v_q16, nrm, sub_id, emit, nwrites, seam_mask = _resolve(
            writes, W, H, rule, cmap)
        frame = _pack_frame(prep, depth, patch_id, u_q16.reshape(-1),
                            v_q16.reshape(-1), nrm, sub_id, emit, nwrites,
                            seam_mask, rule, normal_mode, int(dilate_q4), cmap)
        frame.stats.update(writes.get("others", {}))
        if hiz_stats:
            frame.stats.update(hiz_stats)

    return frame


def seam_stats(frame, ref_coverage):
    """【历史实验入口，判据有 bug，M1.8 不使用】T 形接缝统计（整数）。

    接缝孔洞 = 参考覆盖、方案未覆盖，且 8 邻域里至少有 2 个不同的子片编号。
    这些像素位于相邻子片（切分幂次/拆分层级不同）的公共边附近。
    顺带统计接缝像素数：4 邻域里有不同子片编号的已覆盖像素。
    """
    cov = np.asarray(frame.depth != -1, dtype=bool)
    sub = np.asarray(frame.sub_id)
    H, W = cov.shape
    hole = np.asarray(ref_coverage, dtype=bool) & ~cov
    ys, xs = np.nonzero(hole)
    n = int(ys.size)
    out = {"hole_pixels": n}
    if n == 0:
        out.update({"seam_holes": 0, "interior_holes": 0, "silhouette_holes": 0})
    else:
        neigh = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                yy = np.clip(ys + dy, 0, H - 1)
                xx = np.clip(xs + dx, 0, W - 1)
                v = sub[yy, xx]
                neigh.append(np.where(cov[yy, xx], v, -1))
        neigh = np.stack(neigh, axis=1)
        any_cov = (neigh >= 0).any(axis=1)
        srt = np.sort(neigh, axis=1)
        distinct = np.zeros(n, dtype=bool)
        for k in range(1, srt.shape[1]):
            distinct |= (srt[:, k] >= 0) & (srt[:, k] != srt[:, k - 1])
        out["seam_holes"] = int((any_cov & distinct).sum())
        out["interior_holes"] = int(any_cov.sum())
        out["silhouette_holes"] = int((~any_cov).sum())
    seam = np.zeros((H, W), dtype=bool)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        yy = np.clip(np.arange(H) + dy, 0, H - 1)[:, None]
        xx = np.clip(np.arange(W) + dx, 0, W - 1)[None, :]
        seam |= cov & cov[yy, xx] & (sub[yy, xx] != sub)
    out["seam_pixels"] = int(seam.sum())
    return out


def stitch_prepared(prep: Prepared) -> dict:
    """在 prepare() 的结果上追加接缝缝合三角形（M1.7 第二轮）。

    只追加退化四边形（q3=q0 的三角形）与 `qseam`/`qpad` 标记，不改已有顶点，
    所以「不缝合」的数字与第一轮逐位相同。
    """
    from . import stitch as _stitch
    return _stitch.build(prep)
