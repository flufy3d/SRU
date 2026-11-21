"""微四边形接缝缝合（M1.8 正式模块；来自 M1.7 第二轮实验）。
问题：相邻子片的切分幂次或拆分层级不同时，公共边一侧是弦、另一侧是折线，
两者之间留一条亚像素缝。缝的两端是同一个点，所以缝是一条两端闭合的细长多边形。

做法（拉链）：不改任何已有顶点，只在缝里补三角形——公共边的采样取两侧中较细
的一侧，窄侧用扇形 (P, F_i, F_{i+1}) 把它的弦连到这条折线上。全部整数、
参数是精确二进制有理数；扇形朝向与填充器的左上规则对齐；`qpad=1`（1/16 像素）
是补折线端点取整毛边的保险。由 `sru.core.fill.stitch_prepared` 在填充前调用。

发射顺序：缝合扇形排在该子片全部微四边形之后（见 `sru.core.fill` 模块文档）。

实现要点（M1 性能批处理）：公共边上的采样参数 `N` 与顶点号 `V` 都是**等差序列**
（步长分别是 `2^(D-E)` 与 `nu1`/`1`，翻转后整体反向），所以分组之后不再逐边建
数组、也不再用 `searchsorted`：配对、粗侧各段、各扇形三角形的下标全部用整数
除法一次算出。生成顺序（分组键的字典序、配对顺序、段内 k 升序、末端角落三角形
紧跟该段扇形之后）与原逐边实现逐位相同，见 `docs/golden-model.md`。
"""

from __future__ import annotations

import numpy as np

_Q4 = 16


def _reduce_pow2(m: int, s: int):
    """把 m / 2^s 约成最简二进制分数（m>0）。"""
    m = int(m)
    s = int(s)
    while s > 0 and (m & 1) == 0:
        m >>= 1
        s -= 1
    return m, s


def _edge_keys(pc_row):
    """原始面片 4 条边的 Bézier 控制点**值**（12 个整数）。

    用值而不是控制点索引作键：溟月的面片由 M2.4 的模板导出，索引表是每片独立的
    （`index = arange(P*16)`），没有共享索引；但相邻面片的边界 Bézier 控制点
    由 M2.4 保证逐位相同，所以值元组可以跨面片配对。teapot/torus 的 B 样条
    面片经过同一个 `bspline_to_bezier_int`，共享的 4 个控制点也得到逐位相同的
    Bézier 边界，同样适用。

    `_collect_pieces` 里是同一件事的批量版本（比较先按点、再按坐标，取原序列与
    反序列中字典序较小者）；这里保留逐片写法作参考。
    """
    pc = np.asarray(pc_row).reshape(4, 4, 3)
    def pts(a):
        return tuple((int(p[0]), int(p[1]), int(p[2])) for p in a)
    return {
        "u0": pts(pc[0, :, :]),    # u=0，沿 v
        "u1": pts(pc[-1, :, :]),   # u=1，沿 v
        "v0": pts(pc[:, 0, :]),    # v=0，沿 u
        "v1": pts(pc[:, -1, :]),   # v=1，沿 u
    }


def _trailing_zeros(m):
    """正整数数组里每个数的 2 的因子个数（纯整数）。"""
    mm = np.asarray(m, dtype=np.int64).copy()
    tz = np.zeros(mm.shape, dtype=np.int64)
    while True:
        even = (mm & 1) == 0
        if not bool(even.any()):
            break
        tz = tz + even.astype(np.int64)
        mm = np.where(even, mm >> 1, mm)
    return tz


def _canon_edges(pts):
    """(n,4,3) 的 4 点序列 -> (规范化 12 个整数, 是否反序)。

    规范化 = 「点序列」与「点序列反转」中字典序较小的那个（与原逐片实现的
    `key4 if key4 <= rev else rev` 一致）；比较先按点、再按 (x,y,z)。
    """
    n = int(pts.shape[0])
    if n == 0:
        return np.zeros((0, 12), dtype=np.int64), np.zeros(0, dtype=bool)
    rev = pts[:, ::-1, :]
    out = np.array(pts, dtype=np.int64).reshape(n, 12)
    rev_out = np.array(rev, dtype=np.int64).reshape(n, 12)
    diff = pts != rev
    nz_pt = diff.any(axis=2)
    has = nz_pt.any(axis=1)
    first_pt = np.argmax(nz_pt, axis=1)
    rows = np.arange(n)
    dpt = pts[rows, first_pt, :] - rev[rows, first_pt, :]
    nz_c = dpt != 0
    first_c = np.argmax(nz_c, axis=1)
    val = dpt[rows, first_c]
    flip = has & (val > 0)          # 正序 > 反序 -> 用反序
    out[flip] = rev_out[flip]
    return out, flip


def _ceil_div_pos(a, b):
    """整数 ceil(a/b)，b > 0（a 可以是负数）。"""
    return -((-a) // b)


def _empty_result(prep):
    stats = {
        "interfaces": 0, "pairs_skipped": 0, "coarse_segments": 0,
        "triangles": 0, "degenerate": 0, "corner_triangles": 0,
        "nonmanifold_edges": 0, "common_points": 0, "common_dev_sum_q4": 0,
        "common_dev_max_q4": 0, "common_dev_mean_x1000": 0,
        "common_dev_hist": {}, "endpoint_samples": 0, "endpoint_mismatch": 0,
        "endpoint_dev_max_q4": 0, "raise_power_extra_vertices": 0,
        "raise_power_extra_quads": 0,
    }
    prep.seam_pairs = None
    prep.stitch = stats
    return stats


def _collect_pieces(prep):
    """把每个子片的 4 条边界变成「接口片」（一条边的一段），返回整数组。

    每片一条记录。顶点号序列与参数序列都是等差序列，所以只存 (起点, 步长, 段数)：
    - `Vs`/`Vstep`/`n`：顶点号 V[t] = Vs + t*Vstep，t = 0..n；
    - `num0`/`E`：参数 N[t] = (num0 + t) << (D - E)，D 是该组最大的 E；
    - `kind`：0 = 面片边界（按边界控制点值配对），1 = 内部拆分层级线；
    - `key_e`（nP,12）是规范化后的边界控制点；`key_l` 是内部线的整数键。
    """
    subs = prep.subs
    nS = len(subs)
    if nS == 0:
        z = np.zeros(0, dtype=np.int64)
        return {
            "n": z, "num0": z, "E": z, "Vs": z, "Vstep": z, "inward": z,
            "rank": z, "orig": z, "kind": z, "hi": np.zeros(0, dtype=bool),
            "is_u": np.zeros(0, dtype=bool), "flip": np.zeros(0, dtype=bool),
            "key_e": np.zeros((0, 12), dtype=np.int64), "key_l": z,
        }

    ku = np.array([s["ku"] for s in subs], dtype=np.int64)
    kv = np.array([s["kv"] for s in subs], dtype=np.int64)
    su = np.array([s["su"] for s in subs], dtype=np.int64)
    sv = np.array([s["sv"] for s in subs], dtype=np.int64)
    iu = np.array([s["iu"] for s in subs], dtype=np.int64)
    iv = np.array([s["iv"] for s in subs], dtype=np.int64)
    nu1 = np.array([s["nu1"] for s in subs], dtype=np.int64)
    vbase = np.array([s["vbase"] for s in subs], dtype=np.int64)
    orig = np.array([s["orig"] for s in subs], dtype=np.int64)
    rank = np.arange(nS, dtype=np.int64)

    # 每个子片 4 条边：0 = u0（col 0），1 = u1（col nu1-1），2 = v0（row 0），
    # 3 = v1（row nv）。顺序与原实现一致（先两条 u 边，再两条 v 边）。
    side = np.tile(np.arange(4, dtype=np.int64), nS)
    R = np.repeat(rank, 4)
    OR = orig[R]
    KU = ku[R]; KV = kv[R]; SU = su[R]; SV = sv[R]
    IU = iu[R]; IV = iv[R]; NU1 = nu1[R]; VB = vbase[R]
    is_u = side < 2
    is_col_lo = side == 0
    is_row_lo = side == 2

    one = np.int64(1)
    nu = np.left_shift(one, KU)
    nv = np.left_shift(one, KV)

    n = np.where(is_u, nv, nu)
    E = np.where(is_u, SV + KV, SU + KU)
    num0 = np.where(is_u, IV << KV, IU << KU)
    row = np.where(is_row_lo, 0, nv)
    Vs = np.where(is_u, VB + np.where(is_col_lo, 0, NU1 - 1), VB + row * NU1)
    Vstep = np.where(is_u, NU1, one)
    inward = np.where(is_u, np.where(is_col_lo, 1, -1),
                      np.where(is_row_lo, NU1, -NU1))
    hi = is_col_lo | is_row_lo

    # 参数线位置（内部线键用）与「是否落在面片边界上」。
    # 注意 u0/v0 只判 at_lo、u1/v1 只判 at_hi（与原实现的元组表一致）。
    line = np.where(is_u, IU + np.where(is_col_lo, 0, 1),
                    IV + np.where(is_row_lo, 0, 1))
    at_lo = ((side == 0) & (IU == 0)) | ((side == 2) & (IV == 0))
    at_hi = (((side == 1) & ((IU + 1) == np.left_shift(one, SU))) |
             ((side == 3) & ((IV + 1) == np.left_shift(one, SV))))
    on_border = at_lo | at_hi
    axis = np.where(is_u, 0, 1)
    lineS = np.where(is_u, SU, SV)
    slot = np.where(at_lo, np.where(is_u, 0, 2), np.where(is_u, 1, 3))

    kind = np.where(on_border, 0, 1)
    tz = np.minimum(_trailing_zeros(np.maximum(line, 1)), lineS)
    key_l = ((OR * 2 + axis) << 20) | ((line >> tz) << 10) | (lineS - tz)

    # 边界键：从原始面片的 4 条边取值（与 `_edge_keys` 相同）
    pc_all = np.asarray(prep.pc_all)
    p4 = pc_all[OR]
    pts = np.zeros((side.size, 4, 3), dtype=np.int64)
    for s_val in (0, 1, 2, 3):
        m = slot == s_val
        if not bool(m.any()):
            continue
        if s_val == 0:
            pts[m] = p4[m, 0, :, :]
        elif s_val == 1:
            pts[m] = p4[m, -1, :, :]
        elif s_val == 2:
            pts[m] = p4[m, :, 0, :]
        else:
            pts[m] = p4[m, :, -1, :]
    key_e, flip = _canon_edges(pts)
    # 内部线（L 组）没有「反向共享」的概念，参数与顶点序列都用正向
    flip = np.where(kind == 0, flip, False)

    # 反向的边界：参数与顶点序列一起反向（N 升序、V 一一对应），与原实现一致
    Vs = np.where(flip, Vs + n * Vstep, Vs)
    Vstep = np.where(flip, -Vstep, Vstep)

    return {
        "n": n, "num0": num0, "E": E, "Vs": Vs, "Vstep": Vstep,
        "inward": inward, "rank": R, "orig": OR, "kind": kind, "hi": hi,
        "is_u": is_u, "flip": flip, "key_e": key_e, "key_l": key_l,
    }


def retarget_to_current(prep, apex, a, b, c, f, D, kind):
    """缝合三角形改挂到**正在处理的面片**上：返回 (apex, a, b, patch, sub)。

    一对接口片里后到的那一片（`rank` 大）就是配对发生时正在处理的面片，三角形带它的
    面片号与子片号。跨面片的配对（`kind == 0`）里，来自先到一侧的顶点落在公共边上，
    它在当前面片参数空间里的 (u, v) 可以直接算：

        N    = N0_other + t * Nstep_other          公共边上的规范参数，单位 2^-D
        own  = flip_cur ? 2^D - N : N              当前面片自己方向上的沿边参数
        沿边坐标 = own << (16 - D)                 Q16，0..65536（D <= 16）
        固定坐标 = 当前片在低侧边界（hi 为真）? 0 : 65536
        u 边（is_u）：(u, v) = (固定, 沿边)；v 边：(u, v) = (沿边, 固定)

    这样的顶点复制一份（位置、深度、法线、裁剪标量原样，`vu / vv / vpatch / vsub`
    换成当前面片的），追加在 `prep` 顶点数组的末尾，三角形改指向副本；`prep.n_vertices`
    仍是切分出的顶点数，副本数记在 `prep.n_seam_vertices`。片内拆分线（`kind == 1`）
    两侧同属一个面片，不需要换算。

    c / f：粗侧、细侧接口片的逐三角形参数（字典，键 rank orig Vs Vstep N0 Nstep flip
    is_u hi；N0 / Nstep 已放到分辨率 D）。2026-11-21 之前三角形带细侧的面片号，
    三个顶点的 u、v 各用各的面片的：硬件填充时细侧面片的贴图块可能早已换出。
    """
    apex = np.asarray(apex, dtype=np.int64)
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    n_tri = int(apex.size)
    if not hasattr(prep, "n_seam_vertices"):
        prep.n_seam_vertices = 0
    if n_tri == 0:
        z = np.zeros(0, dtype=np.int64)
        return apex, a, b, z, z
    D = np.asarray(D, dtype=np.int64)
    kind = np.asarray(kind, dtype=np.int64)
    if int(D.max()) > 16:
        raise ValueError("公共边的参数分辨率超过 16 位，Q16 的 u、v 表示不了")
    cur_is_f = np.asarray(f["rank"]) > np.asarray(c["rank"])

    def pick(key, cur):
        return np.where(cur_is_f == cur, np.asarray(f[key]), np.asarray(c[key]))

    cur_rank = pick("rank", True)
    cur_orig = pick("orig", True)
    cur_flip = pick("flip", True).astype(bool)
    cur_is_u = pick("is_u", True).astype(bool)
    cur_hi = pick("hi", True).astype(bool)
    oth_rank = pick("rank", False)
    oth_Vs = pick("Vs", False)
    oth_Vstep = pick("Vstep", False)
    oth_N0 = pick("N0", False)
    oth_Nstep = pick("Nstep", False)

    vsub = np.asarray(prep.vsub)
    cross = kind == 0
    top = np.left_shift(np.int64(1), D)
    fixed = np.where(cur_hi, 0, 65536).astype(np.int64)
    new_v, new_rank, new_orig, new_u, new_v_, where = [], [], [], [], [], []
    for role, V in enumerate((apex, a, b)):
        conv = cross & (vsub[V] == oth_rank)
        sel = np.nonzero(conv)[0]
        if int(sel.size) == 0:
            continue
        num = V[sel] - oth_Vs[sel]
        t = num // oth_Vstep[sel]
        if bool(np.any(t * oth_Vstep[sel] != num)):
            raise ValueError("缝合顶点不在它所属接口片的顶点序列上")
        Nc = oth_N0[sel] + t * oth_Nstep[sel]
        own = np.where(cur_flip[sel], top[sel] - Nc, Nc)
        if bool(np.any((own < 0) | (own > top[sel]))):
            raise ValueError("缝合顶点的沿边参数超出 [0, 1]")
        along = np.left_shift(own, 16 - D[sel])
        new_v.append(V[sel]); new_rank.append(cur_rank[sel]); new_orig.append(cur_orig[sel])
        new_u.append(np.where(cur_is_u[sel], fixed[sel], along))
        new_v_.append(np.where(cur_is_u[sel], along, fixed[sel]))
        where.append((role, sel))

    out = [apex.copy(), a.copy(), b.copy()]
    if new_v:
        src = np.concatenate(new_v)
        rk = np.concatenate(new_rank)
        og = np.concatenate(new_orig)
        uu = np.concatenate(new_u)
        vv = np.concatenate(new_v_)
        nV = int(np.asarray(prep.vx).shape[0])
        key = rk * np.int64(nV) + src
        uniq, first, inv = np.unique(key, return_index=True, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        if bool(np.any(uu[first][inv] != uu)) or bool(np.any(vv[first][inv] != vv)):
            raise ValueError("同一个顶点换算到同一个子片得到了不同的 (u, v)")
        s0 = src[first]
        for name in ("vx", "vy", "vd", "vnx", "vny", "vnz", "vvalid", "va",
                     "vulocal", "vvlocal"):
            arr = getattr(prep, name, None)
            if arr is None:
                continue
            arr = np.asarray(arr)
            setattr(prep, name, np.concatenate([arr, arr[s0]]))
        prep.vu = np.concatenate([np.asarray(prep.vu), uu[first]])
        prep.vv = np.concatenate([np.asarray(prep.vv), vv[first]])
        prep.vpatch = np.concatenate([np.asarray(prep.vpatch), og[first]])
        prep.vsub = np.concatenate([vsub, rk[first]])
        prep.n_seam_vertices = int(prep.n_seam_vertices) + int(uniq.size)
        pos = 0
        for role, sel in where:
            out[role][sel] = nV + inv[pos:pos + int(sel.size)]
            pos += int(sel.size)
    return out[0], out[1], out[2], cur_orig, cur_rank


def _sign(a):
    return (a > 0).astype(np.int64) - (a < 0).astype(np.int64)


def build(prep):
    """在 prep 上追加缝合三角形；返回统计字典。"""
    pieces = _collect_pieces(prep)
    vx = prep.vx
    vy = prep.vy

    pn = pieces["n"]
    pnum0 = pieces["num0"]
    pE = pieces["E"]
    pVs = pieces["Vs"]
    pVstep = pieces["Vstep"]
    pinward = pieces["inward"]
    prank = pieces["rank"]
    porig = pieces["orig"]
    pkind = pieces["kind"]
    phi = pieces["hi"]
    pis_u = pieces["is_u"]
    pflip = pieces["flip"]
    key_e = pieces["key_e"]
    key_l = pieces["key_l"]
    nP = int(pn.size)
    if nP == 0:
        return _empty_result(prep)

    # ---- 分组：面片边界组按规范化控制点的字典序，内部线组按 (orig,axis,m,ss) ----
    isE = pkind == 0
    gid = np.zeros(nP, dtype=np.int64)
    nGE = 0
    if bool(isE.any()):
        uniq, inv = np.unique(key_e[isE], axis=0, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        nGE = int(uniq.shape[0])
        # np.unique 按行字节排；重新按数值字典序编号（与 Python 元组比较一致）
        lex = np.lexsort(tuple(uniq[:, c] for c in range(11, -1, -1)))
        grank = np.empty(nGE, dtype=np.int64)
        grank[lex] = np.arange(nGE, dtype=np.int64)
        gid[isE] = grank[inv]
    nGL = 0
    if bool((~isE).any()):
        uniqL, invL = np.unique(key_l[~isE], return_inverse=True)
        invL = np.asarray(invL).reshape(-1)
        nGL = int(uniqL.size)
        gid[~isE] = nGE + invL     # 升序 = (orig,axis,m,ss) 升序
    nG = nGE + nGL

    # 组内按片号升序（与原实现 append 的顺序一致）
    order = np.lexsort((np.arange(nP, dtype=np.int64), gid))
    counts = np.bincount(gid, minlength=nG).astype(np.int64)
    starts = np.concatenate(([0], np.cumsum(counts)[:-1])).astype(np.int64)
    Dmax = np.maximum.reduceat(pE[order], starts)

    # 非流形统计：同一条边被超过 2 个原始面片共用
    n_nonmanifold = 0
    for g in range(nGE):
        if int(counts[g]) > 2:
            mem = order[starts[g]:starts[g] + counts[g]]
            if np.unique(porig[mem]).size > 2:
                n_nonmanifold += 1

    # ---- 参数序列 N 的起点/步长（翻转后仍是升序等差） ----
    Dp = Dmax[gid]
    Nstep = np.left_shift(np.int64(1), Dp - pE)
    top = np.left_shift(np.int64(1), Dp)
    N0 = np.where(pflip, top - (pnum0 + pn) * Nstep, pnum0 * Nstep)

    # ---- 配对（组按分组序；组内 a 升序、b 升序，与逐边实现同序） ----
    pa_l, pb_l = [], []
    for g in range(nG):
        s0 = int(starts[g])
        s1 = s0 + int(counts[g])
        if s1 - s0 < 2:
            continue
        mem = order[s0:s1]
        if g < nGE:
            ogs = porig[mem]
            for a in range(mem.size):
                for b in range(a + 1, mem.size):
                    if ogs[a] != ogs[b]:
                        pa_l.append(int(mem[a]))
                        pb_l.append(int(mem[b]))
        else:
            lo = mem[~phi[mem]]
            hi = mem[phi[mem]]
            for a in lo.tolist():
                for b in hi.tolist():
                    pa_l.append(int(a))
                    pb_l.append(int(b))

    pa = np.asarray(pa_l, dtype=np.int64)
    pb = np.asarray(pb_l, dtype=np.int64)

    n_interfaces = 0
    n_pairs_skipped = 0
    n_coarse_segments = 0
    n_degenerate = 0
    n_corner = 0
    dev_sum = 0
    dev_max = 0
    dev_n = 0
    dev_hist = {}
    pair_a = []
    pair_b = []
    end_max = 0
    end_mismatch = 0
    end_n = 0
    raise_du = np.zeros(int(prank.size), dtype=np.int64)
    raise_dv = np.zeros(int(prank.size), dtype=np.int64)
    tri_apex = tri_a = tri_b = None
    tri_patch = tri_sub = tri_local = None

    if int(pa.size):
        Ea = pE[pa]; Eb = pE[pb]
        lo_n = np.maximum(N0[pa], N0[pb])
        hi_n = np.minimum(N0[pa] + pn[pa] * Nstep[pa],
                          N0[pb] + pn[pb] * Nstep[pb])
        ok = lo_n < hi_n
        n_pairs_skipped = int(np.count_nonzero(~ok))
        n_interfaces = int(np.count_nonzero(ok))

        # 细侧 = E 大；相等时：片内拆分线（kind == 1）上 hi 为真的一侧算细侧，
        # 面片边界（kind == 0）上仍按先到的一侧（面片提交顺序在金模型与硬件里相同）。
        ptie = np.where(pkind == 1, np.where(phi, 0, 1), prank)
        fine_b = (Eb > Ea) | ((Eb == Ea) & (ptie[pb] < ptie[pa]))
        c_idx = np.where(fine_b, pa, pb)
        f_idx = np.where(fine_b, pb, pa)

        q0 = _ceil_div_pos(lo_n - N0[c_idx], Nstep[c_idx])
        q1 = _ceil_div_pos(hi_n - N0[c_idx], Nstep[c_idx])
        keep = ok & (q1 > q0)
        kp = np.nonzero(keep)[0]
        c_idx = c_idx[kp]; f_idx = f_idx[kp]
        q0 = q0[kp]; q1 = q1[kp]

        if int(kp.size):
            cN0 = N0[c_idx]; fN0 = N0[f_idx]
            cNs = Nstep[c_idx]; fNs = Nstep[f_idx]

            # ---- 公共参数点上的位置偏差（统计量） ----
            cnt_c = (q1 - q0) + 1
            tot_c = int(cnt_c.sum())
            pk_c = np.repeat(np.arange(kp.size, dtype=np.int64), cnt_c)
            off_c = np.arange(tot_c, dtype=np.int64) - np.repeat(
                np.cumsum(cnt_c) - cnt_c, cnt_c)
            qc = q0[pk_c] + off_c
            Nc_val = cN0[pk_c] + qc * cNs[pk_c]
            idxf = _ceil_div_pos(Nc_val - fN0[pk_c], fNs[pk_c])
            common = (idxf <= pn[f_idx][pk_c]) & (
                (fN0[pk_c] + idxf * fNs[pk_c]) == Nc_val)
            if bool(common.any()):
                va = pVs[c_idx][pk_c][common] + qc[common] * pVstep[c_idx][pk_c][common]
                vb_ = pVs[f_idx][pk_c][common] + idxf[common] * pVstep[f_idx][pk_c][common]
                pair_a.append(va)
                pair_b.append(vb_)
                dev = np.abs(vx[va] - vx[vb_]) + np.abs(vy[va] - vy[vb_])
                dev_sum += int(dev.sum())
                dev_max = max(dev_max, int(dev.max()))
                dev_n += int(dev.size)
                ud, uc = np.unique(dev, return_counts=True)
                for d_val, c_val in zip(ud.tolist(), uc.tolist()):
                    dev_hist[int(d_val)] = dev_hist.get(int(d_val), 0) + int(c_val)

            # ---- 抬高幂次备选方案的增量（只为比较，不实施） ----
            dgap = pE[f_idx] - pE[c_idx]
            upd = np.nonzero(dgap > 0)[0]
            if int(upd.size):
                cs = c_idx[upd]
                uside = pis_u[cs]          # u 边 -> 升 dv，否则升 du
                rk = prank[cs]
                if bool(uside.any()):
                    np.maximum.at(raise_dv, rk[uside], dgap[upd][uside])
                if bool((~uside).any()):
                    np.maximum.at(raise_du, rk[~uside], dgap[upd][~uside])

            # ---- 粗侧每一段 -> 扇形 ----
            cnt = q1 - q0
            tot = int(cnt.sum())
            pk = np.repeat(np.arange(kp.size, dtype=np.int64), cnt)
            offs = np.arange(tot, dtype=np.int64) - np.repeat(
                np.cumsum(cnt) - cnt, cnt)
            q = q0[pk] + offs
            ci = c_idx[pk]
            fi = f_idx[pk]
            apex = pVs[ci] + q * pVstep[ci]
            apex_next = apex + pVstep[ci]
            Nq = cN0[pk] + q * cNs[pk]
            Nq1 = Nq + cNs[pk]
            j0 = _ceil_div_pos(Nq - fN0[pk], fNs[pk])
            j1 = _ceil_div_pos(Nq1 - fN0[pk], fNs[pk])
            jlast = np.minimum(j1, pn[fi])
            rail0 = pVs[fi] + j0 * pVstep[fi]
            railN = pVs[fi] + jlast * pVstep[fi]
            rail_len = jlast - j0 + 1
            valid = rail_len >= 2
            n_coarse_segments = int(np.count_nonzero(valid))
            vpk = np.nonzero(valid)[0]

            if int(vpk.size):
                cnt_f = rail_len[vpk] - 1
                tot_f = int(cnt_f.sum())
                pk_f = np.repeat(vpk, cnt_f)
                k_f = np.arange(tot_f, dtype=np.int64) - np.repeat(
                    np.cumsum(cnt_f) - cnt_f, cnt_f)
                ia = pVs[fi][pk_f] + (j0[pk_f] + k_f) * pVstep[fi][pk_f]
                ib = ia + pVstep[fi][pk_f]
                axv = apex[pk_f]

                xa = vx[axv]; ya = vy[axv]
                x1 = vx[ia]; y1 = vy[ia]
                x2 = vx[ib]; y2 = vy[ib]
                s_tri = (x1 - xa) * (y2 - ya) - (y1 - ya) * (x2 - xa)
                deg = s_tri == 0
                n_degenerate += int(np.count_nonzero(deg))
                pin = ia + pinward[fi][pk_f]
                s_fine = (x2 - x1) * (vy[pin] - y1) - (y2 - y1) * (vx[pin] - x1)
                swap = (s_tri > 0) != (s_fine > 0)
                a_sw = np.where(swap, ib, ia)
                b_sw = np.where(swap, ia, ib)

                # 末端角落三角形：(P, F_last, C_{q+1})
                ia_c = railN[vpk]
                ib_c = apex_next[vpk]
                xa_c = vx[apex[vpk]]; ya_c = vy[apex[vpk]]
                x1_c = vx[ia_c]; y1_c = vy[ia_c]
                x2_c = vx[ib_c]; y2_c = vy[ib_c]
                s_tri_c = (x1_c - xa_c) * (y2_c - ya_c) - (y1_c - ya_c) * (x2_c - xa_c)
                deg_c = s_tri_c == 0
                n_corner += int(np.count_nonzero(~deg_c))
                n_degenerate += int(np.count_nonzero(deg_c))

                # 发射顺序：每段内 k 升序，末端角落紧跟该段的扇形之后
                ent_apex = np.concatenate((apex[pk_f], apex[vpk]))
                ent_a = np.concatenate((a_sw, ia_c))
                ent_b = np.concatenate((b_sw, ib_c))
                ent_local = np.concatenate((k_f, rail_len[vpk] - 1))
                ent_keep = np.concatenate((~deg, ~deg_c))
                ent_pos = np.concatenate((pk_f, vpk))
                ent_kind = np.concatenate((np.zeros(tot_f, dtype=np.int64),
                                           np.ones(int(vpk.size), dtype=np.int64)))
                ent_sub = np.concatenate((fi[pk_f], fi[vpk]))
                ent_c = np.concatenate((ci[pk_f], ci[vpk]))
                seq = np.lexsort((ent_local, ent_kind, ent_pos))
                seq = seq[ent_keep[seq]]
                tri_apex = ent_apex[seq]
                tri_a = ent_a[seq]
                tri_b = ent_b[seq]
                tri_local = ent_local[seq]
                tri_piece = ent_sub[seq]
                tri_cpiece = ent_c[seq]

                def _side(ix):
                    return {"rank": prank[ix], "orig": porig[ix], "Vs": pVs[ix],
                            "Vstep": pVstep[ix], "N0": N0[ix], "Nstep": Nstep[ix],
                            "flip": pflip[ix], "is_u": pis_u[ix], "hi": phi[ix]}

                # 三角形带正在处理的面片（后到的一侧）的面片号，u、v 换算到它的参数空间
                tri_apex, tri_a, tri_b, tri_patch, tri_sub = retarget_to_current(
                    prep, tri_apex, tri_a, tri_b, _side(tri_cpiece), _side(tri_piece),
                    Dp[tri_piece], pkind[tri_piece])

    if not hasattr(prep, "n_seam_vertices"):
        prep.n_seam_vertices = 0
    n_tri = 0 if tri_apex is None else int(tri_apex.size)
    if n_tri:
        prep.q0 = np.concatenate([prep.q0, tri_apex])
        prep.q1 = np.concatenate([prep.q1, tri_a])
        prep.q2 = np.concatenate([prep.q2, tri_b])
        prep.q3 = np.concatenate([prep.q3, tri_apex])
        prep.qpatch = np.concatenate([prep.qpatch, tri_patch])
        prep.qsub = np.concatenate([prep.qsub, tri_sub])
        prep.qlocal = np.concatenate([prep.qlocal, tri_local])
        prep.qseam = np.concatenate([prep.qseam, np.ones(n_tri, dtype=bool)])
        prep.qpad = np.concatenate([prep.qpad, np.ones(n_tri, dtype=np.int64)])
        prep.n_quads = int(prep.q0.shape[0])

    # 备选方案（抬高内部幂次）的增量：按子片合并两个方向的所需幂次增量
    extra_v = 0
    extra_q = 0
    nz = np.nonzero((raise_du != 0) | (raise_dv != 0))[0]
    if int(nz.size):
        kus = np.array([prep.subs[k]["ku"] for k in nz.tolist()], dtype=np.int64)
        kvs = np.array([prep.subs[k]["kv"] for k in nz.tolist()], dtype=np.int64)
        n1u = np.array([prep.subs[k]["nu1"] for k in nz.tolist()], dtype=np.int64)
        n1v = np.array([prep.subs[k]["nv1"] for k in nz.tolist()], dtype=np.int64)
        cols = np.left_shift(np.int64(1), kus + raise_du[nz])
        rows = np.left_shift(np.int64(1), kvs + raise_dv[nz])
        extra_v = int(((cols + 1) * (rows + 1) - n1u * n1v).sum())
        extra_q = int((cols * rows - (n1u - 1) * (n1v - 1)).sum())

    stats = {
        "interfaces": int(n_interfaces),
        "pairs_skipped": int(n_pairs_skipped),
        "coarse_segments": int(n_coarse_segments),
        "triangles": int(n_tri),
        "degenerate": int(n_degenerate),
        "corner_triangles": int(n_corner),
        "nonmanifold_edges": int(n_nonmanifold),
        "common_points": int(dev_n),
        "common_dev_sum_q4": int(dev_sum),
        "common_dev_max_q4": int(dev_max),
        "common_dev_mean_x1000": int((dev_sum * 1000) // dev_n) if dev_n else 0,
        "common_dev_hist": {str(k): int(v) for k, v in sorted(dev_hist.items())},
        "endpoint_samples": int(end_n),
        "endpoint_mismatch": int(end_mismatch),
        "endpoint_dev_max_q4": int(end_max),
        "raise_power_extra_vertices": int(extra_v),
        "raise_power_extra_quads": int(extra_q),
    }
    if pair_a:
        prep.seam_pairs = (np.concatenate(pair_a).astype(np.int64),
                           np.concatenate(pair_b).astype(np.int64))
    else:
        prep.seam_pairs = None
    prep.stitch = stats
    return stats
