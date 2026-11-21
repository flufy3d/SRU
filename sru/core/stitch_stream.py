"""缝合的流式整数模型：离线邻接表 + 片上边缓冲。

`stitch.build` 是整帧一次性的：把全部子片的边界接口片按**控制点数值**分组，
组内两两配对，再在粗侧与细侧之间补扇形。硬件一片一片地流过，做不了全局分组。
这里的顺序模型只使用硬件在该时刻拿得到的量：

1. **离线邻接表**（`edge_table`）：每个原始面片 4 条边各有一个确定的边号与方向位。
   边号相同的接口片属于同一条公共边。这张表由主机离线算好，运行时只查表。
2. **片上边缓冲**：接口片到达时，按边号（面片边界）或片内键（拆分层级线）与
   缓冲里已经到达的、可配对接口片逐个配对，然后把自己存进缓冲。同一条边的
   参与者全部处理完以后释放。只被一个面片用到的边不进缓冲。

配对时两片的参数必须放到同一分辨率上。`stitch.build` 用整组的 `Dmax`，流式模型
只知道当前两片，用 `D = max(Ea, Eb)`。两者算出的 `q0, q1, j0, j1, jlast` 相同：
把参数按 `2^(Dmax-D)` 缩小后，所有端点、起点、步长仍是整数，区间端点与
向上取整的商不变，所以逐段扇形的顶点号也相同。

所有运算只用整数、移位、加法、乘法，舍入方式是向下取整除法与
`ceil(a/b) = -((-a)//b)`（b > 0）。`numpy` 只用于单个扇形内部的批量下标计算。

缓冲占用的定义（都按接口片 `n + 1` 个顶点计）：

- `peak_open_edges` / `peak_buffered_vertices`：面片边界（`kind = 0`）的边缓冲；
- `peak_pieces_per_edge`：单条边同时缓冲的接口片数的最大值；
- `peak_open_lines` / `peak_line_vertices`：片内拆分线（`kind = 1`）的缓冲。

`capacity_vertices` 是**面片边界边缓冲**的顶点容量；峰值超过时抛 `ValueError`。
片内拆分线单独计量，不占这个容量。

接受/剔除：`prepare` 之后才知道哪些原始面片可见。被剔除的面片不产生任何接口片，
在模型里视为在接口流开始前就处理完（它不会与任何片配对），所以它的边引用先扣掉。
这只影响缓冲占用的峰值，不影响三角形集合。
"""

from __future__ import annotations

import numpy as np

from . import stitch as _stitch

# 接口片在子片内的 4 个槽位：0 = u0，1 = u1，2 = v0，3 = v1。
_SLOTS = 4


def _edge_points(pc_all):
    """(P,4,4,3) 控制点 -> (P,4,4,3)：每个原始面片 4 条边的 4 个控制点。

    槽位顺序与 `stitch._collect_pieces` 一致：0 = u0、1 = u1、2 = v0、3 = v1。
    """
    pc = np.asarray(pc_all, dtype=np.int64)
    if pc.ndim != 4 or pc.shape[1:] != (4, 4, 3):
        raise ValueError("pc_all 的形状必须是 (P,4,4,3)")
    P = int(pc.shape[0])
    pts = np.empty((P, _SLOTS, 4, 3), dtype=np.int64)
    pts[:, 0] = pc[:, 0, :, :]       # u = 0，沿 v
    pts[:, 1] = pc[:, -1, :, :]      # u = 1，沿 v
    pts[:, 2] = pc[:, :, 0, :]       # v = 0，沿 u
    pts[:, 3] = pc[:, :, -1, :]      # v = 1，沿 u
    return pts


def edge_table(pc_all):
    """离线邻接表：边号、方向位、每条边被几个不同的原始面片用到。

    返回 `{"edge_id": (P,4) int64, "edge_flip": (P,4) bool,
    "edge_count": (n_edges,) int64}`。

    边号按首次出现的面片号、再按槽位递增。分组与方向直接调用
    `stitch._canon_edges`（规范化 = 点序列与其反序中字典序较小者），所以与
    `stitch._collect_pieces` 的 `key_e` / `flip` 完全一致。
    """
    pc = np.asarray(pc_all, dtype=np.int64)
    P = int(pc.shape[0])
    if P == 0:
        return {
            "edge_id": np.zeros((0, _SLOTS), dtype=np.int64),
            "edge_flip": np.zeros((0, _SLOTS), dtype=bool),
            "edge_count": np.zeros(0, dtype=np.int64),
        }

    pts = _edge_points(pc).reshape(P * _SLOTS, 4, 3)
    key, flip = _stitch._canon_edges(pts)
    key = np.asarray(key, dtype=np.int64)

    # 去重后按「首次出现」编号：先按行字节去重，再用每组的最小行号排序。
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    first = np.full(int(uniq.shape[0]), key.shape[0], dtype=np.int64)
    np.minimum.at(first, inv, np.arange(key.shape[0], dtype=np.int64))
    by_first = np.argsort(first, kind="stable")
    rank = np.empty(int(uniq.shape[0]), dtype=np.int64)
    rank[by_first] = np.arange(int(uniq.shape[0]), dtype=np.int64)
    edge_id = rank[inv].reshape(P, _SLOTS)
    n_edges = int(uniq.shape[0])

    # edge_count：每个边号被几个**不同原始面片**用到（同一片两条槽位同号只算一次）。
    pid = np.repeat(np.arange(P, dtype=np.int64), _SLOTS)
    eid = edge_id.reshape(-1)
    order = np.lexsort((pid, eid))
    e_sorted = eid[order]
    p_sorted = pid[order]
    new = np.ones(e_sorted.size, dtype=bool)
    if e_sorted.size > 1:
        new[1:] = (e_sorted[1:] != e_sorted[:-1]) | (p_sorted[1:] != p_sorted[:-1])
    edge_count = np.bincount(e_sorted[new], minlength=n_edges).astype(np.int64)

    return {
        "edge_id": edge_id,
        "edge_flip": np.asarray(flip, dtype=bool).reshape(P, _SLOTS),
        "edge_count": edge_count,
    }


def _trailing_zeros(m):
    """正整数的 2 的因子个数（纯整数，标量）。"""
    m = int(m)
    t = 0
    while (m & 1) == 0:
        m >>= 1
        t += 1
    return t


def _ceil_div_pos(a, b):
    """整数 ceil(a/b)，b > 0；标量与 numpy 数组都适用。"""
    return -((-a) // b)


def _sub_edge_piece(sub, rank, side, table):
    """一个子片的一条边 -> 接口片描述符。

    只含硬件在处理这个子片时已有的量：子片自己的 `ku kv su sv iu iv nu1
    vbase orig`，加上邻接表查到的边号/方向位（面片边界）或片内键（拆分层级线）。
    不使用控制点数值，也不使用整帧的 `Dmax`。
    """
    ku = int(sub["ku"])
    kv = int(sub["kv"])
    su = int(sub["su"])
    sv = int(sub["sv"])
    iu = int(sub["iu"])
    iv = int(sub["iv"])
    nu1 = int(sub["nu1"])
    vbase = int(sub["vbase"])
    orig = int(sub["orig"])

    is_u = side < 2
    is_col_lo = side == 0
    is_row_lo = side == 2
    nu = 1 << ku
    nv = 1 << kv

    if is_u:
        n = nv
        E = sv + kv
        num0 = iv << kv
        Vs = vbase + (0 if is_col_lo else nu1 - 1)
        Vstep = nu1
        inward = 1 if is_col_lo else -1
        line = iu + (0 if is_col_lo else 1)
        lineS = su
        axis = 0
        at_lo = is_col_lo and iu == 0
        at_hi = side == 1 and (iu + 1) == (1 << su)
    else:
        n = nu
        E = su + ku
        num0 = iu << ku
        row = 0 if is_row_lo else nv
        Vs = vbase + row * nu1
        Vstep = 1
        inward = nu1 if is_row_lo else -nu1
        line = iv + (0 if is_row_lo else 1)
        lineS = sv
        axis = 1
        at_lo = is_row_lo and iv == 0
        at_hi = side == 3 and (iv + 1) == (1 << sv)

    hi = is_col_lo or is_row_lo
    on_border = at_lo or at_hi
    kind = 0 if on_border else 1

    key_l = 0
    if kind == 1:
        tz = min(_trailing_zeros(max(line, 1)), lineS)
        key_l = ((orig * 2 + axis) << 20) | ((line >> tz) << 10) | (lineS - tz)

    edge_id = -1
    edge_flip = False
    if kind == 0:
        slot = (0 if is_u else 2) if at_lo else (1 if is_u else 3)
        edge_id = int(table["edge_id"][orig, slot])
        edge_flip = bool(table["edge_flip"][orig, slot])
        if edge_flip:
            # 反向的边界：参数与顶点序列一起反向（N 升序、V 一一对应）。
            Vs = Vs + n * Vstep
            Vstep = -Vstep

    return {
        "n": n, "num0": num0, "E": E, "Vs": Vs, "Vstep": Vstep,
        "inward": inward, "rank": int(rank), "orig": orig, "kind": kind,
        "hi": bool(hi), "is_u": bool(is_u), "flip": bool(edge_flip),
        "edge_id": edge_id, "key_l": key_l,
    }


def _tie(piece):
    """并列键（越小越算细侧）：片内拆分线（kind == 1）上 hi 为真的一侧；
    面片边界（kind == 0）上按先到的顺序（rank 小）。"""
    if int(piece["kind"]) == 1:
        return 0 if bool(piece["hi"]) else 1
    return int(piece["rank"])


def _pair_stats(pa, pb, vx, vy):
    """两片配对后追加的扇形与角落三角形，返回 (apex, a, b, local, 计数)。

    参数一律用 `D = max(Ea, Eb)` 放到同一分辨率；`pa` / `pb` 的先后不影响结果。
    扇形内部的顶点号用 numpy 批量算。
    """
    Ea = int(pa["E"])
    Eb = int(pb["E"])
    D = Ea if Ea > Eb else Eb

    def seq(p):
        step = 1 << (D - int(p["E"]))
        if p["flip"]:
            n0 = (1 << D) - (int(p["num0"]) + int(p["n"])) * step
        else:
            n0 = int(p["num0"]) * step
        return n0, step

    n0a, nsa = seq(pa)
    n0b, nsb = seq(pb)
    lo_n = n0a if n0a > n0b else n0b
    hi_a = n0a + int(pa["n"]) * nsa
    hi_b = n0b + int(pb["n"]) * nsb
    hi_n = hi_a if hi_a < hi_b else hi_b
    if lo_n >= hi_n:
        return None, None, None, None, {"pairs_skipped": 1}

    # 细侧 = E 大；相等时：片内拆分线（kind == 1）上 hi 为真的一侧算细侧，
    # 面片边界（kind == 0）上仍按先到的一侧（rank 小）。
    fine_b = (Eb > Ea) or ((Eb == Ea) and (_tie(pb) < _tie(pa)))
    coarse = pa if fine_b else pb
    fine = pb if fine_b else pa

    n0c = n0a if fine_b else n0b
    nsc = nsa if fine_b else nsb
    n0f = n0b if fine_b else n0a
    nsf = nsb if fine_b else nsa
    q0 = int(_ceil_div_pos(lo_n - n0c, nsc))
    q1 = int(_ceil_div_pos(hi_n - n0c, nsc))
    if q1 <= q0:
        return None, None, None, None, {"interfaces": 1}

    Vsc = int(coarse["Vs"])
    Vstepc = int(coarse["Vstep"])
    Vsf = int(fine["Vs"])
    Vstepf = int(fine["Vstep"])
    nf = int(fine["n"])
    inwardf = int(fine["inward"])

    # 两侧参数序列完全相同（同分辨率、同起点）：每一段恰好一个扇形 + 一个角落。
    # 这是同幂次公共边最常见的情况，直接算下标，省掉 repeat/cumsum。
    if nsc == nsf and n0c == n0f and q1 - q0 > 1:
        q = np.arange(q0, q1, dtype=np.int64)
        apex = Vsc + q * Vstepc
        ia = Vsf + q * Vstepf
        ib = ia + Vstepf
        apex_next = apex + Vstepc

        xa = vx[apex]
        ya = vy[apex]
        x1 = vx[ia]
        y1 = vy[ia]
        x2 = vx[ib]
        y2 = vy[ib]
        x2c = vx[apex_next]
        y2c = vy[apex_next]

        # 两侧在同参数处逐位重合时，扇形与角落三角形都有两个点重合，全退化。
        if (np.array_equal(xa, x1) and np.array_equal(ya, y1) and
                np.array_equal(x2, x2c) and np.array_equal(y2, y2c)):
            n_both = int(q.size) * 2
            return (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64),
                    np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64),
                    {"interfaces": 1, "coarse_segments": int(q.size),
                     "triangles": 0, "degenerate": n_both,
                     "corner_triangles": 0})

        s_tri = (x1 - xa) * (y2 - ya) - (y1 - ya) * (x2 - xa)
        deg = s_tri == 0
        pin = ia + inwardf
        s_fine = (x2 - x1) * (vy[pin] - y1) - (y2 - y1) * (vx[pin] - x1)
        swap = (s_tri > 0) != (s_fine > 0)
        a_sw = np.where(swap, ib, ia)
        b_sw = np.where(swap, ia, ib)

        # 末端角落：F_last 就是本段的细侧第二点 ib。
        ia_c = ib
        ib_c = apex_next
        s_tri_c = (x2 - xa) * (y2c - ya) - (y2 - ya) * (x2c - xa)
        deg_c = s_tri_c == 0

        keep_f = ~deg
        keep_c = ~deg_c
        ap = np.concatenate((apex[keep_f], apex[keep_c]))
        aa = np.concatenate((a_sw[keep_f], ia_c[keep_c]))
        ab = np.concatenate((b_sw[keep_f], ib_c[keep_c]))
        loc = np.concatenate((np.zeros(int(np.count_nonzero(keep_f)), dtype=np.int64),
                              np.ones(int(np.count_nonzero(keep_c)), dtype=np.int64)))
        return ap, aa, ab, loc, {
            "interfaces": 1,
            "coarse_segments": int(q.size),
            "triangles": int(ap.size),
            "degenerate": int(np.count_nonzero(deg) + np.count_nonzero(deg_c)),
            "corner_triangles": int(np.count_nonzero(keep_c)),
        }

    q = np.arange(q0, q1, dtype=np.int64)
    apex = Vsc + q * Vstepc
    Nq = n0c + q * nsc
    Nq1 = Nq + nsc
    j0 = _ceil_div_pos(Nq - n0f, nsf)
    j1 = _ceil_div_pos(Nq1 - n0f, nsf)
    jlast = np.minimum(j1, nf)
    rail_len = jlast - j0 + 1
    valid = rail_len >= 2
    n_seg = int(np.count_nonzero(valid))
    if n_seg == 0:
        return None, None, None, None, {
            "interfaces": 1, "coarse_segments": 0,
            "triangles": 0, "degenerate": 0, "corner_triangles": 0,
        }

    seg = np.nonzero(valid)[0]
    seg_apex = apex[seg]
    seg_apex_next = seg_apex + Vstepc

    # ---- 粗侧每一段 -> 扇形 ----
    cnt = rail_len[seg] - 1
    tot = int(cnt.sum())
    pk = np.repeat(seg, cnt)
    k = np.arange(tot, dtype=np.int64) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    ia = Vsf + (j0[pk] + k) * Vstepf
    ib = ia + Vstepf
    axv = apex[pk]

    xa = vx[axv]
    ya = vy[axv]
    x1 = vx[ia]
    y1 = vy[ia]
    x2 = vx[ib]
    y2 = vy[ib]
    s_tri = (x1 - xa) * (y2 - ya) - (y1 - ya) * (x2 - xa)
    deg = s_tri == 0
    pin = ia + inwardf
    s_fine = (x2 - x1) * (vy[pin] - y1) - (y2 - y1) * (vx[pin] - x1)
    swap = (s_tri > 0) != (s_fine > 0)
    a_sw = np.where(swap, ib, ia)
    b_sw = np.where(swap, ia, ib)

    # ---- 末端角落三角形：(P, F_last, C_{q+1}) ----
    ia_c = Vsf + jlast[seg] * Vstepf
    ib_c = seg_apex_next
    xa_c = vx[seg_apex]
    ya_c = vy[seg_apex]
    x1_c = vx[ia_c]
    y1_c = vy[ia_c]
    x2_c = vx[ib_c]
    y2_c = vy[ib_c]
    s_tri_c = (x1_c - xa_c) * (y2_c - ya_c) - (y1_c - ya_c) * (x2_c - xa_c)
    deg_c = s_tri_c == 0

    keep_f = ~deg
    keep_c = ~deg_c
    n_deg = int(np.count_nonzero(deg)) + int(np.count_nonzero(deg_c))
    n_corner = int(np.count_nonzero(keep_c))

    ap = np.concatenate((axv[keep_f], seg_apex[keep_c]))
    aa = np.concatenate((a_sw[keep_f], ia_c[keep_c]))
    ab = np.concatenate((b_sw[keep_f], ib_c[keep_c]))
    loc = np.concatenate((k[keep_f], (rail_len[seg][keep_c] - 1)))

    stats = {
        "interfaces": 1,
        "coarse_segments": n_seg,
        "triangles": int(ap.size),
        "degenerate": n_deg,
        "corner_triangles": n_corner,
    }
    return ap, aa, ab, loc, stats


def build_stream(prep, table, capacity_vertices=None):
    """按 `prep.subs` 的提交顺序流式追加缝合三角形。

    结果与 `stitch.build` 是同一个三角形集合（发射顺序不同，不影响
    z-buffer 裁决与整帧结果）。返回统计字典，含 `stitch.build` 的主要计数
    与五个缓冲峰值；同时设置 `prep.stitch`、追加 `prep.q0 … qpad`。
    """
    subs = prep.subs
    nS = len(subs)
    stats = {
        "interfaces": 0, "pairs_skipped": 0, "coarse_segments": 0,
        "triangles": 0, "degenerate": 0, "corner_triangles": 0,
        "nonmanifold_edges": 0,
        "peak_open_edges": 0, "peak_buffered_vertices": 0,
        "peak_pieces_per_edge": 0,
        "peak_open_lines": 0, "peak_line_vertices": 0,
    }
    prep.seam_pairs = None
    if not hasattr(prep, "n_seam_vertices"):
        prep.n_seam_vertices = 0

    if nS == 0:
        prep.stitch = stats
        return stats

    edge_id_tab = np.asarray(table["edge_id"], dtype=np.int64)
    edge_flip_tab = np.asarray(table["edge_flip"], dtype=bool)
    edge_count = np.asarray(table["edge_count"], dtype=np.int64)
    P = int(edge_id_tab.shape[0])
    if edge_flip_tab.shape != edge_id_tab.shape:
        raise ValueError("table 的 edge_flip 与 edge_id 形状不一致")
    if edge_id_tab.size:
        if edge_count.size != int(edge_id_tab.max()) + 1:
            raise ValueError("table 的 edge_count 与 edge_id 不一致")
    elif edge_count.size:
        raise ValueError("table 的 edge_count 与 edge_id 不一致")

    # 子片顺序必须把同一原始面片放在一起（prepare 用处理位置稳定排序，
    # 每个 ppos 的所有子片连续）；否则「这个面片处理完了」在流式下没有定义。
    seen_done = set()
    cur_orig = int(subs[0]["orig"])
    for s in subs[1:]:
        o = int(s["orig"])
        if o != cur_orig:
            if o in seen_done:
                raise ValueError("prep.subs 里同一原始面片的子片不连续")
            seen_done.add(cur_orig)
            cur_orig = o

    # 被剔除的面片不产生接口片，视为在接口流之前处理完：先把它的边引用扣掉。
    # 这只会让缓冲更早释放，不改变配对集合。
    remaining = edge_count.copy()
    acc = getattr(prep, "accepted", None)
    if acc is not None:
        acc = np.asarray(acc, dtype=bool).ravel()
        if acc.size != P:
            raise ValueError("prep.accepted 的长度与邻接表的面片数不一致")
        for p in np.nonzero(~acc)[0].tolist():
            eids = np.unique(edge_id_tab[p])
            remaining[eids] -= 1
        remaining = np.maximum(remaining, 0)
    effective = remaining.copy()

    vx = prep.vx
    vy = prep.vy

    edge_bufs = {}          # edge_id -> list[piece]
    line_bufs = {}          # key_l -> list[piece]
    edge_orig_sets = {}     # 非流形统计：edge_id -> set(orig)
    open_edges = set()
    buffered_vertices = 0
    line_vertices = 0

    out_apex, out_a, out_b, out_local = [], [], [], []
    out_c, out_f, out_D, out_kind = [], [], [], []
    _SIDE_KEYS = ("rank", "orig", "Vs", "Vstep", "N0", "Nstep", "flip", "is_u", "hi")

    def side_params(p, D):
        step = 1 << (D - int(p["E"]))
        if p["flip"]:
            n0 = (1 << D) - (int(p["num0"]) + int(p["n"])) * step
        else:
            n0 = int(p["num0"]) * step
        return (int(p["rank"]), int(p["orig"]), int(p["Vs"]), int(p["Vstep"]), n0, step,
                int(bool(p["flip"])), int(bool(p["is_u"])), int(bool(p["hi"])))

    def release_edge(eid):
        nonlocal buffered_vertices
        buf = edge_bufs.pop(eid, None)
        if buf is not None:
            buffered_vertices -= sum(int(q["n"]) + 1 for q in buf)
            open_edges.discard(eid)

    def patch_done(orig, touched_lines):
        nonlocal line_vertices
        # 一个面片用到的边从邻接表查：即使用到的子片在拆分里被剔掉，也要计数。
        for eid in np.unique(edge_id_tab[int(orig)]).tolist():
            if int(effective[eid]) <= 1:
                continue
            r = int(remaining[eid]) - 1
            remaining[eid] = r
            if r == 0:
                release_edge(eid)
        for key in touched_lines:
            buf = line_bufs.pop(key, None)
            if buf is not None:
                line_vertices -= sum(int(q["n"]) + 1 for q in buf)

    def emit_pair(pa, pb):
        fine_is_a = ((int(pa["E"]) > int(pb["E"])) or
                     ((int(pa["E"]) == int(pb["E"])) and
                      _tie(pa) < _tie(pb)))
        fine = pa if fine_is_a else pb
        coarse = pb if fine_is_a else pa
        ap, aa, ab, loc, st = _pair_stats(pa, pb, vx, vy)
        for key, val in st.items():
            stats[key] += int(val)
        if ap is not None and ap.size:
            out_apex.append(ap)
            out_a.append(aa)
            out_b.append(ab)
            out_local.append(loc)
            D = max(int(pa["E"]), int(pb["E"]))
            out_c.append(np.tile(np.asarray(side_params(coarse, D), dtype=np.int64),
                                 (int(ap.size), 1)))
            out_f.append(np.tile(np.asarray(side_params(fine, D), dtype=np.int64),
                                 (int(ap.size), 1)))
            out_D.append(np.full(ap.size, D, dtype=np.int64))
            out_kind.append(np.full(ap.size, int(fine["kind"]), dtype=np.int64))

    touched_lines = set()
    cur_orig = int(subs[0]["orig"])

    for rank in range(nS):
        sub = subs[rank]
        o = int(sub["orig"])
        if o != cur_orig:
            patch_done(cur_orig, touched_lines)
            touched_lines = set()
            cur_orig = o

        for side in range(_SLOTS):
            piece = _sub_edge_piece(sub, rank, side, table)
            if int(piece["kind"]) == 0:
                eid = int(piece["edge_id"])
                if int(effective[eid]) > 1:
                    if eid not in edge_bufs:
                        edge_bufs[eid] = []
                        open_edges.add(eid)
                    buf = edge_bufs[eid]
                    for q in buf:
                        if int(q["orig"]) != int(piece["orig"]):
                            emit_pair(piece, q)
                    buf.append(piece)
                    buffered_vertices += int(piece["n"]) + 1
                    if buffered_vertices > int(stats["peak_buffered_vertices"]):
                        stats["peak_buffered_vertices"] = buffered_vertices
                    if len(buf) > int(stats["peak_pieces_per_edge"]):
                        stats["peak_pieces_per_edge"] = len(buf)
                    if len(open_edges) > int(stats["peak_open_edges"]):
                        stats["peak_open_edges"] = len(open_edges)
                    if (capacity_vertices is not None and
                            buffered_vertices > int(capacity_vertices)):
                        raise ValueError(
                            "缝合边缓冲超出容量：需要 %d 个顶点，容量 %d"
                            % (buffered_vertices, int(capacity_vertices)))
                    if int(edge_count[eid]) > 2:
                        s = edge_orig_sets.get(eid)
                        if s is None:
                            s = set()
                            edge_orig_sets[eid] = s
                        s.add(o)
            else:
                key = int(piece["key_l"])
                touched_lines.add(key)
                if key not in line_bufs:
                    line_bufs[key] = []
                buf = line_bufs[key]
                for q in buf:
                    if bool(q["hi"]) != bool(piece["hi"]):
                        emit_pair(piece, q)
                buf.append(piece)
                line_vertices += int(piece["n"]) + 1
                if line_vertices > int(stats["peak_line_vertices"]):
                    stats["peak_line_vertices"] = line_vertices
                if len(line_bufs) > int(stats["peak_open_lines"]):
                    stats["peak_open_lines"] = len(line_bufs)

    patch_done(cur_orig, touched_lines)

    stats["nonmanifold_edges"] = int(sum(1 for s in edge_orig_sets.values()
                                        if len(s) > 2))

    if out_apex:
        tri_apex = np.concatenate(out_apex)
        tri_a = np.concatenate(out_a)
        tri_b = np.concatenate(out_b)
        tri_local = np.concatenate(out_local)
        cc = np.concatenate(out_c)
        ff = np.concatenate(out_f)
        from .stitch import retarget_to_current
        # 三角形带正在处理的面片（后到的一侧）的面片号，u、v 换算到它的参数空间
        tri_apex, tri_a, tri_b, tri_patch, tri_sub = retarget_to_current(
            prep, tri_apex, tri_a, tri_b,
            {k: cc[:, i] for i, k in enumerate(_SIDE_KEYS)},
            {k: ff[:, i] for i, k in enumerate(_SIDE_KEYS)},
            np.concatenate(out_D), np.concatenate(out_kind))
        n_tri = int(tri_apex.size)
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
        stats["triangles"] = n_tri

    prep.stitch = stats
    return stats
