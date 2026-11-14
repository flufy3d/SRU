"""M1.7 第二轮：微面元接缝缝合（stitch / T 形接缝拉链）。

问题（第一轮）：相邻子片的切分幂次或拆分层级不同时，公共边一侧是弦、另一侧
是折线，两者之间留一条亚像素缝。缝的两个端点是同一个点（两侧子片的角点由
de Casteljau 拆分保端点、相邻面片的边界控制点由 M2.4 保证逐位相同），
所以缝是一条**两端闭合的细长多边形**。

本模块的做法是「拉链」：不改任何已有顶点，只在缝里补三角形。

规则（全部整数、确定）：

1. **公共边的采样取两侧中较细的那一侧。** 对每条接口（两个子片共用的一段
   参数区间）比较两侧在边上各自的采样数；较细一侧的边界折线就是这条公共边
   的采样位置。窄的一侧不重新采样、不移动顶点，只用一个扇形把它的弦连到
   这条折线上：以窄侧那个采样点为扇心，三角形 (P, F_i, F_{i+1}) 覆盖
   「弦 — 折线」之间的那条细长多边形。于是：
   - 公共边上的采样位置只有一份（细侧的顶点），两侧逐位共用；
   - 两端的角点逐位相同（拆分保端点），扇形的第一条/最后一条三角形退化为
     零面积，被填充器跳过；
   - 缝在构造上闭合：扇形的边界正好是窄侧的弦和细侧的折线，没有留下自由边。

2. **参数用精确二进制有理数。** 子片 (iu,iv,su,sv,ku,kv) 在原始面片参数域里
   覆盖 [iu/2^su,(iu+1)/2^su] x [iv/2^sv,(iv+1)/2^sv]，边上第 t 个采样点在
   该轴上的参数是 (i*2^k + t) / 2^(s+k)。两侧用公共分母 2^D（D 是接口上
   最大的 s+k，≤ 12）对齐，因此「哪些采样点重合」是精确整数比较，不用浮点。

3. **接口识别。**
   - 原始面片边界：按 4 个共享控制点索引（`golden._patch_edges` 的同一套键）
     配对；索引元组反向表示两侧参数方向相反，缝合时翻转。
   - 子片内部边界（同一原始面片拆分成不同层级）：键是
     (原始面片, 轴, 约分后的线位置 i/2^s)，两侧共用同一 (u,v) 参数化，不翻转。

4. **扇形的朝向与填充器的左上规则对齐。** 每个扇形三角形按「细侧边界四边形」
   的绕向取符号，使公共边在两侧被反向遍历；填充器的反对称边界规则因此对
   正好落在公共边上的像素恰好判给一侧，不重不漏。另外给扇形三角形记
   `qpad = 1`（1 个 Q4 单位 = 1/16 像素的保守外扩），补掉折线端点取整后
   可能残留的亚像素毛边；这是保险，不是主要机制。

成本：不增加顶点；只增加三角形（退化四边形表示，q3=q0）。三角形数 ≈
细侧落在接口上的采样段数。缝合发生在填充阶段，需要一条「边界顶点 FIFO +
扇形发射」的小电路（见 docs/results/m1_7_microquad.md 第二轮一节）。

本模块只被 `sru/experimental/microquad.py` 的实验路径调用，不改 golden 的默认行为。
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


def _collect_pieces(prep):
    """把每个子片的 4 条边界变成「接口片」（一条边的一段）。"""
    pcs = np.asarray(prep.pc_all)
    ekeys = {}
    pieces = []
    for s in prep.subs:
        orig = s["orig"]
        if orig not in ekeys:
            ekeys[orig] = _edge_keys(pcs[orig])
        ku, kv, su, sv = s["ku"], s["kv"], s["su"], s["sv"]
        iu, iv = s["iu"], s["iv"]
        nu, nv = 1 << ku, 1 << kv
        nu1 = int(s["nu1"])
        base = int(s["vbase"])
        rank = int(s["rank"])
        # --- 两条 u = const 的边（沿 v 采样）---
        for side, col, at_lo, at_hi in (
                ("u0", 0, iu == 0, False),
                ("u1", nu1 - 1, False, iu + 1 == (1 << su))):
            tag = "hi" if side == "u0" else "lo"     # 相对这条线的哪一侧
            if at_lo or at_hi:
                slot = "u0" if at_lo else "u1"
                key4 = ekeys[orig][slot]
                rev = tuple(reversed(key4))
                canon = key4 if key4 <= rev else rev
                key = ("E", canon)
                flip = key4 != canon
            else:
                line = iu if side == "u0" else iu + 1
                m, ss = _reduce_pow2(line, su)
                key = ("L", orig, 0, m, ss)
                flip = False
            t = np.arange(nv + 1, dtype=np.int64)
            V = base + t * nu1 + col
            pieces.append({
                "key": key, "rank": rank, "orig": orig, "side": side,
                "tag": tag, "E": sv + kv, "num0": iv << kv, "n": nv,
                "V": V, "inward": (1 if col == 0 else -1), "flip": flip,
            })
        # --- 两条 v = const 的边（沿 u 采样）---
        for side, row, at_lo, at_hi in (
                ("v0", 0, iv == 0, False),
                ("v1", nv, False, iv + 1 == (1 << sv))):
            tag = "hi" if side == "v0" else "lo"
            if at_lo or at_hi:
                slot = "v0" if at_lo else "v1"
                key4 = ekeys[orig][slot]
                rev = tuple(reversed(key4))
                canon = key4 if key4 <= rev else rev
                key = ("E", canon)
                flip = key4 != canon
            else:
                line = iv if side == "v0" else iv + 1
                m, ss = _reduce_pow2(line, sv)
                key = ("L", orig, 1, m, ss)
                flip = False
            t = np.arange(nu + 1, dtype=np.int64)
            V = base + row * nu1 + t
            pieces.append({
                "key": key, "rank": rank, "orig": orig, "side": side,
                "tag": tag, "E": su + ku, "num0": iu << ku, "n": nu,
                "V": V, "inward": (nu1 if row == 0 else -nu1), "flip": flip,
            })
    return pieces


def _key_sort(key):
    return key


def _sign(a):
    return (a > 0).astype(np.int64) - (a < 0).astype(np.int64)


def build(prep):
    """在 prep 上追加缝合三角形；返回统计字典。"""
    pieces = _collect_pieces(prep)
    groups = {}
    for p in pieces:
        groups.setdefault(p["key"], []).append(p)

    vx = prep.vx
    vy = prep.vy

    tri_apex = []
    tri_a = []
    tri_b = []
    tri_patch = []
    tri_sub = []
    tri_local = []

    n_interfaces = 0
    n_pairs_skipped = 0
    n_coarse_segments = 0
    n_degenerate = 0
    n_corner = 0
    nonmanifold = 0
    dev_sum = 0
    dev_max = 0
    dev_n = 0
    dev_hist = {}
    pair_a = []
    pair_b = []
    end_max = 0
    end_mismatch = 0
    end_n = 0
    # 「抬高内部幂次」备选方案的增量（只为比较，不实施）
    raise_du = {}
    raise_dv = {}

    for key in sorted(groups, key=_key_sort):
        plist = groups[key]
        D = max(int(p["E"]) for p in plist)
        top = 1 << D
        for p in plist:
            t = np.arange(p["n"] + 1, dtype=np.int64)
            nums = (int(p["num0"]) + t) << (D - int(p["E"]))
            V = np.asarray(p["V"], dtype=np.int64)
            if p["flip"]:
                nums = top - nums
                V = V[::-1].copy()
            p["N"] = nums
            p["V2"] = V

        if key[0] == "E":
            origs = sorted({p["orig"] for p in plist})
            if len(origs) > 2:
                nonmanifold += 1
            pairs = []
            for a in range(len(plist)):
                for b in range(a + 1, len(plist)):
                    if plist[a]["orig"] != plist[b]["orig"]:
                        pairs.append((plist[a], plist[b]))
        else:
            lo = [p for p in plist if p["tag"] == "lo"]
            hi = [p for p in plist if p["tag"] == "hi"]
            pairs = [(a, b) for a in lo for b in hi]

        for pa, pb in pairs:
            lo_n = max(int(pa["N"][0]), int(pb["N"][0]))
            hi_n = min(int(pa["N"][-1]), int(pb["N"][-1]))
            if lo_n >= hi_n:
                n_pairs_skipped += 1
                continue
            n_interfaces += 1
            # 细侧 = E 大（采样更密）；相等时取 rank 小的一侧
            if (pb["E"], -pb["rank"]) > (pa["E"], -pa["rank"]):
                fine, coarse = pb, pa
            else:
                fine, coarse = pa, pb

            Nc, Vc = coarse["N"], coarse["V2"]
            Nf, Vf = fine["N"], fine["V2"]

            # 公共参数上的位置偏差（Q4 曼哈顿距离）：跨拆分层级的拆分舍入量化
            q0 = int(np.searchsorted(Nc, lo_n, "left"))
            q1 = int(np.searchsorted(Nc, hi_n, "left"))
            if q1 <= q0:
                continue
            idxf = np.searchsorted(Nf, Nc[q0:q1 + 1], "left")
            okf = idxf < Nf.shape[0]
            common = np.zeros(idxf.shape[0], dtype=bool)
            common[okf] = Nf[idxf[okf]] == Nc[q0:q1 + 1][okf]
            if bool(common.any()):
                va = Vc[q0:q1 + 1][common]
                vb = Vf[idxf[common]]
                pair_a.append(va)
                pair_b.append(vb)
                dev = np.abs(vx[va] - vx[vb]) + np.abs(vy[va] - vy[vb])
                dev_sum += int(dev.sum())
                dev_max = max(dev_max, int(dev.max()))
                dev_n += int(dev.size)
                for d in np.unique(dev):
                    dev_hist[int(d)] = dev_hist.get(int(d), 0) + int((dev == d).sum())
            # 抬高幂次备选：E 每差 1，粗侧整片该方向采样翻倍
            d = int(fine["E"]) - int(coarse["E"])
            if d > 0:
                if coarse["side"] in ("u0", "u1"):
                    prev = raise_dv.get(coarse["rank"], 0)
                    if d > prev:
                        raise_dv[coarse["rank"]] = d
                else:
                    prev = raise_du.get(coarse["rank"], 0)
                    if d > prev:
                        raise_du[coarse["rank"]] = d

            for q in range(q0, q1):
                nq, nq1 = int(Nc[q]), int(Nc[q + 1])
                j0 = int(np.searchsorted(Nf, nq, "left"))
                j1 = int(np.searchsorted(Nf, nq1, "left"))
                apex = int(Vc[q])
                apex_next = int(Vc[q + 1])
                rail = Vf[j0:j1 + 1]
                # 两个端点是否逐位相同（拆分保端点 / M2.4 共享控制点）
                for ii, jj in ((apex, int(rail[0])), (apex_next, int(rail[-1]))):
                    dq = (abs(int(vx[ii]) - int(vx[jj])) +
                          abs(int(vy[ii]) - int(vy[jj])))
                    end_n += 1
                    if dq:
                        end_mismatch += 1
                    if dq > end_max:
                        end_max = dq
                if rail.size < 2:
                    continue
                n_coarse_segments += 1
                xa, ya = int(vx[apex]), int(vy[apex])
                # 扇心 + 细侧折线：三角形 (P, F_i, F_{i+1})，最后补 (P, F_last, C_q+1)
                for k in range(rail.size - 1):
                    ia = int(rail[k])
                    ib = int(rail[k + 1])
                    x1, y1 = int(vx[ia]), int(vy[ia])
                    x2, y2 = int(vx[ib]), int(vy[ib])
                    s_tri = (x1 - xa) * (y2 - ya) - (y1 - ya) * (x2 - xa)
                    if s_tri == 0:
                        n_degenerate += 1
                        continue
                    pin = ia + int(fine["inward"])
                    s_fine = ((x2 - x1) * (int(vy[pin]) - y1) -
                              (y2 - y1) * (int(vx[pin]) - x1))
                    if (s_tri > 0) != (s_fine > 0):
                        ia, ib = ib, ia
                    tri_apex.append(apex)
                    tri_a.append(ia)
                    tri_b.append(ib)
                    tri_patch.append(int(fine["orig"]))
                    tri_sub.append(int(fine["rank"]))
                    tri_local.append(int(k))
                # 末端角落：细侧最后一个点与下一个粗侧顶点之间
                ia = int(rail[-1])
                x1, y1 = int(vx[ia]), int(vy[ia])
                x2, y2 = int(vx[apex_next]), int(vy[apex_next])
                s_tri = (x1 - xa) * (y2 - ya) - (y1 - ya) * (x2 - xa)
                if s_tri != 0:
                    n_corner += 1
                    tri_apex.append(apex)
                    tri_a.append(ia)
                    tri_b.append(apex_next)
                    tri_patch.append(int(fine["orig"]))
                    tri_sub.append(int(fine["rank"]))
                    tri_local.append(int(rail.size - 1))
                else:
                    n_degenerate += 1

    n_tri = len(tri_apex)
    if n_tri:
        apex = np.asarray(tri_apex, dtype=np.int64)
        a = np.asarray(tri_a, dtype=np.int64)
        b = np.asarray(tri_b, dtype=np.int64)
        prep.q0 = np.concatenate([prep.q0, apex])
        prep.q1 = np.concatenate([prep.q1, a])
        prep.q2 = np.concatenate([prep.q2, b])
        prep.q3 = np.concatenate([prep.q3, apex])
        prep.qpatch = np.concatenate([prep.qpatch,
                                      np.asarray(tri_patch, dtype=np.int64)])
        prep.qsub = np.concatenate([prep.qsub,
                                    np.asarray(tri_sub, dtype=np.int64)])
        prep.qlocal = np.concatenate([prep.qlocal,
                                      np.asarray(tri_local, dtype=np.int64)])
        prep.qseam = np.concatenate([prep.qseam, np.ones(n_tri, dtype=bool)])
        prep.qpad = np.concatenate([prep.qpad, np.ones(n_tri, dtype=np.int64)])
        prep.n_quads = int(prep.q0.shape[0])

    # 备选方案（抬高内部幂次）的增量：按子片合并两个方向的所需幂次增量
    extra_v = 0
    extra_q = 0
    for rank, sub in enumerate(prep.subs):
        du = int(raise_du.get(rank, 0))
        dv = int(raise_dv.get(rank, 0))
        if du == 0 and dv == 0:
            continue
        cols = (1 << sub["ku"]) * (1 << du)
        rows = (1 << sub["kv"]) * (1 << dv)
        old_v = int(sub["nu1"]) * int(sub["nv1"])
        new_v = (cols + 1) * (rows + 1)
        old_q = (int(sub["nu1"]) - 1) * (int(sub["nv1"]) - 1)
        new_q = cols * rows
        extra_v += new_v - old_v
        extra_q += new_q - old_q

    stats = {
        "interfaces": int(n_interfaces),
        "pairs_skipped": int(n_pairs_skipped),
        "coarse_segments": int(n_coarse_segments),
        "triangles": int(n_tri),
        "degenerate": int(n_degenerate),
        "corner_triangles": int(n_corner),
        "nonmanifold_edges": int(nonmanifold),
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
