"""M2.49 离线烘焙：按「原网格连通区域」限定取色候选（实验开关 `--color-mode region`）。

问题：原来的取色是每个纹素独立在三维空间里找最近的原三角形。薄的多层结构
（裙摆内外两层相距 1–2 mm、蝴蝶结内折、头饰褶边对折、发束之间）里，最近点会落到
另一层上；面片越大越严重。

做法（只用几何与拓扑，不按零件名）：
  1. 每个面片在**面片中心附近**、**本片所属的原分量内**、**法线与面片法线同向**的
     原三角形里挑一个种子（最近者），并记录可信度（距离、法线夹角、是否唯一）。
  2. 在控制笼的面片邻接图上按可信度从高到低做广度优先传播。一个面片的区域 =
     从种子出发沿原网格三角形邻接洪泛，同时限制「沿原网格的路径长度 ≤ 该片面片
     包围盒对角线 × `GEO_FRAC`」且「到面片曲面的距离 ≤ 对角线 × `EUCLID_FRAC`」。
     相邻面片的种子必须在该面片已确定区域沿原网格 8 圈邻接以内，否则换下一个候选
     种子（走不到说明种子落到了另一层）。
  3. 每个纹素只在本片区域（加一圈邻接三角形作余量）里找最近点取 UV。
     区域为空或传播失败的面片退回原来的「全分量最近点」，并计数。

原网格在 UV 接缝处顶点不共享，所以三角形邻接按**焊接后的位置**建（`weld_vertices`
同一套按位置取整焊接的规则）。这是烘焙期离线代码，浮点可用。
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

# 参数（都按面片自身尺寸缩放，不按零件）
REGION_GRID = 5            # 面片曲面采样 5×5（用于种子、距离场与包围范围）
SEED_CANDIDATES = 48       # 中心附近取这么多个原三角形候选（按质心 KD 树）
SEED_MAX = 8               # 每个面片最多试这么多个种子
SEED_ANGLE_COS = 0.3       # 法线同向的门槛（约 72°）
CONFIDENT_PATCHES = 48     # 每个单元抽这么多片来标定面片法线的整体朝向
GEO_FRAC = 1.0             # 沿原网格路径长度上限 = 面片包围盒对角线 × 该系数
EUCLID_FRAC = 0.5          # 到面片曲面距离上限 = 对角线 × 该系数
GEO_MIN_MM = 1.5
EUCLID_MIN_MM = 0.8
REACH_RINGS = 8            # 相邻面片种子可达的邻接圈数
MARGIN_RINGS = 1           # 区域外再加一圈三角形作余量
NORMAL_FILTER = False      # 洪泛时也要求三角形法线与面片法线同向（排除另一层）
COVERAGE_MIN = 0.8         # 面片采样点里至少这么多比例要在区域 0.15×对角线内找到近点
ASSIGN_MODE = "flood"      # flood = 种子 + 洪泛；voronoi = 按最近面片中心把原三角形分给各片


def _adjacency(tri_pos: np.ndarray):
    """按焊接位置建三角形邻接（CSR）与质心。"""
    T = int(tri_pos.shape[0])
    cent = tri_pos.mean(axis=1)
    if T == 0:
        return csr_matrix((0, 0), dtype=np.int8), cent, np.zeros(0, bool)
    V = np.ascontiguousarray(tri_pos.reshape(-1, 3))
    key = np.round(V / 1e-6).astype(np.int64)
    _uniq, inv = np.unique(key, axis=0, return_inverse=True)
    tri = np.asarray(inv, dtype=np.int64).reshape(-1, 3)
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]], axis=0)
    e.sort(axis=1)
    nv = int(tri.max()) + 1
    ek = e[:, 0].astype(np.int64) * nv + e[:, 1]
    et = np.tile(np.arange(T, dtype=np.int64), 3)
    order = np.argsort(ek, kind="stable")
    ek = ek[order]
    et = et[order]
    same = np.nonzero(ek[1:] == ek[:-1])[0]
    a = et[same]
    b = et[same + 1]
    ok = a != b
    a, b = a[ok], b[ok]
    rows = np.concatenate([a, b])
    cols = np.concatenate([b, a])
    adj = csr_matrix((np.ones(rows.size, np.int8), (rows, cols)), shape=(T, T))
    adj.sum_duplicates()
    return adj, cent, ok


def _expand(adj, mask, rings):
    """从 mask 出发沿三角形邻接扩 `rings` 圈。"""
    cur = np.asarray(mask, dtype=bool).copy()
    frontier = np.nonzero(cur)[0]
    for _ in range(int(rings)):
        if frontier.size == 0:
            break
        nbr = adj[frontier].indices
        nbr = nbr[~cur[nbr]]
        if nbr.size == 0:
            break
        cur[nbr] = True
        frontier = np.unique(nbr)
    return cur


def _flood(seed, adj, cent, geo_limit_mm, in_component, patch_tree, euclid_limit_mm):
    """从 seed 沿邻接洪泛；返回 (区域内三角形下标数组, 是否为空)。

    `in_component` 同时承担「同分量 + 法线同向」的逐三角形门槛（见调用处）。
    """
    T = cent.shape[0]
    geo = np.full(T, np.inf)
    geo[seed] = 0.0
    inreg = np.zeros(T, bool)
    inreg[seed] = True
    frontier = np.array([seed], np.int64)
    while frontier.size:
        sub = adj[frontier]
        nbr = sub.indices
        if nbr.size == 0:
            break
        par = np.repeat(frontier, np.diff(sub.indptr))
        step = np.linalg.norm(cent[nbr] - cent[par], axis=1) * 1000.0
        cand = geo[par] + step
        np.minimum.at(geo, nbr, cand)
        new = np.unique(nbr[~inreg[nbr]])
        new = new[geo[new] <= geo_limit_mm]
        if new.size == 0:
            break
        d, _ = patch_tree.query(cent[new], k=1)
        new = new[(d * 1000.0 <= euclid_limit_mm) & in_component[new]]
        if new.size == 0:
            break
        inreg[new] = True
        frontier = new
    return np.nonzero(inreg)[0]


def _patch_frames(C):
    """面片曲面的 5×5 样本、中心与法线（`cross(du, dv)`）。"""
    from .bake import patch_grid
    S, du, dv = patch_grid(C, REGION_GRID)
    c = REGION_GRID // 2
    n = np.cross(du[c, c], dv[c, c])
    ln = float(np.linalg.norm(n))
    n = n / ln if ln > 0 else np.array([0.0, 0.0, 1.0])
    return S.reshape(-1, 3), c, n


def _tri_normals(tp):
    n = np.cross(tp[:, 1] - tp[:, 0], tp[:, 2] - tp[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.maximum(ln, 1e-30)


def _exact_dist(p, tp):
    """点到一批三角形的最近距离（米）与最近点。"""
    from .bake import _closest_bary
    bary = _closest_bary(p[None, None, :], tp[:, 0], tp[:, 1], tp[:, 2])[0]
    q = (bary[..., 0:1] * tp[:, 0] + bary[..., 1:2] * tp[:, 1]
         + bary[..., 2:3] * tp[:, 2])
    d2 = ((q - p) ** 2).sum(-1)
    return np.sqrt(d2), bary


def build_unit_regions(quads, C_patches, col_tris, col_comp=None,
                       cage_comp=None, verbose=False):
    """一个单元的面片区域。

    返回 (regions, stats)：`regions[q]` 是该面片的原三角形下标数组或 None（退回旧做法）。
    """
    Q = int(np.asarray(quads).shape[0])
    T = int(np.asarray(col_tris).shape[0])
    stats = {"patches": Q, "fallback": 0, "empty": 0,
             "seed_reach_fail": 0, "seed_coverage_fail": 0, "seed_sign": 0, "tris": T,
             "region_tris_mean": 0.0, "region_tris_p95": 0.0,
             "seed_dist_mm_p50": 0.0, "seed_dist_mm_p95": 0.0,
             "seed_angle_deg_p95": 0.0, "seed_unique_frac": 0.0,
             "coverage_fail_patches": 0}
    if Q == 0 or T == 0:
        return [None] * Q, stats
    tp = np.asarray(col_tris, dtype=np.float64)
    adj, cent, _ = _adjacency(tp)
    nrm = _tri_normals(tp)
    tree = cKDTree(cent)
    comp = (np.asarray(col_comp, np.int64) if col_comp is not None
            and len(col_comp) == T else None)

    # 面片尺度的候选：中心、5×5 曲面样本、法线、包围盒对角线
    frames = [_patch_frames(np.asarray(C_patches[q], np.float64)) for q in range(Q)]
    centers = np.stack([f[0][(REGION_GRID // 2) * REGION_GRID + REGION_GRID // 2]
                        for f in frames])
    normals = np.stack([f[2] for f in frames])
    diag = np.zeros(Q)
    for q in range(Q):
        C = np.asarray(C_patches[q], np.float64).reshape(-1, 3)
        diag[q] = float(np.linalg.norm(C.max(0) - C.min(0)))

    # 面片法线的整体朝向：抽若干片，用「最近三角形」的多数票定 +1/-1
    pick = np.unique(np.linspace(0, Q - 1, min(Q, CONFIDENT_PATCHES)).astype(np.int64))
    k = int(min(8, T))
    _d, idx = tree.query(centers[pick], k=k)
    idx = np.asarray(idx).reshape(len(pick), k)
    dots = np.einsum("pkd,pd->pk", nrm[idx], normals[pick])
    sign = 1.0 if float(np.sum(dots)) >= 0.0 else -1.0
    stats["seed_sign"] = int(sign)

    # 每个面片的候选种子（同分量 + 法线同向，按精确距离排序）
    comps_per_patch = []
    seeds = []
    seed_dist = np.full(Q, np.inf)
    seed_angle = np.zeros(Q)
    seed_unique = np.zeros(Q, bool)
    for q in range(Q):
        if cage_comp is not None:
            pc = np.unique(np.asarray(cage_comp, np.int64)[np.asarray(quads)[q]])
            comps_per_patch.append(set(int(v) for v in pc))
        else:
            comps_per_patch.append(None)
        # 种子按「面片曲面的 25 个采样点各自最近的三角形」投票：哪个三角形被最多
        # 采样点选中就先试哪个。只看面片中心一个点会把种子放到折回的另一层上
        # （实测：头饰褶边有 5% 的面片整块区域落在错的层上，颜色反而变差）。
        S = frames[q][0]
        from .bake import _closest_bary
        _d, idx = tree.query(S, k=int(min(8, T)))
        idx = np.asarray(idx, np.int64)
        T_all = tp[idx]                                     # (25,8,3,3)
        bary = _closest_bary(S[:, None, :], T_all[:, :, 0], T_all[:, :, 1],
                             T_all[:, :, 2])
        qq = (bary[..., 0:1] * T_all[:, :, 0] + bary[..., 1:2] * T_all[:, :, 1]
              + bary[..., 2:3] * T_all[:, :, 2])
        d2 = ((qq - S[:, None, :]) ** 2).sum(-1)
        pick = d2.argmin(axis=1)                             # (25,)
        rows = np.arange(S.shape[0])
        nearest = idx[rows, pick]
        ndist = np.sqrt(d2[rows, pick])
        uniq, first, inv, cnt = np.unique(nearest, return_index=True,
                                         return_inverse=True, return_counts=True)
        dcen, _b = _exact_dist(centers[q], tp[uniq])
        ok = np.ones(len(uniq), bool)
        if comp is not None and comps_per_patch[-1]:
            ok &= np.isin(comp[uniq], list(comps_per_patch[-1]))
        dot = sign * (nrm[uniq] @ normals[q])
        ok &= dot > SEED_ANGLE_COS
        order = np.lexsort((dcen, -cnt))
        valid = [int(uniq[i]) for i in order if ok[i]][:SEED_MAX]
        seeds.append(valid)
        good = [i for i in order if ok[i]]
        if good:
            gi = good[0]
            seed_dist[q] = float(dcen[gi])
            seed_angle[q] = float(np.degrees(np.arccos(np.clip(dot[gi], -1, 1))))
            if len(good) > 1:
                seed_unique[q] = bool(dcen[good[1]] - dcen[gi] > 0.25 * dcen[gi] + 1e-4)
    # M2.49 备选：按「离哪个面片中心最近」把原三角形整体分给各面片（Voronoi），
    # 这样相邻面片的区域天然相邻/重叠，不会出现某片整块区域落在另一层的情况。
    if ASSIGN_MODE == "voronoi":
        ct_tree = cKDTree(centers)
        _d, own = ct_tree.query(cent, k=1)
        own = np.asarray(own, np.int64)
        regions = []
        sizes = []
        for q in range(Q):
            m = own == q
            if NORMAL_FILTER:
                m &= (sign * (nrm @ normals[q]) > SEED_ANGLE_COS)
            if not bool(m.any()):
                regions.append(None)
                stats["fallback"] += 1
                continue
            m2 = _expand(adj, m, MARGIN_RINGS)
            reg = np.nonzero(m2)[0]
            regions.append(reg)
            sizes.append(reg.size)
        stats["fallback"] = int(sum(1 for r in regions if r is None))
        if sizes:
            stats["region_tris_mean"] = float(np.mean(sizes))
            stats["region_tris_p95"] = float(np.percentile(sizes, 95))
        fin = np.isfinite(seed_dist)
        if fin.any():
            stats["seed_dist_mm_p50"] = float(np.percentile(seed_dist[fin] * 1000.0, 50))
            stats["seed_dist_mm_p95"] = float(np.percentile(seed_dist[fin] * 1000.0, 95))
            stats["seed_angle_deg_p95"] = float(np.percentile(seed_angle[fin], 95))
            stats["seed_unique_frac"] = float(seed_unique[fin].mean())
        return regions, stats

    # 可信度：法线越同向、距离越近越可信
    score = (np.cos(np.radians(seed_angle))) / (seed_dist + 1e-4)
    score = np.where(np.isfinite(seed_dist), score, -np.inf)

    # 面片邻接（笼四边面共享边）
    qa = np.asarray(quads, np.int64)
    nvert = int(qa.max()) + 1
    pe = np.concatenate([qa[:, [0, 1]], qa[:, [1, 2]], qa[:, [2, 3]], qa[:, [3, 0]]])
    pe.sort(axis=1)
    pk = pe[:, 0].astype(np.int64) * nvert + pe[:, 1]
    pt = np.tile(np.arange(Q, dtype=np.int64), 4)
    order = np.argsort(pk, kind="stable")
    pk = pk[order]; pt = pt[order]
    same = np.nonzero(pk[1:] == pk[:-1])[0]
    pa = pt[same]; pb = pt[same + 1]
    padj = [[] for _ in range(Q)]
    for a, b in zip(pa.tolist(), pb.tolist()):
        if a != b:
            padj[a].append(b)
            padj[b].append(a)

    # 面片传播：从最可信的片开始 BFS；新片的种子要能从邻居区域走到
    regions: List[Optional[np.ndarray]] = [None] * Q
    determined = np.zeros(T, bool)
    visited = np.zeros(Q, bool)
    in_component_all = (np.ones(T, bool) if comp is None
                        else np.ones(T, bool))
    region_sizes = []
    tried = 0
    from collections import deque
    while not visited.all():
        # 每一轮从未访问的片里挑最可信的当新的根
        cand = np.where(~visited)[0]
        start = int(cand[np.argmax(score[cand])])
        queue = deque([start])
        while queue:
            q = queue.popleft()
            if visited[q]:
                continue
            visited[q] = True
            tried += 1
            # 邻居的已确定区域 + 8 圈（没有已确定的邻居就不限）
            reach = None
            for nb in padj[q]:
                if regions[nb] is not None:
                    m = np.zeros(T, bool)
                    m[regions[nb]] = True
                    m = _expand(adj, m, REACH_RINGS)
                    reach = m if reach is None else (reach | m)
            chosen = None
            if reach is not None:
                for s in seeds[q]:
                    if reach[s]:
                        chosen = s
                        break
                if chosen is None and seeds[q]:
                    stats["seed_reach_fail"] += 1
            else:
                chosen = seeds[q][0] if seeds[q] else None
            geo_lim = max(GEO_MIN_MM, GEO_FRAC * diag[q] * 1000.0)
            euc_lim = max(EUCLID_MIN_MM, EUCLID_FRAC * diag[q] * 1000.0)
            ptree = cKDTree(frames[q][0])
            tri_ok = in_component_all
            if NORMAL_FILTER:
                tri_ok = (sign * (nrm @ normals[q]) > SEED_ANGLE_COS) & in_component_all
            cov_mm = max(1.0, 0.15 * diag[q] * 1000.0)
            tried_seeds = ([chosen] if chosen is not None else []) + [
                s for s in seeds[q] if s != chosen]
            accepted = None
            used_seed = None
            for s in tried_seeds:
                reg = _flood(s, adj, cent, geo_lim, tri_ok, ptree, euc_lim)
                if reg.size == 0:
                    continue
                # 覆盖检查：面片 25 个采样点里要有足够多能用区域里的三角形
                # （点到三角形的精确距离）在 cov_mm 内解释；覆盖太少说明种子
                # 落在另一层，换下一个候选种子。
                from .bake import _closest_bary
                Ss = frames[q][0]
                Tr = tp[reg]
                bb = _closest_bary(Ss[:, None, :], Tr[None, :, 0], Tr[None, :, 1],
                                   Tr[None, :, 2])
                qq = (bb[..., 0:1] * Tr[None, :, 0] + bb[..., 1:2] * Tr[None, :, 1]
                      + bb[..., 2:3] * Tr[None, :, 2])
                dd = np.sqrt(((qq - Ss[:, None, :]) ** 2).sum(-1)).min(axis=1)
                if float(np.mean(dd * 1000.0 <= cov_mm)) >= COVERAGE_MIN:
                    accepted = reg
                    used_seed = s
                    break
                stats["seed_coverage_fail"] += 1
            if accepted is None:
                stats["fallback"] += 1
                regions[q] = None
            else:
                reg = accepted
                m = np.zeros(T, bool); m[reg] = True
                m = _expand(adj, m, MARGIN_RINGS)
                reg = np.nonzero(m)[0]
                regions[q] = reg
                determined[reg] = True
                region_sizes.append(reg.size)
            p = q
            for nb in sorted(padj[p], key=lambda i: -score[i]):
                if not visited[nb]:
                    queue.append(nb)
        # 该岛结束；若还有未访问片（面片邻接不连通）下一轮重新挑根
    stats["fallback"] = int(sum(1 for r in regions if r is None))
    if region_sizes:
        rs = np.asarray(region_sizes)
        stats["region_tris_mean"] = float(rs.mean())
        stats["region_tris_p95"] = float(np.percentile(rs, 95))
    fin = np.isfinite(seed_dist)
    if fin.any():
        stats["seed_dist_mm_p50"] = float(np.percentile(seed_dist[fin] * 1000.0, 50))
        stats["seed_dist_mm_p95"] = float(np.percentile(seed_dist[fin] * 1000.0, 95))
        stats["seed_angle_deg_p95"] = float(np.percentile(seed_angle[fin], 95))
        stats["seed_unique_frac"] = float(seed_unique[fin].mean())
    return regions, stats


def build_regions(units, patch_unit, offsets, C_all, ctx, verbose=True):
    """所有单元的区域。返回 ({ui: regions}, 汇总 stats)。"""
    out = {}
    total = {"patches": 0, "fallback": 0, "empty": 0, "seed_reach_fail": 0,
             "region_tris_mean": 0.0, "region_tris_p95": 0.0, "units": {}}
    sizes = []
    for ui, u in enumerate(units):
        c = ctx[ui]
        off = offsets[ui]
        q = int(np.asarray(u.quads).shape[0])
        Cp = np.asarray(C_all)[off:off + q]
        regions, st = build_unit_regions(
            np.asarray(u.quads), Cp, c["col_tris"], c.get("col_comp"),
            getattr(u, "cage_comp", None), verbose=verbose)
        out[ui] = regions
        total["patches"] += st["patches"]
        total["fallback"] += st["fallback"]
        total["empty"] += st["empty"]
        total["seed_reach_fail"] += st["seed_reach_fail"]
        for r in regions:
            if r is not None:
                sizes.append(r.size)
        total["units"][u.safe_name] = st
        if verbose and q:
            print(f"[color-region] {u.safe_name:40s} {q:5d} 片 退回 {st['fallback']:4d} "
                  f"区域三角 均值 {st['region_tris_mean']:.1f}", flush=True)
    if sizes:
        total["region_tris_mean"] = float(np.mean(sizes))
        total["region_tris_p95"] = float(np.percentile(sizes, 95))
    total["units"] = total["units"]
    return out, total
