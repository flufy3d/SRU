"""M2.4f 沿原网格行列结构抽稀（离线工具，允许浮点）。

输入是 AI 生成头发网格自带的「梯子状发带」：三角配对成四边形后，沿对边追踪
得到 (W+1)×(L+1) 的规则顶点阵列；参数就是 (i/W, 纵向弧长比例)，不做法向/最近点
搜索，重叠的发带层之间不会互相吸附。每张条带再抽稀成 (w+1)×(l+1) 的纯四边控制
网格（直接从原顶点取子集），进入现有的模板/编译流程。

本模块只负责：配对、分解、参数化、抽稀、误差；全局贪心预算在 plan()。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import gridcage as gc
from .stencil import apply_stencils_float, build_stencils


# --------------------------------------------------------------------------- #
# 1) 三角配对成四边形
# --------------------------------------------------------------------------- #


def _score_pair(p, u, w, q, n1, n2):
    """p,u,q,w 是合并后的环；u-w 是共享边。返回 [0,1] 质量分。"""
    cop = 0.5 * (1.0 + float(np.dot(n1, n2)))       # 共面
    pts = np.asarray([p, u, q, w], dtype=np.float64)
    ang = 0.0
    for k in range(4):
        a = pts[(k - 1) % 4] - pts[k]
        b = pts[(k + 1) % 4] - pts[k]
        la = np.linalg.norm(a)
        lb = np.linalg.norm(b)
        if la < 1e-12 or lb < 1e-12:
            ang += 1.0
            continue
        c = abs(float(np.dot(a, b)) / (la * lb))
        ang += c                                   # 直角 -> 0
    right = 1.0 - ang / 4.0
    diag = float(np.linalg.norm(u - w))
    other = float(np.linalg.norm(p - q))
    bonus = 1.0 if diag >= 0.98 * other else 0.0
    return 0.45 * cop + 0.45 * right + 0.10 * bonus


@dataclass
class Ribbon:
    grid: np.ndarray                 # (L+1, W+1) 原顶点 id
    quads: np.ndarray                # (Q,4) 原顶点
    W: int
    L: int
    length: float
    width: float
    area: float

    def points(self, v):
        m = self.grid >= 0
        return np.asarray(v)[self.grid[m]]


def pair_quads(v: np.ndarray, t: np.ndarray, forbid=None):
    """贪心最大权配对（质量分从高到低，每个三角形只用一次）。

    forbid 是不许被配对消掉的边 (k,2)（折痕边）：公共边在其中的两个三角形不配成四边面。"""
    v = np.asarray(v, dtype=np.float64)
    t = np.asarray(t, dtype=np.int64).reshape(-1, 3)
    if t.shape[0] == 0:
        return np.zeros((0, 4), np.int64), t, {"quad_ratio": 0.0, "quads": 0}
    emap: Dict[Tuple[int, int], List[int]] = {}
    for ti, tri in enumerate(t):
        for k in range(3):
            a, b = int(tri[k]), int(tri[(k + 1) % 3])
            key = (a, b) if a < b else (b, a)
            emap.setdefault(key, []).append(ti)
    normals = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    ln = np.linalg.norm(normals, axis=1)
    ln[ln < 1e-18] = 1.0
    normals = normals / ln[:, None]
    banned = set()
    if forbid is not None and len(forbid):
        for x, y in np.asarray(forbid, dtype=np.int64).reshape(-1, 2).tolist():
            banned.add((x, y) if x < y else (y, x))
    cand = []
    for key, fl in emap.items():
        if len(fl) != 2 or key in banned:
            continue
        t1, t2 = fl
        u, w = key
        p = [int(x) for x in t[t1] if int(x) not in (u, w)]
        q = [int(x) for x in t[t2] if int(x) not in (u, w)]
        if not p or not q:
            continue
        score = _score_pair(v[p[0]], v[u], v[w], v[q[0]], normals[t1], normals[t2])
        cand.append((score, t1, t2, p[0], u, q[0], w))
    cand.sort(key=lambda x: -x[0])
    used = np.zeros(t.shape[0], dtype=bool)
    quads = []
    for score, t1, t2, p, u, q, w in cand:
        if used[t1] or used[t2]:
            continue
        used[t1] = used[t2] = True
        quads.append([p, u, q, w])
    quads = np.asarray(quads, dtype=np.int64) if quads else np.zeros((0, 4), np.int64)
    left = t[~used]
    qa = 0.0
    if quads.shape[0]:
        qa = 0.5 * float(np.linalg.norm(
            np.cross(v[quads[:, 2]] - v[quads[:, 0]],
                     v[quads[:, 3]] - v[quads[:, 1]]), axis=1).sum())
    at = float(gc.face_areas(v, t).sum())
    return quads, left, {
        "quads": int(quads.shape[0]), "leftover_tris": int(left.shape[0]),
        "quad_ratio": qa / max(at, 1e-30), "paired_tris": int(used.sum())}


def _quad_edge_len(v, f, k):
    return float(np.linalg.norm(v[f[(k + 1) % 4]] - v[f[k]]))


def trace_chains(v: np.ndarray, quads: np.ndarray):
    """把四边形网格拆成「1 格宽 × L 格长」的梯子链（沿长方向走）。

    这样不需要整数格点标注；每条链就是原网格的一列，天然保留行列结构与
    卷曲，也不会跨层吸附。W=1 表示横向 1 格，多列并排的条带会得到多条平行链。
    """
    v = np.asarray(v, dtype=np.float64)
    q = np.asarray(quads, dtype=np.int64)
    Q = q.shape[0]
    ef: Dict[Tuple[int, int], List[int]] = {}
    for fi, f in enumerate(q):
        for k in range(4):
            a, b = int(f[k]), int(f[(k + 1) % 4])
            key = (a, b) if a < b else (b, a)
            ef.setdefault(key, []).append(fi)

    def other(fi, a, b):
        key = (a, b) if a < b else (b, a)
        fl = ef.get(key, [])
        if len(fl) != 2:
            return None, None
        nj = fl[0] if fl[1] == fi else fl[1]
        if nj == fi:
            return None, None
        f = [int(x) for x in q[nj]]
        # 邻面里与共享边相对的边（下一道横档）
        ia, ib = f.index(a), f.index(b)
        e0 = (f[ia], f[(ia + 3) % 4]) if (ia + 3) % 4 != ib else (f[ib], f[(ib + 3) % 4])
        # 更稳的做法：取邻面两条不与共享边相交的边里、与当前行进方向最一致的一条
        cand = []
        for k in range(4):
            x, y = f[k], f[(k + 1) % 4]
            if x in (a, b) or y in (a, b):
                continue
            cand.append((x, y))
        if not cand:
            return None, None
        return nj, cand[0]

    used = np.zeros(Q, dtype=bool)
    chains = []
    for seed in range(Q):
        if used[seed]:
            continue
        f = [int(x) for x in q[seed]]
        # 选择跨越方向：两条对边中较短的那一对（横向），沿另一方向走
        pairs = [(0, 2), (1, 3)]
        best = None
        for ka, kb in pairs:
            la = _quad_edge_len(v, f, ka) + _quad_edge_len(v, f, kb)
            # 跨过 ka 边是否能找到邻居
            a, b = f[ka], f[(ka + 1) % 4]
            nj, nxt = other(seed, a, b)
            if nj is None:
                continue
            if best is None or la < best[0]:
                best = (la, ka, nj, nxt)
        if best is None:
            continue
        chain = [(seed, f)]
        used[seed] = True
        # 向前
        cur, nj, nxt = seed, best[2], best[3]
        guard = 0
        while nj is not None and not used[nj] and guard < Q:
            guard += 1
            used[nj] = True
            nf = [int(x) for x in q[nj]]
            chain.append((nj, nf))
            # 继续跨越本格远端的那条边
            nj2, nxt2 = other(nj, nxt[0], nxt[1])
            nj, nxt = nj2, nxt2
        # 向后
        back = []
        curq, curf = seed, f
        # 起始面的另一对边（与前进跨边相对）
        a0, b0 = None, None
        ka = best[1]
        # 后向穿越的是同一对边里的另一条
        kb = (ka + 2) % 4
        a0, b0 = curf[kb], curf[(kb + 1) % 4]
        nj, nxt = other(seed, a0, b0)
        guard = 0
        while nj is not None and not used[nj] and guard < Q:
            guard += 1
            used[nj] = True
            nf = [int(x) for x in q[nj]]
            back.append((nj, nf))
            nj, nxt = other(nj, nxt[0], nxt[1])
        chain = back[::-1] + chain
        chains.append(chain)
    return chains


def _chain_to_ribbon(v, chain):
    """链 -> 2 列顶点阵列。每格贡献两个「远端」顶点。"""
    rows = []
    prev = None
    for k, (fi, f) in enumerate(chain):
        if k == 0:
            # 头一格：取两条对边里较短的那一对作为「远端」
            pairs = [(0, 2), (1, 3)]
            best = None
            for ka, kb in pairs:
                la = _quad_edge_len(v, f, ka) + _quad_edge_len(v, f, kb)
                if best is None or la < best[0]:
                    best = (la, (ka, kb))
            (ka, kb) = best[1]
            pair = [f[ka], f[(ka + 1) % 4]]
        else:
            # 与上一格共享的边 + 对边
            shared = [x for x in f if x not in prev]
            # 本格的两个「远端」顶点是与共享边相对的边
            pair = None
            # 直接找不与 prev 两个顶点相邻的边
            cand = []
            for kk in range(4):
                x, y = f[kk], f[(kk + 1) % 4]
                if not set([x, y]) & set(prev):
                    cand.append((x, y))
            if cand:
                pair = list(cand[0])
        if pair is None:
            continue
        rows.append(pair)
        prev = f
    if len(rows) < 2:
        return None
    # 让两列顺序在相邻行之间保持一致（按距离配对）
    rows2 = [rows[0]]
    for r in rows[1:]:
        p = rows2[-1]
        if np.linalg.norm(v[r[0]] - v[p[0]]) + np.linalg.norm(v[r[1]] - v[p[1]]) <= \
           np.linalg.norm(v[r[1]] - v[p[0]]) + np.linalg.norm(v[r[0]] - v[p[1]]):
            rows2.append(r)
        else:
            rows2.append([r[1], r[0]])
    grid = np.asarray(rows2, dtype=np.int64)
    # 长度/宽度/面积
    col0 = np.asarray(v)[grid[:, 0]]
    col1 = np.asarray(v)[grid[:, 1]]
    length = float(np.linalg.norm(np.diff(col0, axis=0), axis=1).sum())
    width = float(np.linalg.norm(col1 - col0, axis=1).mean())
    p0 = np.asarray(v)[grid[:-1, 0]]
    p1 = np.asarray(v)[grid[1:, 0]]
    p2 = np.asarray(v)[grid[1:, 1]]
    p3 = np.asarray(v)[grid[:-1, 1]]
    area = 0.5 * float(np.linalg.norm(np.cross(p2 - p0, p3 - p1), axis=1).sum())
    return Ribbon(grid, np.zeros((0, 4), np.int64), 1, grid.shape[0] - 1,
                  length, width, abs(area))


def decompose(v: np.ndarray, t: np.ndarray, min_faces: int = 4):
    """三角形网格 -> 四边形 -> 平行梯子链。返回 (ribbons, v, leftover_t, stats)。"""
    v = np.asarray(v, dtype=np.float64)
    t = np.asarray(t, dtype=np.int64).reshape(-1, 3)
    quads, left, pstats = pair_quads(v, t)
    stats = {"quad_ratio": pstats["quad_ratio"], "paired_tris": pstats["paired_tris"],
             "quads": pstats["quads"], "leftover_tris": pstats["leftover_tris"],
             "ribbons": 0, "ribbon_faces": 0, "coverage": 0.0,
             "ribbon_area": 0.0, "fragment_area": 0.0}
    if quads.shape[0] == 0:
        return [], v, t, stats
    chains = trace_chains(v, quads)
    ribbons = []
    ribbon_area = 0.0
    for ch in chains:
        if len(ch) < 2:
            continue
        r = _chain_to_ribbon(v, ch)
        if r is not None:
            ribbons.append(r)
            ribbon_area += r.area
    all_area = float(gc.face_areas(v, t).sum())
    qa = 0.5 * float(np.linalg.norm(np.cross(v[quads[:, 2]] - v[quads[:, 0]],
                                           v[quads[:, 3]] - v[quads[:, 1]]), axis=1).sum())
    stats.update({"ribbons": len(ribbons), "ribbon_faces": int(quads.shape[0]),
                  "ribbon_area": ribbon_area, "fragment_area": max(all_area - ribbon_area, 0.0),
                  "coverage": min(ribbon_area / max(all_area, 1e-30), qa / max(all_area, 1e-30)),
                  "quad_area_ratio": qa / max(all_area, 1e-30)})
    return ribbons, v, left, stats

# --------------------------------------------------------------------------- #
# 3) 参数与抽稀
# --------------------------------------------------------------------------- #


def _row_param(v, grid):
    """纵向参数：每行所有列的累计弧长比例（对列取平均）。"""
    L = grid.shape[0] - 1
    acc = np.zeros(grid.shape[0])
    cnt = np.zeros(grid.shape[0])
    for i in range(grid.shape[1]):
        col = grid[:, i]
        if np.any(col < 0):
            continue
        p = np.asarray(v)[col]
        s = np.linalg.norm(np.diff(p, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(s)])
        acc += cum / max(cum[-1], 1e-12)
        cnt += 1
    if cnt.any():
        acc = acc / np.maximum(cnt, 1.0)
    else:
        acc = np.linspace(0, 1, grid.shape[0])
    return acc


def _row_curvature(v, grid):
    """每行的弯曲度（用于挑下一行加在哪里）。"""
    L = grid.shape[0] - 1
    out = np.zeros(L + 1)
    for j in range(1, L):
        for i in range(1, grid.shape[1] - 1):
            a, b, c = grid[j - 1, i], grid[j, i], grid[j + 1, i]
            if min(a, b, c) < 0:
                continue
            pa, pb, pc = np.asarray(v)[[a, b, c]]
            u = pb - pa
            w = pc - pb
            lu, lw = np.linalg.norm(u), np.linalg.norm(w)
            if lu < 1e-12 or lw < 1e-12:
                continue
            cos = np.clip(np.dot(u, w) / (lu * lw), -1, 1)
            out[j] = max(out[j], float(np.arccos(cos)))
    return out


def _pick_cols(W: int, w: int):
    if w <= 0:
        return [0, W]
    idx = np.linspace(0, W, w + 1)
    return sorted({int(round(x)) for x in idx})


def _fill_row(v, grid, j, cols):
    """取某行指定列的顶点；缺失时用同行最近有效点（再不行用列插值）。"""
    row = grid[j]
    out = []
    for i in cols:
        if row[i] >= 0:
            out.append(int(row[i]))
            continue
        cand = np.nonzero(row >= 0)[0]
        if cand.size:
            k = int(cand[np.argmin(np.abs(cand - i))])
            out.append(int(row[k]))
        else:
            col = grid[:, i]
            cand2 = np.nonzero(col >= 0)[0]
            out.append(int(col[cand2[0]]) if cand2.size else -1)
    return out


def cage_from_rows(v, r: Ribbon, w: int, rows: List[int]):
    """从条带网格抽出一张 (len(rows))×(w+1) 的纯四边控制网格。"""
    cols = _pick_cols(r.W, w)
    vids = [_fill_row(v, r.grid, j, cols) for j in rows]
    # 去掉整行塌成一点（发梢）的行，避免退化四边面
    keep = [0]
    for k in range(1, len(vids)):
        if len(set(vids[k])) >= 2:
            keep.append(k)
    vids = [vids[k] for k in keep]
    if len(vids) < 2 or len(cols) < 2:
        return None, None
    out_v = []
    remap = []
    for row in vids:
        rr = []
        for vid in row:
            rr.append(len(out_v))
            out_v.append(np.asarray(v)[vid])
        remap.append(rr)
    q = []
    for j in range(len(remap) - 1):
        for i in range(len(cols) - 1):
            q.append([remap[j][i], remap[j][i + 1],
                      remap[j + 1][i + 1], remap[j + 1][i]])
    q = np.asarray(q, dtype=np.int64)
    # 去掉顶点重复的四边面（极端缺口）
    good = np.array([len(set(map(int, row))) == 4 for row in q], dtype=bool)
    q = q[good]
    if q.shape[0] == 0:
        return None, None
    return np.asarray(out_v, dtype=np.float64), q


def ribbon_error(v, r: Ribbon, w: int, rows: List[int], n: int = 5):
    """抽稀笼的 Bézier 曲面到原条带顶点的最大/95 分位距离（mm）。"""
    cv, cq = cage_from_rows(v, r, w, rows)
    if cv is None:
        return {"max_mm": float("inf"), "p95_mm": float("inf"), "median_mm": float("inf")}
    try:
        st = build_stencils(cv, cq)
    except Exception:
        return {"max_mm": float("inf"), "p95_mm": float("inf"), "median_mm": float("inf")}
    from scipy.spatial import cKDTree

    from .fit import build_M

    M, _ = build_M(st, n_samples=n)
    sp = np.asarray(M @ cv, dtype=np.float64)
    src = r.points(v)
    if sp.shape[0] == 0 or src.shape[0] == 0:
        return {"max_mm": float("inf"), "p95_mm": float("inf"), "median_mm": float("inf")}
    d, _ = cKDTree(sp).query(src, k=1)
    return {"max_mm": float(d.max() * 1000.0),
            "p95_mm": float(np.percentile(d, 95) * 1000.0),
            "median_mm": float(np.median(d) * 1000.0)}


def min_config(r: Ribbon):
    """最小配置：宽度 1 或 2 列，纵向 3 行（条带太短就 2 行）。"""
    w = 1 if r.W <= 2 else 2
    rows = [0, r.L] if r.L < 2 else [0, max(1, r.L // 2), r.L]
    return w, rows


def next_rows(v, r: Ribbon, w: int, rows: List[int], k: int = 3):
    """候选：在每个间隙插入曲率最大的一行。"""
    cur = _row_curvature(v, r.grid)
    cand = []
    for a, b in zip(rows[:-1], rows[1:]):
        if b - a <= 1:
            continue
        js = np.arange(a + 1, b)
        if js.size == 0:
            continue
        # 曲率优先，其次取中点
        j = int(js[np.argmax(cur[js])])
        cand.append((a, b, j))
    cand.sort(key=lambda x: -cur[x[2]])
    return [j for _, _, j in cand[:k]]


def fit_ribbon_plan(component_v, component_t, weight=1.0):
    """为单个分量生成条带列表与初始最小配置。"""
    ribbons, _, _, stats = decompose(component_v, component_t)
    out = []
    for r in ribbons:
        w, rows = min_config(r)
        err = ribbon_error(component_v, r, w, rows)
        out.append({"ribbon": r, "w": w, "rows": rows, "err": err,
                    "weight": float(weight)})
    return out, stats


# --------------------------------------------------------------------------- #
# 4) 链 -> 发带（并查集合并），参数 (s,t) 与模板曲面最小二乘拟合
# --------------------------------------------------------------------------- #


def _chain_grids(v, chains):
    out = []
    for ch in chains:
        r = _chain_to_ribbon(v, ch)
        if r is not None and r.grid.shape[0] >= 2:
            out.append(r)
    return out


def merge_chains(ribs: List[Ribbon], min_share: float = 0.5):
    """并排共享一串顶点的链并成一条发带。返回 [[Ribbon,...], ...]"""
    n = len(ribs)
    if n == 0:
        return []
    # 用「沿长度方向的共享边」判并排，避免多条链只在发根共享一个顶点就被并成一团
    edges = []
    for r in ribs:
        e = set()
        for c in (0, 1):
            col = r.grid[:, c]
            for a, b in zip(col[:-1], col[1:]):
                e.add((int(a), int(b)) if a < b else (int(b), int(a)))
        edges.append(e)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(n):
        for j in range(i + 1, n):
            inter = len(edges[i] & edges[j])
            if inter >= max(2, int(min_share * min(len(edges[i]), len(edges[j])))):
                ra, rb = find(i), find(j)
                if ra != rb:
                    parent[rb] = ra
    groups: Dict[int, List[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return [[ribs[i] for i in g] for g in groups.values()]


def _order_group(v, group: List[Ribbon]):
    """把一组并排链排成路径并统一方向（t=0 在发根）。返回 [(rib, side)]。

    side=0 表示网格第 0 列是「左」边线；side=1 表示第 1 列是左边线。
    """
    n = len(group)
    if n == 1:
        r = group[0]
        # 方向：行 0 的一端取 y 更大（靠近头顶）为发根
        a = np.asarray(v)[r.grid[0]].mean(axis=0)
        b = np.asarray(v)[r.grid[-1]].mean(axis=0)
        if b[1] > a[1]:
            r.grid = r.grid[::-1]
        return [(r, 0)]
    # 邻接（共享顶点数）
    sets = [set(r.grid.reshape(-1).tolist()) for r in group]
    adj = [[] for _ in group]
    for i in range(n):
        for j in range(i + 1, n):
            if len(sets[i] & sets[j]) >= 2:
                adj[i].append(j)
                adj[j].append(i)
    deg = [len(a) for a in adj]
    start = int(np.argmin(deg)) if min(deg) <= 1 else 0
    order = []
    seen = set()
    stack = [start]
    while stack:
        i = stack.pop()
        if i in seen:
            continue
        seen.add(i)
        order.append(i)
        for j in sorted(adj[i], key=lambda x: deg[x]):
            if j not in seen:
                stack.append(j)
    for i in range(n):
        if i not in seen:
            order.append(i)
    # 方向统一
    for i in order:
        r = group[i]
        a = np.asarray(v)[r.grid[0]].mean(axis=0)
        b = np.asarray(v)[r.grid[-1]].mean(axis=0)
        if b[1] > a[1]:
            r.grid = r.grid[::-1]
    # 每一列选哪一侧与前一列共享
    out = [(group[order[0]], 0)]
    prev = group[order[0]]
    prev_side = 0
    for i in order[1:]:
        r = group[i]
        prev_shared = set(prev.grid[:, prev_side].tolist())
        left = 0 if len(prev_shared & set(r.grid[:, 0].tolist())) >= \
            len(prev_shared & set(r.grid[:, 1].tolist())) else 1
        out.append((r, left))
        prev = r
        prev_side = left
    return out


def ribbon_params(v, group: List[Ribbon]):
    """一组并排链 -> {vid: (s,t)}，t 用链中心线累计弧长比例。"""
    order = _order_group(v, group)
    W = len(order)
    st_sum: Dict[int, List[float]] = {}

    def add(vid, s, t):
        a = st_sum.setdefault(int(vid), [0.0, 0.0, 0.0])
        a[0] += s
        a[1] += t
        a[2] += 1.0

    for k, (r, side) in enumerate(order):
        p = np.asarray(v)[r.grid]
        mid = 0.5 * (p[:, 0] + p[:, 1])
        seg = np.linalg.norm(np.diff(mid, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        t = cum / max(cum[-1], 1e-12)
        left = side
        right = 1 - side
        for j in range(r.grid.shape[0]):
            add(r.grid[j, left], k / W, t[j])
            add(r.grid[j, right], (k + 1) / W, t[j])
    return {vid: (a[0] / a[2], a[1] / a[2]) for vid, a in st_sum.items()}, W


def _initial_control(v, params, w, l):
    src = np.asarray([[params[vid][0], params[vid][1]] for vid in params])
    pts = np.asarray([v[vid] for vid in params])
    out = np.zeros(((l + 1) * (w + 1), 3))
    for j in range(l + 1):
        for i in range(w + 1):
            q = np.array([i / w, j / l])
            d = np.sum((src - q[None, :]) ** 2, axis=1)
            k = int(np.argmin(d))
            out[j * (w + 1) + i] = pts[k]
    return out


def _control_quads(w, l):
    q = []
    for j in range(l):
        for i in range(w):
            a = j * (w + 1) + i
            q.append([a, a + 1, a + w + 2, a + w + 1])
    return np.asarray(q, dtype=np.int64)


def _B16(u, v_):
    s = 1.0 - u
    bu = np.array([s ** 3, 3 * u * s ** 2, 3 * u * u * s, u ** 3])
    s2 = 1.0 - v_
    bv = np.array([s2 ** 3, 3 * v_ * s2 ** 2, 3 * v_ * v_ * s2, v_ ** 3])
    return np.outer(bv, bu).reshape(-1)


def fit_ribbon_surface(v, params, w, l, reg: float = 2e-4, iters: int = 1):
    """模板曲面（规则控制网格）在 (s,t) 处对原顶点的最小二乘拟合。

    返回值 (P (l+1)(w+1)×3, quads, err dict)。系数矩阵由 build_stencils 的
    行模板给出，所以拟合目标就是将来金模型渲染的同一条曲面。
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    from .fit import patch_A

    P0 = _initial_control(v, params, w, l)
    q = _control_quads(w, l)
    st = build_stencils(P0, q)
    rows, cols, vals = [], [], []
    targets = []
    ids = list(params.keys())
    for ri, vid in enumerate(ids):
        s, t = params[vid]
        u = min(max(s * w, 0.0), w - 1e-9)
        vv = min(max(t * l, 0.0), l - 1e-9)
        i = int(np.floor(u))
        j = int(np.floor(vv))
        uu = u - i
        vv2 = vv - j
        p = j * w + i
        A, neigh = patch_A(st, p)
        B = _B16(uu, vv2)
        coef = B @ A
        for k, c in enumerate(coef):
            if abs(c) > 1e-12:
                rows.append(ri)
                cols.append(int(neigh[k]))
                vals.append(float(c))
        targets.append(np.asarray(v)[vid])
    targets = np.asarray(targets)
    n = len(ids)
    K = P0.shape[0]
    M = coo_matrix((vals, (rows, cols)), shape=(n, K)).tocsr()
    MtM = (M.T @ M).toarray() + reg * np.eye(K)
    MtX = np.asarray(M.T @ targets)
    lamP = reg * P0
    P = np.linalg.solve(MtM, MtX + lamP)
    pred = np.asarray(M @ P)
    d = np.linalg.norm(pred - targets, axis=1) * 1000.0
    err = {"p95_mm": float(np.percentile(d, 95)), "max_mm": float(d.max()),
           "median_mm": float(np.median(d)), "samples": int(n),
           "control_points": int(K)}
    return P, q, err


def build_ribbon_cage(v, t, w: int = 1, l: int = 8, min_coverage: float = 0.6,
                      min_share: float = 0.5):
    """一个连通分量 -> 若干条发带笼。返回 (cages, stats)。

    cages: [{"vertices","quads","params","err","W","chains","area"}]
    """
    ribbons, _, _, st = decompose(v, t)
    if not ribbons:
        return [], {"coverage": 0.0, "ribbons": 0, "fallback": True, **st}
    groups = merge_chains(ribbons, min_share=min_share)
    # 宽发带限制在 4 列以内：超过的按已排序的链路径切成多条，避免把折返的
    # 两层发带并成一条 W=17 的「扇子」（拟合会在层间拉出 20–100 mm 的曲面）。
    split_groups = []
    for g in groups:
        if len(g) <= 4:
            split_groups.append(g)
            continue
        ordered = [r for r, _ in _order_group(v, g)]
        for k in range(0, len(ordered), 4):
            split_groups.append(ordered[k:k + 4])
    cages = []
    for g in split_groups:
        if not g:
            continue
        params, W = ribbon_params(v, g)
        if W < 1 or len(params) < 6:
            continue
        P, q, err = fit_ribbon_surface(v, params, w, l)
        cages.append({"vertices": P, "quads": q, "params": params, "err": err,
                      "W": W, "chains": len(g),
                      "area": float(sum(r.area for r in g))})
    cov = sum(c["area"] for c in cages) / max(float(gc.face_areas(v, t).sum()), 1e-30)
    return cages, {"coverage": float(min(cov, st["coverage"])), "ribbons": len(cages),
                   "groups": len(groups), "fallback": bool(cov < min_coverage), **st}
