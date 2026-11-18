#!/usr/bin/env python
"""M2.60 纯四边形网格的弦收缩 / 局部收缩工具（Spot 自适应密度建笼用）。

为什么要自己写一份：M2.57/M2.59 的结论是「片数够了，但密度是均匀的」——
`quadsimp`（三角配对 + 弦收缩）在三角网格上 393 点停住，QuadriFlow 按面积均匀铺格子。
本轮要回答：**输入本来就是规则四边形网格时，弦收缩能走多低、布局能不能保住**，
并且要在规则网格上做**区域性的密度变化**（身体疏、角/耳/蹄密）。

本模块只做四边形网格上的几何/拓扑运算，自包含（不依赖 `quadsimp` 的内部函数，
这样即使 `sru/asset/` 正在被别的里程碑改动也不会被拖住）：

1. 弦追踪：从一个面的一条边穿到对边，直到回到起点（闭弦）或撞到边界。
2. 整条弦收缩（与 `sru/asset/quadsimp.py::simplify` 同一套 QEM 代价与拒绝规则：
   合并组的均方根曲面偏差、法线不翻（点积 ≥ 0.2）、欧拉示性数不变、
   非流形边不增加、弦外的面不得退化）。
3. **局部收缩**（局部的弦段）：只收缩一条弦上代价低的一截，两端的面各退化成
   退化四边面 `[a,b,c,c]`（规范 13.6 允许的三角形切面）。这是让密度在区域之间
   变化的手段：弦是全局的（闭合环），整条收缩会把头顶的分辨率一起带走；局部
   收缩可以在「角/耳的根部」停下来。
4. 局部特征尺寸 `feature_size`：每个顶点到「图距离 > 5 的最近顶点」的欧氏距离的一半，
   用来做代价加权（薄的地方不许出现大四边形）。这是通用几何量，不含任何零件名。
5. 位置拟合（极限位置贴回原曲面）：与 `quadsimp.fit_limit_to_surface` 同一套迭代，
   复制在这里是为了自包含。

如果这套做法被采纳，应当落到的模块：
- 弦追踪 / 收缩 / 局部收缩 → `sru/asset/quadsimp.py`（新增 `simplify_local`）
- 特征尺寸加权 → `sru/asset/quadsimp.py`（`_plan` 的代价项，或 `Mesh.weight` 按顶点）
- 规则四边形输入 → `sru/asset/generic.py::build_cage` 需要一条「纯四边形输入」分支
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

FLIP_DOT = 0.2       # 与 quadsimp 相同：收缩前后相邻面法线点积低于它算翻面
BOUNDARY_WEIGHT = 30.0


# --------------------------------------------------------------------------- #
# OBJ
# --------------------------------------------------------------------------- #

def read_obj(path):
    """读 v / f（f 只取顶点号），返回 (v (n,3), faces list[list[int]])。"""
    verts, faces = [], []
    with Path(path).open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            p = line.split()
            if not p:
                continue
            if p[0] == "v":
                verts.append((float(p[1]), float(p[2]), float(p[3])))
            elif p[0] == "f":
                faces.append([int(tok.split("/")[0]) - 1 for tok in p[1:]])
    return np.asarray(verts, np.float64), faces


def read_quad_obj(path):
    v, faces = read_obj(path)
    w = np.array([len(f) for f in faces], np.int64)
    if w.size and (w != 4).any():
        raise ValueError(f"不是纯四边形网格：面宽 {np.unique(w)}")
    return v, np.asarray(faces, np.int64).reshape(-1, 4)


def write_quad_obj(path, v, q, header="m2_60"):
    v = np.asarray(v, np.float64)
    q = np.asarray(q, np.int64).reshape(-1, 4)
    lines = [f"# {header}", "# 由 scripts/m2_60_quadops.py 生成"]
    lines += [f"v {x:.17g} {y:.17g} {z:.17g}" for x, y, z in v.tolist()]
    lines += ["f " + " ".join(str(i + 1) for i in row) for row in q.tolist()]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return int(len(v)), int(len(q))


# --------------------------------------------------------------------------- #
# 拓扑
# --------------------------------------------------------------------------- #

def edge_faces(q):
    """{(a,b): [(face, k), ...]}，key 小号在前，k 是该边在面里的起始角索引。"""
    ef = {}
    for f, row in enumerate(np.asarray(q, np.int64).reshape(-1, 4).tolist()):
        for k in range(4):
            a, b = row[k], row[(k + 1) & 3]
            if a == b:                       # 退化边不建
                continue
            key = (a, b) if a < b else (b, a)
            ef.setdefault(key, []).append((f, k))
    return ef


def valences(v, q):
    q = np.asarray(q, np.int64).reshape(-1, 4)
    e = np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]], 0)
    e = e[e[:, 0] != e[:, 1]]
    ue = np.unique(np.sort(e, 1), axis=0)
    deg = np.bincount(ue.ravel(), minlength=len(v))
    used = np.bincount(q.ravel(), minlength=len(v)) > 0
    return deg, used


def trace_chords(q):
    """所有弦。返回 [dict(faces=[...], rungs=[(a,b)...], closed, self_cross)]。

    约定：faces[i] 的**出口**边是 rungs[i]，也就是 faces[i+1] 的入口边（闭弦模长）。
    所以收缩 faces[i..j] 这一段要收缩 rungs[i-1..j]（见 `plan_run`）。
    """
    q = np.asarray(q, np.int64).reshape(-1, 4)
    m = len(q)
    ef = edge_faces(q)
    seen = np.zeros((m, 2), bool)
    chords = []
    for f0 in range(m):
        for d in (0, 1):
            if seen[f0, d & 1]:
                continue
            faces, rungs = [], []
            f, dd = f0, d
            closed = False
            guard = 0
            while True:
                guard += 1
                if guard > m + 2:
                    break
                seen[f, dd & 1] = True
                faces.append(f)
                k = (dd + 2) & 3
                a, b = int(q[f][k]), int(q[f][(k + 1) & 3])
                rungs.append((a, b) if a < b else (b, a))
                fl = ef.get((min(a, b), max(a, b)), [])
                if len(fl) != 2:
                    break                    # 边界 / 非流形：开弦
                nf, nk = fl[0] if fl[0][0] != f else fl[1]
                if nf == f:
                    break
                f, dd = nf, nk
                if f == f0 and (dd & 1) == (d & 1):
                    closed = True
                    break
            chords.append({"faces": faces, "rungs": rungs, "closed": bool(closed),
                           "self_cross": len(set(faces)) != len(faces)})
    return chords


# --------------------------------------------------------------------------- #
# 二次误差度量
# --------------------------------------------------------------------------- #

def vertex_quadrics(orig_v, orig_t):
    """每个原顶点累加相邻三角形的面积加权平面二次型（4x4）。"""
    orig_v = np.asarray(orig_v, np.float64)
    t = np.asarray(orig_t, np.int64).reshape(-1, 3)
    n = len(orig_v)
    Q = np.zeros((n, 4, 4), np.float64)
    if len(t) == 0:
        return Q
    p0, p1, p2 = orig_v[t[:, 0]], orig_v[t[:, 1]], orig_v[t[:, 2]]
    cr = np.cross(p1 - p0, p2 - p0)
    area2 = np.linalg.norm(cr, axis=1)
    ok = area2 > 1e-18
    nrm = np.zeros_like(cr)
    nrm[ok] = cr[ok] / area2[ok, None]
    d = -(nrm * p0).sum(1)
    pl = np.concatenate([nrm, d[:, None]], 1)
    K = pl[:, :, None] * pl[:, None, :] * (0.5 * area2)[:, None, None]
    for c in range(3):
        np.add.at(Q, t[:, c], K)
    return Q


def quadrics_for(v, orig_v, orig_t, k=8):
    """当前网格每个顶点的二次型：最近 k 个原顶点的二次型平均。"""
    Q = vertex_quadrics(orig_v, orig_t)
    if len(v) == len(orig_v) and np.allclose(v, orig_v):
        return Q
    from scipy.spatial import cKDTree
    tree = cKDTree(np.asarray(orig_v, np.float64))
    kk = int(min(k, len(orig_v)))
    _d, idx = tree.query(np.asarray(v, np.float64), k=kk)
    idx = np.asarray(idx, np.int64).reshape(len(v), kk)
    return Q[idx].mean(1)


def _qerr(A, p):
    h = np.array([p[0], p[1], p[2], 1.0])
    return float(h @ A @ h)


def merge_point(v, qv, a, b):
    """合并 a、b 的新位置与代价（米）：QEM 最小 + 均方根误差。"""
    A = np.asarray(qv[a]) + np.asarray(qv[b])
    cands = [v[a], v[b], 0.5 * (v[a] + v[b])]
    errs = [_qerr(A, c) for c in cands]
    k = int(np.argmin(errs))
    e = max(errs[k], 0.0)
    wsum = float(A[0, 0] + A[1, 1] + A[2, 2])
    rms = (e / wsum) ** 0.5 if wsum > 0 else 0.0
    return cands[k], rms, A


# --------------------------------------------------------------------------- #
# 局部特征尺寸（薄处 / 突出物）
# --------------------------------------------------------------------------- #

def feature_size(orig_v, orig_t, min_graph=8, k=300):
    """每个顶点到「图距离 > min_graph 的最近顶点」的欧氏距离的一半。

    薄片、角、耳这类突出物的特征尺寸小（十几 mm），身体大（几百 mm）。
    图距离用无权 BFS 的最短路（scipy dijkstra, unweighted），只对候选顶点查。
    """
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    v = np.asarray(orig_v, np.float64)
    t = np.asarray(orig_t, np.int64).reshape(-1, 3)
    n = len(v)
    rows = np.concatenate([t[:, 0], t[:, 1], t[:, 2]])
    cols = np.concatenate([t[:, 1], t[:, 2], t[:, 0]])
    g = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsr()
    g = (g + g.T).tocsr()
    tree = cKDTree(v)
    kk = int(min(k + min_graph + 2, n))
    _d, idx = tree.query(v, k=kk)
    idx = np.asarray(idx, np.int64).reshape(n, kk)
    fs = np.full(n, np.inf, np.float64)
    step = max(1, int(2_000_000 // max(n, 1)))
    for s in range(0, n, step):
        e = min(n, s + step)
        dist = dijkstra(g, unweighted=True, indices=np.arange(s, e), limit=min_graph + 1)
        cand = idx[s:e]
        d = np.take_along_axis(dist, cand, axis=1)
        far = d > min_graph
        dd = np.linalg.norm(v[cand] - v[s:e][:, None, :], axis=2)
        dd[~far] = np.inf
        fs[s:e] = 0.5 * dd.min(1)
    bad = ~np.isfinite(fs)
    if bad.any():
        fs[bad] = float(np.nanmax(fs[~bad])) if (~bad).any() else 1.0
    return np.maximum(fs, 1e-4)


class FeatureField:
    """把一个逐原顶点的标量场（特征尺寸）插到任意点上（最近原顶点的值）。"""

    def __init__(self, orig_v, fs):
        from scipy.spatial import cKDTree
        self.v = np.asarray(orig_v, np.float64)
        self.fs = np.asarray(fs, np.float64)
        self.tree = cKDTree(self.v)

    def at(self, pts):
        pts = np.atleast_2d(np.asarray(pts, np.float64))
        _d, i = self.tree.query(pts, k=1)
        return self.fs[np.asarray(i, np.int64)]


# --------------------------------------------------------------------------- #
# 收缩
# --------------------------------------------------------------------------- #

def _face_normals(v, q):
    p = np.asarray(v)[np.asarray(q)]
    nrm = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
    l = np.linalg.norm(nrm, axis=1, keepdims=True)
    return nrm / np.maximum(l, 1e-30)


def _euler(q):
    q = np.asarray(q, np.int64).reshape(-1, 4)
    if q.size == 0:
        return 0
    used = np.bincount(q.ravel()) > 0
    e = np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]], 0)
    e = e[e[:, 0] != e[:, 1]]
    ue = np.unique(np.sort(e, 1), axis=0)
    return int(used.sum()) - len(ue) + len(q)


def _collapse(v, q, qv, faces_del, rung_plans, cap_faces=()):
    """删掉 faces_del，合并 rung_plans 里的顶点对。

    rung_plans: [(a, b, pos, A)]，每个是一组要并成一点的顶点对。
    cap_faces: 允许退化成 [a,b,c,c] 的面（局部收缩的两端）。
    返回 (v, q, qv, vmap) 或 (None, 原因)。
    """
    faces = set(int(f) for f in faces_del)
    caps = set(int(f) for f in cap_faces)
    vmap = np.arange(len(v), dtype=np.int64)
    newpos, newA = {}, {}
    for a, b, pos, A in rung_plans:
        ra, rb = int(vmap[a]), int(vmap[b])
        if ra == rb:
            return None, "rung already merged", None, None
        r = min(ra, rb)
        vmap[vmap == max(ra, rb)] = r
        newpos[r] = pos
        newA[r] = A
    keep = np.array([i not in faces for i in range(len(q))], bool)
    q0 = np.asarray(q, np.int64)
    q2 = vmap[q0[keep]]
    idx = np.nonzero(keep)[0]
    caps2 = np.isin(idx, np.array(sorted(caps), np.int64)) if caps else np.zeros(len(q2), bool)
    s = np.sort(q2, 1)
    deg = (s[:, 1:] == s[:, :-1]).any(1)
    if (deg & ~caps2).any():
        return None, "degenerate outside chord", None, None
    for i in np.nonzero(caps2)[0]:
        row = q2[i]
        eq = [row[k] == row[(k + 1) & 3] for k in range(4)]
        if sum(eq) != 1:
            return None, "cap not a triangle", None, None
        k = eq.index(True)
        r = (k + 2) & 3
        q2[i] = [row[(0 + r) & 3], row[(1 + r) & 3], row[(2 + r) & 3], row[(3 + r) & 3]]
        if not (q2[i][2] == q2[i][3] and q2[i][0] != q2[i][1] and q2[i][1] != q2[i][2]):
            return None, "cap rotation failed", None, None
    if len(np.unique(np.sort(q2, 1), axis=0)) != len(q2):
        return None, "duplicate face", None, None
    if _euler(q2) != _euler(q0):
        return None, "euler changed", None, None
    if any(len(fl) > 2 for fl in edge_faces(q2).values()):
        return None, "nonmanifold created", None, None
    v2 = np.asarray(v, np.float64).copy()
    for r, p in newpos.items():
        v2[r] = p
    touched = np.zeros(len(v), bool)
    for a, b, _p, _A in rung_plans:
        touched[a] = True
        touched[b] = True
    aff = touched[q0[keep]].any(1)
    mov = np.nonzero(aff & ~caps2)[0]
    if mov.size:
        before = _face_normals(v, q0[keep][mov])
        after = _face_normals(v2, q2[mov])
        if ((before * after).sum(1) < FLIP_DOT).any():
            return None, "flip", None, None
    qv2 = np.asarray(qv, np.float64).copy()
    for a, b, _p, A in rung_plans:
        qv2[int(vmap[a])] = A
    return v2, q2, qv2, vmap


def _face_size(v, q, f):
    p = np.asarray(v)[np.asarray(q)[f]]
    a = 0.5 * float(np.linalg.norm(np.cross(p[2] - p[0], p[3] - p[1])))
    return float(np.sqrt(max(a, 1e-18)))


def plan_chord(v, qv, chord, ff=None, alpha=1.0, mode="qem", q=None, v_geom=None,
               fs_power=1.0):
    """整条弦的 (代价, [(a,b,pos,A)...])。自交弦不收缩。

    mode="qem"  代价 = max 合并组的均方根曲面偏差（米），上层再除以省下的面数
                —— 与 `quadsimp` 一致，偏向长弦（身体），会饿死头/腿。
    mode="rel"  代价 = max(均方根偏差 / sqrt(该面面积))（无量纲）——「同样片数下
                哪个四边形先缩」按**相对**误差排，小块（角/耳/蹄）因为面积小、
                绝对误差小，不会因此占便宜；薄处再乘 1+(h/特征尺寸)²。
                这就是本轮要的「按误差的优先级 + 轮廓敏感项」。
    """
    if chord["self_cross"]:
        return None, "self_cross"
    if mode == "fs":
        # 按局部特征尺寸分配的采样密度：h/fs 最小的弦先收缩（h = sqrt(面面积)）。
        # 目标是把 h/fs 拉平，也就是「身体疏、角/耳/蹄密」——理想控制笼的密度规律。
        ratios = []
        for f in chord["faces"]:
            h = _face_size(v, q, f)
            cen = np.asarray(v)[np.asarray(q)[f]].mean(0)
            fs = float(ff.at(cen[None])[0])
            ratios.append(h / max(fs, 1e-9) ** float(fs_power))
        plans = []
        for a, b in chord["rungs"]:
            if a == b:
                continue
            p, rms, A = merge_point(v, qv, a, b)
            plans.append((int(a), int(b), p, A))
        return (float(np.median(ratios)), plans), "ok"
    plans = []
    cost = 0.0
    qq = q if q is not None else None
    for rung_i, (a, b) in enumerate(chord["rungs"]):
        if a == b:
            continue
        p, rms, A = merge_point(v, qv, a, b)
        c = rms
        if mode == "rel":
            # 横档两侧的弦面：rungs[i] 是 faces[i] 的出口边，faces 与 rungs 一一对应
            f = chord["faces"][rung_i % len(chord["faces"])]
            h = _face_size(v, q, f)
            c = rms / max(h, 1e-9)
        if ff is not None:
            h2 = float(np.linalg.norm(v[a] - v[b]))
            fs = float(ff.at(p[None])[0])
            c *= 1.0 + alpha * (h2 / max(fs, 1e-9)) ** 2
        cost = max(cost, c)
        plans.append((int(a), int(b), p, A))
    return (cost, plans), "ok"


def _merge_touched(vmap, touched):
    out = np.zeros(len(vmap), bool)
    sel = vmap[touched]
    if sel.size:
        out[np.unique(sel)] = True
    return out


def _mark_ring(q, touched, ring_ids):
    """把 ring_ids 的一环（相邻面里的所有顶点）标进 touched。"""
    touched[ring_ids] = True
    rows = q[np.isin(q, ring_ids).any(1)]
    if len(rows):
        touched[rows.ravel()] = True


def simplify_chords(v, q, qv, target_faces, ff=None, alpha=1.0,
                    batch_frac=0.25, allow_self=False, verbose=False,
                    keep_reasons=True, mode="qem", tau0=5e-4, growth=1.3,
                    fs_power=1.0):
    """整条弦收缩到不高于 target_faces 个面。

    v 可以是原顶点（此时 qv 用 `quadrics_for` 给），也可以是重网格输出。
    每轮重追弦、按「代价 / 省下的面数」排序、批量收缩互不相邻的弦。
    返回 (v, q, stats)；stats 里有每类拒绝的计数。
    """
    v = np.asarray(v, np.float64).copy()
    q = np.asarray(q, np.int64).reshape(-1, 4).copy()
    qv = np.asarray(qv, np.float64).copy()
    stats = {"start_faces": int(len(q)), "rounds": 0, "reasons": {},
             "chords": 0, "self_cross": 0, "open": 0, "applied": [],
             "mode": mode, "taus": []}
    tau = float(tau0)
    while len(q) > target_faces:
        stats["rounds"] += 1
        chords = trace_chords(q)
        stats["chords"] = len(chords)
        stats["self_cross"] = int(sum(c["self_cross"] for c in chords))
        stats["open"] = int(sum(not c["closed"] for c in chords))
        scored = []
        for c in chords:
            pl, why = plan_chord(v, qv, c, ff=ff, alpha=alpha, mode=mode, q=q,
                                 fs_power=fs_power)
            if pl is None:
                stats["reasons"][why] = stats["reasons"].get(why, 0) + 1
                continue
            cost, plans = pl
            saved = len(c["faces"])
            key = cost / max(saved, 1) if mode == "qem" else cost
            scored.append((key, cost, c, plans, saved))
        if not scored:
            stats["reasons"]["no chord left"] = 1
            break
        scored.sort(key=lambda x: (x[0], x[1]))
        touched = np.zeros(len(v), bool)
        done = 0
        budget = max(1, int(len(scored) * batch_frac))
        for eff, cost, c, plans, saved in scored:
            if done >= budget:
                break
            ring = np.zeros(len(v), bool)
            for a, b, _p, _A in plans:
                ring[a] = True
                ring[b] = True
            if touched[ring].any():
                continue
            if mode == "rel" and eff > tau:
                continue
            if len(q) - saved < target_faces * 0.92 and done > 0:
                continue
            out = _collapse(v, q, qv, c["faces"], plans)
            if out[0] is None:
                stats["reasons"][out[1]] = stats["reasons"].get(out[1], 0) + 1
                continue
            v, q, qv, vmap = out
            touched = _merge_touched(vmap, touched)
            nring = np.zeros(len(v), bool)
            for a, b, _p, _A in plans:
                nring[int(vmap[a])] = True
            _mark_ring(q, nring, np.nonzero(nring)[0])
            touched |= nring
            stats["applied"].append({"faces": len(c["faces"]), "eff": float(eff)})
            done += 1
        stats["taus"].append([float(tau), int(len(q)), int(done)])
        if verbose:
            print(f"  round {stats['rounds']}: faces {len(q)} applied {done} tau {tau:.3e}",
                  flush=True)
        if done == 0:
            stats["reasons"]["no valid collapse"] = \
                stats["reasons"].get("no valid collapse", 0) + 1
            break
    stats["end_faces"] = int(len(q))
    if not keep_reasons:
        stats.pop("reasons")
    return v, q, stats


# --------------------------------------------------------------------------- #
# 局部收缩（弦段 + 两端退化四边面）
# --------------------------------------------------------------------------- #

def plan_run(v, q, qv, chord, i, j, ff=None, alpha=1.0, fs_power=1.0):
    """收缩 faces[i..j]（沿弦的顺序，闭弦允许回绕）。返回 (代价, plans, cap_faces)。

    需要收缩的横档是 rungs[i-1 .. j]（模长），也就是这些面两端的出口/入口边。
    两端的面 faces[i-1]、faces[j+1] 会变成退化四边面。
    """
    k = len(chord["faces"])
    if chord["self_cross"] or not chord["closed"]:
        return None, "not a closed simple chord"
    rung_idx = [((t - 1) % k) for t in range(i, j + 2)]
    if len(set(rung_idx)) != len(rung_idx):
        return None, "run wraps twice"
    plans = []
    cost = 0.0
    for ri in rung_idx:
        a, b = chord["rungs"][ri]
        p, rms, A = merge_point(v, qv, a, b)
        f = chord["faces"][ri % k]
        c = rms
        if ff is not None:
            h = _face_size(v, q, f)
            fs = float(ff.at(p[None])[0])
            c = h / max(fs, 1e-9) ** float(fs_power)
        cost = max(cost, c)
        plans.append((int(a), int(b), p, A))
    caps = [chord["faces"][(i - 1) % k], chord["faces"][(j + 1) % k]]
    return (cost, plans, caps), "ok"


def run_saved_faces(i, j):
    """跑一段 [i..j] 净省的面数（两端各留一个三角形，折半计）。"""
    t = j - i + 1
    return t - 1 - 1          # 删掉 t 个面、多出 2 个三角形（≈1 个四边面）


# --------------------------------------------------------------------------- #
# 拟合（极限位置贴回原曲面）
# --------------------------------------------------------------------------- #

def limit_positions(v, quads, corner=None):
    """Catmull–Clark 极限位置（内部价 n 的极限模板；边界三次 B 样条；角点不动）。"""
    v = np.asarray(v, np.float64)
    q = np.asarray(quads, np.int64).reshape(-1, 4)
    n = len(v)
    out = v.copy()
    if len(q) == 0:
        return out
    e = np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]], 0)
    e = e[e[:, 0] != e[:, 1]]
    ue = np.unique(np.sort(e, 1), axis=0)
    cnt = {}
    for a, b in e.tolist():
        k = (a, b) if a < b else (b, a)
        cnt[k] = cnt.get(k, 0) + 1
    isb = np.zeros(n, bool)
    bn = np.zeros((n, 3))
    bdeg = np.zeros(n, int)
    for (a, b), c in cnt.items():
        if c == 1:
            isb[a] = isb[b] = True
            bn[a] += v[b]
            bn[b] += v[a]
            bdeg[a] += 1
            bdeg[b] += 1
    val = np.bincount(q.ravel(), minlength=n)
    ea, eb = ue[:, 0], ue[:, 1]
    esum = np.zeros((n, 3))
    np.add.at(esum, ea, v[eb])
    np.add.at(esum, eb, v[ea])
    ecnt = np.bincount(np.concatenate([ea, eb]), minlength=n)
    fsum = np.zeros((n, 3))
    for k in range(4):
        np.add.at(fsum, q[:, k], v[q[:, (k + 2) & 3]])
    inner = (~isb) & (val > 0)
    nn = ecnt[inner].astype(np.float64)
    out[inner] = (nn[:, None] ** 2 * v[inner] + 4.0 * esum[inner] + fsum[inner]) / \
        (nn * (nn + 5.0))[:, None]
    bd = isb & (bdeg == 2) & (val > 1)
    if corner is not None:
        bd &= ~np.asarray(corner, bool)
    out[bd] = (4.0 * v[bd] + bn[bd]) / 6.0
    out[isb & ~bd] = v[isb & ~bd]
    return out


def _closest_on_triangles(p, tri_pts):
    """点 p 到一组三角形（k,3,3）的最近点。"""
    a, b, c = tri_pts[:, 0], tri_pts[:, 1], tri_pts[:, 2]
    ab, ac, ap = b - a, c - a, p - a
    d1 = (ab * ap).sum(1); d2 = (ac * ap).sum(1)
    bp = p - b
    d3 = (ab * bp).sum(1); d4 = (ac * bp).sum(1)
    cp = p - c
    d5 = (ab * cp).sum(1); d6 = (ac * cp).sum(1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    res = np.empty_like(a)
    done = np.zeros(len(a), bool)

    def put(mask, val):
        m = mask & ~done
        res[m] = val[m]
        done[m] = True

    put((d1 <= 0) & (d2 <= 0), a)
    put((d3 >= 0) & (d4 <= d3), b)
    put((d6 >= 0) & (d5 <= d6), c)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = d1 / (d1 - d3)
        put((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + t[:, None] * ab)
        t = d2 / (d2 - d6)
        put((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + t[:, None] * ac)
        t = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        put((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), b + t[:, None] * (c - b))
        den = va + vb + vc
        vv = vb / den; ww = vc / den
        put(np.ones(len(a), bool), a + ab * vv[:, None] + ac * ww[:, None])
    d = np.linalg.norm(res - p, axis=1)
    return res[int(np.nanargmin(d))]


def _vertex_triangles(orig_t, n):
    order = np.argsort(orig_t.ravel(), kind="stable")
    owner = orig_t.ravel()[order]
    tri = order // 3
    starts = np.searchsorted(owner, np.arange(n))
    ends = np.searchsorted(owner, np.arange(n), side="right")
    return [tri[s:e] for s, e in zip(starts, ends)]


def fit_limit_to_surface(v, quads, reps, orig_v, orig_t, iterations=10, damping=0.8):
    """调整顶点，使极限位置落在原曲面上；目标点只在该顶点代表的原顶点相邻三角形里找。"""
    orig_v = np.asarray(orig_v, np.float64)
    orig_t = np.asarray(orig_t, np.int64).reshape(-1, 3)
    quads = np.asarray(quads, np.int64).reshape(-1, 4)
    vt = _vertex_triangles(orig_t, len(orig_v))
    local = []
    for r in reps:
        ids = np.unique(np.concatenate([vt[i] for i in r])) if len(r) else np.zeros(0, np.int64)
        local.append(orig_v[orig_t[ids]])
    v0 = np.asarray(v, np.float64).copy()
    v = v0.copy()
    target = v.copy()
    for i in range(len(v)):
        if len(local[i]):
            target[i] = _closest_on_triangles(v[i], local[i])
    n = len(v)
    ue = np.unique(np.sort(np.concatenate(
        [quads[:, [0, 1]], quads[:, [1, 2]], quads[:, [2, 3]], quads[:, [3, 0]]]), 1), axis=0)
    ea, eb = ue[:, 0], ue[:, 1]
    el = np.linalg.norm(v0[ea] - v0[eb], axis=1)
    esum = np.bincount(np.concatenate([ea, eb]), weights=np.concatenate([el, el]), minlength=n)
    ecnt = np.maximum(np.bincount(np.concatenate([ea, eb]), minlength=n), 1)
    reach = 0.5 * esum / ecnt
    for it in range(iterations):
        lim = limit_positions(v, quads)
        if it and it % 3 == 0:
            for i in range(len(v)):
                if len(local[i]):
                    target[i] = _closest_on_triangles(lim[i], local[i])
        v = v + damping * (target - lim)
        off = v - v0
        ol = np.linalg.norm(off, axis=1)
        over = ol > reach
        if over.any():
            v[over] = v0[over] + off[over] * (reach[over] / ol[over])[:, None]
    return v


# --------------------------------------------------------------------------- #
# 局部收缩调度（C）：按 h/特征尺寸 逐段收缩
# --------------------------------------------------------------------------- #

def face_ratios(v, q, ff, fs_power=1.0):
    """每个面的 h / 特征尺寸^p（h = sqrt(面积)）。越大表示相对越粗。"""
    v = np.asarray(v, np.float64)
    q = np.asarray(q, np.int64).reshape(-1, 4)
    p = v[q]
    a = 0.5 * np.linalg.norm(np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]), axis=1)
    h = np.sqrt(np.maximum(a, 1e-18))
    cen = p.mean(1)
    fs = np.asarray(ff.at(cen), np.float64)
    return h / np.maximum(fs, 1e-9) ** float(fs_power)


def simplify_local(v, q, qv, target_faces, ff, fs_power=1.0, min_faces=5,
                   growth=1.15, max_rounds=400, verbose=False, pre_target=None,
                   tau_abs=None):
    """局部弦段收缩：每轮取 h/特征尺寸 最小的一段弦收缩，直到目标片数。

    段的两端各留一个退化四边面（规范 13.6 的三角形切面）。这一部分代价写进
    stats["caps"]；段的长度（删掉的面数）写进 stats["saved"]。
    """
    v = np.asarray(v, np.float64).copy()
    q = np.asarray(q, np.int64).reshape(-1, 4).copy()
    qv = np.asarray(qv, np.float64).copy()
    stats = {"start_faces": int(len(q)), "rounds": 0, "runs": 0, "caps": 0,
             "saved": 0, "reasons": {}, "taus": [], "pre": None}
    if pre_target is not None and len(q) > pre_target:
        v, q, st = simplify_chords(v, q, qv, int(pre_target), ff=ff, mode="fs",
                                   fs_power=fs_power)
        st = dict(st)
        st.pop("applied", None)
        stats["pre"] = st
        stats["start_faces"] = int(len(q))
    tau = 0.0 if tau_abs is None else float(tau_abs)
    while len(q) > target_faces and stats["rounds"] < max_rounds:
        stats["rounds"] += 1
        chords = trace_chords(q)
        ratio = face_ratios(v, q, ff, fs_power)
        best = None
        for ci, c in enumerate(chords):
            if c["self_cross"] or not c["closed"]:
                stats["reasons"]["self_cross" if c["self_cross"] else "open"] =                     stats["reasons"].get("self_cross" if c["self_cross"] else "open", 0) + 1
                continue
            rf = ratio[np.asarray(c["faces"], np.int64)]
            k = len(rf)
            if k < min_faces + 2:
                continue
            ok = rf <= max(tau, 0.0)
            if not ok.any():
                continue
            if ok.all():
                # 整条弦都在门槛内：按整条收缩（省 2 个退化面）
                cand = (float(rf.max()), k - 1, ci, 0, k - 1, True)
                if best is None or (cand[0], -cand[1]) < (best[0], -best[1]):
                    best = cand
                continue
            start = int(np.argmin(ok))
            order = np.concatenate([np.arange(start + 1, k), np.arange(0, start + 1)])
            oks = ok[order]
            t = 0
            while t < len(order):
                if not oks[t]:
                    t += 1
                    continue
                s0 = t
                while t < len(order) and oks[t]:
                    t += 1
                if t - s0 < min_faces:
                    continue
                if order[s0] == 0 and order[t - 1] == k - 1:
                    i, j = 0, k - 1
                elif order[s0] == 0:
                    i, j = int(order[t - 1]), k - 1
                else:
                    i, j = int(order[s0]), int(order[t - 1])
                if j < i:
                    continue
                nf = j - i + 1
                cand = (float(rf[i:j + 1].max()), nf - 1, ci, i, j, False)
                if best is None or (cand[0], -cand[1]) < (best[0], -best[1]):
                    best = cand
        if best is None:
            if tau <= 0.0:
                # 门槛从当前最小的 h/fs 开始
                tau = float(np.percentile(ratio, 1))
                stats["taus"].append([tau, int(len(q)), 0])
                continue
            tau *= growth
            stats["taus"].append([float(tau), int(len(q)), 0])
            if tau > 50.0:
                stats["reasons"]["tau exhausted"] = 1
                break
            continue
        _r, saved, ci, i, j, whole = best
        c = chords[ci]
        if whole:
            pl, why = plan_chord(v, qv, c, ff=None, mode="qem")
            faces_del = list(c["faces"])
            caps = ()
        else:
            pl, why = plan_run(v, q, qv, c, i, j, ff=ff, fs_power=fs_power)
            faces_del = [c["faces"][(i + t) % len(c["faces"])] for t in range(j - i + 1)]
            caps = pl[2] if pl else ()
        if pl is None:
            stats["reasons"][why] = stats["reasons"].get(why, 0) + 1
            tau = max(tau, _r) * 1.01
            continue
        out = _collapse(v, q, qv, faces_del, pl[1], () if whole else caps)
        if out[0] is None:
            stats["reasons"][out[1]] = stats["reasons"].get(out[1], 0) + 1
            tau = max(tau, _r) * 1.01
            continue
        v, q, qv, vmap = out
        stats["runs"] += 1
        stats["saved"] += int(saved)
        if not whole:
            stats["caps"] += 2
        if verbose and stats["runs"] % 10 == 0:
            print(f"  [C] run {stats['runs']} faces {len(q)} ratio {_r:.3f}", flush=True)
    stats["end_faces"] = int(len(q))
    return v, q, stats
