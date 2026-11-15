"""四边网格的保结构减面：弦收缩（polychord collapse）。离线工具，可用浮点。

输入是「三角配对」之后的网格（四边面为主，夹少量三角形），输出纯四边的控制笼。
原网格自带的行列结构、缺口、孔、边界、分层全部保留：每次抽掉一整列或一整行
四边面（一条弦），其余面保持四边。

术语
----
弦      从一个四边面的一条边穿到对边，进入对边另一侧的四边面，如此继续，直到边界、
        三角形、非流形边或回到起点。弦 = 一串四边面 + 被它横穿的边（横档）。
收缩    把一条弦的每条横档收成一个点。弦上的四边面消失；弦的端头若抵着一个三角形，
        该三角形也随之退化消失——这就是消除三角形的办法。

代价用二次误差度量（QEM）：每个原顶点累加其相邻原三角形所在平面的二次型（按面积
加权），边界边另加一张垂直于面的约束平面。合并后的顶点继承二次型之和，代价是新位置
到这些平面的加权均方根距离（米），与分量大小无关，可以跨分量比较。

不做任何最近点搜索：每个笼顶点记着它代表哪些原顶点，位置修正只在这些原顶点相邻的
原三角形上投影，多层重叠的发片之间互不干扰。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "Mesh", "build_mesh", "simplify", "limit_positions", "fit_limit_to_surface",
    "residual_to_original", "mesh_stats", "detect_creases",
]

BOUNDARY_WEIGHT = 30.0      # 边界约束平面相对面平面的权重
TIP_DEG = 60.0              # 边界内角小于这个角度的顶点是尖端，位置冻结
SOFT_DEG = 135.0            # 边界内角小于这个角度的顶点是软角点：合并时优先保留它的位置
FLIP_DOT = 0.2              # 收缩前后面法线点积低于此值视为翻面
CREASE_CORNER_DEG = 135.0   # 折痕线上的转角小于这个角度的顶点是折痕角点，位置冻结


# --------------------------------------------------------------------------- #
# 数据结构
# --------------------------------------------------------------------------- #

@dataclass
class Mesh:
    v: np.ndarray                       # (n,3) 当前顶点位置
    quads: np.ndarray                   # (m,4) 环绕顺序
    tris: np.ndarray                    # (k,3)
    quadric: np.ndarray                 # (n,4,4) 每个顶点累计的二次型
    fixed: np.ndarray                   # (n,) bool 尖端/非流形顶点，位置不动
    soft: np.ndarray                    # (n,) bool 软角点
    feature: np.ndarray                 # (n,) bool 非流形边/边界捏点上的顶点：可沿特征线合并，不许离开
    reps: List[np.ndarray]              # 每个顶点代表的原顶点编号
    orig_v: np.ndarray                  # 原顶点
    orig_t: np.ndarray                  # 原三角形
    weight: np.ndarray = field(default=None)   # (n,) 重要性权重（乘在代价上）
    crease: np.ndarray = field(default=None)   # (k,2) 折痕边（当前顶点编号，小号在前）

    @property
    def n_vertices(self) -> int:
        return int(len(self.v))


def _edge_keys(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    lo = np.minimum(a, b).astype(np.int64)
    hi = np.maximum(a, b).astype(np.int64)
    return lo * n + hi


def _all_edges(quads: np.ndarray, tris: np.ndarray, n: int) -> np.ndarray:
    parts = []
    if len(quads):
        parts.append(_edge_keys(quads, np.roll(quads, -1, axis=1), n).ravel())
    if len(tris):
        parts.append(_edge_keys(tris, np.roll(tris, -1, axis=1), n).ravel())
    if not parts:
        return np.zeros(0, np.int64)
    return np.concatenate(parts)


def _boundary_and_nonmanifold(quads, tris, n):
    keys = _all_edges(quads, tris, n)
    uk, cnt = np.unique(keys, return_counts=True)
    return uk[cnt == 1], uk[cnt > 2], uk


def _vertex_quadrics(orig_v: np.ndarray, orig_t: np.ndarray,
                     crease: Optional[np.ndarray] = None) -> np.ndarray:
    n = len(orig_v)
    Q = np.zeros((n, 4, 4))
    if len(orig_t) == 0:
        return Q
    p0, p1, p2 = orig_v[orig_t[:, 0]], orig_v[orig_t[:, 1]], orig_v[orig_t[:, 2]]
    cr = np.cross(p1 - p0, p2 - p0)
    area2 = np.linalg.norm(cr, axis=1)
    ok = area2 > 1e-14
    nrm = np.zeros_like(cr)
    nrm[ok] = cr[ok] / area2[ok, None]
    d = -(nrm * p0).sum(1)
    pl = np.concatenate([nrm, d[:, None]], 1)                    # (T,4)
    K = pl[:, :, None] * pl[:, None, :] * (0.5 * area2)[:, None, None]
    for c in range(3):
        np.add.at(Q, orig_t[:, c], K)
    # 边界约束：过边界边、垂直于所在三角形的平面
    e = np.concatenate([orig_t[:, [0, 1]], orig_t[:, [1, 2]], orig_t[:, [2, 0]]])
    tri_of = np.concatenate([np.arange(len(orig_t))] * 3)
    keys = _edge_keys(e[:, 0], e[:, 1], n)
    uk, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    bm = cnt[inv] == 1
    if crease is not None and len(crease):
        # 折痕边与边界同样加约束平面（两侧三角形各一张），顶点不许离开折痕线
        bm |= np.isin(keys, _edge_keys(crease[:, 0], crease[:, 1], n))
    if bm.any():
        eb, tb = e[bm], tri_of[bm]
        ev = orig_v[eb[:, 1]] - orig_v[eb[:, 0]]
        m = np.cross(ev, nrm[tb])
        ml = np.linalg.norm(m, axis=1)
        good = ml > 1e-14
        m[good] /= ml[good, None]
        dd = -(m * orig_v[eb[:, 0]]).sum(1)
        plb = np.concatenate([m, dd[:, None]], 1)
        w = BOUNDARY_WEIGHT * (ev * ev).sum(1)
        Kb = plb[:, :, None] * plb[:, None, :] * w[:, None, None]
        Kb[~good] = 0
        np.add.at(Q, eb[:, 0], Kb)
        np.add.at(Q, eb[:, 1], Kb)
    return Q


def _corner_mask(v, quads, tris, crease=None):
    """返回 (fixed, soft, feature)。fixed：边界尖端，位置冻结，两个尖端不能合并。
    feature：非流形边上的顶点与边界捏点，可以互相合并（位置取其中之一），不许被拉离。
    soft：边界上的一般折角，合并时优先保留它的位置，但两个软角点可以合并。"""
    n = len(v)
    bkeys, nmkeys, _ = _boundary_and_nonmanifold(quads, tris, n)
    fixed = np.zeros(n, bool)
    soft = np.zeros(n, bool)
    feature = np.zeros(n, bool)
    if len(nmkeys):
        feature[nmkeys // n] = True
        feature[nmkeys % n] = True
    if crease is not None and len(crease):
        # 折痕线上的角点：端点、交汇点（含折痕碰到边界处）、转角小于 CREASE_CORNER_DEG 的点
        ck = np.unique(_edge_keys(crease[:, 0], crease[:, 1], n))
        allk = np.unique(np.concatenate([ck, bkeys]))
        deg = np.bincount(np.concatenate([allk // n, allk % n]), minlength=n)
        oncr = np.zeros(n, bool)
        oncr[ck // n] = True
        oncr[ck % n] = True
        fixed |= oncr & (deg != 2)
        cnb: Dict[int, List[int]] = {}
        for x, y in zip((ck // n).tolist(), (ck % n).tolist()):
            cnb.setdefault(x, []).append(y)
            cnb.setdefault(y, []).append(x)
        cos_c = np.cos(np.radians(CREASE_CORNER_DEG))
        for x, ys in cnb.items():
            if len(ys) != 2 or deg[x] != 2:
                continue
            d0, d1 = v[ys[0]] - v[x], v[ys[1]] - v[x]
            l0, l1 = np.linalg.norm(d0), np.linalg.norm(d1)
            if l0 > 1e-12 and l1 > 1e-12 and float(d0 @ d1) / (l0 * l1) > cos_c:
                fixed[x] = True
    if len(bkeys) == 0:
        return fixed, soft, feature
    a, b = bkeys // n, bkeys % n
    nb: Dict[int, List[int]] = {}
    for x, y in zip(a.tolist(), b.tolist()):
        nb.setdefault(x, []).append(y)
        nb.setdefault(y, []).append(x)
    cos_tip = np.cos(np.radians(TIP_DEG))
    cos_soft = np.cos(np.radians(SOFT_DEG))
    for x, ys in nb.items():
        if len(ys) != 2:
            feature[x] = True          # 捏点：两条边界在此相遇
            continue
        d0 = v[ys[0]] - v[x]
        d1 = v[ys[1]] - v[x]
        l0, l1 = np.linalg.norm(d0), np.linalg.norm(d1)
        if l0 < 1e-12 or l1 < 1e-12:
            continue
        cs = float(d0 @ d1) / (l0 * l1)             # 边界内角的余弦
        if cs > cos_tip:
            fixed[x] = True
        elif cs > cos_soft:
            soft[x] = True
    return fixed, soft, feature


def build_mesh(orig_v: np.ndarray, orig_t: np.ndarray, quads: np.ndarray,
               tris: np.ndarray, weight: Optional[np.ndarray] = None,
               crease: Optional[np.ndarray] = None) -> Mesh:
    """由原网格（三角形）和它的配对结果（四边面 + 剩余三角形，同一套顶点编号）建网格。

    crease 是折痕边（原顶点编号，(k,2)）。折痕在收缩中像边界一样对待：折痕线不会被
    抽掉或粘到别的折痕/边界上，折痕上的顶点只沿折痕线合并，折痕的端点、交汇点和拐角
    位置冻结。不是当前网格的边的折痕（比如被配对成了四边面的对角线）会被丢掉。"""
    orig_v = np.asarray(orig_v, np.float64)
    orig_t = np.asarray(orig_t, np.int64).reshape(-1, 3)
    # 四边面的顶点顺序必须已经是环绕顺序（pair_quads 按拓扑给出）。不能按几何去猜：
    # 细长或对折的四边面（荷叶边）对角线比边还短，按「周长最短」重排会把对角线当成边，
    # 拓扑就乱了（实测头饰褶边的欧拉示性数从 0 变成 -38，收缩卡死）。
    quads = np.asarray(quads, np.int64).reshape(-1, 4)
    tris = np.asarray(tris, np.int64).reshape(-1, 3)
    n = len(orig_v)
    used = np.zeros(n, bool)
    if len(quads):
        used[quads.ravel()] = True
    if len(tris):
        used[tris.ravel()] = True
    remap = -np.ones(n, np.int64)
    remap[used] = np.arange(int(used.sum()))
    ids = np.nonzero(used)[0]
    v = orig_v[ids].copy()
    q = remap[quads] if len(quads) else quads
    t = remap[tris] if len(tris) else tris
    cr0 = (np.sort(np.asarray(crease, np.int64).reshape(-1, 2), 1)
           if crease is not None and len(crease) else np.zeros((0, 2), np.int64))
    Q = _vertex_quadrics(orig_v, orig_t, cr0)[ids]
    cr = remap[cr0] if len(cr0) else cr0
    if len(cr):
        nn = len(v)
        ok = (cr >= 0).all(1)
        ok &= np.isin(_edge_keys(cr[:, 0], cr[:, 1], nn), _all_edges(q, t, nn))
        cr = np.sort(cr[ok], 1)
    fixed, soft, feature = _corner_mask(v, q, t, cr)
    reps = [np.array([i], np.int64) for i in ids]
    w = np.ones(len(v)) if weight is None else np.asarray(weight, np.float64)[ids]
    return Mesh(v=v, quads=q, tris=t, quadric=Q, fixed=fixed, soft=soft, feature=feature, reps=reps,
                orig_v=orig_v, orig_t=orig_t, weight=w, crease=cr)


# --------------------------------------------------------------------------- #
# 弦追踪
# --------------------------------------------------------------------------- #

@dataclass
class Chord:
    faces: List[int]                    # 经过的四边面
    rungs: List[Tuple[int, int]]        # 横档（顶点对）
    closed: bool
    self_cross: bool
    touches_tri: bool


def _trace_chords(quads: np.ndarray, tris: np.ndarray, n: int) -> List[Chord]:
    m = len(quads)
    ql = quads.tolist()
    edge_q: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for f, q in enumerate(ql):
        for k in range(4):
            a, b = q[k], q[(k + 1) & 3]
            key = (a, b) if a < b else (b, a)
            edge_q.setdefault(key, []).append((f, k))
    edge_t: Dict[Tuple[int, int], int] = {}
    for t in tris.tolist():
        for k in range(3):
            a, b = t[k], t[(k + 1) % 3]
            key = (a, b) if a < b else (b, a)
            edge_t[key] = edge_t.get(key, 0) + 1

    def ekey(f, k):
        a, b = ql[f][k], ql[f][(k + 1) & 3]
        return (a, b) if a < b else (b, a)

    visited = np.zeros((m, 2), bool)
    chords: List[Chord] = []
    for f0 in range(m):
        for d in (0, 1):
            if visited[f0, d]:
                continue
            visited[f0, d] = True
            faces = [f0]
            rungs = [ekey(f0, d), ekey(f0, d + 2)]
            closed = False
            touches = False
            for side in (d, d + 2):
                cur, e = f0, side
                while True:
                    key = ekey(cur, e)
                    if key in edge_t:
                        touches = True
                        break
                    inc = edge_q[key]
                    if len(inc) != 2:
                        break
                    nf, nk = inc[0] if inc[0][0] != cur else inc[1]
                    if nf == cur:               # 同一个面的两条边重合（退化）
                        break
                    if visited[nf, nk & 1]:
                        if nf == f0 and (nk & 1) == d:
                            closed = True
                        break
                    visited[nf, nk & 1] = True
                    faces.append(nf)
                    e = (nk + 2) & 3
                    rungs.append(ekey(nf, e))
                    cur = nf
                if closed:
                    break
            uniq = list(dict.fromkeys(rungs))
            chords.append(Chord(faces=faces, rungs=uniq, closed=closed,
                                self_cross=len(set(faces)) != len(faces),
                                touches_tri=touches))
    # 只属于三角形的边（两侧都没有四边面）：收缩它可以直接消掉三角形
    for key in edge_t:
        if key not in edge_q:
            chords.append(Chord(faces=[], rungs=[key], closed=False,
                                self_cross=False, touches_tri=True))
    return chords


# --------------------------------------------------------------------------- #
# 收缩一条弦
# --------------------------------------------------------------------------- #

def _groups(rungs: Sequence[Tuple[int, int]]) -> List[List[int]]:
    parent: Dict[int, int] = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in rungs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    g: Dict[int, List[int]] = {}
    for x in list(parent):
        g.setdefault(find(x), []).append(x)
    return list(g.values())


def _qerr(A: np.ndarray, p: np.ndarray) -> float:
    h = np.array([p[0], p[1], p[2], 1.0])
    return float(h @ A @ h)


def _plan(mesh: Mesh, chord: Chord, bmask: np.ndarray, bedges=None):
    """为一条弦算出各合并组的新位置与代价；不可行返回 None。"""
    cost = 0.0
    out = []
    if bedges is not None:
        # 横档两端都在边界上而横档本身不是边界边：收缩它会把两条边界粘到一起
        # （发片之间的缺口被粘死，或一格宽的细发带被压成一条线）。禁止。
        for a, b in chord.rungs:
            if bmask[a] and bmask[b] and ((a, b) if a < b else (b, a)) not in bedges:
                return None
    for g in _groups(chord.rungs):
        gi = np.array(g, np.int64)
        fx = gi[mesh.fixed[gi]]
        if len(fx) > 1:
            return None
        A = mesh.quadric[gi].sum(0)
        if len(fx) == 1:
            p = mesh.v[fx[0]]
            e = _qerr(A, p)
        else:
            ft = gi[mesh.feature[gi]]
            sf = gi[mesh.soft[gi]]
            bd = gi[bmask[gi]]
            if len(ft):
                cands = [mesh.v[i] for i in ft]
            elif len(sf):
                cands = [mesh.v[i] for i in sf]
            else:
                src = bd if len(bd) else gi
                cands = [mesh.v[src].mean(0)] + [mesh.v[i] for i in src]
            errs = [_qerr(A, c) for c in cands]
            k = int(np.argmin(errs))
            p, e = cands[k], errs[k]
        # 均方根偏差（米）：平方距离之和除以权重之和再开方，与分量的面积大小无关，
        # 所以细小发束与大片发壳之间可以公平比较。一条弦取各合并组里最大的那个。
        wsum = float(A[0, 0] + A[1, 1] + A[2, 2])
        rms = (max(e, 0.0) / wsum) ** 0.5 if wsum > 0 else 0.0
        cost = max(cost, rms * float(mesh.weight[gi].max()))
        out.append((gi, p, A))
    return cost, out


def _topology_signature(quads, tris, n):
    keys = _all_edges(quads, tris, n)
    if len(keys) == 0:
        return 0, 0, 0, 0
    uk, cnt = np.unique(keys, return_counts=True)
    nb = int((cnt == 1).sum())
    nm = int((cnt > 2).sum())
    used = np.zeros(n, bool)
    if len(quads):
        used[quads.ravel()] = True
    if len(tris):
        used[tris.ravel()] = True
    euler = int(used.sum()) - len(uk) + len(quads) + len(tris)
    # 边界上的捏点：一个顶点连着多于两条边界边
    bk = uk[cnt == 1]
    deg = np.bincount(np.concatenate([bk // n, bk % n]), minlength=n) if len(bk) else np.zeros(n, int)
    pinch = int((deg > 2).sum())
    return euler, nm, pinch, nb


def _face_normals(v, faces):
    if len(faces) == 0:
        return np.zeros((0, 3))
    p = v[faces]
    if faces.shape[1] == 4:
        nrm = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
    else:
        nrm = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    l = np.linalg.norm(nrm, axis=1, keepdims=True)
    return nrm / np.maximum(l, 1e-20)


def _apply(mesh: Mesh, chord: Chord, plan, sig, alive: np.ndarray) -> bool:
    """尝试收缩；成功则就地更新 mesh 并返回 True。一轮之内面表的行号不变：
    消失的四边面只在 alive 里标记，由调用者在轮末统一删除。"""
    n = len(mesh.v)
    vmap = np.arange(n)
    newpos = {}
    for gi, p, A in plan:
        r = int(gi.min())
        vmap[gi] = r
        newpos[r] = (p, A, gi)
    q, t = mesh.quads, mesh.tris
    keep = alive.copy()
    if chord.faces:
        keep[np.array(chord.faces)] = False
    q2 = vmap[q[keep]]
    # 弦外的四边面不得退化
    if len(q2):
        s = np.sort(q2, 1)
        if (s[:, 1:] == s[:, :-1]).any():
            return False
        if len(np.unique(s, axis=0)) != len(s):
            return False
    t2 = vmap[t] if len(t) else t
    if len(t2):
        st = np.sort(t2, 1)
        t2 = t2[~(st[:, 1:] == st[:, :-1]).any(1)]
        if len(t2):
            st = np.sort(t2, 1)
            if len(np.unique(st, axis=0)) != len(st):
                return False
    # 拓扑不变量：欧拉示性数不变，非流形边与边界捏点不增加，边界不被粘死
    euler, nm, pinch, nb = _topology_signature(q2, t2, n)
    if euler != sig[0] or nm > sig[1] or pinch > sig[2]:
        return False
    # 法线不翻转
    v2 = mesh.v.copy()
    for r, (p, _, _) in newpos.items():
        v2[r] = p
    moved = np.zeros(n, bool)
    moved[list(newpos)] = True
    if len(q2):
        aff = moved[q2].any(1)
        if aff.any():
            before = _face_normals(mesh.v, q[keep][aff])
            after = _face_normals(v2, q2[aff])
            if ((before * after).sum(1) < FLIP_DOT).any():
                return False
    # 提交
    for r, (p, A, gi) in newpos.items():
        mesh.v[r] = p
        mesh.quadric[r] = A
        mesh.fixed[r] = bool(mesh.fixed[gi].any())
        mesh.soft[r] = bool(mesh.soft[gi].any())
        mesh.feature[r] = bool(mesh.feature[gi].any())
        mesh.weight[r] = float(mesh.weight[gi].max())
        mesh.reps[r] = np.concatenate([mesh.reps[i] for i in gi])
    mesh.quads = vmap[q]
    alive[:] = keep
    mesh.tris = t2
    if mesh.crease is not None and len(mesh.crease):
        c2 = np.sort(vmap[mesh.crease], 1)
        c2 = c2[c2[:, 0] != c2[:, 1]]
        mesh.crease = np.unique(c2, axis=0) if len(c2) else c2
    return True


def _compact(mesh: Mesh) -> None:
    n = len(mesh.v)
    used = np.zeros(n, bool)
    if len(mesh.quads):
        used[mesh.quads.ravel()] = True
    if len(mesh.tris):
        used[mesh.tris.ravel()] = True
    ids = np.nonzero(used)[0]
    remap = -np.ones(n, np.int64)
    remap[ids] = np.arange(len(ids))
    mesh.v = mesh.v[ids]
    mesh.quadric = mesh.quadric[ids]
    mesh.fixed = mesh.fixed[ids]
    mesh.soft = mesh.soft[ids]
    mesh.feature = mesh.feature[ids]
    mesh.weight = mesh.weight[ids]
    mesh.reps = [mesh.reps[i] for i in ids]
    mesh.quads = remap[mesh.quads] if len(mesh.quads) else mesh.quads
    mesh.tris = remap[mesh.tris] if len(mesh.tris) else mesh.tris
    if mesh.crease is not None and len(mesh.crease):
        c2 = remap[mesh.crease]
        mesh.crease = c2[(c2 >= 0).all(1)]


def _live_vertices(mesh: Mesh) -> int:
    used = np.zeros(len(mesh.v), bool)
    if len(mesh.quads):
        used[mesh.quads.ravel()] = True
    if len(mesh.tris):
        used[mesh.tris.ravel()] = True
    return int(used.sum())


# 自交的弦（同一个面被经过两次）是否允许收缩。交叉处四个顶点并成一个点，形状损失大，
# 实测会把细丝带压出塌陷面片，默认不允许。
ALLOW_SELF_CROSS = False


def simplify(mesh: Mesh, target: int, max_cost: Optional[float] = None,
             batch_frac: float = 0.08, remove_tris: bool = True,
             history: Optional[list] = None, verbose: bool = False,
             floor: int = 0) -> Mesh:
    """收缩到不多于 target 个顶点（或代价超过 max_cost）为止。

    先消三角形（只收缩抵着三角形的弦），再做一般收缩。每轮重新追一次弦，按代价从小到大
    取一批互不相邻的弦收缩。history 若给出，每轮追加 (顶点数, 本轮最大代价)。
    floor 是顶点数下限，消三角形阶段也遵守（到了下限就停，剩下的三角形留给调用方处理）。
    """
    target = max(int(target), int(floor))
    phase_tri = remove_tris and len(mesh.tris) > 0
    stall = 0
    while True:
        nlive = _live_vertices(mesh)
        if phase_tri and nlive <= floor:
            phase_tri = False
        if not phase_tri and nlive <= target:
            break
        n = len(mesh.v)
        chords = _trace_chords(mesh.quads, mesh.tris, n)
        if phase_tri:
            chords = [c for c in chords if c.touches_tri]
        if not ALLOW_SELF_CROSS:
            chords = [c for c in chords if not c.self_cross]
        bkeys, _, _ = _boundary_and_nonmanifold(mesh.quads, mesh.tris, n)
        if mesh.crease is not None and len(mesh.crease):
            # 折痕边与边界边同样对待：不许粘合，合并位置留在折痕线上
            bkeys = np.unique(np.concatenate(
                [bkeys, _edge_keys(mesh.crease[:, 0], mesh.crease[:, 1], n)]))
        bmask = np.zeros(n, bool)
        if len(bkeys):
            bmask[bkeys // n] = True
            bmask[bkeys % n] = True
        bedges = set(zip((bkeys // n).tolist(), (bkeys % n).tolist()))
        scored = []
        for c in chords:
            pl = _plan(mesh, c, bmask, bedges)
            if pl is not None:
                scored.append((pl[0], c, pl[1]))
        if not scored:
            if phase_tri:
                phase_tri = False
                continue
            break
        scored.sort(key=lambda x: x[0])
        budget = max(1, int(len(scored) * batch_frac))
        touched = np.zeros(n, bool)
        alive = np.ones(len(mesh.quads), bool)
        done = 0
        worst = 0.0
        for cost, c, pl in scored:
            if done >= budget:
                break
            if max_cost is not None and cost > max_cost and not phase_tri:
                break
            if nlive <= (floor if phase_tri else target):
                break
            vs = set()
            for a, b in c.rungs:
                vs.add(a); vs.add(b)
            ring = np.fromiter(vs, np.int64)
            if touched[ring].any():
                continue
            removed = sum(len(g[0]) - 1 for g in pl)
            if not phase_tri and nlive - removed < target * 0.97 and done > 0:
                continue                      # 接近目标时不要一步迈过头
            qa = mesh.quads[alive]
            sig = _topology_signature(qa, mesh.tris, n)
            # 记下这条弦的一环邻域，批内其它弦不得再碰
            nbr = np.zeros(n, bool)
            nbr[ring] = True
            if len(qa):
                nbr[qa[nbr[qa].any(1)].ravel()] = True
            if len(mesh.tris):
                nbr[mesh.tris[nbr[mesh.tris].any(1)].ravel()] = True
            if _apply(mesh, c, pl, sig, alive):
                touched |= nbr
                done += 1
                nlive -= removed
                worst = max(worst, cost)
        mesh.quads = mesh.quads[alive]
        if history is not None:
            history.append((_live_vertices(mesh), worst))
        if verbose:
            print(f"  round: verts {_live_vertices(mesh)} quads {len(mesh.quads)} "
                  f"tris {len(mesh.tris)} applied {done} worst {worst:.3e}")
        if done == 0:
            stall += 1
            if phase_tri:
                phase_tri = False
                stall = 0
            elif stall >= 2 or batch_frac >= 1.0:
                break
            else:
                batch_frac = 1.0             # 放开批量上限再试一轮
        else:
            stall = 0
        if phase_tri and len(mesh.tris) == 0:
            phase_tri = False
    _compact(mesh)
    return mesh


# --------------------------------------------------------------------------- #
# 极限位置与位置修正
# --------------------------------------------------------------------------- #

def limit_positions(v: np.ndarray, quads: np.ndarray, corner: Optional[np.ndarray] = None,
                    sharp: Optional[np.ndarray] = None) -> np.ndarray:
    """Catmull–Clark 极限位置。内部顶点用价 n 的极限模板，边界顶点用三次 B 样条的
    (1,4,1)/6，角点（corner 为真，或边界上只属于一个面的顶点）不动。
    sharp 是折痕边 (k,2)：折痕上的顶点按边界处理（只看折痕线上的两个邻点），
    折痕边数不等于 2 的顶点不动。"""
    n = len(v)
    out = v.copy()
    if len(quads) == 0:
        return out
    bkeys, _, _ = _boundary_and_nonmanifold(quads, np.zeros((0, 3), np.int64), n)
    if sharp is not None and len(sharp):
        bkeys = np.unique(np.concatenate([bkeys, _edge_keys(sharp[:, 0], sharp[:, 1], n)]))
    isb = np.zeros(n, bool)
    bn = np.zeros((n, 3))
    bdeg = np.zeros(n, int)
    if len(bkeys):
        a, b = bkeys // n, bkeys % n
        isb[a] = True; isb[b] = True
        np.add.at(bn, a, v[b]); np.add.at(bn, b, v[a])
        np.add.at(bdeg, a, 1); np.add.at(bdeg, b, 1)
    val = np.bincount(quads.ravel(), minlength=n)
    # 边邻点之和（每条边一次）与对角点之和（每个面一次）
    ek = np.unique(_edge_keys(quads, np.roll(quads, -1, axis=1), n).ravel())
    ea, eb = ek // n, ek % n
    esum = np.zeros((n, 3))
    np.add.at(esum, ea, v[eb]); np.add.at(esum, eb, v[ea])
    ecnt = np.bincount(np.concatenate([ea, eb]), minlength=n)
    fsum = np.zeros((n, 3))
    for k in range(4):
        np.add.at(fsum, quads[:, k], v[quads[:, (k + 2) & 3]])
    inner = (~isb) & (val > 0)
    nn = ecnt[inner].astype(np.float64)
    out[inner] = (nn[:, None] ** 2 * v[inner] + 4.0 * esum[inner] + fsum[inner]) / (nn * (nn + 5.0))[:, None]
    bd = isb & (bdeg == 2)
    if corner is not None:
        bd &= ~corner
    bd &= val > 1                       # 只属于一个面的边界顶点是角
    out[bd] = (4.0 * v[bd] + bn[bd]) / 6.0
    out[isb & ~bd] = v[isb & ~bd]       # 角点、折痕端点与交汇点
    return out


def _closest_on_triangles(p: np.ndarray, tri_pts: np.ndarray) -> np.ndarray:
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


def _vertex_triangles(orig_t: np.ndarray, n: int) -> List[np.ndarray]:
    order = np.argsort(orig_t.ravel(), kind="stable")
    owner = orig_t.ravel()[order]
    tri = order // 3
    starts = np.searchsorted(owner, np.arange(n))
    ends = np.searchsorted(owner, np.arange(n), side="right")
    return [tri[s:e] for s, e in zip(starts, ends)]


def fit_limit_to_surface(mesh: Mesh, iterations: int = 10, damping: float = 0.8) -> np.ndarray:
    """调整笼顶点，使极限位置落在原曲面上。目标点只在该顶点代表的原顶点的相邻原三角形
    里找（不跨层）。返回新的笼顶点位置（mesh.v 同步更新）。"""
    vt = _vertex_triangles(mesh.orig_t, len(mesh.orig_v))
    local = []
    for r in mesh.reps:
        ids = np.unique(np.concatenate([vt[i] for i in r])) if len(r) else np.zeros(0, np.int64)
        local.append(mesh.orig_v[mesh.orig_t[ids]])
    v0 = mesh.v.copy()
    v = v0.copy()
    target = v.copy()
    for i in range(len(v)):
        if len(local[i]):
            target[i] = _closest_on_triangles(v[i], local[i])
    # 每个顶点的活动范围：不超过它相邻边平均长度的一半（防止粗网格上迭代过冲出尖刺）
    n = len(v)
    ek = np.unique(_edge_keys(mesh.quads, np.roll(mesh.quads, -1, axis=1), n).ravel()) if len(mesh.quads) else np.zeros(0, np.int64)
    ea, eb = ek // n, ek % n
    el = np.linalg.norm(v0[ea] - v0[eb], axis=1)
    esum = np.bincount(np.concatenate([ea, eb]), weights=np.concatenate([el, el]), minlength=n)
    ecnt = np.maximum(np.bincount(np.concatenate([ea, eb]), minlength=n), 1)
    reach = 0.5 * esum / ecnt
    for it in range(iterations):
        lim = limit_positions(v, mesh.quads, mesh.fixed | mesh.feature, mesh.crease)
        if it and it % 3 == 0:          # 目标随极限位置重新投影，沿切向滑到最近处
            for i in range(len(v)):
                if len(local[i]):
                    target[i] = _closest_on_triangles(lim[i], local[i])
        v = v + damping * (target - lim)
        off = v - v0
        ol = np.linalg.norm(off, axis=1)
        over = ol > reach
        if over.any():
            v[over] = v0[over] + off[over] * (reach[over] / ol[over])[:, None]
    mesh.v = v
    return v


def subdivide_cc(v: np.ndarray, quads: np.ndarray, corner: Optional[np.ndarray] = None,
                 parent: Optional[np.ndarray] = None):
    """一次 Catmull–Clark 细分（纯四边网格）。边界按三次 B 样条，角点不动。
    返回 (新顶点, 新四边面, 每个新面的来源面编号, 新的角点掩码)。"""
    return _subdivide(v, quads, corner, parent, None)[:4]


def _subdivide(v, quads, corner, parent, sharp):
    """subdivide_cc 的带折痕版本：sharp 是折痕边 (k,2)，按边界规则细分；多返回新的折痕边。"""
    n, m = len(v), len(quads)
    if parent is None:
        parent = np.arange(m)
    fp = v[quads].mean(1)
    ek_all = _edge_keys(quads, np.roll(quads, -1, axis=1), n)            # (m,4)
    uk, inv, cnt = np.unique(ek_all.ravel(), return_inverse=True, return_counts=True)
    inv = inv.reshape(m, 4)
    ea, eb = uk // n, uk % n
    mid = 0.5 * (v[ea] + v[eb])
    fsum = np.zeros((len(uk), 3))
    for k in range(4):
        np.add.at(fsum, inv[:, k], fp)
    interior_e = cnt == 2
    is_sharp = np.zeros(len(uk), bool)
    if sharp is not None and len(sharp):
        is_sharp = np.isin(uk, _edge_keys(sharp[:, 0], sharp[:, 1], n))
        interior_e &= ~is_sharp
    ep = mid.copy()
    ep[interior_e] = 0.5 * mid[interior_e] + 0.25 * fsum[interior_e]
    val_f = np.bincount(quads.ravel(), minlength=n).astype(np.float64)
    F = np.zeros((n, 3))
    for k in range(4):
        np.add.at(F, quads[:, k], fp)
    R = np.zeros((n, 3))
    ecount = np.zeros(n)
    np.add.at(R, ea, mid); np.add.at(R, eb, mid)
    np.add.at(ecount, ea, 1); np.add.at(ecount, eb, 1)
    isb = np.zeros(n, bool)
    be = ~interior_e
    isb[ea[be]] = True; isb[eb[be]] = True
    bsum = np.zeros((n, 3))
    bdeg = np.zeros(n, int)
    np.add.at(bsum, ea[be], v[eb[be]]); np.add.at(bsum, eb[be], v[ea[be]])
    np.add.at(bdeg, ea[be], 1); np.add.at(bdeg, eb[be], 1)
    nv = v.copy()
    inner = (~isb) & (val_f > 0)
    nn = ecount[inner]
    nv[inner] = (F[inner] / val_f[inner, None] + 2.0 * R[inner] / nn[:, None]
                 + (nn[:, None] - 3.0) * v[inner]) / nn[:, None]
    bd = isb & (bdeg == 2) & (val_f > 1)
    if corner is not None:
        bd &= ~corner
    nv[bd] = 0.75 * v[bd] + 0.125 * bsum[bd]
    nv[isb & ~bd] = v[isb & ~bd]
    newv = np.concatenate([nv, ep, fp])
    eoff, foff = n, n + len(uk)
    fi = np.arange(m)
    child = [np.stack([quads[:, k], eoff + inv[:, k], foff + fi, eoff + inv[:, (k + 3) & 3]], 1)
             for k in range(4)]
    newq = np.concatenate(child)
    newparent = np.concatenate([parent] * 4)
    newcorner = None
    if corner is not None:
        newcorner = np.zeros(len(newv), bool)
        newcorner[:n] = corner
    newsharp = None
    if is_sharp.any():
        ei = np.nonzero(is_sharp)[0]
        newsharp = np.sort(np.concatenate([np.stack([ea[ei], eoff + ei], 1),
                                           np.stack([eb[ei], eoff + ei], 1)]), 1)
    return newv, newq, newparent, newcorner, newsharp


def residual_to_original(mesh: Mesh, levels: int = 2) -> Dict[str, float]:
    """每个原顶点到笼的细分曲面的距离（毫米）。曲面取 Catmull–Clark 细分 levels 次的网格
    （模板面片逼近的就是这张极限曲面）。每个原顶点只在「代表它的笼顶点」相邻的面细分出来
    的小面里找最近点，不跨层。"""
    if len(mesh.quads) == 0:
        return {"median_mm": 0.0, "p95_mm": 0.0, "max_mm": 0.0, "n": 0}
    sv, sq, par, cr = mesh.v, mesh.quads, None, (mesh.fixed | mesh.feature)
    sh = mesh.crease if mesh.crease is not None and len(mesh.crease) else None
    for _ in range(levels):
        sv, sq, par, cr, sh = _subdivide(sv, sq, cr, par, sh)
    order = np.argsort(par, kind="stable")
    ps = par[order]
    starts = np.searchsorted(ps, np.arange(len(mesh.quads)))
    ends = np.searchsorted(ps, np.arange(len(mesh.quads)), side="right")
    n = len(mesh.v)
    faces_of: List[List[int]] = [[] for _ in range(n)]
    for f, q in enumerate(mesh.quads.tolist()):
        for x in q:
            faces_of[x].append(f)
    d = []
    for i in range(n):
        fs = faces_of[i]
        if not fs:
            continue
        sub = np.concatenate([order[starts[f]:ends[f]] for f in fs])
        q = sq[sub]
        tp = np.concatenate([sv[q[:, [0, 1, 2]]], sv[q[:, [0, 2, 3]]]])
        for o in mesh.reps[i]:
            c = _closest_on_triangles(mesh.orig_v[o], tp)
            d.append(np.linalg.norm(c - mesh.orig_v[o]))
    d = np.array(d) * 1000.0 if d else np.zeros(1)
    return {"median_mm": float(np.median(d)), "p95_mm": float(np.percentile(d, 95)),
            "max_mm": float(d.max()), "n": int(len(d))}


def detect_creases(orig_v: np.ndarray, orig_t: np.ndarray, angle_deg: float = 50.0,
                   min_chain: int = 3) -> np.ndarray:
    """从三角网格里找折痕边：两侧三角形法线夹角不小于 angle_deg 的流形内部边，
    并且连成的折痕线至少有 min_chain 条边（零星的尖边不算）。返回 (k,2) 顶点编号。"""
    v = np.asarray(orig_v, np.float64)
    t = np.asarray(orig_t, np.int64).reshape(-1, 3)
    n = len(v)
    if len(t) == 0:
        return np.zeros((0, 2), np.int64)
    nrm = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    ln = np.linalg.norm(nrm, axis=1)
    good = ln > 1e-18
    nrm[good] /= ln[good, None]
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    f = np.tile(np.arange(len(t)), 3)
    key = _edge_keys(e[:, 0], e[:, 1], n)
    o = np.argsort(key, kind="stable")
    key, f = key[o], f[o]
    uk, start, cnt = np.unique(key, return_index=True, return_counts=True)
    two = cnt == 2
    a, b = f[start[two]], f[start[two] + 1]
    cs = (nrm[a] * nrm[b]).sum(1)
    sharp = good[a] & good[b] & (cs <= np.cos(np.radians(angle_deg)))
    ck = uk[two][sharp]
    if len(ck) == 0:
        return np.zeros((0, 2), np.int64)
    ed = np.stack([ck // n, ck % n], 1)
    # 连通的折痕线（按公共顶点连通）至少 min_chain 条边
    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for x, y in ed.tolist():
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry
    root = np.array([find(int(x)) for x in ed[:, 0]])
    ur, inv, c = np.unique(root, return_inverse=True, return_counts=True)
    return ed[c[inv] >= int(min_chain)]


def mesh_stats(mesh: Mesh) -> Dict[str, float]:
    n = len(mesh.v)
    euler, nm, pinch, nb = _topology_signature(mesh.quads, mesh.tris, n)
    val = np.bincount(mesh.quads.ravel(), minlength=n) if len(mesh.quads) else np.zeros(n, int)
    return {"vertices": _live_vertices(mesh), "quads": int(len(mesh.quads)),
            "tris": int(len(mesh.tris)), "euler": euler, "nonmanifold_edges": nm,
            "boundary_pinch": pinch, "boundary_edges": nb,
            "max_valence": int(val.max()) if n else 0}


# --------------------------------------------------------------------------- #
# 多个分量共用一份预算
# --------------------------------------------------------------------------- #

def simplify_group(meshes: List[Mesh], total_target: int, cost0: float = 2e-5,
                   growth: float = 1.25, history: Optional[list] = None,
                   floors: Optional[Sequence[int]] = None, verbose: bool = False,
                   max_tau: Optional[float] = None) -> float:
    """把一组分量减到总顶点数不超过 total_target。

    所有分量共用一个代价门槛 τ：每个分量各自收缩到「最便宜的弦也比 τ 贵」为止，然后把 τ
    放大一档再来。代价是到原曲面的加权平方距离，可以跨分量比较，所以这等价于在所有分量
    里统一挑最便宜的弦收缩——点数自然流向弯得厉害、细节多的分量。
    floors[i] 是第 i 个分量的顶点数下限。返回最后用到的 τ。
    history 若给出，每档追加 (τ, 总顶点数, 各分量顶点数列表)。
    max_tau 是 τ 的上限（米）：到了上限还没减到目标就停下，返回时总数会高于目标。
    没有上限时，个别抽不动的分量会把 τ 顶到很大，别的分量被压坏来替它凑数。
    """
    tau = cost0
    floors = list(floors) if floors is not None else [0] * len(meshes)
    for m, fl in zip(meshes, floors):     # 先把三角形消掉，这一步不受 τ 约束，但遵守下限
        if len(m.tris):
            simplify(m, target=10 ** 9, remove_tris=True, floor=fl)
    while True:
        total = sum(_live_vertices(m) for m in meshes)
        if history is not None:
            history.append((tau, total, [_live_vertices(m) for m in meshes]))
        if verbose:
            print(f"  tau {tau:.2e} total {total}")
        if total <= total_target:
            return tau
        before = total
        over = total - total_target
        for m, fl in zip(meshes, floors):
            nv = _live_vertices(m)
            if nv <= fl:
                continue
            # 最后一档只允许减掉还多出来的部分，免得一步迈过头
            simplify(m, target=max(fl, nv - over), max_cost=tau, remove_tris=False)
            over = sum(_live_vertices(x) for x in meshes) - total_target
            if over <= 0:
                break
        after = sum(_live_vertices(m) for m in meshes)
        if after == before and tau > 1.0:
            return tau                    # 再放大门槛也减不动了
        if max_tau is not None and tau >= max_tau:
            return tau
        tau *= growth
        if max_tau is not None:
            tau = min(tau, max_tau)
