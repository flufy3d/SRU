"""Loop–Schaefer 几何面片模板（M2.4，离线工具，允许浮点/Fraction）。

依据：
  Charles Loop, Scott Schaefer, "Approximating Catmull-Clark Subdivision
  Surfaces with Bicubic Patches", ACM TOG 27(1), 2008（技术报告 MSR-TR-2007-44）。
  - 规则情形：Figure 4 的 mask a/b/c，等价于均匀双三次 B 样条 -> Bézier。
  - 任意价：Figure 5 的 generalized masks
      interior: (n V + 2 E1 + 2 E2 + D) / (n+5)
      edge:     (2n V + 4 W + 2(B1+B2) + (A1+A2)) / (2(n+5))
      corner:   (n^2 V + 4 Σ edge-neighbors + Σ face-diagonals) / (n(n+5))
  - 边界：Appendix A / Figure 13–14
      corner (>=2 faces): (4V + Wprev + Wnext)/6；one face: V
      boundary edge point: (2V + W)/3
      interior near boundary: (2k V + 2E_boundary + 2E_interior + D)/(2k+5)
                              one face: (4V + 2E1 + 2E2 + D)/9
  v0 只实现几何面片（位置），不实现切向面片。

每个面片 16 个 Bézier 控制点 = 稀疏权重 × 该面片邻域笼顶点。
权重用 Fraction 精确构造，再统一量化到 Q=14 的整数；每行权重和恰为 2^14
（把舍入余数加到最后一项/最大项上，见 `_quantize_row`）。
相同局部连接（角点价、边界）的行使用同一模板；模板表按「权重序列」去重。
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, List, Tuple

import numpy as np

WEIGHT_FRAC_BITS = 14
WEIGHT_ONE = 1 << WEIGHT_FRAC_BITS


def _q(w: Fraction) -> int:
    """Fraction -> Q14 整数，最近舍入（半入远离零）。"""
    num = w.numerator * WEIGHT_ONE
    den = w.denominator
    if num >= 0:
        return (num + den // 2) // den
    return -((-num + den // 2) // den)


def _quantize_row(row: Dict[int, Fraction]) -> Dict[int, int]:
    """量化一行；把舍入余数加到最后一项，保证和 = 2^14。"""
    if not row:
        return {}
    items = sorted(row.items())
    out = {v: _q(w) for v, w in items}
    diff = WEIGHT_ONE - sum(out.values())
    if diff:
        # 加到绝对值最大的项上
        vmax = max(out, key=lambda v: abs(out[v]))
        out[vmax] += diff
    return {v: w for v, w in out.items() if w != 0}


# --------------------------------------------------------------------------- #
# 连接关系
# --------------------------------------------------------------------------- #


@dataclass
class CageTopology:
    vertices: np.ndarray
    quads: np.ndarray
    edge_faces: Dict[Tuple[int, int], List[Tuple[int, int, int]]]
    vertex_faces: Dict[int, List[int]]
    vertex_edges: Dict[int, List[Tuple[int, int]]]
    boundary_edges: set
    valence: np.ndarray
    boundary: np.ndarray
    crease_edges: set = None
    crease_deg: np.ndarray = None
    degenerate: np.ndarray = None

    def is_sharp(self, v: int) -> bool:
        return self.crease_deg is not None and int(self.crease_deg[v]) > 0

    def is_corner(self, v: int) -> bool:
        """折痕角点：折痕边数不是 2（端点、交汇点）。位置冻结、角控制点等于笼顶点。"""
        return self.crease_deg is not None and int(self.crease_deg[v]) not in (0, 2)

    @property
    def num_vertices(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def num_faces(self) -> int:
        return int(self.quads.shape[0])


def build_topology(vertices: np.ndarray, quads: np.ndarray, crease=None) -> CageTopology:
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    q = np.asarray(quads, dtype=np.int64).reshape(-1, 4)
    edge_faces: Dict[Tuple[int, int], List[Tuple[int, int, int]]] = defaultdict(list)
    vertex_faces: Dict[int, List[int]] = defaultdict(list)
    vertex_edges: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    degenerate = np.zeros(q.shape[0], dtype=bool)
    for fi, f in enumerate(q):
        for i in range(4):
            a, b = int(f[i]), int(f[(i + 1) % 4])
            if a == b:
                # 退化边（三角形切面 [a,b,c,c]）：不是一条边，不参与价数/邻接
                degenerate[fi] = True
                continue
            k = (a, b) if a < b else (b, a)
            edge_faces[k].append((fi, a, b))
            if k not in vertex_edges[a]:
                vertex_edges[a].append(k)
            if k not in vertex_edges[b]:
                vertex_edges[b].append(k)
        for x in f:
            vertex_faces[int(x)].append(fi)
    boundary_edges = {k for k, lst in edge_faces.items() if len(lst) == 1}
    valence = np.zeros(v.shape[0], dtype=np.int64)
    for k in edge_faces:
        valence[k[0]] += 1
        valence[k[1]] += 1
    boundary = np.zeros(v.shape[0], dtype=bool)
    for a, b in boundary_edges:
        boundary[a] = True
        boundary[b] = True
    crease_edges = set()
    crease_deg = np.zeros(v.shape[0], dtype=np.int64)
    if crease is not None and len(np.asarray(crease).reshape(-1, 2)):
        for a, b in np.asarray(crease, np.int64).reshape(-1, 2).tolist():
            a, b = int(a), int(b)
            if a == b:
                continue
            k = (a, b) if a < b else (b, a)
            if k not in crease_edges:
                crease_edges.add(k)
                crease_deg[a] += 1
                crease_deg[b] += 1
    return CageTopology(v, q, dict(edge_faces), dict(vertex_faces),
                        dict(vertex_edges), boundary_edges, valence, boundary,
                        crease_edges, crease_deg, degenerate)


def _other_face_vertices(topo: CageTopology, edge: Tuple[int, int], face: int):
    """共享 edge 的另一个四边面（不含 face）的另外两个顶点。"""
    for fj, u, w in topo.edge_faces.get(edge, []):
        if fj == face:
            continue
        f = topo.quads[fj]
        return [int(x) for x in f if int(x) not in edge]
    return None


def _face_other(f, a, b):
    """四边面 f 中除 a、b 外的两个顶点。"""
    return [int(x) for x in f if int(x) != a and int(x) != b]


# --------------------------------------------------------------------------- #
# 面片行
# --------------------------------------------------------------------------- #


def _corner_row(topo: CageTopology, v: int) -> Dict[int, Fraction]:
    n = int(topo.valence[v])
    if topo.crease_deg is not None and int(topo.crease_deg[v]) > 0:
        if int(topo.crease_deg[v]) != 2:
            # 折痕角点（端点、≥3 条折痕交汇）：位置冻结，角控制点就是笼顶点
            return {v: Fraction(1)}
        # 普通折痕点：与网格边界同一套三次 B 样条规则（4V + 两个折痕邻点)/6
        nb = []
        for a, b in topo.vertex_edges[v]:
            k = (a, b) if a < b else (b, a)
            if k in topo.crease_edges:
                nb.append(int(b if a == v else a))
        nb = sorted(set(nb))
        if len(nb) >= 2:
            return {v: Fraction(4, 6), nb[0]: Fraction(1, 6), nb[1]: Fraction(1, 6)}
        return {v: Fraction(1)}
    if topo.boundary[v]:
        # 边界顶点：相邻边界边
        bneigh = []
        for a, b in topo.vertex_edges[v]:
            if (a, b) in topo.boundary_edges or (b, a) in topo.boundary_edges:
                other = b if a == v else a
                bneigh.append(int(other))
        bneigh = sorted(set(bneigh))
        if len(bneigh) >= 2:
            return {v: Fraction(4, 6), bneigh[0]: Fraction(1, 6), bneigh[1]: Fraction(1, 6)}
        return {v: Fraction(1)}
    # 内部：n^2 V + 4 Σ edge-neighbors + Σ face-diagonals
    row = {v: Fraction(n * n, n * (n + 5))}
    for a, b in topo.vertex_edges[v]:
        other = b if a == v else a
        row[int(other)] = row.get(int(other), Fraction(0)) + Fraction(4, n * (n + 5))
    seen_diag = set()
    for fi in topo.vertex_faces.get(v, []):
        f = [int(x) for x in topo.quads[fi]]
        # 对角顶点：与 v 不相邻的另一个顶点
        idx = f.index(v) if v in f else -1
        if idx < 0:
            continue
        diag = f[(idx + 2) % 4]
        key = (fi, diag)
        if key in seen_diag:
            continue
        seen_diag.add(key)
        row[int(diag)] = row.get(int(diag), Fraction(0)) + Fraction(1, n * (n + 5))
    return row


def _interior_row(topo: CageTopology, v: int, e1: int, e2: int, d: int) -> Dict[int, Fraction]:
    n = int(topo.valence[v])
    if topo.boundary[v] or topo.is_sharp(v):
        # 折痕顶点跨折痕方向不做切向连续：按「带边界的内部点」推，两侧各算各的
        # 边界顶点被 k 个四边面包含；n = 2k（论文 Appendix A）
        k = len({fi for fi in topo.vertex_faces.get(v, [])})
        if k <= 1:
            den = 9
            return {v: Fraction(4, den), e1: Fraction(2, den),
                    e2: Fraction(2, den), d: Fraction(1, den)}
        den = 2 * k + 5
        return {v: Fraction(2 * k, den), e1: Fraction(2, den),
                e2: Fraction(2, den), d: Fraction(1, den)}
    den = n + 5
    return {v: Fraction(n, den), e1: Fraction(2, den),
            e2: Fraction(2, den), d: Fraction(1, den)}


def _edge_row(topo: CageTopology, v: int, w: int, face: int) -> Dict[int, Fraction]:
    """边 V->W 上、离 V 1/3 处的 Bézier 边控制点。"""
    edge = (v, w) if v < w else (w, v)
    if edge in topo.boundary_edges or (topo.crease_edges and edge in topo.crease_edges):
        # 折痕边与网格边界一样：只由该边两个端点决定（两侧逐位相同、公共边不裂缝）
        return {v: Fraction(2, 3), w: Fraction(1, 3)}
    n = int(topo.valence[v])
    if topo.boundary[v]:
        n = 2 * len(topo.vertex_faces.get(v, []))
    den = 2 * (n + 5)
    row = {v: Fraction(2 * n, den), w: Fraction(4, den)}
    # 两个相邻面各贡献：靠近 V 的另一个顶点权重 2，靠近 W 的另一个顶点权重 1
    for fj, u, ww in topo.edge_faces.get(edge, []):
        f = topo.quads[fj]
        others = [int(x) for x in f if int(x) not in (v, w)]
        # 判断哪个与 V 相邻（在面内相邻），哪个与 W 相邻
        for x in others:
            # 面内相邻关系
            if (abs(list(f).index(x) - list(f).index(v)) % 4) in (1, 3):
                row[x] = row.get(x, Fraction(0)) + Fraction(2, den)
            else:
                row[x] = row.get(x, Fraction(0)) + Fraction(1, den)
    return row


def build_patch_rows(topo: CageTopology):
    """返回每个面片的 16 行（每行 dict 顶点->Fraction）；按 Fig.3 顺序。"""
    P = topo.num_faces
    rows_all = []
    corner_cache = {}
    edge_cache = {}
    for fi in range(P):
        c = [int(x) for x in topo.quads[fi]]  # c0,c1,c2,c3
        # 角点行
        def corner(v):
            if v not in corner_cache:
                corner_cache[v] = _corner_row(topo, v)
            return dict(corner_cache[v])

        # 边点：按面内方向 (v,w) 缓存；相邻面反向时用 (w,v) 的同一个点
        def edge(v, w):
            key = (v, w)
            if key not in edge_cache:
                edge_cache[key] = _edge_row(topo, v, w, fi)
            return dict(edge_cache[key])

        # 16 个控制点的行，Fig.3：
        # v=0: b00(c0), b10(edge 1/3 c0->c1), b20(edge 2/3 c0->c1), b30(c1)
        # v=1: b01(edge 1/3 c0->c3), b11(near c0), b21(near c1), b31(edge 1/3 c1->c2)
        # v=2: b02(edge 2/3 c0->c3), b12(near c3), b22(near c2), b32(edge 2/3 c1->c2)
        # v=3: b03(c3), b13(edge 1/3 c3->c2), b23(edge 2/3 c3->c2), b33(c2)
        # 注意 edge(v,w) 返回离 v 1/3 的点；2/3 点用 edge(w,v)。
        r = [None] * 16
        r[0] = corner(c[0])
        r[1] = edge(c[0], c[1])
        r[2] = edge(c[1], c[0])
        r[3] = corner(c[1])
        r[4] = edge(c[0], c[3])
        r[5] = _interior_row(topo, c[0], c[1], c[3], c[2])
        r[6] = _interior_row(topo, c[1], c[2], c[0], c[3])
        r[7] = edge(c[1], c[2])
        r[8] = edge(c[3], c[0])
        r[9] = _interior_row(topo, c[3], c[0], c[2], c[1])
        r[10] = _interior_row(topo, c[2], c[3], c[1], c[0])
        r[11] = edge(c[2], c[1])
        r[12] = corner(c[3])
        r[13] = edge(c[3], c[2])
        r[14] = edge(c[2], c[3])
        r[15] = corner(c[2])
        if topo.degenerate is not None and bool(topo.degenerate[fi]):
            # 三角形切面 [a,b,c,c]：整条退化边（v=1 的四个控制点 b03/b13/b23/b33）
            # 都等于角点 c 的角控制点 → 面片边界收成一点，形如平面三角形。
            last = corner(c[3])
            r[12] = dict(last)
            r[13] = dict(last)
            r[14] = dict(last)
            r[15] = dict(last)
        rows_all.append(r)
    return rows_all


@dataclass
class StencilMesh:
    vertices: np.ndarray
    quads: np.ndarray
    topo: CageTopology
    patch_neighbors: List[np.ndarray]
    patch_template: np.ndarray
    template_rows: List[List[np.ndarray]]  # whole-patch 模板（仅用于存储对比）
    template_kmax: int
    patch_row_template: np.ndarray = None
    row_template_weights: List[np.ndarray] = None
    patch_row_local: List[List[np.ndarray]] = None
    row_template_slots: List[List[np.ndarray]] = None   # 每行模板的 16 行 slot 序列
    stats: dict = field(default_factory=dict)

    @property
    def num_patches(self) -> int:
        return len(self.patch_neighbors)

    @property
    def num_vertices(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def num_templates(self) -> int:
        return len(self.template_rows)

    @property
    def num_row_templates(self) -> int:
        return len(self.row_template_weights) if self.row_template_weights is not None else 0


def build_stencils(vertices: np.ndarray, quads: np.ndarray, frac_bits: int = WEIGHT_FRAC_BITS,
                   crease=None) -> StencilMesh:
    topo = build_topology(vertices, quads, crease=crease)
    rows_all = build_patch_rows(topo)
    patch_neighbors = []
    patch_template = np.zeros(topo.num_faces, dtype=np.int64)
    template_map: Dict[tuple, int] = {}
    template_rows: List[List[np.ndarray]] = []
    template_kmax = 0
    row_template_map: Dict[tuple, int] = {}
    row_template_weights: List[np.ndarray] = []
    row_template_slots: List[List[np.ndarray]] = []
    patch_row_template = np.zeros((topo.num_faces, 16), dtype=np.int64)
    patch_row_local: List[List[np.ndarray]] = []
    k_hist: Dict[int, int] = defaultdict(int)
    macs = 0
    for fi, rows in enumerate(rows_all):
        qrows = [_quantize_row(r) for r in rows]
        # 按 (权重降序, 价, 边界) 排序；同权同价的顶点在模板里可互换。
        ordered = [sorted(row.items(), key=lambda kv: (-kv[1], int(topo.valence[kv[0]]),
                                                        int(topo.boundary[kv[0]]), kv[0]))
                   for row in qrows]
        # 规范角色顺序：邻域按「角点 -> 各角点一环」排列，行内按 slot 升序
        cslots, slot_of = _canonical_slots(topo, fi)
        local = slot_of
        neigh = list(cslots)
        resorted = []
        for items in ordered:
            items2 = sorted(items, key=lambda kv: local.get(kv[0], 10 ** 6))
            resorted.append(items2)
        ordered = resorted
        # 模板 key：每行的 (局部索引, 权重)。模板表按局部索引顺序存权重。
        row_idx = []
        row_w = []
        for items in ordered:
            row_idx.append(tuple(local[v] for v, _ in items))
            row_w.append(tuple(w for _, w in items))
        key = tuple(zip(row_idx, row_w))
        tid = template_map.get(key)
        if tid is None:
            tid = len(template_rows)
            template_map[key] = tid
            trows = []
            kmax = 0
            for idx, w in zip(row_idx, row_w):
                trows.append((np.asarray(idx, dtype=np.int64),
                              np.asarray(w, dtype=np.int64)))
                kmax = max(kmax, len(w))
            template_rows.append(trows)
            template_kmax = max(template_kmax, kmax)
        patch_neighbors.append(np.asarray(neigh, dtype=np.int64))
        patch_template[fi] = tid
        # 行模板：按「权重 + 局部索引序列」去重。局部索引序列由该片的邻域
        # 顺序（按行首次出现排列）唯一决定，所以同一模板的片序列相同 ——
        # 每片只存行模板号，索引序列存在模板表里（资产格式 mode=2）。
        locals_row = []
        for k, (idx, w) in enumerate(zip(row_idx, row_w)):
            keyw = (tuple(w), tuple(idx))
            rid = row_template_map.get(keyw)
            if rid is None:
                rid = len(row_template_weights)
                row_template_map[keyw] = rid
                row_template_weights.append(np.asarray(w, dtype=np.int64))
                row_template_slots.append(np.asarray(idx, dtype=np.int64))
            patch_row_template[fi, k] = rid
            locals_row.append(np.asarray(idx, dtype=np.int64))
        patch_row_local.append(locals_row)
        k_hist[len(neigh)] += 1
        macs += sum(len(items) for items in ordered)

    stats = {
        "num_patches": int(topo.num_faces),
        "num_vertices": int(topo.num_vertices),
        "num_templates": int(len(template_rows)),
        "template_kmax": int(template_kmax),
        "patch_k_min": int(min(k_hist)) if k_hist else 0,
        "patch_k_max": int(max(k_hist)) if k_hist else 0,
        "patch_k_mean": float(np.mean([k for k, c in k_hist.items() for _ in range(c)])) if k_hist else 0.0,
        "patch_k_hist": {int(k): int(c) for k, c in sorted(k_hist.items())},
        "macs_total": int(macs),
        "macs_per_patch": float(macs / max(topo.num_faces, 1)),
        "weight_frac_bits": int(frac_bits),
        "template_weight_count": int(sum(len(w) for t in template_rows for _, w in t)),
        "num_row_templates": int(len(row_template_weights)),
        "row_template_weight_count": int(sum(len(w) for w in row_template_weights)),
        "row_local_index_count": int(sum(len(x) for rows in patch_row_local for x in rows)),
    }
    # 存储量（字节）：patch 邻居 + 行模板 id + 行局部索引 + 行模板表
    n_patch = topo.num_faces
    kbytes = sum(len(neigh) for neigh in patch_neighbors) * 2
    rid_bytes = n_patch * 16 * 2
    local_bytes = stats["row_local_index_count"] * 1
    table_bytes = stats["row_template_weight_count"] * 2
    stats["storage_bytes_row_template"] = int(kbytes + rid_bytes + local_bytes + table_bytes)
    stats["storage_bytes_whole_patch"] = int(
        kbytes + n_patch * 2
        + len(template_rows) * 16 * template_kmax * 2)
    return StencilMesh(topo.vertices, topo.quads, topo, patch_neighbors,
                       patch_template, template_rows, template_kmax,
                       patch_row_template, row_template_weights, patch_row_local,
                       stats=stats, row_template_slots=row_template_slots)


def apply_stencils_float(vertices: np.ndarray, st: StencilMesh) -> np.ndarray:
    """用模板导出每片 16 个 Bézier 控制点（浮点，离线拟合用）。"""
    v = np.asarray(vertices, dtype=np.float64)
    P = st.num_patches
    out = np.zeros((P, 16, 3), dtype=np.float64)
    for fi in range(P):
        neigh = st.patch_neighbors[fi]
        for k in range(16):
            rid = int(st.patch_row_template[fi, k])
            idx = st.patch_row_local[fi][k]
            w = st.row_template_weights[rid]
            out[fi, k] = (w[:, None] * v[neigh[idx]]).sum(axis=0) / float(WEIGHT_ONE)
    return out.reshape(P, 4, 4, 3)


def apply_stencils_int(vertices_q: np.ndarray, st: StencilMesh, frac_bits: int = WEIGHT_FRAC_BITS):
    """整数模板：笼顶点定点 -> 每片 16 个定点 Bézier 控制点。

    权重为 Q14 整数；乘加用 int64 精确求和，最后只做一次 round_div(2^14)。
    """
    v = np.asarray(vertices_q, dtype=np.int64)
    P = st.num_patches
    out = np.zeros((P, 16, 3), dtype=np.int64)
    one = 1 << int(frac_bits)
    for fi in range(P):
        neigh = st.patch_neighbors[fi]
        for k in range(16):
            rid = int(st.patch_row_template[fi, k])
            idx = st.patch_row_local[fi][k]
            w = st.row_template_weights[rid]
            acc = (w[:, None] * v[neigh[idx]]).sum(axis=0)
            out[fi, k] = _round_div(acc, one)
    return out.reshape(P, 4, 4, 3)


def _round_div(a, b: int):
    a = np.asarray(a, dtype=np.int64)
    b = int(b)
    if b < 0:
        a = -a
        b = -b
    return np.where(a >= 0, (a + b // 2) // b, -((-a + b // 2) // b))


# --------------------------------------------------------------------------- #
# 规范角色排序（M2.4b 存储压缩）
# --------------------------------------------------------------------------- #
#
# 每片的 16 行用到的顶点只可能来自：
#   slot 0..3   面片四个角点 c0..c3
#   slot 4..11  四条边各自「另一侧的面」的两个顶点（近 c_i / 近 c_{i+1}）
#   slot 12..15 边界角点的环外边界邻居（很少用）
# 只要把每片邻域按这个固定顺序排好，每一行用到的局部索引就只取决于
# 该片的局部连接（也就是行模板），不需要逐片存。`build_stencils` 同时
# 算好这张 slot 表；资产格式 mode=2 只存 slot 表 + 行模板号 + 模板里的
# slot 序列，读回时再展开成 patch_row_local，渲染通路不变。


def _patch_slots(topo: CageTopology, fi: int):
    """返回 (slots, 全局顶点->slot 映射, 每行 slot 序列, 是否有未映射项)。"""
    c = [int(x) for x in topo.quads[fi]]
    slots: List[int] = list(c) + [0] * 8 + [0] * 4
    have = [False] * 16
    for i in range(4):
        have[i] = True

    def edge_other(i):
        a, b = c[i], c[(i + 1) % 4]
        edge = (a, b) if a < b else (b, a)
        for fj, u, w in topo.edge_faces.get(edge, []):
            if fj == fi:
                continue
            f = [int(x) for x in topo.quads[fj]]
            others = [x for x in f if x not in (a, b)]
            # 在邻面里与 a / b 相邻的那个
            na = nb = None
            for x in others:
                xa = abs(f.index(x) - f.index(a)) % 4
                xb = abs(f.index(x) - f.index(b)) % 4
                if xa in (1, 3):
                    na = x
                elif xb in (1, 3):
                    nb = x
            if na is None and others:
                na = others[0]
            if nb is None and len(others) > 1:
                nb = others[1]
            return na, nb
        return None, None

    for i in range(4):
        na, nb = edge_other(i)
        if na is not None:
            slots[4 + 2 * i] = int(na)
            have[4 + 2 * i] = True
        if nb is not None:
            slots[5 + 2 * i] = int(nb)
            have[5 + 2 * i] = True
    # 边界角点的环外邻居
    for i in range(4):
        v = c[i]
        if not topo.boundary[v]:
            continue
        extra = None
        for a, b in topo.vertex_edges[v]:
            k = (a, b) if a < b else (b, a)
            if k not in topo.boundary_edges:
                continue
            other = b if a == v else a
            if other not in slots:
                extra = int(other)
                break
        slots[12 + i] = int(extra) if extra is not None else 0
        have[12 + i] = True if extra is not None else False
    return slots, have


def _canonical_slots(topo: CageTopology, fi: int):
    """按「角点 -> 各角点的一环（按环上角度）」的规范顺序排邻域。

    返回 (slots, slot_of)：slots 是全局顶点索引列表（可能有重复，重复是
    安全的，因为同一个顶点在环上的两个位置都指向它），slot_of 是
    顶点 -> 第一个 slot 的映射。角点固定占 0..3。
    """
    c = [int(x) for x in topo.quads[fi]]
    v = topo.vertices
    slots: List[int] = list(c)
    used = set(c)
    # 面片法线（用于排序一环）
    p = v[c]
    nrm = np.cross(p[2] - p[0], p[3] - p[1])
    ln = float(np.linalg.norm(nrm))
    nrm = nrm / ln if ln > 1e-12 else np.array([0.0, 0.0, 1.0])
    for i in range(4):
        vv = c[i]
        ring = []
        for a, b in topo.vertex_edges.get(vv, []):
            other = b if a == vv else a
            if other in used:
                continue
            ring.append(int(other))
        for fj in topo.vertex_faces.get(vv, []):
            f = [int(x) for x in topo.quads[fj]]
            idx = f.index(vv)
            diag = f[(idx + 2) % 4]
            if diag not in used:
                ring.append(int(diag))
        ring = sorted(set(ring))
        if len(ring) > 1:
            # 以「指向下一个角点」的方向为 0 角，按环上角度排序
            base = v[c[(i + 1) % 4]] - v[vv]
            base = base - nrm * float(base @ nrm)
            lb = np.linalg.norm(base)
            if lb < 1e-12:
                base = v[c[(i - 1) % 4]] - v[vv]
                base = base - nrm * float(base @ nrm)
                lb = np.linalg.norm(base)
            base = base / lb if lb > 1e-12 else np.array([1.0, 0.0, 0.0])
            side = np.cross(nrm, base)
            ang = []
            for x in ring:
                d = v[x] - v[vv]
                d = d - nrm * float(d @ nrm)
                ang.append((float(np.arctan2(d @ side, d @ base)), x))
            ang.sort()
            ring = [x for _, x in ang]
        slots.extend(ring)
    slot_of: Dict[int, int] = {}
    uniq: List[int] = []
    for x in slots:
        if x not in slot_of:
            slot_of[x] = len(uniq)
            uniq.append(x)
    return uniq, slot_of


# --------------------------------------------------------------------------- #
# 面片几何自检（M2.4c）
# --------------------------------------------------------------------------- #
#
# 模板算错（角色排序错、索引错、边界规则错）的后果不是崩溃，而是面片静默塌成
# 一条线：顶点数、面积都在，渲染出来却是几个像素。所以每次编译都做两项与模板
# 实现无关的检查：
#
#   1. 角点检查：每片 4 个角的 Bézier 控制点必须等于该笼顶点的 Catmull–Clark
#      极限位置（内部 (n^2 V + 4 ΣE + ΣD)/(n(n+5))；边界 (4V + W1 + W2)/6）。
#      这里从拓扑重新算一遍，不读模板行，因此能抓到「权重配到错误的笼顶点」。
#   2. 面积检查：16 个控制点围成的控制网面积与笼上该四边面面积同量级。
#      比值 < 0.2 视为塌陷（编译报错）；> 5 说明笼上那个四边面本身退化
#      （顶点几乎共线），面片本身没塌，按警告列出。

AREA_RATIO_LOW = 0.2
AREA_RATIO_HIGH = 5.0
# Q14 权重量化会带来 ~1e-4 m 量级的角点噪声，所以容差取 1 mm：
# 角色配错（把行权重给到相邻笼顶点）移动的是毫米到厘米量级。
CORNER_TOL_M = 1e-3


class PatchGeometryError(Exception):
    """模板产出了塌陷的面片。"""


def patch_control_points(vertices: np.ndarray, st: StencilMesh) -> np.ndarray:
    """向量化导出每片 16 个控制点（浮点）。形状 (P,4,4,3)。"""
    v = np.asarray(vertices, dtype=np.float64)
    P = st.num_patches
    K = 1
    for rows in st.patch_row_local:
        for a in rows:
            K = max(K, int(len(a)))
    idx = np.zeros((P, 16, K), dtype=np.int64)
    w = np.zeros((P, 16, K), dtype=np.float64)
    for p in range(P):
        neigh = np.asarray(st.patch_neighbors[p], dtype=np.int64)
        for k in range(16):
            loc = np.asarray(st.patch_row_local[p][k], dtype=np.int64)
            ww = np.asarray(st.row_template_weights[int(st.patch_row_template[p, k])],
                            dtype=np.float64) / float(WEIGHT_ONE)
            n = min(int(len(loc)), int(len(ww)))
            idx[p, k, :n] = neigh[loc[:n]]
            w[p, k, :n] = ww[:n]
    return (v[idx] * w[..., None]).sum(axis=2).reshape(P, 4, 4, 3)


def control_net_area(C: np.ndarray) -> np.ndarray:
    """16 个控制点围成的控制网面积（3×3 个子四边形三角化）。"""
    p = np.asarray(C, dtype=np.float64).reshape(-1, 4, 4, 3)
    s = np.zeros(p.shape[0], dtype=np.float64)
    for j in range(3):
        for i in range(3):
            q00 = p[:, j, i]
            q10 = p[:, j, i + 1]
            q01 = p[:, j + 1, i]
            q11 = p[:, j + 1, i + 1]
            s += 0.5 * np.linalg.norm(np.cross(q10 - q00, q01 - q00), axis=1)
            s += 0.5 * np.linalg.norm(np.cross(q11 - q10, q01 - q10), axis=1)
    return s


def catmull_clark_limit_positions(vertices: np.ndarray, quads: np.ndarray,
                                  return_affine: bool = False, crease=None):
    """Catmull–Clark 极限位置规则，直接由拓扑算（不经过模板行）。

    极限位置规则的前提是「角点 mask 权重和为 1」。面上出现非流形捏点
    （一条边被 3 个以上四边面共用、或一个顶点上有多片独立的扇）时，
    Σ权重 > 1，规则不再成立；`return_affine=True` 时同时返回每个顶点
    是否满足该前提，供自检把「非流形」和「角色配错」分开。
    """
    topo = build_topology(vertices, quads, crease=crease)
    v = np.asarray(vertices, dtype=np.float64)
    out = np.zeros_like(v)
    affine = np.ones(topo.num_vertices, dtype=bool)
    for vi in range(topo.num_vertices):
        n = int(topo.valence[vi])
        edges = topo.vertex_edges.get(vi, [])
        faces = topo.vertex_faces.get(vi, [])
        if n == 0 or not faces:
            out[vi] = v[vi]
            continue
        if topo.is_sharp(vi):
            # 折痕：普通折痕点走边界三次 B 样条 (4V + 两邻点)/6；角点不动
            if int(topo.crease_deg[vi]) == 2:
                nb = [int(b if a == vi else a) for a, b in edges
                      if ((a, b) if a < b else (b, a)) in topo.crease_edges]
                nb = sorted(set(nb))
                out[vi] = ((4.0 * v[vi] + v[nb[0]] + v[nb[1]]) / 6.0
                           if len(nb) >= 2 else v[vi])
            else:
                out[vi] = v[vi]
            continue
        if topo.boundary[vi]:
            bneigh = []
            for a, b in edges:
                k = (a, b) if a < b else (b, a)
                if k in topo.boundary_edges:
                    bneigh.append(int(b if a == vi else a))
            bneigh = sorted(set(bneigh))
            if len(bneigh) >= 2:
                out[vi] = (4.0 * v[vi] + v[bneigh[0]] + v[bneigh[1]]) / 6.0
            else:
                out[vi] = v[vi]
            continue
        acc = float(n * n) * v[vi]
        for a, b in edges:
            acc = acc + 4.0 * v[int(b if a == vi else a)]
        seen = set()
        ndiag = 0
        for fi in faces:
            f = [int(x) for x in topo.quads[fi]]
            diag = f[(f.index(vi) + 2) % 4]
            if (fi, diag) in seen:
                continue
            seen.add((fi, diag))
            acc = acc + v[diag]
            ndiag += 1
        out[vi] = acc / float(n * (n + 5))
        # 权重的分子和必须是 5n 才等于 1（4·价 + 对角数 = 5n）
        if 4 * len(edges) + ndiag != 5 * n:
            affine[vi] = False
    if return_affine:
        return out, affine
    return out


def check_patch_geometry(vertices: np.ndarray, quads: np.ndarray,
                         st: StencilMesh | None = None,
                         patch_unit: np.ndarray | None = None,
                         unit_names: List[str] | None = None,
                         area_low: float = AREA_RATIO_LOW,
                         area_high: float = AREA_RATIO_HIGH,
                         corner_tol: float = CORNER_TOL_M,
                         max_report: int = 12) -> dict:
    """检查每片控制点的角点位置与面积。返回统计与违规清单。

    违规清单里的元素是 (单元名, 面片号, 数值)，单元名在没给 patch_unit 时为空串。
    """
    v = np.asarray(vertices, dtype=np.float64)
    q = np.asarray(quads, dtype=np.int64).reshape(-1, 4)
    if st is None:
        st = build_stencils(v, q)
    C = patch_control_points(v, st)
    limit, affine = catmull_clark_limit_positions(
        v, q, return_affine=True,
        crease=(np.asarray(sorted(st.topo.crease_edges), np.int64)
                if st is not None and st.topo.crease_edges else None))
    P = q.shape[0]

    degenerate = (q[:, 2] == q[:, 3]) | (q[:, 0] == q[:, 1]) | (q[:, 1] == q[:, 2]) | (q[:, 3] == q[:, 0])
    corners = np.stack([C[:, 0, 0], C[:, 0, 3], C[:, 3, 3], C[:, 3, 0]], axis=1)
    want = limit[q[:, [0, 1, 2, 3]]]
    corner_err = np.linalg.norm(corners - want, axis=2)
    # 非流形捏点上的角点不参与「角色配错」判定（极限位置规则在那里不成立），
    # 单独统计，避免把笼本身的非流形算成模板错。
    corner_affine = affine[q[:, [0, 1, 2, 3]]]
    corner_err_affine = np.where(corner_affine, corner_err, 0.0).max(axis=1)
    corner_err = corner_err.max(axis=1)
    # 退化（三角形）面片：面积比与角点位置规则按平面三角形另行判定，不套四边面阈值
    if degenerate.any():
        corner_err_affine = np.where(degenerate, 0.0, corner_err_affine)
        corner_err = np.where(degenerate, 0.0, corner_err)
    nonmanifold = (~corner_affine).any(axis=1)

    net = control_net_area(C)
    cage = 0.5 * np.linalg.norm(np.cross(v[q[:, 2]] - v[q[:, 0]],
                                         v[q[:, 3]] - v[q[:, 1]]), axis=1)
    ratio = net / np.maximum(cage, 1e-12)
    if degenerate.any():
        ratio = np.where(degenerate, 1.0, ratio)

    units = (np.asarray(patch_unit, dtype=np.int64) if patch_unit is not None
             else np.zeros(P, dtype=np.int64))
    names = list(unit_names) if unit_names is not None else []

    def label(i):
        ui = int(units[i])
        nm = names[ui] if 0 <= ui < len(names) else ""
        return (nm, int(i))

    def as_rows(mask, values):
        rows = []
        for i in np.nonzero(mask)[0]:
            nm, pi = label(int(i))
            rows.append((nm, pi, float(values[int(i)])))
        return rows

    collapsed = as_rows(ratio < float(area_low), ratio)
    inflated = as_rows(ratio > float(area_high), ratio)
    corner_bad = as_rows(corner_err_affine > float(corner_tol), corner_err_affine)
    nonmanifold_patches = [label(int(i)) for i in np.nonzero(nonmanifold)[0]]
    return {
        "patches": int(P),
        "area_ratio_min": float(ratio.min()) if P else 0.0,
        "area_ratio_median": float(np.median(ratio)) if P else 0.0,
        "area_ratio_max": float(ratio.max()) if P else 0.0,
        "corner_err_max_mm": float(corner_err_affine.max() * 1000.0) if P else 0.0,
        "collapsed": collapsed[:max_report],
        "collapsed_count": len(collapsed),
        "inflated": inflated[:max_report],
        "inflated_count": len(inflated),
        "corner_bad": corner_bad[:max_report],
        "corner_bad_count": len(corner_bad),
        "nonmanifold": nonmanifold_patches[:max_report],
        "nonmanifold_count": len(nonmanifold_patches),
        "area_low": float(area_low),
        "area_high": float(area_high),
    }


def describe_patch_problem(rows, kind: str) -> str:
    head = {"collapsed": "塌陷面片（面积比 < 阈值）",
            "inflated": "笼上退化四边面（面积比 > 阈值）",
            "nonmanifold": "非流形捏点上的面片（极限位置规则不适用）",
            "corner": "角点与极限位置不符"}[kind]
    parts = []
    for nm, pi, val in rows:
        parts.append(f"{nm or '<unit>'}#{pi} ({val:.3f})")
    return f"{head}: " + ", ".join(parts)
