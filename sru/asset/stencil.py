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

    @property
    def num_vertices(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def num_faces(self) -> int:
        return int(self.quads.shape[0])


def build_topology(vertices: np.ndarray, quads: np.ndarray) -> CageTopology:
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    q = np.asarray(quads, dtype=np.int64).reshape(-1, 4)
    edge_faces: Dict[Tuple[int, int], List[Tuple[int, int, int]]] = defaultdict(list)
    vertex_faces: Dict[int, List[int]] = defaultdict(list)
    vertex_edges: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for fi, f in enumerate(q):
        for i in range(4):
            a, b = int(f[i]), int(f[(i + 1) % 4])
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
    return CageTopology(v, q, dict(edge_faces), dict(vertex_faces),
                        dict(vertex_edges), boundary_edges, valence, boundary)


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
    if topo.boundary[v]:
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
    if edge in topo.boundary_edges:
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


def build_stencils(vertices: np.ndarray, quads: np.ndarray, frac_bits: int = WEIGHT_FRAC_BITS) -> StencilMesh:
    topo = build_topology(vertices, quads)
    rows_all = build_patch_rows(topo)
    patch_neighbors = []
    patch_template = np.zeros(topo.num_faces, dtype=np.int64)
    template_map: Dict[tuple, int] = {}
    template_rows: List[List[np.ndarray]] = []
    template_kmax = 0
    row_template_map: Dict[tuple, int] = {}
    row_template_weights: List[np.ndarray] = []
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
        # 局部顶点表：按 16 行的顺序首次出现
        local: Dict[int, int] = {}
        neigh = []
        for items in ordered:
            for v, _ in items:
                if v not in local:
                    local[v] = len(neigh)
                    neigh.append(v)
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
        # 行模板：权重序列去重；每片存 16 个行模板 id + 每行的局部索引
        locals_row = []
        for k, (idx, w) in enumerate(zip(row_idx, row_w)):
            keyw = tuple(w)
            rid = row_template_map.get(keyw)
            if rid is None:
                rid = len(row_template_weights)
                row_template_map[keyw] = rid
                row_template_weights.append(np.asarray(w, dtype=np.int64))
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
                       patch_row_template, row_template_weights, patch_row_local, stats)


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
