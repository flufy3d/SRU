"""M2.6 绑定转移：蒙皮权重与表情形态键增量 -> 控制笼顶点（离线工具，允许浮点）。

运行时（M3.1）控制点更新模型：

    P(t) = skin( P_rest + Σ_e w_e · ΔP_e )

本模块把原 VRM 网格上的两类逐顶点数据转移到笼顶点：

  1. 表情增量 ΔP_e：对每个表情，原网格变形后的目标曲面是 ``mesh + D_e``。
     在与 M2.4 相同的对应关系（面片 8×8 采样点 ↔ 原网格最近点，重心坐标插值）
     下解线性最小二乘

         min || M · ΔP_e - d_e ||² + λ ||ΔP_e||² ,
         M = B(u,v) · A  （M2.4 的采样矩阵，A 为 Loop–Schaefer 模板）

     41 个表情共用同一个矩阵分解。另实现「最近点直接取位移」作对照。
  2. 蒙皮权重：对每根骨骼 j，把逐顶点标量场 w_j 用同一个 M 拟合到笼顶点，
     每个笼顶点保留最大 4 个非负权重并归一化到 Q12。

坐标：VRM 静止姿态世界坐标，y 轴朝上，米。资产写出时表情增量用 Q16
（1 ulp ≈ 0.0153 mm），蒙皮权重用 Q12。

设计上只依赖「笼顶点 + 四边面 + 模板 + 与原网格的对应关系」，不依赖
控制笼的具体质量；M2.3 重做上衣/裙子/头发后可直接重跑。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .cage import CageUnit
from .fit import build_M, compute_C, sample_normals
from .parts import Unit, build_unit_set
from .purequad import _closest_points_multi
from .stencil import StencilMesh, build_stencils
from .vrm import VRMModel

try:  # scipy 在 requirements.txt 中
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import splu
    from scipy.spatial import cKDTree
except Exception:  # pragma: no cover
    coo_matrix = None
    splu = None
    cKDTree = None

# 资产格式
SKIN_WEIGHT_FRAC = 12
EXPR_FRAC_BITS = 16
# 稀疏化阈值：0.02 mm（Q16 约 1.3 ulp；量化后小于半个 ulp 的项也会变 0）
EXPR_ZERO_THRESHOLD = 2.0e-5

FACE_GROUPS = ("face", "eyes", "brow_lash", "mouth")
WELD_TOL = 1e-6


# --------------------------------------------------------------------------- #
# 几何对应
# --------------------------------------------------------------------------- #


def triangle_normals(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    v = np.asarray(verts, dtype=np.float64).reshape(-1, 3)
    t = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    n = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    ln = np.linalg.norm(n, axis=1)
    ln[ln < 1e-30] = 1.0
    return n / ln[:, None]


def barycentric_coords(points: np.ndarray, a: np.ndarray, b: np.ndarray,
                       c: np.ndarray) -> np.ndarray:
    """点 p 在三角形 (a,b,c) 上的重心坐标 (N,3)，不假设 p 在面内。"""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    a = np.asarray(a, dtype=np.float64).reshape(-1, 3)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 3)
    c = np.asarray(c, dtype=np.float64).reshape(-1, 3)
    v0 = b - a
    v1 = c - a
    v2 = p - a
    d00 = np.sum(v0 * v0, axis=1)
    d01 = np.sum(v0 * v1, axis=1)
    d11 = np.sum(v1 * v1, axis=1)
    d20 = np.sum(v2 * v0, axis=1)
    d21 = np.sum(v2 * v1, axis=1)
    den = d00 * d11 - d01 * d01
    bad = np.abs(den) < 1e-30
    den = np.where(bad, 1.0, den)
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    u = 1.0 - v - w
    out = np.stack([u, v, w], axis=1)
    if bad.any():
        out[bad] = (1.0, 0.0, 0.0)
    return out


def nearest_tri_bary(points: np.ndarray, verts: np.ndarray, tris: np.ndarray,
                     k: int = 16, chunk: int = 65536) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """点到三角网格的最近点、三角形索引、重心坐标。

    与 ``purequad.closest_points_and_normals`` 用同样的候选策略（三角形重心
    KD 树取 k 个候选，再精确求点到三角形最近点）；额外返回三角形索引与重心
    坐标，供形变/权重插值使用。
    """
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    v = np.asarray(verts, dtype=np.float64).reshape(-1, 3)
    t = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    n = p.shape[0]
    if n == 0 or t.shape[0] == 0:
        return p.copy(), np.zeros(0, dtype=np.int64), np.zeros((0, 3), dtype=np.float64)
    a = v[t[:, 0]]
    b = v[t[:, 1]]
    c = v[t[:, 2]]
    cen = (a + b + c) / 3.0
    tree = cKDTree(cen)
    kk = min(max(1, int(k)), t.shape[0])
    best_d = np.full(n, np.inf)
    best_p = np.zeros_like(p)
    best_t = np.zeros(n, dtype=np.int64)
    for s in range(0, n, int(chunk)):
        e = min(s + int(chunk), n)
        dd, ii = tree.query(p[s:e], k=kk)
        if kk == 1:
            ii = ii[:, None]
        for j in range(kk):
            col = ii[:, j]
            cp, dj = _closest_points_multi(p[s:e], a[col], b[col], c[col])
            take = dj < best_d[s:e]
            if take.any():
                idx = np.nonzero(take)[0]
                best_d[s:e][idx] = dj[idx]
                best_p[s:e][idx] = cp[idx]
                best_t[s:e][idx] = col[idx]
    tri = best_t
    bary = barycentric_coords(best_p, a[tri], b[tri], c[tri])
    return best_p, tri, bary


def interpolate_vertex_attr(attr: np.ndarray, tris: np.ndarray,
                            tri_idx: np.ndarray, bary: np.ndarray) -> np.ndarray:
    """按三角形重心坐标插值逐顶点属性；attr 可为 (N,) 或 (N,C)。"""
    a = np.asarray(attr, dtype=np.float64)
    t = np.asarray(tris, dtype=np.int64)
    one_dim = a.ndim == 1
    if one_dim:
        a = a[:, None]
    tri_idx = np.asarray(tri_idx, dtype=np.int64)
    bary = np.asarray(bary, dtype=np.float64)
    idx = t[tri_idx]  # (M,3)
    out = (a[idx[:, 0]] * bary[:, 0:1] +
           a[idx[:, 1]] * bary[:, 1:2] +
           a[idx[:, 2]] * bary[:, 2:3])
    return out[:, 0] if one_dim else out


def sample_matrix(P: np.ndarray, quads: np.ndarray, n_samples: int = 8,
                  stencil: Optional[StencilMesh] = None):
    """返回 M2.4 采样矩阵 M (patches*S, V)、每片采样数 S 与模板。"""
    st = stencil if stencil is not None else build_stencils(P, quads)
    M, S = build_M(st, n_samples=n_samples)
    return M, S, st


def _correspondence(P: np.ndarray, st: StencilMesh, orig_v: np.ndarray,
                    orig_t: np.ndarray, n_samples: int = 8,
                    orig_comp: Optional[np.ndarray] = None,
                    cage_comp: Optional[np.ndarray] = None):
    """M2.4 风格的对应：最近点 + 采样法线一致性过滤 + 距离离群剔除。

    `orig_comp` / `cage_comp` 给出时，每个采样点只在「它所在笼片所属分量」的原三角形里
    找最近点：两个分量贴得很近时（上下两排牙齿相距约 2 mm）最近点会跨分量，
    啮合类的表情位移（下颌下移 25 mm）就被搬到静止的一排上（实测 aa 曲面误差
    中位 6.1 mm、渲染出一条横跨口腔的白块）。单分量单元不受影响。
    """
    M, S = build_M(st, n_samples=n_samples)
    C = compute_C(P, st)
    nrm = sample_normals(C, n_samples=n_samples)
    pts = np.asarray(M @ P)
    cp, tri, bary = nearest_tri_bary(pts, orig_v, orig_t)
    if orig_comp is not None and cage_comp is not None:
        ot = np.asarray(orig_t, dtype=np.int64)
        tri_comp = np.asarray(orig_comp, dtype=np.int64)[ot[:, 0]]
        face_comp = np.asarray(cage_comp, dtype=np.int64)[
            np.asarray(st.quads, dtype=np.int64)[np.arange(pts.shape[0]) // S, 0]]
        mism = tri_comp[tri] != face_comp
        for c in np.unique(face_comp[mism]):
            sel = np.nonzero(mism & (face_comp == c))[0]
            cand = np.nonzero(tri_comp == c)[0]
            if not len(cand):
                continue
            cp2, tri2, bary2 = nearest_tri_bary(pts[sel], orig_v, ot[cand])
            cp[sel] = cp2
            tri[sel] = cand[tri2]
            bary[sel] = bary2
    dist = np.linalg.norm(pts - cp, axis=1)
    tn = triangle_normals(orig_v, orig_t)[tri]
    keep = np.sum(nrm * tn, axis=1) > 0.15
    if keep.any():
        lim = max(1e-4, float(np.percentile(dist[keep], 99.0)) * 2.0)
        keep &= dist < lim
    if int(keep.sum()) < 32:
        keep = np.ones_like(keep)
    return M, S, pts, cp, tri, bary, keep, dist


# --------------------------------------------------------------------------- #
# 定点量化
# --------------------------------------------------------------------------- #


def round_half_away(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def quantize_expression(delta: np.ndarray, frac_bits: int = EXPR_FRAC_BITS,
                        threshold: float = EXPR_ZERO_THRESHOLD) -> np.ndarray:
    """稀疏化 + Q(frac_bits) 量化，返回 int64 (V,3)。"""
    d = np.asarray(delta, dtype=np.float64).reshape(-1, 3).copy()
    d[np.abs(d) < float(threshold)] = 0.0
    q = round_half_away(d * float(1 << int(frac_bits))).astype(np.int64)
    lim = 1 << 15
    if q.size and (q.min() < -lim or q.max() > lim - 1):
        raise ValueError("表情增量超出 int16 范围")
    return q


def quantize_skin_weights(idx: np.ndarray, w: np.ndarray,
                          frac_bits: int = SKIN_WEIGHT_FRAC,
                          fallback_bone: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """最多 4 骨骼、非负、每行和 = 2^frac_bits（最大余数法）。"""
    idx = np.asarray(idx, dtype=np.int64).reshape(-1, 4)
    w = np.asarray(w, dtype=np.float64).reshape(-1, 4)
    w = np.clip(w, 0.0, None)
    s = w.sum(axis=1)
    empty = s <= 1e-15
    if empty.any():
        w[empty, 0] = 1.0
        idx[empty, 0] = int(fallback_bone)
        s = w.sum(axis=1)
    w = w / s[:, None]
    one = 1 << int(frac_bits)
    q = np.floor(w * one).astype(np.int64)
    rem = one - q.sum(axis=1)
    # 按小数余量从大到小分配，保证和为 one
    frac = w * one - q
    order = np.argsort(-frac, axis=1, kind="stable")
    rows = np.arange(q.shape[0])[:, None]
    for j in range(4):
        take = rem > 0
        if not take.any():
            break
        col = order[:, j]
        q[rows[take, 0], col[take]] += 1
        rem[take] -= 1
    q = np.clip(q, 0, one)
    return idx.astype(np.int32), q.astype(np.int32)


def _top4(idx: np.ndarray, w: np.ndarray, fallback_bone: int = 0):
    """每行取最大 4 个非负权重。idx/w 形状 (V,B)。"""
    idx = np.asarray(idx, dtype=np.int64)
    w = np.asarray(w, dtype=np.float64)
    w = np.clip(w, 0.0, None)
    if w.shape[1] <= 4:
        pad = 4 - w.shape[1]
        w4 = np.pad(w, ((0, 0), (0, pad)))
        if idx.ndim == 1:
            i4 = np.pad(idx[:, None], ((0, 0), (0, pad)), constant_values=int(fallback_bone))
        else:
            i4 = np.pad(idx, ((0, 0), (0, pad)), constant_values=int(fallback_bone))
        return i4[:, :4], w4
    order = np.argsort(-w, axis=1, kind="stable")[:, :4]
    rows = np.arange(w.shape[0])[:, None]
    return idx[rows, order], np.take_along_axis(w, order, axis=1)


# --------------------------------------------------------------------------- #
# 单个单元的转移
# --------------------------------------------------------------------------- #


@dataclass
class UnitSource:
    """一个笼单元对应的原网格顶点属性（世界坐标）。"""
    safe_name: str
    ov: np.ndarray
    ot: np.ndarray
    joints: np.ndarray  # (N,4) 全局骨骼索引
    weights: np.ndarray  # (N,4)
    expr_deltas: Dict[str, np.ndarray] = field(default_factory=dict)  # name -> (N,3)
    node_index: int = -1
    mesh_index: int = -1
    prim_index: int = -1
    mesh_world: np.ndarray = field(default_factory=lambda: np.eye(4))
    missing_vertices: int = 0


@dataclass
class UnitRig:
    safe_name: str
    category: str
    group: str
    vertices: np.ndarray
    quads: np.ndarray
    orig_vertices: np.ndarray
    orig_tris: np.ndarray
    stencil: StencilMesh
    M: object                      # scipy 稀疏采样矩阵（8×8）
    sample_count: int
    fit_tri: np.ndarray
    fit_bary: np.ndarray
    fit_keep: np.ndarray
    orig_joints: np.ndarray
    orig_weights: np.ndarray
    expr_target: Optional[np.ndarray]      # (E,N,3) 原网格逐顶点目标位移；无表情为 None
    expr_fit: np.ndarray           # (V,E,3) 定点还原后的浮点增量
    expr_direct: np.ndarray        # (V,E,3) 直接转移对照
    skin_fit_idx: np.ndarray       # (V,4)
    skin_fit_w: np.ndarray         # (V,4) 浮点，已归一化
    skin_direct_idx: np.ndarray
    skin_direct_w: np.ndarray
    bones_used: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    stats: dict = field(default_factory=dict)


@dataclass
class RigTransfer:
    bone_names: List[str]
    bone_parents: np.ndarray
    bone_rest_matrices: np.ndarray
    bone_inverse_bind_matrices: np.ndarray
    bone_nodes: List[int]
    humanoid: Dict[str, int]
    cp_bone_indices: np.ndarray
    cp_bone_weights: np.ndarray
    expression_names: List[str]
    expression_increments: List[dict]
    expr_frac_bits: int
    expr_float: np.ndarray             # (V,E,3) 量化后浮点（资产实际值）
    expr_direct_float: np.ndarray      # (V,E,3)
    skin_fit_idx: np.ndarray
    skin_fit_w: np.ndarray             # 量化还原后的浮点
    skin_direct_idx: np.ndarray
    skin_direct_w: np.ndarray
    units: List[UnitRig]
    unit_ranges: Dict[str, Tuple[int, int]]
    spring_data: dict
    metadata: dict
    model: Optional[VRMModel] = None

    def expression_index(self, name: str) -> int:
        return self.expression_names.index(name)

    def unit(self, safe_name: str) -> UnitRig:
        for u in self.units:
            if u.safe_name == safe_name:
                return u
        raise KeyError(safe_name)

    def expression_deltas(self, name: str) -> np.ndarray:
        e = self.expression_index(name)
        return self.expr_float[:, e, :]


def _unit_source_map(model: VRMModel, unit_set) -> Dict[str, UnitSource]:
    """把 parts.Unit 的顶点映射回源 primitive，并取出蒙皮/形态键属性。"""
    mesh_by_name = {mm.name: mm for mm in model.meshes}
    node_by_mesh = {n.mesh: n for n in model.nodes if n.mesh is not None}
    out: Dict[str, UnitSource] = {}
    for u in unit_set.units:
        mesh = mesh_by_name.get(u.mesh_name)
        if mesh is None:
            continue
        prim = mesh.primitives[u.prim_index]
        node = node_by_mesh.get(mesh.index)
        world = node.world_matrix if node is not None else np.eye(4)
        R = np.asarray(world[:3, :3], dtype=np.float64)
        t = np.asarray(world[:3, 3], dtype=np.float64)
        wp = np.asarray(prim.positions, dtype=np.float64) @ R.T + t
        key = np.round(wp / WELD_TOL).astype(np.int64)
        first: Dict[tuple, int] = {}
        for i, k in enumerate(map(tuple, key)):
            first.setdefault(k, i)
        uk = np.round(np.asarray(u.positions, dtype=np.float64) / WELD_TOL).astype(np.int64)
        src = np.empty(uk.shape[0], dtype=np.int64)
        missing = 0
        for i, k in enumerate(map(tuple, uk)):
            j = first.get(k)
            if j is None:
                missing += 1
                j = 0
            src[i] = j
        # 焊接组内权重/形态键若有差异，取第一个（本模型实测 ≤1e-9）
        joints = prim.joints[src] if prim.joints is not None else np.zeros((src.size, 4), np.int64)
        weights = prim.weights[src] if prim.weights is not None else np.zeros((src.size, 4))
        deltas: Dict[str, np.ndarray] = {}
        for ti, mt in enumerate(prim.morph_targets):
            if mt.position is None:
                continue
            d = np.asarray(mt.position, dtype=np.float64) @ R.T
            deltas[f"__target_{ti}"] = d[src]
        out[u.safe_name] = UnitSource(
            safe_name=u.safe_name, ov=np.asarray(u.positions, dtype=np.float64),
            ot=np.asarray(u.triangles, dtype=np.int64),
            joints=np.asarray(joints, dtype=np.int64),
            weights=np.asarray(weights, dtype=np.float64),
            expr_deltas=deltas,
            node_index=int(node.index) if node is not None else -1,
            mesh_index=int(mesh.index), prim_index=int(u.prim_index),
            mesh_world=np.asarray(world, dtype=np.float64),
            missing_vertices=int(missing),
        )
    return out


def _pack_unit_source(cage_unit: CageUnit, source_map: Dict[str, UnitSource],
                      unit_map: Dict[str, Unit],
                      model: VRMModel) -> UnitSource:
    """合并来源单元（hair_fine 这类由多个源单元拼成的笼）。"""
    names = list(cage_unit.source_units) or [cage_unit.safe_name]
    srcs = [source_map[n] for n in names if n in source_map]
    if not srcs:
        raise KeyError(f"找不到笼单元 {cage_unit.safe_name} 的源 primitive")
    if len(srcs) == 1:
        base = srcs[0]
        ov = base.ov
        ot = base.ot
        joints = base.joints
        weights = base.weights
        deltas = dict(base.expr_deltas)
        mesh_world = base.mesh_world
        node_index = base.node_index
    else:
        ovs, ots, js, ws = [], [], [], []
        off = 0
        for s in srcs:
            ovs.append(s.ov)
            ots.append(s.ot + off)
            js.append(s.joints)
            ws.append(s.weights)
            off += s.ov.shape[0]
        ov = np.concatenate(ovs, axis=0)
        ot = np.concatenate(ots, axis=0)
        joints = np.concatenate(js, axis=0)
        weights = np.concatenate(ws, axis=0)
        keys = sorted(set().union(*[set(s.expr_deltas) for s in srcs]))
        deltas = {k: np.concatenate([s.expr_deltas.get(k, np.zeros_like(s.ov)) for s in srcs], axis=0)
                  for k in keys}
        mesh_world = srcs[0].mesh_world
        node_index = srcs[0].node_index
    # 与笼 npz 里保存的原网格核一下顺序；npz 缺失时（如 3000 档 hair_fine）
    # 直接用来源单元拼出的原网格。
    have_npz = (cage_unit.orig_vertices.shape[0] > 0 and
                cage_unit.orig_tris.shape[0] > 0)
    if have_npz and (cage_unit.orig_vertices.shape != ov.shape or
                     (ov.size and float(np.abs(cage_unit.orig_vertices - ov).max()) > 1e-7)):
        # 顺序不同：以笼 npz 的顶点顺序为准，属性用最近源顶点搬运
        cp, tri, _ = nearest_tri_bary(cage_unit.orig_vertices, ov, ot, k=8)
        # 这里只搬属性，最近点所在三角形的三个顶点平均
        def _pick(a):
            t = ot[tri]
            return (a[t[:, 0]] + a[t[:, 1]] + a[t[:, 2]]) / 3.0
        joints = _pick(joints).astype(np.int64)
        weights = _pick(weights)
        ws = weights.sum(axis=1)
        ws[ws <= 0] = 1.0
        weights = weights / ws[:, None]
        deltas = {k: _pick(v) for k, v in deltas.items()}
        ov = np.asarray(cage_unit.orig_vertices, dtype=np.float64)
        ot = np.asarray(cage_unit.orig_tris, dtype=np.int64)
    return UnitSource(
        safe_name=cage_unit.safe_name, ov=ov, ot=ot, joints=joints, weights=weights,
        expr_deltas=deltas, node_index=node_index, mesh_index=srcs[0].mesh_index,
        prim_index=srcs[0].prim_index, mesh_world=mesh_world,
    )


def _expression_delta_for(src: UnitSource, binds: Sequence[dict]) -> np.ndarray:
    """一个表情在一个单元上的逐顶点世界位移。"""
    d = np.zeros_like(src.ov)
    for b in binds:
        if int(b.get("node", -1)) != int(src.node_index):
            continue
        ti = int(b.get("index", -1))
        arr = src.expr_deltas.get(f"__target_{ti}")
        if arr is None:
            continue
        d += float(b.get("weight", 1.0)) * arr
    return d


def transfer_unit(cage_unit: CageUnit, src: UnitSource, expression_names: Sequence[str],
                  expression_binds: Sequence[Sequence[dict]],
                  n_samples: int = 8,
                  lam_rel_expr: float = 0.01,
                  lam_rel_skin: float = 0.05,
                  expr_frac_bits: int = EXPR_FRAC_BITS,
                  expr_threshold: float = EXPR_ZERO_THRESHOLD) -> UnitRig:
    """对一个笼单元做表情增量拟合 + 蒙皮权重拟合。"""
    P = np.asarray(cage_unit.vertices, dtype=np.float64)
    quads = np.asarray(cage_unit.quads, dtype=np.int64)
    st = build_stencils(P, quads)
    M, S, pts, cp, tri, bary, keep, dist = _correspondence(
        P, st, src.ov, src.ot, n_samples=n_samples,
        orig_comp=cage_unit.orig_comp, cage_comp=cage_unit.cage_comp)
    V = P.shape[0]
    E = len(expression_names)
    Mk = M[keep]
    MtM = (Mk.T @ Mk).tocsr()
    diag = MtM.diagonal()
    base = float(np.mean(diag[diag > 0])) if np.any(diag > 0) else 1.0

    # ---- 表情增量 ----
    all_delta = np.stack([_expression_delta_for(src, b) for b in expression_binds], axis=0) \
        if E else np.zeros((0, src.ov.shape[0], 3))
    has_expr = bool(E and np.any(np.abs(all_delta) > 0.0))
    reg_scale = 1.0
    if has_expr:
        dsamp = np.stack([
            interpolate_vertex_attr(all_delta[e], src.ot, tri, bary) for e in range(E)
        ], axis=0)  # (E, rows, 3)
        rhs = (Mk.T @ dsamp[:, keep, :].transpose(1, 0, 2).reshape(int(keep.sum()), -1))
        # 最小二乘在很粗的小单元（牙齿、睫毛）上会外插出比原目标大几倍的
        # 控制点位移。按目标幅度的 1.5 倍设上限，必要时加大 λ 重解。
        cap = 1.5 * float(np.abs(all_delta).max()) + 1e-9
        sol = None
        for mult in (1.0, 5.0, 20.0, 100.0, 500.0):
            reg = max(1e-9, float(lam_rel_expr) * base * mult)
            A = (MtM + coo_matrix((np.full(V, reg), (np.arange(V), np.arange(V))),
                                  shape=(V, V))).tocsc()
            lu = splu(A)
            sol_try = np.asarray(lu.solve(rhs), dtype=np.float64).reshape(V, E, 3)
            sol = sol_try
            reg_scale = mult
            if float(np.abs(sol_try).max()) <= cap:
                break
    else:
        sol = np.zeros((V, E, 3), dtype=np.float64)

    # 直接转移：笼顶点最近点处的位移
    cpv, triv, baryv = nearest_tri_bary(P, src.ov, src.ot)
    direct = np.stack([
        interpolate_vertex_attr(all_delta[e], src.ot, triv, baryv) for e in range(E)
    ], axis=0).transpose(1, 0, 2) if E else np.zeros((V, 0, 3))

    # 量化到资产格式（Q16），评估也用量化后的值
    fit_q = np.zeros((V, E, 3), dtype=np.int64)
    dir_q = np.zeros((V, E, 3), dtype=np.int64)
    for e in range(E):
        fit_q[:, e, :] = quantize_expression(sol[:, e, :], expr_frac_bits, expr_threshold)
        dir_q[:, e, :] = quantize_expression(direct[:, e, :], expr_frac_bits, expr_threshold)
    scale = float(1 << int(expr_frac_bits))
    expr_fit = fit_q.astype(np.float64) / scale
    expr_direct = dir_q.astype(np.float64) / scale

    # ---- 蒙皮权重 ----
    bones_used = np.unique(src.joints[src.weights > 0]) if src.joints.size else np.zeros(0, np.int64)
    bones_used = np.asarray([b for b in bones_used if b >= 0], dtype=np.int64)
    B = int(bones_used.size)
    if B:
        bcol = {int(b): i for i, b in enumerate(bones_used)}
        Worig = np.zeros((src.ov.shape[0], B), dtype=np.float64)
        for k in range(4):
            jj = src.joints[:, k]
            ww = src.weights[:, k]
            valid = ww > 0
            if not valid.any():
                continue
            col = np.array([bcol.get(int(x), -1) for x in jj[valid]], dtype=np.int64)
            ok = col >= 0
            if ok.any():
                rows = np.nonzero(valid)[0][ok]
                Worig[rows, col[ok]] += ww[valid][ok]
        Qs = interpolate_vertex_attr(Worig, src.ot, tri, bary)          # (rows,B)
        X0 = interpolate_vertex_attr(Worig, src.ot, triv, baryv)        # (V,B)
        regw = max(1e-9, float(lam_rel_skin) * base)
        Aw = (MtM + coo_matrix((np.full(V, regw), (np.arange(V), np.arange(V))),
                               shape=(V, V))).tocsc()
        luw = splu(Aw)
        rhs_w = np.asarray(Mk.T @ Qs[keep], dtype=np.float64) + regw * X0
        X = np.asarray(luw.solve(rhs_w), dtype=np.float64)
        fit_idx4, fit_w4 = _top4(np.broadcast_to(bones_used[None, :], X.shape), X,
                                 fallback_bone=int(bones_used[0]))
        dir_idx4, dir_w4 = _top4(np.broadcast_to(bones_used[None, :], X0.shape), X0,
                                 fallback_bone=int(bones_used[0]))
        bones_fallback = int(bones_used[0])
    else:
        fit_idx4 = np.zeros((V, 4), dtype=np.int64)
        dir_idx4 = np.zeros((V, 4), dtype=np.int64)
        fit_w4 = np.zeros((V, 4), dtype=np.float64)
        dir_w4 = np.zeros((V, 4), dtype=np.float64)
        bones_fallback = 0
    fit_idx_q, fit_w_q = quantize_skin_weights(fit_idx4, fit_w4,
                                               fallback_bone=bones_fallback)
    dir_idx_q, dir_w_q = quantize_skin_weights(dir_idx4, dir_w4,
                                               fallback_bone=bones_fallback)
    fit_w_float = fit_w_q.astype(np.float64) / float(1 << SKIN_WEIGHT_FRAC)
    dir_w_float = dir_w_q.astype(np.float64) / float(1 << SKIN_WEIGHT_FRAC)

    stats = {
        "safe_name": cage_unit.safe_name,
        "category": cage_unit.category,
        "group": cage_unit.group,
        "control_points": int(V),
        "patches": int(st.num_patches),
        "correspondence_keep_ratio": float(keep.mean()),
        "neutral_median_mm": float(np.median(dist[keep]) * 1000.0),
        "expr_reg_scale": float(reg_scale),
        "max_expr_cp_increment_mm": float(np.abs(sol).max() * 1000.0) if sol.size else 0.0,
        "bones_used": [int(b) for b in bones_used],
        "max_bones_per_cp": int((fit_w_q > 0).sum(axis=1).max()) if V else 0,
    }
    return UnitRig(
        safe_name=cage_unit.safe_name, category=cage_unit.category, group=cage_unit.group,
        vertices=P, quads=quads, orig_vertices=src.ov, orig_tris=src.ot,
        stencil=st, M=M, sample_count=int(S), fit_tri=tri, fit_bary=bary, fit_keep=keep,
        orig_joints=np.asarray(src.joints, dtype=np.int64),
        orig_weights=np.asarray(src.weights, dtype=np.float64),
        expr_target=(all_delta if has_expr else None),
        expr_fit=expr_fit, expr_direct=expr_direct,
        skin_fit_idx=fit_idx_q, skin_fit_w=fit_w_float,
        skin_direct_idx=dir_idx_q, skin_direct_w=dir_w_float,
        bones_used=bones_used, stats=stats,
    )


# --------------------------------------------------------------------------- #
# 骨骼表、姿态、LBS
# --------------------------------------------------------------------------- #


def build_bone_table(model: VRMModel):
    """返回 (names, parents, rest_world, ibm, bone_nodes, humanoid)。"""
    if not model.skins:
        raise ValueError("模型没有 skin")
    skin = model.skins[0]
    bones = [int(x) for x in skin.joints]
    node_to_bone = {n: i for i, n in enumerate(bones)}
    names = [model.node_name(n) for n in bones]
    parents = np.full(len(bones), -1, dtype=np.int32)
    # 沿节点父链找最近的骨骼祖先
    parent_of = {}
    for n in model.nodes:
        for c in n.children:
            parent_of[int(c)] = int(n.index)
    for i, n in enumerate(bones):
        p = parent_of.get(n)
        while p is not None and p not in node_to_bone:
            p = parent_of.get(p)
        parents[i] = node_to_bone.get(p, -1) if p is not None else -1
    rest = np.stack([model.nodes[n].world_matrix for n in bones], axis=0)
    ibm = np.asarray(skin.inverse_bind_matrices, dtype=np.float64).reshape(len(bones), 4, 4)
    humanoid = {str(k): int(node_to_bone[v]) for k, v in model.humanoid.items()
                if v in node_to_bone}
    return names, parents, rest, ibm, bones, humanoid


def _rot_axis(axis: str, deg: float) -> np.ndarray:
    a = np.deg2rad(float(deg))
    c, s = np.cos(a), np.sin(a)
    R = np.eye(4)
    if axis == "x":
        R[1, 1], R[1, 2], R[2, 1], R[2, 2] = c, -s, s, c
    elif axis == "y":
        R[0, 0], R[0, 2], R[2, 0], R[2, 2] = c, s, -s, c
    else:
        R[0, 0], R[0, 1], R[1, 0], R[1, 1] = c, -s, s, c
    return R


def node_world_matrices_posed(model: VRMModel,
                              poses: Sequence[Tuple[str, str, float]]) -> np.ndarray:
    """按 humanoid 骨骼名给世界轴旋转，返回所有节点的姿态世界矩阵。

    poses: [(bone_name, 'x'|'y'|'z', 角度)]。旋转以骨骼静止世界位置为轴心，
    并刚性带动其子树；多根骨骼叠加时从根到叶依次左乘。
    """
    n = len(model.nodes)
    R_by_node: Dict[int, np.ndarray] = {}
    for name, axis, deg in poses:
        node = model.humanoid.get(name)
        if node is None:
            continue
        p = np.asarray(model.nodes[int(node)].world_matrix, dtype=np.float64)[:3, 3]
        T = np.eye(4)
        T[:3, 3] = p
        Ti = np.eye(4)
        Ti[:3, 3] = -p
        R = T @ _rot_axis(axis, deg) @ Ti
        # 同一骨骼多次旋转：后写的左乘（世界轴）
        R_by_node[int(node)] = R @ R_by_node.get(int(node), np.eye(4))
    out = np.zeros((n, 4, 4), dtype=np.float64)
    parent_of = {}
    for nd in model.nodes:
        for c in nd.children:
            parent_of[int(c)] = int(nd.index)
    roots = [i for i in range(n) if i not in parent_of]
    # 递归：C_child = C_parent @ R_self
    stack = [(r, np.eye(4)) for r in roots]
    seen = set()
    while stack:
        idx, C = stack.pop()
        if idx in seen:
            continue
        seen.add(idx)
        C2 = C @ R_by_node.get(idx, np.eye(4)) if idx in R_by_node else C
        out[idx] = C2 @ np.asarray(model.nodes[idx].world_matrix, dtype=np.float64)
        for c in model.nodes[idx].children:
            stack.append((int(c), C2))
    for i in range(n):
        if i not in seen:
            out[i] = np.asarray(model.nodes[i].world_matrix, dtype=np.float64)
    return out


def skin_matrices(posed_world: np.ndarray, bone_nodes: Sequence[int],
                  ibm: np.ndarray, mesh_world: np.ndarray) -> np.ndarray:
    """S_j = pose_world(joint) · IBM_j · inv(mesh_world)，静止时为单位阵。"""
    inv_mesh = np.linalg.inv(np.asarray(mesh_world, dtype=np.float64))
    S = np.stack([posed_world[int(node)] @ ibm[j] @ inv_mesh
                  for j, node in enumerate(bone_nodes)], axis=0)
    return S


def lbs_points(positions: np.ndarray, joints: np.ndarray, weights: np.ndarray,
               mats: np.ndarray) -> np.ndarray:
    """线性混合蒙皮参考实现（浮点）。"""
    p = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    j = np.asarray(joints, dtype=np.int64).reshape(-1, 4)
    w = np.asarray(weights, dtype=np.float64).reshape(-1, 4)
    M = np.asarray(mats, dtype=np.float64)  # (B,4,4)
    out = np.zeros_like(p)
    for k in range(4):
        wk = w[:, k]
        nz = wk > 0
        if not nz.any():
            continue
        S = M[j[nz, k]]
        q = np.einsum("nij,nj->ni", S[:, :3, :3], p[nz]) + S[:, :3, 3]
        out[nz] += wk[nz, None] * q
    return out


# --------------------------------------------------------------------------- #
# 主入口
# --------------------------------------------------------------------------- #


def spring_data_from_model(model: VRMModel) -> dict:
    springs = []
    for sp in model.springs:
        springs.append({
            "name": sp.name,
            "joints": [{
                "node": int(j.node), "name": model.node_name(j.node),
                "stiffness": float(j.stiffness), "gravityPower": float(j.gravity_power),
                "gravityDir": [float(x) for x in j.gravity_dir],
                "dragForce": float(j.drag_force), "hitRadius": float(j.hit_radius),
            } for j in sp.joints],
            "colliderGroups": [int(x) for x in sp.collider_groups],
        })
    colliders = []
    for c in model.colliders:
        if c.shape_type == "sphere":
            shape = {"sphere": {"offset": [float(x) for x in c.offset],
                                "radius": float(c.radius)}}
        elif c.shape_type == "capsule":
            shape = {"capsule": {"offset": [float(x) for x in c.offset],
                                 "radius": float(c.radius),
                                 "tail": [float(x) for x in (c.tail or [0, 0, 0])]}}
        else:
            shape = {"unknown": {"offset": [float(x) for x in c.offset],
                                 "radius": float(c.radius)}}
        colliders.append({
            "node": int(c.node), "name": model.node_name(c.node), "shape": shape,
        })
    groups = [{"name": g.name, "colliders": [int(x) for x in g.colliders]}
              for g in model.collider_groups]
    return {"springs": springs, "colliders": colliders, "colliderGroups": groups}


def build_rig(model: VRMModel, cage_units: Sequence[CageUnit], *,
              n_samples: int = 8,
              lam_rel_expr: float = 0.01,
              lam_rel_skin: float = 0.05,
              expr_frac_bits: int = EXPR_FRAC_BITS,
              expr_threshold: float = EXPR_ZERO_THRESHOLD,
              verbose: bool = False) -> RigTransfer:
    """从 VRM 模型 + 已拟合的笼单元生成蒙皮/表情转移结果。"""
    if coo_matrix is None or splu is None or cKDTree is None:
        raise RuntimeError("M2.6 需要 scipy")
    unit_set = build_unit_set(model)
    unit_map = {u.safe_name: u for u in unit_set.units}
    source_map = _unit_source_map(model, unit_set)
    expr_names = list(model.expressions_preset.keys()) + list(model.expressions_custom.keys())
    expr_infos = list(model.expressions_preset.values()) + list(model.expressions_custom.values())
    expr_binds = [list(e.morph_target_binds) for e in expr_infos]

    bone_names, bone_parents, bone_rest, bone_ibm, bone_nodes, humanoid = build_bone_table(model)

    units: List[UnitRig] = []
    cp_idx = []
    cp_w = []
    cp_direct_idx = []
    cp_direct_w = []
    ranges: Dict[str, Tuple[int, int]] = {}
    off = 0
    for i, cu in enumerate(cage_units):
        src = _pack_unit_source(cu, source_map, unit_map, model)
        ur = transfer_unit(cu, src, expr_names, expr_binds,
                           n_samples=n_samples, lam_rel_expr=lam_rel_expr,
                           lam_rel_skin=lam_rel_skin, expr_frac_bits=expr_frac_bits,
                           expr_threshold=expr_threshold)
        ur.stats["mesh_index"] = int(src.mesh_index)
        ur.stats["prim_index"] = int(src.prim_index)
        ur.stats["node_index"] = int(src.node_index)
        ur.stats["mesh_world"] = np.asarray(src.mesh_world).tolist()
        ur.stats["source_vertices_missing"] = int(src.missing_vertices)
        units.append(ur)
        ranges[cu.safe_name] = (off, off + ur.vertices.shape[0])
        cp_idx.append(ur.skin_fit_idx)
        cp_w.append(ur.skin_fit_w)
        cp_direct_idx.append(ur.skin_direct_idx)
        cp_direct_w.append(ur.skin_direct_w)
        off += ur.vertices.shape[0]
        if verbose:
            print(f"  [{i+1}/{len(cage_units)}] {cu.safe_name}: V={ur.vertices.shape[0]} "
                  f"keep={ur.stats['correspondence_keep_ratio']:.2f} "
                  f"bones={len(ur.bones_used)}", flush=True)

    V = off
    E = len(expr_names)
    expr_float = np.zeros((V, E, 3), dtype=np.float64)
    expr_direct = np.zeros((V, E, 3), dtype=np.float64)
    for ur in units:
        s, e = ranges[ur.safe_name]
        expr_float[s:e] = ur.expr_fit
        expr_direct[s:e] = ur.expr_direct

    # 稀疏 + 量化 + 紧凑数组
    increments = []
    sparse_stats = []
    for ei, name in enumerate(expr_names):
        d = expr_float[:, ei, :]
        q = quantize_expression(d, expr_frac_bits, expr_threshold)
        nz = np.any(q != 0, axis=1)
        cps = np.nonzero(nz)[0].astype(np.int64)
        entry = {
            "name": name,
            "cps": cps.tolist(),
            "dx": q[cps, 0].tolist(),
            "dy": q[cps, 1].tolist(),
            "dz": q[cps, 2].tolist(),
        }
        increments.append(entry)
        nvals = int(np.count_nonzero(q[cps])) if cps.size else 0
        sparse_stats.append({
            "name": name, "affected_cps": int(cps.size),
            "nonzero_components": nvals,
            "max_abs_mm": float(np.abs(q).max() * 1000.0 / float(1 << expr_frac_bits)) if q.size else 0.0,
        })

    cp_bone_idx = np.concatenate(cp_idx, axis=0) if cp_idx else np.zeros((0, 4), np.int32)
    cp_bone_w = np.concatenate(cp_w, axis=0) if cp_w else np.zeros((0, 4), np.float64)
    q_idx, q_w = quantize_skin_weights(cp_bone_idx, cp_bone_w,
                                       fallback_bone=0)
    # 由定点权重还原浮点（评估/资产都用它）
    cp_w_float = q_w.astype(np.float64) / float(1 << SKIN_WEIGHT_FRAC)
    dir_idx_all = np.concatenate(cp_direct_idx, axis=0) if cp_direct_idx else np.zeros((0, 4), np.int32)
    dir_w_all = np.concatenate(cp_direct_w, axis=0) if cp_direct_w else np.zeros((0, 4), np.float64)
    _, qd_w = quantize_skin_weights(dir_idx_all, dir_w_all, fallback_bone=0)
    dir_w_float = qd_w.astype(np.float64) / float(1 << SKIN_WEIGHT_FRAC)

    # 统计
    bone_hist = np.bincount((q_w > 0).sum(axis=1), minlength=5)[:5]
    used_bones = np.unique(q_idx[q_w > 0]) if q_w.size else np.zeros(0, np.int64)
    meta = {
        "num_bones": int(len(bone_names)),
        "num_expressions": int(E),
        "expressions_with_increments": int(sum(1 for x in sparse_stats if x["affected_cps"] > 0)),
        "expr_frac_bits": int(expr_frac_bits),
        "expr_zero_threshold_mm": float(expr_threshold * 1000.0),
        "expr_affected_total": int(sum(x["affected_cps"] for x in sparse_stats)),
        "expr_nonzero_total": int(sum(x["nonzero_components"] for x in sparse_stats)),
        "skin_weight_frac": int(SKIN_WEIGHT_FRAC),
        "cp_bone_hist": {int(i): int(c) for i, c in enumerate(bone_hist)},
        "bones_used_by_controls": int(used_bones.size),
        "control_points": int(V),
        "units": int(len(units)),
        "sparse_stats": sparse_stats,
    }
    return RigTransfer(
        bone_names=bone_names, bone_parents=bone_parents,
        bone_rest_matrices=bone_rest, bone_inverse_bind_matrices=bone_ibm,
        bone_nodes=bone_nodes, humanoid=humanoid,
        cp_bone_indices=q_idx.astype(np.int32), cp_bone_weights=q_w.astype(np.int32),
        expression_names=expr_names, expression_increments=increments,
        expr_frac_bits=int(expr_frac_bits),
        expr_float=expr_float, expr_direct_float=expr_direct,
        skin_fit_idx=q_idx.astype(np.int32), skin_fit_w=cp_w_float,
        skin_direct_idx=dir_idx_all.astype(np.int32), skin_direct_w=dir_w_float,
        units=units, unit_ranges=ranges,
        spring_data=spring_data_from_model(model), metadata=meta, model=model,
    )


# --------------------------------------------------------------------------- #
# 验收度量
# --------------------------------------------------------------------------- #


def _frac_stats(d: np.ndarray) -> dict:
    d = np.asarray(d, dtype=np.float64)
    if d.size == 0:
        return {"median_mm": 0.0, "p95_mm": 0.0, "max_mm": 0.0, "samples": 0}
    return {
        "median_mm": float(np.median(d) * 1000.0),
        "p95_mm": float(np.percentile(d, 95) * 1000.0),
        "max_mm": float(np.max(d) * 1000.0),
        "samples": int(d.size),
    }


def _expression_metrics(ur: UnitRig, e: int, variant: str = "fit"):
    """返回 (曲面距离数组, 位移误差数组, 目标位移幅度)。"""
    dP = (ur.expr_fit if variant == "fit" else ur.expr_direct)[:, e, :]
    pts = np.asarray(ur.M @ (ur.vertices + dP))
    if ur.expr_target is not None:
        target = ur.expr_target[e]
        target_ov = ur.orig_vertices + target
        target_disp = interpolate_vertex_attr(target, ur.orig_tris,
                                              ur.fit_tri, ur.fit_bary)
    else:
        target_ov = ur.orig_vertices
        target_disp = np.zeros_like(pts)
    cp, _, _ = nearest_tri_bary(pts, target_ov, ur.orig_tris)
    surf = np.linalg.norm(pts - cp, axis=1)
    actual = np.asarray(ur.M @ dP)
    disp = np.linalg.norm(actual - target_disp, axis=1)
    amp = float(np.linalg.norm(target_disp, axis=1).max()) if target_disp.size else 0.0
    return surf, disp, amp


def evaluate_expression_unit(ur: UnitRig, e: int, variant: str = "fit") -> dict:
    """单单元、单表情：曲面距离 + 位移场误差。"""
    surf, disp, amp = _expression_metrics(ur, e, variant)
    ss = _frac_stats(surf)
    ds = _frac_stats(disp)
    ds["relative_pct"] = float(100.0 * ds["max_mm"] / 1000.0 / amp) if amp > 1e-12 else 0.0
    ds["amplitude_mm"] = float(amp * 1000.0)
    return {"surface": ss, "displacement": ds}


def evaluate_expressions(rig: RigTransfer, variant: str = "fit",
                         groups: Sequence[str] = FACE_GROUPS,
                         names: Optional[Sequence[str]] = None,
                         verbose: bool = False) -> dict:
    """对所有（或指定）表情，在脸部相关单元上汇总曲面/位移误差。"""
    sel = [u for u in rig.units if u.group in groups]
    names = list(rig.expression_names if names is None else names)
    out = {}
    for name in names:
        e = rig.expression_index(name)
        dists, disps, amps = [], [], []
        per_unit = {}
        for ur in sel:
            surf, disp, amp = _expression_metrics(ur, e, variant)
            dists.append(surf)
            disps.append(disp)
            amps.append(amp)
            us = _frac_stats(surf)
            ds = _frac_stats(disp)
            ds["relative_pct"] = float(100.0 * ds["max_mm"] / 1000.0 / amp) if amp > 1e-12 else 0.0
            ds["amplitude_mm"] = float(amp * 1000.0)
            per_unit[ur.safe_name] = {"surface": us, "displacement": ds}
        dall = np.concatenate(dists) if dists else np.zeros(0)
        eall = np.concatenate(disps) if disps else np.zeros(0)
        st = _frac_stats(dall)
        es = _frac_stats(eall)
        amp = max(amps) if amps else 0.0
        es["relative_pct"] = float(100.0 * es["max_mm"] / 1000.0 / amp) if amp > 1e-12 else 0.0
        es["amplitude_mm"] = float(amp * 1000.0)
        out[name] = {"surface": st, "displacement": es, "units": per_unit}
        if verbose:
            print(f"  {name:28s} surf med {st['median_mm']:7.3f} p95 {st['p95_mm']:8.3f} "
                  f"max {st['max_mm']:9.3f}  disp med {es['median_mm']:7.3f} "
                  f"rel {es['relative_pct']:6.2f}%  amp {es['amplitude_mm']:7.2f} mm",
                  flush=True)
    return out


def evaluate_skin(rig: RigTransfer, poses: Sequence[Tuple[str, str, float]],
                  variant: str = "fit",
                  groups: Optional[Sequence[str]] = None) -> dict:
    """一组姿态下，原网格 LBS 与「笼 LBS + 面片」的距离。"""
    if rig.model is None:
        raise ValueError("RigTransfer 没有保留 model，无法做姿态验证")
    if groups is not None:
        groups = tuple(groups)
    posed = node_world_matrices_posed(rig.model, poses)
    pidx = rig.skin_fit_idx if variant == "fit" else rig.skin_direct_idx
    pw = rig.skin_fit_w if variant == "fit" else rig.skin_direct_w
    per_group: Dict[str, List[np.ndarray]] = {}
    for ur in rig.units:
        if groups is not None and ur.group not in groups:
            continue
        mesh_world = np.asarray(ur.stats.get("mesh_world", np.eye(4)), dtype=np.float64)
        S = skin_matrices(posed, rig.bone_nodes, rig.bone_inverse_bind_matrices, mesh_world)
        ov = lbs_points(ur.orig_vertices, ur.orig_joints, ur.orig_weights, S)
        pv = lbs_points(ur.vertices, pidx[slice(*rig.unit_ranges[ur.safe_name])],
                        pw[slice(*rig.unit_ranges[ur.safe_name])], S)
        pts = np.asarray(ur.M @ pv)
        cp, _, _ = nearest_tri_bary(pts, ov, ur.orig_tris)
        d = np.linalg.norm(pts - cp, axis=1)
        per_group.setdefault(ur.group, []).append(d)
    out = {}
    for g, arrs in per_group.items():
        out[g] = _frac_stats(np.concatenate(arrs))
    allarr = np.concatenate([x for arrs in per_group.values() for x in arrs]) \
        if per_group else np.zeros(0)
    out["all"] = _frac_stats(allarr)
    return out


# --------------------------------------------------------------------------- #
# 资产读取辅助
# --------------------------------------------------------------------------- #


def expression_control_points(asset, name: str) -> np.ndarray:
    """资产里取出「中性控制点 + 该表情增量」，返回 Q(ctrl) 整数表。"""
    cp = np.asarray(asset.control_points, dtype=np.int64).copy()
    bits = int(getattr(asset, "expr_frac_bits", 12))
    s = float(1 << bits)
    for entry in asset.expression_increments:
        if str(entry.get("name", "")) != str(name):
            continue
        if "cps" in entry:
            cps = np.asarray(entry["cps"], dtype=np.int64)
            dx = np.asarray(entry.get("dx", []), dtype=np.int64)
            dy = np.asarray(entry.get("dy", []), dtype=np.int64)
            dz = np.asarray(entry.get("dz", []), dtype=np.int64)
        else:  # 旧 per-entry 形式
            items = entry.get("increments", entry if isinstance(entry, list) else [])
            cps = np.array([int(x["cp"]) for x in items], dtype=np.int64)
            dx = np.array([int(x["dx"]) for x in items], dtype=np.int64)
            dy = np.array([int(x["dy"]) for x in items], dtype=np.int64)
            dz = np.array([int(x["dz"]) for x in items], dtype=np.int64)
        if cps.size:
            # 表情增量 Q(expr) -> 控制点 Q(ctrl)，最近舍入（半远离零）
            shift = int(asset.ctrl_frac_bits) - bits
            for k, arr in enumerate((dx, dy, dz)):
                if shift >= 0:
                    cp[cps, k] += round_half_away(arr.astype(np.float64) * float(1 << shift)).astype(np.int64)
                else:
                    cp[cps, k] += round_half_away(arr.astype(np.float64) / float(1 << (-shift))).astype(np.int64)
    return cp
