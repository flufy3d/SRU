"""M2.3 控制笼：部件单元划分、分类与预算分配（sru/asset/parts.py）。

设计要点（2026-11-14 返修）：
  - 控制点预算的单位是「控制笼顶点数」，不是面片数。
  - 部件按 mesh/节点名 + 材质名分类；头发摇摆束一个 mesh 一个单元，
    束内多个连通分量保留为同一单元的分量。
  - 头部 primitive 的 19 个连通分量按包围盒位置/面积/对称性识别为
    脸皮、额头、后脑皮肤、左右眼球组、左右眉毛、左右睫毛、鼻子、耳朵。
  - 小分量并入所属单元，不单独占位；屏幕尺寸不足 1 像素的分量丢弃并记录。
  - 预算按「表面积 × 重要性权重」分到单元，并按类别设占比目标与下限。

坐标约定：VRM 静止姿态，y 轴朝上，单位米；角色正面朝 +z。
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .vrm import VRMModel, load_vrm


# 800x600 全身镜头：角色约 1.56 m 高、占约 560 px 高。
PX_PER_M = 560.0 / 1.56


# --------------------------------------------------------------------------- #
# 数据结构
# --------------------------------------------------------------------------- #


@dataclass
class Topology:
    vertex_count: int = 0
    edge_count: int = 0
    face_count: int = 0
    triangle_count: int = 0
    connected_components: int = 0
    boundary_edges: int = 0
    boundary_loops: int = 0
    nonmanifold_edges: int = 0
    euler_chi: int = 0
    orientable: bool = True
    genus_est: Optional[int] = None


@dataclass
class Stats:
    tri_count: int
    vertex_count: int
    surface_area: float
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    topology: Topology

    @property
    def bbox_diag(self) -> float:
        return float(np.linalg.norm(np.asarray(self.bbox_max) - np.asarray(self.bbox_min)))

    @property
    def boundary_edges(self) -> int:
        return self.topology.boundary_edges

    @property
    def boundary_loops(self) -> int:
        return self.topology.boundary_loops

    @property
    def nonmanifold_edges(self) -> int:
        return self.topology.nonmanifold_edges

    @property
    def euler_chi(self) -> int:
        return self.topology.euler_chi

    @property
    def orientable(self) -> bool:
        return self.topology.orientable

    @property
    def connected_components(self) -> int:
        return self.topology.connected_components

    @property
    def genus_est(self) -> Optional[int]:
        return self.topology.genus_est


@dataclass
class Component:
    """单元内的一个连通分量（已焊接、已从原 primitive 拆出）。"""

    index: int
    positions: np.ndarray
    triangles: np.ndarray
    stats: Stats
    category: str
    group: str
    name: str
    screen_diag_px: float
    source_mesh: str
    source_node: str
    prim_index: int
    importance_weight: float = 1.0
    notes: str = ""
    # 原模型顶点法线判定的硬边（该分量局部顶点编号，(k,2)）。None = 没有法线数据
    hard_edges: Optional[np.ndarray] = None

    @property
    def tri_count(self) -> int:
        return self.stats.tri_count

    @property
    def surface_area(self) -> float:
        return self.stats.surface_area

    @property
    def bbox_min(self) -> np.ndarray:
        return self.stats.bbox_min

    @property
    def bbox_max(self) -> np.ndarray:
        return self.stats.bbox_max

    def to_record(self) -> dict:
        st = self.stats
        return {
            "component_index": int(self.index),
            "name": self.name,
            "category": self.category,
            "group": self.group,
            "tri_count": int(st.tri_count),
            "vertex_count": int(st.vertex_count),
            "surface_area_mm2": float(st.surface_area * 1e6),
            "bbox_min": [float(x) for x in st.bbox_min],
            "bbox_max": [float(x) for x in st.bbox_max],
            "bbox_center": [float(x) for x in (st.bbox_min + st.bbox_max) / 2],
            "bbox_size": [float(x) for x in st.bbox_max - st.bbox_min],
            "screen_diag_px": float(self.screen_diag_px),
            "boundary_loops": int(st.boundary_loops),
            "euler_chi": int(st.euler_chi),
            "nonmanifold_edges": int(st.nonmanifold_edges),
            "orientable": bool(st.orientable),
            "importance_weight": float(self.importance_weight),
        }


@dataclass
class Unit:
    name: str
    safe_name: str
    category: str
    group: str
    mesh_name: str
    node_name: str
    prim_index: int
    component_index: int  # 单元内第一个分量的序号（单分量单元常用）
    positions: np.ndarray
    triangles: np.ndarray
    stats: Stats
    components: List[Component]
    triangle_component: np.ndarray  # (T,) 每个三角面属于哪个分量（Unit.components 的序号）
    importance_weight: float = 1.0
    target_points: int = 0
    actual_points: int = 0
    method: str = ""

    @property
    def n_components(self) -> int:
        return len(self.components)

    def to_record(self) -> dict:
        st = self.stats
        return {
            "name": self.name,
            "safe_name": self.safe_name,
            "category": self.category,
            "group": self.group,
            "mesh_name": self.mesh_name,
            "node_name": self.node_name,
            "prim_index": int(self.prim_index),
            "component_index": int(self.component_index),
            "n_components": int(self.n_components),
            "tri_count": int(st.tri_count),
            "vertex_count": int(st.vertex_count),
            "surface_area_mm2": float(st.surface_area * 1e6),
            "bbox_min": [float(x) for x in st.bbox_min],
            "bbox_max": [float(x) for x in st.bbox_max],
            "bbox_diag_mm": float(st.bbox_diag * 1000.0),
            "boundary_loops": int(st.boundary_loops),
            "euler_chi": int(st.euler_chi),
            "nonmanifold_edges": int(st.nonmanifold_edges),
            "orientable": bool(st.orientable),
            "importance_weight": float(self.importance_weight),
            "target_points": int(self.target_points),
            "actual_points": int(self.actual_points),
            "method": self.method,
            "components": [c.to_record() for c in self.components],
        }


@dataclass
class Discarded:
    source_mesh: str
    source_node: str
    prim_index: int
    category: str
    name: str
    tri_count: int
    surface_area_mm2: float
    bbox_diag_mm: float
    screen_diag_px: float
    reason: str


@dataclass
class UnitSet:
    units: List[Unit]
    discarded: List[Discarded]
    face_components: List[dict]


# --------------------------------------------------------------------------- #
# 焊接、分量、统计
# --------------------------------------------------------------------------- #


def weld_vertices(
    positions: np.ndarray,
    triangles: np.ndarray,
    tol: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按位置焊接重复顶点，删除退化三角形。

    返回 (welded_positions (K,3), welded_triangles (M,3), old_to_new (N,))。
    tol <= 0 时不做焊接（只删除退化面）。
    """
    positions = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    triangles = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    n = positions.shape[0]
    if n == 0:
        return positions.copy(), triangles.copy(), np.zeros(0, dtype=np.int64)
    if tol is None or tol <= 0:
        old_to_new = np.arange(n, dtype=np.int64)
        wpos = positions.copy()
    else:
        keys = np.round(positions / float(tol)).astype(np.int64)
        uniq, first, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
        # np.unique 的 axis=0 结果按字典序，first 是每个唯一键第一次出现的位置
        old_to_new = np.asarray(inv, dtype=np.int64).reshape(-1)
        wpos = positions[np.asarray(first, dtype=np.int64)]
    wtri = old_to_new[triangles].astype(np.int64).reshape(-1, 3)
    mask = (wtri[:, 0] != wtri[:, 1]) & (wtri[:, 1] != wtri[:, 2]) & (wtri[:, 0] != wtri[:, 2])
    wtri = wtri[mask]
    # 删除没有被三角形使用的顶点（保持索引连续）
    used = np.unique(wtri.reshape(-1)) if wtri.size else np.zeros(0, dtype=np.int64)
    if used.size and (used.size != wpos.shape[0] or used[-1] != wpos.shape[0] - 1):
        remap = -np.ones(wpos.shape[0], dtype=np.int64)
        remap[used] = np.arange(used.size, dtype=np.int64)
        wpos = wpos[used]
        wtri = remap[wtri]
        old_to_new = remap[old_to_new]
    return wpos, wtri, old_to_new


def split_components(
    positions: np.ndarray,
    triangles: np.ndarray,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """按三角形共享顶点拆分连通分量，按表面积从大到小排序。"""
    positions = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    triangles = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    if triangles.shape[0] == 0:
        return []
    n = positions.shape[0]
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]], axis=0)
    row = np.concatenate([edges[:, 0], edges[:, 1]])
    col = np.concatenate([edges[:, 1], edges[:, 0]])
    data = np.ones(row.shape[0], dtype=np.int8)
    adj = coo_matrix((data, (row, col)), shape=(n, n)).tocsr()
    ncomp, labels = connected_components(adj, directed=False)
    tri_comp = labels[triangles[:, 0]]
    out: List[Tuple[np.ndarray, np.ndarray]] = []
    for c in np.unique(tri_comp):
        ctri = triangles[tri_comp == c]
        if ctri.shape[0] == 0:
            continue
        used = np.unique(ctri.reshape(-1))
        remap = -np.ones(n, dtype=np.int64)
        remap[used] = np.arange(used.size, dtype=np.int64)
        out.append((positions[used], remap[ctri]))
    # 按面积降序，便于「最大分量 = 脸皮」等规则
    out.sort(key=lambda pt: -_triangle_areas(pt[0], pt[1]).sum())
    return out


def _triangle_areas(positions: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    a = positions[triangles[:, 0]]
    b = positions[triangles[:, 1]]
    c = positions[triangles[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)


def _edge_keys(triangles: np.ndarray, n_verts: int) -> np.ndarray:
    triangles = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    edges = np.concatenate(
        [triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]], axis=0
    )
    a = np.minimum(edges[:, 0], edges[:, 1]).astype(np.int64)
    b = np.maximum(edges[:, 0], edges[:, 1]).astype(np.int64)
    return a * (int(n_verts) + 1) + b, edges


def _orientable_from_edges(triangles: np.ndarray, edge_keys: np.ndarray, edge_ends: np.ndarray) -> Tuple[bool, int]:
    """用带奇偶的并查集判断可定向性；返回 (orientable, nonmanifold_edge_count)。"""
    triangles = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    f = triangles.shape[0]
    # 每条边出现的 (face, u, v) 列表
    order = np.argsort(edge_keys, kind="stable")
    ks = edge_keys[order]
    starts = np.r_[0, np.nonzero(np.diff(ks))[0] + 1]
    ends = np.r_[starts[1:], len(ks)] if len(ks) else np.zeros(0, dtype=np.int64)
    parent = np.arange(f, dtype=np.int64)
    parity = np.zeros(f, dtype=np.int8)
    nonmanifold = 0

    def find(x: int) -> Tuple[int, int]:
        # 返回 (root, x 到 root 的奇偶)
        path = []
        y = x
        p = 0
        while parent[y] != y:
            path.append(y)
            p ^= int(parity[y])
            y = int(parent[y])
        root = y
        # 路径压缩
        y = x
        cur = 0
        for node in path:
            nxt = int(parent[node])
            e = int(parity[node])
            parent[node] = root
            parity[node] = np.int8(p ^ cur)
            cur ^= e
            y = nxt
        return root, p

    def union(a: int, b: int, rel: int) -> bool:
        ra, pa = find(a)
        rb, pb = find(b)
        if ra == rb:
            return (pa ^ pb) == rel
        parent[ra] = rb
        parity[ra] = np.int8(pa ^ pb ^ rel)
        return True

    for s, e in zip(starts, ends):
        if e - s <= 1:
            continue
        if e - s > 2:
            nonmanifold += 1
            return False, nonmanifold
        i0 = int(order[s])
        i1 = int(order[s + 1])
        f0 = i0 // 3
        f1 = i1 // 3
        # edge_ends 与 order 对齐：取每条边在各自三角面中的方向
        u0, v0 = int(edge_ends[i0, 0]), int(edge_ends[i0, 1])
        u1, v1 = int(edge_ends[i1, 0]), int(edge_ends[i1, 1])
        # 共享边若方向相反（u0==v1 and v0==u1），两面的绕向一致；否则需要翻转一个
        rel = 0 if (u0 == v1 and v0 == u1) else 1
        if not union(f0, f1, rel):
            return False, nonmanifold
    return True, nonmanifold


def topology_of(positions: np.ndarray, triangles: np.ndarray) -> Topology:
    positions = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    triangles = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    v = positions.shape[0]
    f = triangles.shape[0]
    if f == 0:
        return Topology(vertex_count=v, face_count=0, triangle_count=0)
    keys, ends = _edge_keys(triangles, v)
    uniq, counts = np.unique(keys, return_counts=True)
    e = int(uniq.size)
    bmask = counts == 1
    bedges = int(bmask.sum())
    nonman = int((counts > 2).sum())
    orientable, nonman2 = _orientable_from_edges(triangles, keys, ends)
    # 边界环数：L = E_b - V_b + C_b
    if bedges:
        # 取每条 count==1 的边；用顶点图连通分量
        order = np.argsort(keys, kind="stable")
        ks = keys[order]
        starts = np.r_[0, np.nonzero(np.diff(ks))[0] + 1]
        bkey = set(int(uniq[i]) for i in np.nonzero(bmask)[0])
        # 用边端点构建边界图
        end_by_key = {}
        for i in range(len(keys)):
            if int(keys[i]) in bkey:
                end_by_key[int(keys[i])] = (int(ends[i, 0]), int(ends[i, 1]))
        bverts = set()
        b_edges = []
        for k in bkey:
            a, b = end_by_key[k]
            b_edges.append((a, b))
            bverts.add(a)
            bverts.add(b)
        # 顶点图连通分量
        bv = sorted(bverts)
        idx = {v0: i for i, v0 in enumerate(bv)}
        row = np.array([idx[a] for a, _ in b_edges], dtype=np.int64)
        col = np.array([idx[b] for _, b in b_edges], dtype=np.int64)
        if bv:
            adj = coo_matrix((np.ones(len(row) * 2), (np.r_[row, col], np.r_[col, row])),
                             shape=(len(bv), len(bv))).tocsr()
            c, _ = connected_components(adj, directed=False)
        else:
            c = 0
        boundary_loops = int(len(b_edges) - len(bv) + c)
    else:
        boundary_loops = 0
    # 连通分量（所有被三角形用到的顶点）
    used = np.unique(triangles.reshape(-1))
    rows = np.concatenate([triangles[:, 0], triangles[:, 1], triangles[:, 2]])
    cols = np.concatenate([triangles[:, 1], triangles[:, 2], triangles[:, 0]])
    adj = coo_matrix(
        (np.ones(rows.shape[0], dtype=np.int8), (rows, cols)),
        shape=(v, v),
    ).tocsr()
    adj = adj + adj.T
    ncomp, labels = connected_components(adj, directed=False)
    comps = len(np.unique(labels[used]))
    chi = int(v - e + f)
    genus = None
    if bedges == 0 and orientable:
        genus = int(round((2 - chi) / 2.0))
    return Topology(
        vertex_count=int(v),
        edge_count=int(e),
        face_count=int(f),
        triangle_count=int(f),
        connected_components=int(comps),
        boundary_edges=bedges,
        boundary_loops=int(boundary_loops),
        nonmanifold_edges=int(max(nonman, nonman2)),
        euler_chi=chi,
        orientable=bool(orientable),
        genus_est=genus,
    )


def component_stats(positions: np.ndarray, triangles: np.ndarray) -> Stats:
    positions = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    triangles = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    if triangles.size:
        area = float(_triangle_areas(positions, triangles).sum())
    else:
        area = 0.0
    if positions.size:
        mn = positions.min(axis=0)
        mx = positions.max(axis=0)
    else:
        mn = np.zeros(3)
        mx = np.zeros(3)
    topo = topology_of(positions, triangles)
    return Stats(
        tri_count=int(triangles.shape[0]),
        vertex_count=int(positions.shape[0]),
        surface_area=area,
        bbox_min=np.asarray(mn, dtype=np.float64),
        bbox_max=np.asarray(mx, dtype=np.float64),
        topology=topo,
    )


# --------------------------------------------------------------------------- #
# 分类
# --------------------------------------------------------------------------- #


def _transform_points(positions: np.ndarray, world: np.ndarray) -> np.ndarray:
    positions = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    R = np.asarray(world, dtype=np.float64)[:3, :3]
    t = np.asarray(world, dtype=np.float64)[:3, 3]
    return positions @ R.T + t[None, :]




# --------------------------------------------------------------------------- #
# 硬边：按原模型（glTF）顶点法线判定
# --------------------------------------------------------------------------- #

_NORMAL_SPLIT_CACHE: Dict[Tuple[str, int], Dict[Tuple[int, int, int], bool]] = {}


def _primitive_split_normals(model: VRMModel, mesh_name: str, prim_index: int
                              ) -> Optional[Dict[Tuple[int, int, int], bool]]:
    """该图元上，按位置焊接后每个位置是否用了多个不同的顶点法线（拆分法线）。

    返回 {位置的量化键: 是否拆分法线}；图元没有 NORMAL 时返回 None。
    量化键与 weld_vertices 的 tol=1e-6 一致。
    """
    key = (mesh_name, int(prim_index))
    if key in _NORMAL_SPLIT_CACHE:
        return _NORMAL_SPLIT_CACHE[key]
    mesh = next((m for m in model.meshes if m.name == mesh_name), None)
    if mesh is None or int(prim_index) >= len(mesh.primitives):
        return None
    prim = mesh.primitives[int(prim_index)]
    nrm = getattr(prim, "normals", None)
    if nrm is None:
        return None
    pos = np.asarray(prim.positions, np.float64)
    nrm = np.asarray(nrm, np.float64)
    ln = np.linalg.norm(nrm, axis=1)
    ln[ln < 1e-12] = 1.0
    nrm = nrm / ln[:, None]
    keys = np.round(pos / 1e-6).astype(np.int64)
    table: Dict[Tuple[int, int, int], set] = {}
    for i in range(len(keys)):
        k = tuple(int(x) for x in keys[i])
        table.setdefault(k, set()).add(tuple(np.round(nrm[i], 3)))
    out = {k: len(v) > 1 for k, v in table.items()}
    _NORMAL_SPLIT_CACHE[key] = out
    return out


def hard_edges_for_mesh(model: VRMModel, mesh_name: str, prim_index: int,
                        positions: np.ndarray, triangles: np.ndarray,
                        angle_deg: float = 5.0) -> Optional[np.ndarray]:
    """任意子网格的硬边（按原模型顶点法线，按位置查拆分标记）。"""
    table = _primitive_split_normals(model, mesh_name, int(prim_index))
    if table is None:
        return None
    pos = np.asarray(positions, np.float64)
    keys = np.round(pos / 1e-6).astype(np.int64)
    split = np.zeros(len(pos), dtype=bool)
    for i in range(len(pos)):
        split[i] = bool(table.get(tuple(int(x) for x in keys[i]), False))
    t = np.asarray(triangles, np.int64)
    if len(t) == 0:
        return np.zeros((0, 2), np.int64)
    n = np.cross(pos[t[:, 1]] - pos[t[:, 0]], pos[t[:, 2]] - pos[t[:, 0]])
    ln = np.linalg.norm(n, axis=1)
    ln[ln < 1e-12] = 1.0
    n = n / ln[:, None]
    emap: Dict[Tuple[int, int], List[int]] = {}
    for fi, tri in enumerate(t.tolist()):
        a, b, cc = tri
        for u, w in ((a, b), (b, cc), (cc, a)):
            k = (u, w) if u < w else (w, u)
            emap.setdefault(k, []).append(fi)
    cos_thr = float(np.cos(np.radians(angle_deg)))
    out = []
    for (u, w), fl in emap.items():
        if len(fl) != 2:
            continue
        if not (split[u] or split[w]):
            continue
        if float(n[fl[0]] @ n[fl[1]]) <= cos_thr:
            out.append((u, w))
    return np.asarray(sorted(out), np.int64) if out else np.zeros((0, 2), np.int64)


def hard_edges_for_component(model: VRMModel, c: Component,
                             angle_deg: float = 5.0) -> Optional[np.ndarray]:
    """按原模型顶点法线求硬边：流形内部边，两端任一处用了不同法线且两面夹角 > 阈值。"""
    return hard_edges_for_mesh(model, c.source_mesh, c.prim_index,
                               c.positions, c.triangles, angle_deg)


def _material_name(model: VRMModel, prim) -> str:
    if prim.material is None:
        return ""
    if 0 <= int(prim.material) < len(model.materials):
        return model.materials[int(prim.material)].name
    return ""


def _base_category(node_name: str, mesh_name: str, material: str) -> Tuple[str, str]:
    """返回 (category, group)。只处理非头部脸皮 primitive。"""
    n = node_name.lower()
    m = material
    if node_name == "Body" or mesh_name == "body_00001.001":
        if m == "Material_upper_body":
            return "衣服-上身", "upper"
        if m == "Material_lower_body":
            return "衣服-下身", "skirt"
        if m == "Material_accessories":
            return "配饰", "accessory"
        if m == "Material_skin_unified":
            return "身体皮肤", "body"
        return "其它", "other"
    if node_name == "Hair" or mesh_name == "head_00013":
        return "头发-主发块", "hair"
    if node_name == "Head" or mesh_name == "head_00001.002":
        if m == "Material_head.001":
            return "脸部", "face"  # 由分量分类覆盖
        if m == "DeepSeek_Mouth_Inner":
            return "口内-内壁", "mouth"
        if m == "DeepSeek_Mouth_Teeth":
            return "口内-牙", "mouth"
        if m == "DeepSeek_Mouth_Tongue":
            return "口内-舌", "mouth"
        if m == "DeepSeek_Mouth_LipSkin":
            return "口内-唇", "mouth"
        return "口内-其它", "mouth"
    if n.startswith("spring_") and "_hair_" in n:
        return "头发-摇摆束", "hair"
    if node_name == "Spring_59_skirt" or "skirt" in n:
        return "衣服-裙摆", "skirt"
    if "whale_tail" in n:
        return "配饰-鲸尾", "tail"
    if "ribbon" in n:
        return "配饰-丝带", "ribbon"
    return "其它", "other"


# 各类别在预算中的目标和重要性。组占比是「控制点数占比」，不是面数。
GROUP_TARGET_SHARE: Dict[str, float] = {
    "face": 0.300,       # 脸皮 + 额头 + 耳朵 + 鼻子（可见脸部）
    "eyes": 0.035,
    "brow_lash": 0.025,
    "mouth": 0.045,
    "hair": 0.220,
    "upper": 0.170,
    "skirt": 0.080,
    "body": 0.065,
    "tail": 0.025,
    "ribbon": 0.030,
    "accessory": 0.005,
    "other": 0.000,
}

CATEGORY_WEIGHT: Dict[str, float] = {
    "脸皮": 1.0,
    "眼睛-眼白": 1.0,
    "眼睛-虹膜": 1.4,
    "眼睛-高光": 0.6,
    "脸部-额头": 1.0,
    "脸部-耳朵": 0.5,
    "脸部-鼻子": 0.8,
    "眼睛": 1.0,
    "眉毛": 1.0,
    "睫毛": 1.0,
    "口内-内壁": 1.0,
    "口内-牙": 1.0,
    "口内-舌": 1.0,
    "口内-唇": 1.0,
    "头发-主发块": 1.2,
    "头发-摇摆束": 1.0,
    "衣服-上身": 1.0,
    "衣服-下身": 1.0,
    "衣服-裙摆": 1.0,
    "身体皮肤": 1.0,
    "头部-后脑皮肤": 0.2,
    "配饰": 1.0,
    "配饰-鲸尾": 1.0,
    "配饰-丝带": 1.0,
    "脸部-未识别": 0.3,
}


# --------------------------------------------------------------------------- #
# 脸部 19 个分量的识别
# --------------------------------------------------------------------------- #


def _side_name(x: float, eps: float = 0.005) -> str:
    if x > eps:
        return "x正"
    if x < -eps:
        return "x负"
    return "中"


def _face_component_role(
    comp: Component,
    face_stats: Stats,
    eye_centers: List[np.ndarray],
    eye_center_y: float,
) -> Tuple[str, str, str]:
    """返回 (category, group, note)。face_stats 是脸皮分量的统计。"""
    st = comp.stats
    ctr = (st.bbox_min + st.bbox_max) / 2
    size = st.bbox_max - st.bbox_min
    area = float(st.surface_area)
    face_area = float(face_stats.surface_area)
    face_h = float(face_stats.bbox_max[1] - face_stats.bbox_min[1])
    face_w = float(face_stats.bbox_max[0] - face_stats.bbox_min[0])
    rel_x = (ctr[0] - face_stats.bbox_min[0]) / max(face_w, 1e-9)
    rel_y = (ctr[1] - face_stats.bbox_min[1]) / max(face_h, 1e-9)
    side = _side_name(ctr[0])

    # 后脑/头皮：第二大面积，位置在脸皮上方，深度较靠后
    if area > 0.30 * face_area and rel_y > 0.65:
        return "头部-后脑皮肤", "body", "面积第二大、位于脸皮上方，头发下的头部皮肤"
    # 额头片：面积较大、横向覆盖脸宽、位于眼睛上方
    if area > 0.05 * face_area and rel_y > 0.55 and size[0] > 0.30 * face_w:
        return "脸部-额头", "face", "脸皮上方的额头/上脸皮片"
    # 耳朵：位于脸两侧
    if st.tri_count > 400 and abs(ctr[0]) > 0.28 * face_w:
        return "脸部-耳朵", "face", f"位于脸侧（{side}）"
    # 眉毛 / 睫毛：横向细长，位于眼睛上方。要在「眼睛邻近」之前判断，
    # 否则贴着眼球的睫毛会被并进眼球组。
    if size[0] > 0.025 and size[1] < 0.020 and ctr[1] > eye_center_y:
        dy = (ctr[1] - eye_center_y) * 1000.0
        if dy > 25.0:
            return "眉毛", "brow_lash", f"眼睛上方 {dy:.1f} mm，横向细长"
        return "睫毛", "brow_lash", f"眼睛上方 {dy:.1f} mm，贴近眼睑"
    # 眼球（含虹膜/高光/眼睑小块）：靠近眼睛中心
    if eye_centers:
        d = min(float(np.linalg.norm(ctr - ec)) for ec in eye_centers)
        if d < 0.035:
            return "眼睛", "eyes", f"眼睛区域，距眼球中心 {d*1000:.1f} mm"
    # 鼻子：小面积、位于脸中线、最靠前
    if area < 60e-6 and abs(ctr[0] - (face_stats.bbox_min[0] + face_stats.bbox_max[0]) / 2) < 0.02:
        return "脸部-鼻子", "face", "脸中线、最靠前的小片"
    return "脸部-未识别", "face", f"位置 rel=({rel_x:.2f},{rel_y:.2f})，面积 {area*1e6:.1f} mm²"


def _classify_head_components(
    model: VRMModel,
    node_name: str,
    mesh_name: str,
    prim_index: int,
    comps: List[Tuple[np.ndarray, np.ndarray]],
    stats_list: List[Stats],
) -> Tuple[List[Unit], List[dict]]:
    """头部 Material_head.001 primitive 的分量分类，返回单元与分量表。"""
    if not comps:
        return [], []
    face_idx = int(np.argmax([st.surface_area for st in stats_list]))
    face_stats = stats_list[face_idx]
    # 眼睛中心：先找面积/三角数像眼球的、位于脸皮中上部的分量
    eye_centers: List[np.ndarray] = []
    eye_center_y = 0.0
    for i, st in enumerate(stats_list):
        if i == face_idx:
            continue
        ctr = (st.bbox_min + st.bbox_max) / 2
        size = st.bbox_max - st.bbox_min
        rel_y = (ctr[1] - face_stats.bbox_min[1]) / max(face_stats.bbox_max[1] - face_stats.bbox_min[1], 1e-9)
        if st.tri_count > 300 and 0.25 < rel_y < 0.65 and abs(ctr[0]) > 0.01:
            # 眼球/虹膜/眼睑候选
            if 0.01 < abs(ctr[0]) < 0.10 and size[2] < 0.06:
                eye_centers.append(ctr)
    if eye_centers:
        eye_center_y = float(np.mean([c[1] for c in eye_centers]))
    else:
        eye_center_y = float(face_stats.bbox_min[1] + 0.5 * (face_stats.bbox_max[1] - face_stats.bbox_min[1]))

    records = []
    assignments: List[Tuple[int, str, str, str, str]] = []  # comp idx, category, group, note, side
    for i, (pos, tri) in enumerate(comps):
        st = stats_list[i]
        ctr = (st.bbox_min + st.bbox_max) / 2
        # 构造临时 Component 仅用于角色判断
        tmp = Component(
            index=i, positions=pos, triangles=tri, stats=st,
            category="", group="", name="", screen_diag_px=0.0,
            source_mesh=mesh_name, source_node=node_name, prim_index=prim_index,
        )
        if i == face_idx:
            cat, grp, note = "脸皮", "face", "面积最大的分量"
        else:
            cat, grp, note = _face_component_role(tmp, face_stats, eye_centers, eye_center_y)
        side = _side_name(ctr[0])
        assignments.append((i, cat, grp, note, side))
        records.append({
            "component_index": i,
            "role": cat,
            "tri_count": int(st.tri_count),
            "surface_area_mm2": float(st.surface_area * 1e6),
            "bbox_center": [float(x) for x in ctr],
            "bbox_size": [float(x) for x in st.bbox_max - st.bbox_min],
            "rel_center": [
                float((ctr[0] - face_stats.bbox_min[0]) / max(face_stats.bbox_max[0] - face_stats.bbox_min[0], 1e-9)),
                float((ctr[1] - face_stats.bbox_min[1]) / max(face_stats.bbox_max[1] - face_stats.bbox_min[1], 1e-9)),
            ],
            "side": side,
            "note": note,
        })

    # 分组：脸皮/额头/耳朵/鼻子各自成单元；左右眼球组、左右眉毛、左右睫毛分别成单元。
    units: List[Unit] = []
    used = set()
    def make_unit(sel: List[int], category: str, group: str) -> None:
        nonlocal used
        sel = [i for i in sel if i not in used]
        if not sel:
            return
        used.update(sel)
        # 合并位置/三角面
        poses = []
        tris = []
        tri_comp = []
        off = 0
        comps_out = []
        for i in sel:
            p, t = comps[i]
            poses.append(p)
            tris.append(t + off)
            tri_comp.append(np.full(t.shape[0], len(comps_out), dtype=np.int32))
            st = stats_list[i]
            side = _side_name(float((st.bbox_min[0] + st.bbox_max[0]) / 2))
            cname = category if len(sel) == 1 else f"{category}-{side}"
            comps_out.append(Component(
                index=i, positions=p, triangles=t, stats=st,
                category=category, group=group, name=cname,
                screen_diag_px=float(st.bbox_diag * PX_PER_M),
                source_mesh=mesh_name, source_node=node_name, prim_index=prim_index,
                importance_weight=CATEGORY_WEIGHT.get(category, 1.0),
            ))
            off += p.shape[0]
        merged_pos = np.concatenate(poses, axis=0)
        merged_tri = np.concatenate(tris, axis=0)
        merged_stats = component_stats(merged_pos, merged_tri)
        # 单元类别：眼球组用「眼睛」，其余用分类
        if category in ("眼睛", "眼睛-眼白", "眼睛-虹膜", "眼睛-高光"):
            unit_cat = category
        elif category == "眉毛":
            unit_cat = "眉毛"
        elif category == "睫毛":
            unit_cat = "睫毛"
        else:
            unit_cat = category
        side = _side_name(float((merged_stats.bbox_min[0] + merged_stats.bbox_max[0]) / 2))
        if unit_cat == "脸部-未识别":
            disp = "脸部-未识别-" + "-".join(str(c.index) for c in comps_out)
        elif unit_cat in ("脸皮", "脸部-额头", "脸部-鼻子", "头部-后脑皮肤"):
            disp = unit_cat
        else:
            disp = f"{unit_cat}-{side}"
        safe_cat = {
            "脸皮": "face_skin",
            "脸部-额头": "face_forehead",
            "脸部-鼻子": "face_nose",
            "脸部-耳朵": "face_ear",
            "头部-后脑皮肤": "head_back",
            "眼睛": "eye",
            "眼睛-眼白": "eyewhite",
            "眼睛-虹膜": "iris",
            "眼睛-高光": "eyehi",
            "眉毛": "brow",
            "睫毛": "lash",
            "脸部-未识别": "face_unknown",
        }.get(unit_cat, "face_part")
        side_ascii = {"x正": "xpos", "x负": "xneg"}.get(side, "")
        suffix = f"_{side_ascii}" if side_ascii else ""
        safe = sanitize_name(f"{safe_cat}_{node_name}_p{prim_index}{suffix}")
        u = Unit(
            name=f"{disp} [{node_name} p{prim_index}]",
            safe_name=safe,
            category=unit_cat,
            group=group,
            mesh_name=mesh_name,
            node_name=node_name,
            prim_index=prim_index,
            component_index=sel[0],
            positions=merged_pos,
            triangles=merged_tri,
            stats=merged_stats,
            components=comps_out,
            triangle_component=np.concatenate(tri_comp, axis=0),
            importance_weight=CATEGORY_WEIGHT.get(unit_cat, 1.0),
        )
        units.append(u)

    # 脸皮单独
    make_unit([face_idx], "脸皮", "face")
    # 额头/耳朵/鼻子/后脑/未识别各自单独（同类多个则合并）
    for cat, grp in (("脸部-额头", "face"), ("脸部-耳朵", "face"), ("脸部-鼻子", "face"),
                     ("头部-后脑皮肤", "body"), ("脸部-未识别", "face")):
        sel = [i for i, c, g, n, s in assignments if c == cat]
        if sel:
            make_unit(sel, cat, grp)
    # 左右眼球组：把「眼白 / 虹膜 / 高光」拆成独立单元，各自一个笼和材质。
    # 原来的做法把 4 个分量塞进一个笼，虹膜的小盘片被 60 mm 的眼球笼吞掉，
    # 渲染出来就是「不规则蓝色块、左右不对称」。
    for side in ("x负", "x正"):
        sel = [i for i, c, g, n, s in assignments if c == "眼睛" and s == side]
        if not sel:
            continue
        sel = sorted(sel, key=lambda i: -stats_list[i].surface_area)
        roles = ["眼睛-眼白", "眼睛-虹膜"] + ["眼睛-高光"] * max(0, len(sel) - 2)
        for i, role in zip(sel, roles):
            make_unit([i], role, "eyes")
    # 眉毛、睫毛按左右
    for cat, grp in (("眉毛", "brow_lash"), ("睫毛", "brow_lash")):
        for side in ("x负", "x正"):
            sel = [i for i, c, g, n, s in assignments if c == cat and s == side]
            if sel:
                make_unit(sel, cat, grp)
    # 兜底：任何未分配的分量
    rest = [i for i in range(len(comps)) if i not in used]
    if rest:
        make_unit(rest, "脸部-未识别", "face")

    # 把记录按最终单元归属补上 unit 名
    unit_of_comp = {}
    for u in units:
        for c in u.components:
            unit_of_comp[c.index] = u.name
    for rec in records:
        rec["assigned_unit"] = unit_of_comp.get(rec["component_index"], "")
    return units, records


# --------------------------------------------------------------------------- #
# 单元构建
# --------------------------------------------------------------------------- #


def build_unit_set(
    model: VRMModel,
    weld_tol: float = 1e-6,
    min_screen_px: float = 1.0,
) -> UnitSet:
    mesh_node = {n.mesh: n for n in model.nodes if n.mesh is not None}
    units: List[Unit] = []
    discarded: List[Discarded] = []
    face_components: List[dict] = []
    used_safe = set()

    def unique_safe(s: str) -> str:
        base = s
        k = 2
        while s in used_safe:
            s = f"{base}_{k}"
            k += 1
        used_safe.add(s)
        return s

    for mi, mesh in enumerate(model.meshes):
        node = mesh_node.get(mi)
        node_name = node.name if node is not None else mesh.name
        world = node.world_matrix if node is not None else np.eye(4, dtype=np.float64)
        for pi, prim in enumerate(mesh.primitives):
            pos = _transform_points(prim.positions, world)
            tris = np.asarray(prim.indices, dtype=np.int64).reshape(-1, 3)
            wpos, wtris, _ = weld_vertices(pos, tris, tol=weld_tol)
            comps = split_components(wpos, wtris)
            if not comps:
                continue
            stats_list = [component_stats(p, t) for p, t in comps]
            material = _material_name(model, prim)
            base_cat, base_group = _base_category(node_name, mesh.name, material)

            if node_name == "Head" and material == "Material_head.001":
                head_units, table = _classify_head_components(
                    model, node_name, mesh.name, pi, comps, stats_list
                )
                for u in head_units:
                    u.safe_name = unique_safe(u.safe_name)
                units.extend(head_units)
                face_components.extend(table)
                continue

            # 非头部脸皮：一个 primitive 一个单元，保留全部分量。
            keep: List[Tuple[int, np.ndarray, np.ndarray, Stats]] = []
            for ci, ((cp, ct), st) in enumerate(zip(comps, stats_list)):
                screen_px = float(st.bbox_diag * PX_PER_M)
                if screen_px < min_screen_px:
                    discarded.append(Discarded(
                        source_mesh=mesh.name, source_node=node_name, prim_index=pi,
                        category=base_cat, name=f"{base_cat}-{ci}",
                        tri_count=int(st.tri_count),
                        surface_area_mm2=float(st.surface_area * 1e6),
                        bbox_diag_mm=float(st.bbox_diag * 1000.0),
                        screen_diag_px=screen_px,
                        reason=f"包围盒对角线 {st.bbox_diag*1000:.2f} mm ≈ {screen_px:.2f} px < {min_screen_px:.1f} px",
                    ))
                else:
                    keep.append((ci, cp, ct, st))
            if not keep:
                continue
            poses = []
            tri_arrays = []
            tri_comp = []
            comps_out = []
            off = 0
            for ci, cp, ct, st in keep:
                poses.append(cp)
                tri_arrays.append(ct + off)
                tri_comp.append(np.full(ct.shape[0], len(comps_out), dtype=np.int32))
                comps_out.append(Component(
                    index=ci, positions=cp, triangles=ct, stats=st,
                    category=base_cat, group=base_group,
                    name=base_cat if len(keep) == 1 else f"{base_cat}-{ci}",
                    screen_diag_px=float(st.bbox_diag * PX_PER_M),
                    source_mesh=mesh.name, source_node=node_name, prim_index=pi,
                    importance_weight=CATEGORY_WEIGHT.get(base_cat, 1.0),
                ))
                off += cp.shape[0]
            merged_pos = np.concatenate(poses, axis=0)
            merged_tri = np.concatenate(tri_arrays, axis=0)
            merged_stats = component_stats(merged_pos, merged_tri)
            cat_ascii = _CATEGORY_ASCII.get(base_cat, "unit")
            safe = unique_safe(sanitize_name(f"{cat_ascii}_{node_name}_p{pi}"))
            units.append(Unit(
                name=f"{base_cat} [{node_name} p{pi}]",
                safe_name=safe,
                category=base_cat,
                group=base_group,
                mesh_name=mesh.name,
                node_name=node_name,
                prim_index=pi,
                component_index=keep[0][0],
                positions=merged_pos,
                triangles=merged_tri,
                stats=merged_stats,
                components=comps_out,
                triangle_component=np.concatenate(tri_comp, axis=0),
                importance_weight=CATEGORY_WEIGHT.get(base_cat, 1.0),
            ))

    # 硬边：按原模型顶点法线（美术标的硬边），逐分量算一次
    for u in units:
        for c in u.components:
            c.hard_edges = hard_edges_for_component(model, c)
    return UnitSet(units=units, discarded=discarded, face_components=face_components)


def build_units(model: VRMModel, weld_tol: float = 1e-6, min_screen_px: float = 1.0) -> List[Unit]:
    return build_unit_set(model, weld_tol=weld_tol, min_screen_px=min_screen_px).units


# --------------------------------------------------------------------------- #
# 预算分配
# --------------------------------------------------------------------------- #


def _unit_min_points(u: Unit) -> int:
    """一个单元至少能表达每个连通分量的一个三角形。"""
    return max(4, 3 * max(1, u.n_components))


def allocate_control_points(
    units: List[Unit],
    total_points: int,
    group_shares: Optional[Dict[str, float]] = None,
) -> Dict[int, int]:
    """按组占比 + 组内 表面积×重要性权重 分配控制点数。

    返回 {unit_index: target_points}，在可行时总和严格等于 total_points。
    """
    shares = dict(GROUP_TARGET_SHARE if group_shares is None else group_shares)
    groups = sorted({u.group for u in units})
    # 组下限 = 组内单元最小值之和
    group_min: Dict[str, int] = {}
    for u in units:
        group_min[u.group] = group_min.get(u.group, 0) + _unit_min_points(u)
    min_total = sum(group_min.values())
    if min_total > total_points:
        # 不能低于每个分量一个三角形；此时如实超预算
        alloc = {i: _unit_min_points(u) for i, u in enumerate(units)}
        for i, u in enumerate(units):
            u.target_points = alloc[i]
        return alloc

    # 组目标：先按份额，再抬到组下限
    target = {g: max(group_min.get(g, 0), int(round(shares.get(g, 0.0) * total_points))) for g in groups}
    # 归一化到 total_points
    s = sum(target.values())
    if s != total_points:
        # 按可调余量（目标 - 下限）比例调整
        diff = total_points - s
        adjustable = {g: max(0, target[g] - group_min.get(g, 0)) for g in groups}
        asum = sum(adjustable.values())
        if asum == 0:
            # 全部都是下限，按组大小分配余量
            for g in groups:
                target[g] += int(round(diff * group_min[g] / max(sum(group_min.values()), 1)))
        else:
            for g in groups:
                target[g] += int(round(diff * adjustable[g] / asum))
        # 整数修正
        diff = total_points - sum(target.values())
        order = sorted(groups, key=lambda g: -group_min.get(g, 0))
        k = 0
        while diff != 0 and order:
            g = order[k % len(order)]
            if diff > 0:
                target[g] += 1
                diff -= 1
            else:
                if target[g] > group_min.get(g, 0):
                    target[g] -= 1
                    diff += 1
                else:
                    order = [x for x in order if x != g]
                    if not order:
                        break
            k += 1

    alloc: Dict[int, int] = {}
    for g in groups:
        idx = [i for i, u in enumerate(units) if u.group == g]
        mins = np.array([_unit_min_points(units[i]) for i in idx], dtype=np.int64)
        scores = np.array([
            max(float(units[i].stats.surface_area), 1e-12) * max(float(units[i].importance_weight), 1e-6)
            for i in idx
        ], dtype=np.float64)
        budget = int(target.get(g, int(mins.sum())))
        budget = max(budget, int(mins.sum()))
        remain = budget - int(mins.sum())
        if remain > 0:
            if scores.sum() <= 0:
                scores[:] = 1.0
            cont = scores / scores.sum() * float(remain)
            add = np.floor(cont).astype(np.int64)
            left = remain - int(add.sum())
            frac = cont - add
            order = np.argsort(-frac)
            for k in range(left):
                add[order[k % len(order)]] += 1
            vals = mins + add
        else:
            vals = mins
        # 调整到 budget
        d = budget - int(vals.sum())
        if d > 0:
            order = np.argsort(-scores)
            for k in range(d):
                vals[order[k % len(order)]] += 1
        elif d < 0:
            order = np.argsort(scores)
            for k in range(-d):
                ii = order[k % len(order)]
                if vals[ii] > mins[ii]:
                    vals[ii] -= 1
        for i, v in zip(idx, vals):
            alloc[i] = int(v)

    # 全局修正
    cur = sum(alloc.values())
    if cur != total_points:
        diff = total_points - cur
        order = sorted(range(len(units)), key=lambda i: -units[i].stats.surface_area)
        k = 0
        while diff != 0:
            i = order[k % len(order)]
            if diff > 0:
                alloc[i] += 1
                diff -= 1
            elif alloc[i] > _unit_min_points(units[i]):
                alloc[i] -= 1
                diff += 1
            k += 1
            if k > 100000:
                break
    for i, u in enumerate(units):
        u.target_points = int(alloc.get(i, _unit_min_points(u)))
    return alloc


def apply_budget(units: List[Unit], alloc: Dict[int, int]) -> None:
    for i, u in enumerate(units):
        u.target_points = int(alloc.get(i, _unit_min_points(u)))


# --------------------------------------------------------------------------- #
# 命名与 IO
# --------------------------------------------------------------------------- #


_CATEGORY_ASCII = {
    "脸皮": "face_skin",
    "脸部-额头": "face_forehead",
    "脸部-鼻子": "face_nose",
    "脸部-耳朵": "face_ear",
    "头部-后脑皮肤": "head_back",
    "脸部-未识别": "face_unknown",
    "眼睛": "eye",
    "眉毛": "brow",
    "睫毛": "lash",
    "口内-内壁": "mouth_inner",
    "口内-牙": "mouth_teeth",
    "口内-舌": "mouth_tongue",
    "口内-唇": "mouth_lip",
    "口内-其它": "mouth_other",
    "头发-主发块": "hair_main",
    "头发-摇摆束": "hair_spring",
    "衣服-上身": "upper_body",
    "衣服-下身": "lower_body",
    "衣服-裙摆": "skirt",
    "身体皮肤": "body_skin",
    "配饰": "accessory",
    "配饰-鲸尾": "tail",
    "配饰-丝带": "ribbon",
    "其它": "other",
}


def sanitize_name(s: str) -> str:
    s = s.strip().replace(" ", "_").replace(".", "_").replace("-", "_")
    s = re.sub(r"[^A-Za-z0-9_]", "", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "unit"


def safe_name_for_unit(u: Unit) -> str:
    cat = _CATEGORY_ASCII.get(u.category, "unit")
    node = sanitize_name(u.node_name)
    side = ""
    if u.category in ("眼睛", "眉毛", "睫毛"):
        ctr = (u.stats.bbox_min[0] + u.stats.bbox_max[0]) / 2
        side = "_xpos" if ctr > 1e-4 else ("_xneg" if ctr < -1e-4 else "")
    return sanitize_name(f"{cat}_{node}_p{u.prim_index}{side}")


def save_units_npz(units: Sequence[Unit], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for u in units:
        np.savez(
            out_dir / f"{u.safe_name}.npz",
            vertices=np.asarray(u.positions, dtype=np.float64),
            triangles=np.asarray(u.triangles, dtype=np.int32),
            triangle_component=np.asarray(u.triangle_component, dtype=np.int32),
            target_points=np.int32(u.target_points),
        )


def load_model(model_path) -> VRMModel:
    return load_vrm(model_path)


def summary_counts(units: Sequence[Unit]) -> Dict[str, int]:
    return dict(Counter(u.category for u in units))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path,
                    default=Path(__file__).resolve().parents[2] / ".." / "deepseek-chan-vrm" / "DeepSeek-chan.vrm")
    ap.add_argument("--budget", type=int, default=5000)
    args = ap.parse_args()
    model = load_vrm(args.model)
    us = build_unit_set(model)
    print(f"units={len(us.units)} discarded={len(us.discarded)}")
    print(summary_counts(us.units))
    allocate_control_points(us.units, args.budget)
    for u in us.units:
        print(f"{u.safe_name:45s} {u.category:14s} tri={u.stats.tri_count:6d} "
              f"area={u.stats.surface_area*1e6:9.1f}mm2 comps={u.n_components:2d} "
              f"target={u.target_points:4d} loops={u.stats.boundary_loops:3d} chi={u.stats.euler_chi:4d}")
