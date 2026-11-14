"""M2.3 控制笼可视化：正交投影 2D 线框（sru/asset/cageviz.py）。

模型坐标：y 朝上，角色正面朝 +z。
  - front：相机在 +z，横轴 x、纵轴 y；只画法线朝 +z 的面。
  - side ：相机在 -x，横轴 z、纵轴 y；只画法线朝 -x 的面。

按类别上色；原网格用细线 + 低透明度填充，控制笼用较粗线。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

CATEGORY_COLORS: Dict[str, str] = {
    "脸皮": "#e0607e",
    "脸部-额头": "#e08a9a",
    "脸部-鼻子": "#d94f6e",
    "脸部-耳朵": "#d98a9a",
    "脸部-未识别": "#b05060",
    "眼睛": "#3aa6d8",
    "眉毛": "#8a5ad8",
    "睫毛": "#b07ae0",
    "口内-内壁": "#8a2020",
    "口内-牙": "#f0e8d8",
    "口内-舌": "#d85a5a",
    "口内-唇": "#c04a6a",
    "头发-主发块": "#c98a3a",
    "头发-摇摆束": "#e0a850",
    "衣服-上身": "#4a7ad8",
    "衣服-下身": "#4aa06a",
    "衣服-裙摆": "#3a8a5a",
    "身体皮肤": "#e8c8a8",
    "头部-后脑皮肤": "#c8a888",
    "配饰": "#888888",
    "配饰-鲸尾": "#3aa8a8",
    "配饰-丝带": "#d05ab0",
    "其它": "#666666",
}

CATEGORY_LABEL_EN: Dict[str, str] = {
    "脸皮": "face skin",
    "脸部-额头": "forehead",
    "脸部-鼻子": "nose",
    "脸部-耳朵": "ear",
    "脸部-未识别": "face misc",
    "眼睛": "eyes",
    "眉毛": "brows",
    "睫毛": "lashes",
    "口内-内壁": "mouth inner",
    "口内-牙": "teeth",
    "口内-舌": "tongue",
    "口内-唇": "lips",
    "头发-主发块": "hair main",
    "头发-摇摆束": "hair strands",
    "衣服-上身": "upper body",
    "衣服-下身": "lower body",
    "衣服-裙摆": "skirt",
    "身体皮肤": "body skin",
    "头部-后脑皮肤": "head back",
    "配饰": "accessory",
    "配饰-鲸尾": "whale tail",
    "配饰-丝带": "ribbon",
    "其它": "other",
}

VIEW_FRONT = ("front", np.array([0.0, 0.0, 1.0]), 0, 1)
VIEW_SIDE = ("side", np.array([-1.0, 0.0, 0.0]), 2, 1)


@dataclass
class DrawMesh:
    vertices: np.ndarray
    quads: np.ndarray
    tris: np.ndarray
    category: str


def _face_normals(vertices: np.ndarray, faces: Sequence[np.ndarray]) -> np.ndarray:
    v = np.asarray(vertices, dtype=np.float64)
    n = np.zeros((len(faces), 3), dtype=np.float64)
    for i, f in enumerate(faces):
        p = v[f]
        m = len(f)
        acc = np.zeros(3, dtype=np.float64)
        for k in range(m):
            a = p[k]
            b = p[(k + 1) % m]
            acc[0] += (a[1] - b[1]) * (a[2] + b[2])
            acc[1] += (a[2] - b[2]) * (a[0] + b[0])
            acc[2] += (a[0] - b[0]) * (a[1] + b[1])
        n[i] = acc
    return n


def _faces(quads, tris) -> List[np.ndarray]:
    out = []
    q = np.asarray(quads, dtype=np.int64)
    if q.size:
        out.extend([f for f in q.reshape(-1, 4)])
    t = np.asarray(tris, dtype=np.int64)
    if t.size:
        out.extend([f for f in t.reshape(-1, 3)])
    return out


def _segments(faces: Sequence[np.ndarray]) -> List[Tuple[int, int]]:
    segs = set()
    for f in faces:
        m = len(f)
        for i in range(m):
            a, b = int(f[i]), int(f[(i + 1) % m])
            segs.add((a, b) if a < b else (b, a))
    return list(segs)


def draw_mesh(
    ax,
    mesh: DrawMesh,
    view,
    *,
    edge_color: Optional[str] = None,
    linewidth: float = 0.25,
    alpha_edge: float = 0.35,
    fill_alpha: float = 0.10,
    zorder: float = 1.0,
) -> None:
    from matplotlib.collections import LineCollection, PolyCollection

    name, view_normal, h_axis, v_axis = view
    v = np.asarray(mesh.vertices, dtype=np.float64)
    faces = _faces(mesh.quads, mesh.tris)
    if not faces:
        return
    normals = _face_normals(v, faces)
    ln = np.linalg.norm(normals, axis=1)
    ln[ln < 1e-30] = 1.0
    dots = (normals / ln[:, None]) @ view_normal
    keep = dots > 0.0
    faces = [f for f, k in zip(faces, keep) if k]
    if not faces:
        return
    color = CATEGORY_COLORS.get(mesh.category, "#666666")
    polys = [v[f][:, [h_axis, v_axis]] for f in faces]
    segs = _segments(faces)
    lines = [np.array([[v[a, h_axis], v[a, v_axis]], [v[b, h_axis], v[b, v_axis]]])
             for a, b in segs]
    if fill_alpha > 0:
        ax.add_collection(PolyCollection(polys, facecolors=color, edgecolors="none",
                                         alpha=fill_alpha, zorder=zorder))
    if lines:
        ax.add_collection(LineCollection(lines, colors=edge_color or color,
                                         linewidths=linewidth, alpha=alpha_edge,
                                         zorder=zorder + 0.1))


def draw_singular_points(ax, vertices, quads, tris, view, color: str = "#e01010",
                         size: float = 10.0) -> int:
    """在 2D 投影上标出内部奇异点（价 != 4），返回数量。"""
    from sru.asset.quadcheck import edge_map, face_list, vertices_valence

    name, view_normal, h_axis, v_axis = view
    v = np.asarray(vertices, dtype=np.float64)
    faces = face_list(quads, tris)
    if not faces:
        return 0
    em = edge_map(faces)
    bset = set()
    for key, lst in em.items():
        if len(lst) == 1:
            bset.add(key[0]); bset.add(key[1])
    val = vertices_valence(v, quads, tris)
    normals = _face_normals(v, faces)
    ln = np.linalg.norm(normals, axis=1)
    ln[ln < 1e-30] = 1.0
    dots = (normals / ln[:, None]) @ view_normal
    front = dots > 0.0
    # 顶点是否被前向面使用
    used_front = set()
    for f, k in zip(faces, front):
        if k:
            used_front.update(int(x) for x in f)
    sing = [i for i in range(v.shape[0]) if val[i] > 0 and i not in bset and val[i] != 4
            and i in used_front]
    if sing:
        ax.scatter(v[sing, h_axis], v[sing, v_axis], c=color, s=size, zorder=6,
                   edgecolors="white", linewidths=0.4)
    return len(sing)


def draw_triangles_fill(ax, vertices, tris, view, color: str = "#ff9a3a",
                        alpha: float = 0.65) -> None:
    from matplotlib.collections import PolyCollection
    name, view_normal, h_axis, v_axis = view
    v = np.asarray(vertices, dtype=np.float64)
    t = np.asarray(tris, dtype=np.int64)
    if t.size == 0:
        return
    faces = [f for f in t.reshape(-1, 3)]
    normals = _face_normals(v, faces)
    ln = np.linalg.norm(normals, axis=1)
    ln[ln < 1e-30] = 1.0
    keep = ((normals / ln[:, None]) @ view_normal) > 0.0
    polys = [v[f][:, [h_axis, v_axis]] for f, k in zip(faces, keep) if k]
    if polys:
        ax.add_collection(PolyCollection(polys, facecolors=color, edgecolors="none",
                                         alpha=alpha, zorder=3))


def bbox_of(meshes: Iterable[DrawMesh]) -> Tuple[np.ndarray, np.ndarray]:
    mins = []
    maxs = []
    for m in meshes:
        if m.vertices.size:
            mins.append(m.vertices.min(0))
            maxs.append(m.vertices.max(0))
    if not mins:
        return np.zeros(3), np.ones(3)
    return np.min(np.asarray(mins), axis=0), np.max(np.asarray(maxs), axis=0)


def setup_axes(ax, bbox_min, bbox_max, view, pad: float = 0.04) -> None:
    name, view_normal, h_axis, v_axis = view
    lo = np.asarray(bbox_min)[[h_axis, v_axis]]
    hi = np.asarray(bbox_max)[[h_axis, v_axis]]
    span = np.maximum(hi - lo, 1e-6)
    lo = lo - pad * span
    hi = hi + pad * span
    ax.set_xlim(float(lo[0]), float(hi[0]))
    ax.set_ylim(float(lo[1]), float(hi[1]))
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (m)" if h_axis == 0 else "z (m)", fontsize=8)
    ax.set_ylabel("y (m)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(True, color="#eeeeee", linewidth=0.4, zorder=0)


def add_legend(ax, categories: Sequence[str], ncol: int = 2) -> None:
    from matplotlib.lines import Line2D
    handles = []
    labels = []
    seen = set()
    for cat in categories:
        if cat in seen:
            continue
        seen.add(cat)
        handles.append(Line2D([0], [0], color=CATEGORY_COLORS.get(cat, "#666"),
                              lw=2.0))
        labels.append(CATEGORY_LABEL_EN.get(cat, cat))
    if handles:
        ax.legend(handles, labels, fontsize=6.5, ncol=ncol, frameon=False,
                  loc="lower left")
