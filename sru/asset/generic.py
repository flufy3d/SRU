"""M2.57 通用入口：带 UV 的三角网格 OBJ + 贴图 -> .sru 资产。

这条通路不碰 VRM、骨骼、零件类别名、`tmp/cage_grid`，也不使用溟月的三个镜头预设。
流程与 `sru.asset.compile.compile_asset` 的同名步骤一致，只是把「读 VRM 零件」换成
「读一个 OBJ」：

  1. 读 OBJ：按位置焊接顶点（保留每三角形角点的 UV，所以 UV 接缝不受影响）；
  2. 归一化：包围盒中心移到原点，最长轴缩放到 `target_extent` 米（默认 1.6，
     与溟月身高同量级），比例记在返回值和资产 META 里；
  3. 按连通分量拆开，每个分量用弦收缩建纯四边控制笼（`ribbon.pair_quads` +
     `quadsimp`，与 `scripts/m2_42_rd.py::build_quadsimp_cage` 同一套机制），
     目标顶点数按分量表面积分；残留三角形写成退化四边面 `[a,b,c,c]`（规范 13.6）；
  4. 拟合：`sru.asset.fit.fit_unit`（最小二乘只动笼顶点）；
  5. 组装：`build_stencils` -> `SruAsset`（模板面片、单材质）；
  6. 烘焙：`sru.asset.bake.bake_asset`，位移用 `shared`（公共边共用位移），
     每片贴图等级由调用方给（默认统一 32；M2.55 的 `intrinsic` 可选但依赖
     正在改动的 `sru/asset/levels.py`，默认不用）；
  7. 写 `.sru`，旁边的 `.cage.npz` 存笼顶点/四边形，供线框与评估工具使用。

为了让 `bake_asset` 能从 OBJ 的贴图与 UV 取色，这里构造一个**极小的仿 glTF 模型对象**
（`SimpleNamespace`，字段与 `sru.asset.vrm.VRMModel` 里被烘焙/命名代码用到的那几个
相同：meshes/nodes/materials/textures/images/gltf/bin_data）。贴图的 PNG 字节原样
放进 `bin_data`，`_image_rgba` 用 PIL 解出来，所以不需要临时文件，也不依赖 VRM。

与溟月通路的差异（M2.57 报告的「溟月专用假设清单」）：
  - 不读 `parts.build_unit_set` 的零件名/类别名；本模块自己按连通分量分组；
  - 不用 `compile.visible_levels`（它按三个固定镜头 + 类别下限表定等级）；
  - 不用 `tmp/cage_grid`/`tmp/fit`，笼与拟合都在内存里；
  - 不写骨骼/表情/裁剪距离场/蒙皮。

命令行（单零件编译）::

    python -m sru.asset.generic --obj spot_triangulated.obj --texture spot_texture.png \
        --patches 180 --out tmp/spot/spot_180.sru
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .cage import CageUnit
from .format import SruAsset, write_sru
from .stencil import build_stencils, check_patch_geometry, patch_control_points

REPO = Path(__file__).resolve().parents[2]

# 归一化目标：最长轴 1.6 m（溟月身高约 1.56–1.6 m，见 parts.PX_PER_M）。
DEFAULT_EXTENT_M = 1.6
# 建笼时折痕检测的几何常数（与 scripts/m2_42_rd.py 一致，不是按名字的例外表）
CREASE_ANGLE = 50.0
CREASE_MIN_RATIO = 0.30
CREASE_MAX_VERTS = 150
MIN_TRIS = 4
# 每个分量至少给多少笼顶点（要能围出一个闭合的四边形网格）
MIN_COMP_POINTS = 8
# 低目标时允许 quadsimp 收缩「自交」的闭弦（Spot 在 393 点后只剩这种）；拓扑/法线
# 检查仍在 `_apply` 里。实测打开后 Spot 的形状明显变差，默认关闭。
ALLOW_SELF_CROSS = False
# 对角线收缩时相邻四边形法线的最小点积（防止折出 >90° 的二面角）。太严会停在
# 目标之上，太松会折出鼓包；0.1 ≈ 84°。
COLLAPSE_MIN_DIHEDRAL = -1.0   # 一环二面角检查（-1 = 关闭；见报告）
# 对角线收缩时相邻四边形法线的最小点积（防止折出 >90° 的二面角）。太严会停在
# 目标之上，太松会折出鼓包；0.1 ≈ 84°，实测在 Spot 上兼顾片数与形状。
COLLAPSE_MIN_DIHEDRAL = -1.0   # 一环二面角检查（-1 = 关闭；见报告）


# --------------------------------------------------------------------------- #
# OBJ 读取与归一化
# --------------------------------------------------------------------------- #


@dataclass
class ObjMesh:
    """焊接后的三角网格 + 每三角形角点的 UV（UV 接缝保留在角点上）。"""

    positions: np.ndarray        # (N,3) float64，已归一化（米）
    triangles: np.ndarray        # (T,3) int64，指向 positions
    tri_uv: np.ndarray           # (T,3,2) float64，OBJ 的 vt（v 已翻成图像行方向）
    # 未焊接的渲染顶点（按 (v,vt) 对拆分），供 bake_asset 的 UV 查找
    render_positions: np.ndarray  # (R,3)
    render_uv: np.ndarray         # (R,2)
    render_triangles: np.ndarray  # (T,3) int64
    texture: tuple                # (rgb (h,w,3) uint8, alpha (h,w) uint8)
    texture_bytes: bytes
    texture_size: tuple
    scale: float                  # OBJ 单位 -> 米
    center: np.ndarray            # 归一化前被移到原点的包围盒中心（OBJ 单位）
    source: str
    name: str = "mesh"

    @property
    def bbox_min(self):
        return self.positions.min(axis=0)

    @property
    def bbox_max(self):
        return self.positions.max(axis=0)

    @property
    def diag(self):
        return float(np.linalg.norm(self.bbox_max - self.bbox_min))


def _parse_obj(path: Path):
    """返回 (v (N,3), vt (K,2), faces [(顶点下标列表, uv 下标列表)])。"""
    verts: list = []
    uvs: list = []
    faces: list = []
    with Path(path).open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line or line[0] == "#":
                continue
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "v":
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif parts[0] == "vt":
                uvs.append([float(parts[1]), float(parts[2])])
            elif parts[0] == "f":
                vi, ti = [], []
                for tok in parts[1:]:
                    fields = tok.split("/")
                    vi.append(int(fields[0]))
                    if len(fields) > 1 and fields[1]:
                        ti.append(int(fields[1]))
                    else:
                        ti.append(0)
                faces.append((vi, ti))
    return np.asarray(verts, np.float64), np.asarray(uvs, np.float64), faces


def _resolve(idx: int, n: int) -> int:
    return idx - 1 if idx > 0 else n + idx


def load_texture(path: Path):
    from PIL import Image

    raw = Path(path).read_bytes()
    im = Image.open(Path(path)).convert("RGBA")
    arr = np.asarray(im)
    return (np.ascontiguousarray(arr[:, :, :3]), np.ascontiguousarray(arr[:, :, 3])), raw


def load_obj(path, texture_path=None, target_extent: float = DEFAULT_EXTENT_M,
             weld_tol: float = 1e-6, flip_v: bool = True) -> ObjMesh:
    """读 OBJ -> ObjMesh（位置焊接、UV 保留在角点、归一化到米）。"""
    v, vt, faces = _parse_obj(Path(path))
    if v.size == 0 or not faces:
        raise SystemExit(f"{path}: 没有顶点或面")
    if vt.size == 0:
        vt = np.zeros((1, 2), np.float64)
    n_v, n_t = v.shape[0], vt.shape[0]

    # 三角形化 + 每角点 UV
    tri = []
    tri_uv = []
    for vi, ti in faces:
        ids = [_resolve(x, n_v) for x in vi]
        uids = [_resolve(x, n_t) for x in ti]
        for k in range(1, len(ids) - 1):
            tri.append([ids[0], ids[k], ids[k + 1]])
            tri_uv.append([vt[uids[0]], vt[uids[k]], vt[uids[k + 1]]])
    tri = np.asarray(tri, np.int64)
    tri_uv = np.asarray(tri_uv, np.float64)
    if flip_v:
        # OBJ 的 v 轴朝上，图像行朝下；bake/rasterize_ref 都按「图像行」取样。
        tri_uv = tri_uv.copy()
        tri_uv[:, :, 1] = 1.0 - tri_uv[:, :, 1]

    # 归一化：先按最长轴缩放到 target_extent，再把包围盒中心移到原点
    bmin, bmax = v.min(axis=0), v.max(axis=0)
    extent = float(np.max(bmax - bmin))
    scale = float(target_extent) / max(extent, 1e-12)
    center = 0.5 * (bmin + bmax)
    v = (v - center[None, :]) * scale
    tri_uv = np.where(np.isfinite(tri_uv), tri_uv, 0.0)

    # 按位置焊接（tol 按归一化后的米制）
    tol = float(weld_tol) * max(1.0, target_extent / DEFAULT_EXTENT_M)
    keys = np.round(v / tol).astype(np.int64)
    uniq, first, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    remap = np.asarray(inv, np.int64).reshape(-1)
    wpos = v[np.asarray(first, np.int64)]
    wtri = remap[tri]
    keep = ((wtri[:, 0] != wtri[:, 1]) & (wtri[:, 1] != wtri[:, 2])
            & (wtri[:, 0] != wtri[:, 2]))
    wtri = wtri[keep]
    tri_uv = tri_uv[keep]
    used = np.unique(wtri.reshape(-1)) if wtri.size else np.zeros(0, np.int64)
    if used.size and (used.size != wpos.shape[0]):
        fill = -np.ones(wpos.shape[0], np.int64)
        fill[used] = np.arange(used.size)
        wpos = wpos[used]
        wtri = fill[wtri]

    # 渲染顶点：按 (原顶点, UV) 对拆分，bake_asset 的 _prim_uv_tris 用位置键匹配
    pairs = {}
    rpos = []
    ruv = []
    rtri = np.zeros_like(wtri)
    for k, (ids, uvs) in enumerate(zip(tri[keep], tri_uv)):
        for a in range(3):
            key = (int(ids[a]), tuple(np.round(uvs[a], 9)))
            j = pairs.get(key)
            if j is None:
                j = len(rpos)
                pairs[key] = j
                rpos.append(v[ids[a]])
                ruv.append(uvs[a])
            rtri[k, a] = j
    rpos = np.asarray(rpos, np.float64)
    ruv = np.asarray(ruv, np.float64)

    if texture_path is None:
        tex = (np.full((1, 1, 3), 255, np.uint8), np.full((1, 1), 255, np.uint8))
        raw = b""
        size = (1, 1)
    else:
        tex, raw = load_texture(Path(texture_path))
        size = (int(tex[0].shape[1]), int(tex[0].shape[0]))
    name = Path(path).stem
    return ObjMesh(positions=wpos, triangles=wtri, tri_uv=tri_uv,
                   render_positions=rpos, render_uv=ruv, render_triangles=rtri,
                   texture=tex, texture_bytes=raw, texture_size=size,
                   scale=scale, center=np.asarray(center, np.float64),
                   source=str(path), name=name)


def read_obj_quads(path, target_extent: float = DEFAULT_EXTENT_M,
                   scale: float | None = None, center=None):
    """读一个纯四边/混合 n 边控制笼 OBJ -> (V, Q)。

    `spot_control_mesh.obj` 是 160 四边面 + 16 五边面 + 4 三角面（不是任务里写的
    180 四边面）。四边面直接使用；三角面写成退化四边面 `[a,b,c,c]`（规范 13.6）；
    n≥5 的面上加一个面心点，拆成 n 个四边面 —— 这是 Catmull-Clark 面细分的
    标准做法，控制笼外形不变，但面心多一个价数 n 的奇点（报告里如实写）。

    `scale`/`center` 给定时使用与三角网格**完全相同**的归一化变换（对照理想笼时
    必须这样，否则两个模型差一个整体比例，量出来的距离会大一个数量级）。
    """
    v, _vt, faces = _parse_obj(Path(path))
    bmin, bmax = v.min(axis=0), v.max(axis=0)
    if scale is None:
        scale = float(target_extent) / max(float(np.max(bmax - bmin)), 1e-12)
        center = 0.5 * (bmin + bmax)
    v = (v - np.asarray(center, np.float64)[None, :]) * float(scale)
    out_v = [v]
    quads = []
    extra = []
    next_id = v.shape[0]
    for vi, _ti in faces:
        ids = [_resolve(x, v.shape[0]) for x in vi]
        if len(ids) == 4:
            quads.append(ids)
        elif len(ids) == 3:
            quads.append([ids[0], ids[1], ids[2], ids[2]])
        else:
            c = v[ids].mean(axis=0)
            extra.append(c)
            ci = next_id
            next_id += 1
            for k in range(len(ids)):
                quads.append([ids[k], ids[(k + 1) % len(ids)], ci, ci])
    if extra:
        out_v.append(np.asarray(extra, np.float64))
    V = np.concatenate(out_v, axis=0)
    Q = np.asarray(quads, np.int64)
    return V, Q


# --------------------------------------------------------------------------- #
# 仿 glTF 模型：只实现 bake_asset / parts 用到的那几个字段
# --------------------------------------------------------------------------- #


def make_model(obj: ObjMesh, texture_path=None, category: str = "mesh"):
    """构造 bake_asset 需要的极小模型对象（不读 VRM，不落临时文件）。

    字段与 `sru.asset.vrm.VRMModel` 中被 `bake_asset`、`parts.build_unit_set`
    用到的部分相同：mesh 一个 primitive（positions/uvs/indices/material），
    一个节点，一个材质（base_color_texture=0），一张图（PNG 字节在 bin_data）。
    """
    ns = SimpleNamespace
    prim = ns(positions=obj.render_positions, normals=None, uvs=obj.render_uv,
              indices=obj.render_triangles.reshape(-1), joints=None, weights=None,
              material=0, morph_targets=[])
    mesh = ns(index=0, name=obj.name, primitives=[prim])
    node = ns(index=0, name=obj.name, children=[], mesh=0, skin=None,
              local_matrix=np.eye(4), world_matrix=np.eye(4))
    mat = ns(index=0, name=obj.name, alpha_mode="OPAQUE", alpha_cutoff=None,
             double_sided=False, base_color_factor=[1.0, 1.0, 1.0, 1.0],
             base_color_texture=0 if len(obj.texture_bytes) else None,
             shade_color_factor=[0.0, 0.0, 0.0], shade_texture=None,
             mtoon={}, textures={})
    tex = ns(index=0, source_image=0 if len(obj.texture_bytes) else None, sampler=None)
    img = ns(index=0, name=f"{obj.name}_texture", mime_type="image/png",
             width=obj.texture_size[0], height=obj.texture_size[1],
             buffer_view=0 if len(obj.texture_bytes) else None,
             has_alpha=False, alpha_nontrivial_ratio=0.0)
    gltf = {"asset": {"version": "2.0"}, "bufferViews": [
        {"byteOffset": 0, "byteLength": len(obj.texture_bytes)}]}
    return ns(path=str(obj.source), gltf=gltf, bin_data=obj.texture_bytes,
              asset={}, nodes=[node], meshes=[mesh], materials=[mat],
              textures=[tex], images=[img], skins=[], humanoid={},
              expressions_preset={}, expressions_custom={}, look_at={},
              first_person={}, meta={}, spring_bone={}, springs=[],
              colliders=[], collider_groups=[])


# --------------------------------------------------------------------------- #
# 连通分量与建笼
# --------------------------------------------------------------------------- #


def _components(positions, triangles):
    from .parts import split_components

    return split_components(positions, triangles)


def _crease_candidates(pv, pt):
    from . import meshpatch, quadsimp  # noqa: F401

    e = np.sort(np.concatenate([pt[:, [0, 1]], pt[:, [1, 2]], pt[:, [2, 0]]]), 1)
    n_edges = len(np.unique(e, axis=0))
    cr = quadsimp.detect_creases(pv, pt, angle_deg=CREASE_ANGLE)
    if n_edges and len(cr) / n_edges >= CREASE_MIN_RATIO:
        return cr
    return np.zeros((0, 2), np.int64)


def _edge_counts(quads):
    q = np.asarray(quads, np.int64)
    if q.size == 0:
        return np.zeros(0, np.int64)
    e = np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]], 0)
    e = np.sort(e, 1)
    key = e[:, 0].astype(np.int64) * (int(e.max()) + 1) + e[:, 1]
    return np.unique(key, return_counts=True)


def _quad_normals(v, q):
    p = np.asarray(v, np.float64)[np.asarray(q, np.int64)]
    n = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.maximum(ln, 1e-30)


def _collapse_one(v, q, i, j, p):
    """把顶点 j 合到 i（位置 p），删掉含两个顶点的四边形。

    返回 (v2,q2) 或 None（会产生退化/重复面、非流形边、法线翻转时拒绝）。
    """
    v = np.asarray(v, np.float64)
    q = np.asarray(q, np.int64)
    if i == j:
        return None
    q2 = q.copy()
    q2[q2 == j] = i
    s = np.sort(q2, 1)
    bad = (s[:, 1:] == s[:, :-1]).any(1) | (s[:, 0] == s[:, 3])
    keep = ~bad
    # 只允许「对角线所在的那一个四边形」消失
    if int(bad.sum()) != 1:
        return None
    qn = q2[keep]
    if len(qn) < 4:
        return None
    sn = np.sort(qn, 1)
    if len(np.unique(sn, axis=0)) != len(sn):
        return None
    # 闭合/流形：每条边恰好 2 个面（有边界时边界数不变、非流形边不增加）
    _ka, ca = _edge_counts(q)
    k2, c2 = _edge_counts(qn)
    if int((ca > 2).sum()) != int((c2 > 2).sum()):
        return None
    if int((ca == 1).sum()) != int((c2 == 1).sum()):
        return None
    # 受影响的四边形法线不得翻转，且不能折叠出新的大于 90° 的二面角
    v2 = v.copy()
    v2[i] = p
    aff = np.nonzero((q == i).any(1) | (q == j).any(1))[0]
    aff = aff[keep[aff]]
    if aff.size:
        n0 = _quad_normals(v, q[aff])
        n1 = _quad_normals(v2, q2[aff])
        if (n0 * n1).sum(1).min() < 0.0:
            return None
    ring = np.nonzero((qn == i).any(1))[0]
    if ring.size >= 2:
        best = _quad_normals(v2, qn[ring])
        _e = np.concatenate([qn[ring][:, [0, 1]], qn[ring][:, [1, 2]],
                             qn[ring][:, [2, 3]], qn[ring][:, [3, 0]]], 0)
        _e = np.sort(_e, 1)
        f = np.tile(ring, 4)
        key = _e[:, 0].astype(np.int64) * (len(v2) + 1) + _e[:, 1]
        order = np.argsort(key, kind="stable")
        key, f = key[order], f[order]
        same = key[1:] == key[:-1]
        if same.any():
            a_i, b_i = f[:-1][same], f[1:][same]
            nn = _quad_normals(v2, qn)
            dd = (nn[a_i] * nn[b_i]).sum(1)
            if float(dd.min()) < COLLAPSE_MIN_DIHEDRAL:
                return None
    return v2, qn, i


def coarsen_quads(v, q, target_quads, max_steps=4000, quadric=None, reps=None):
    """四边形网格的贪心对角线收缩：每个四边形两条对角线候选，按二次误差选最小。

    这是给 `quadsimp.simplify` 在低目标上停住（Spot 停在 393 点 / 391 面）之后的
    兜底。一次收缩把对角线两端并成一个点、恰好删掉该四边形，欧拉示性数不变。
    位置取「两端点/中点里二次误差最小者」，最后仍由 `fit_limit_to_surface`
    把笼贴回原曲面。只用几何量，不按名字。
    """
    from . import quadsimp

    v = np.asarray(v, np.float64)
    q = np.asarray(q, np.int64).reshape(-1, 4)
    if len(q) == 0:
        return v, q
    target = max(4, int(target_quads))
    if quadric is None:
        tri = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]], 0)
        quadric = quadsimp._vertex_quadrics(v, tri)
    steps = 0
    while len(q) > target and steps < max_steps:
        steps += 1
        cand = []
        for qi in range(len(q)):
            for a, b in ((q[qi, 0], q[qi, 2]), (q[qi, 1], q[qi, 3])):
                a, b = int(a), int(b)
                A = quadric[a] + quadric[b]
                w = float(A[0, 0] + A[1, 1] + A[2, 2])
                pts = (v[a], v[b], 0.5 * (v[a] + v[b]))
                errs = [quadsimp._qerr(A, x) for x in pts]
                k = int(np.argmin(errs))
                cost = max(errs[k], 0.0) / max(w, 1e-30)
                cand.append((cost, qi, a, b, pts[k], A))
        cand.sort(key=lambda x: (x[0], x[1]))
        done = False
        for cost, qi, a, b, p, A in cand[:64]:
            r = _collapse_one(v, q, a, b, p)
            if r is None:
                r = _collapse_one(v, q, b, a, p)
            if r is None:
                continue
            v, q, surv = r
            quadric[surv] = A
            if reps is not None:
                other = b if surv == a else a
                reps[surv] = np.concatenate([reps[surv], reps[other]])
            done = True
            break
        if not done:
            break
    return v, q


def build_cage(positions, triangles, target_points: int, verbose=False):
    """任意三角网格 -> 纯四边控制笼（无零件名/类别名/已有笼）。

    返回 (V (n,3), Q (m,4), crease (k,2), comp (n,) 顶点所属连通分量, rows)。
    与 `scripts/m2_42_rd.py::build_quadsimp_cage` 同一套机制：沿非流形边拆片、
    折痕检测、三角配对、弦收缩、极限位置贴回原曲面、残留三角形写成退化四边面、
    开放边界贴回原边界、逐面朝向对齐。
    """
    from . import gridcage as gc
    from . import meshpatch, quadsimp, ribbon

    comps = _components(positions, triangles)
    if not comps:
        raise SystemExit("网格没有三角形")
    areas = np.array([gc.face_areas(p, t).sum() for p, t in comps], np.float64)
    total_area = float(areas.sum())
    n_comp = len(comps)
    target_points = max(int(target_points), MIN_COMP_POINTS * n_comp)
    base = np.full(n_comp, MIN_COMP_POINTS, np.int64)
    remain = target_points - int(base.sum())
    if remain > 0:
        share = areas / max(total_area, 1e-30)
        add = np.floor(share * remain).astype(np.int64)
        left = remain - int(add.sum())
        for k in np.argsort(-(share * remain - add))[:left]:
            add[k] += 1
        base += add
    comp_targets = base

    pieces = []   # (comp_id, pv, pt, crease, target)
    for ci, (pv, pt) in enumerate(comps):
        if pt.shape[0] < MIN_TRIS:
            continue
        subs = meshpatch.split_all(pv, pt)
        subs = [(p, t) for p, t in subs if t.shape[0] >= MIN_TRIS]
        if not subs:
            continue
        w = np.array([p.shape[0] for p, _t in subs], np.float64)
        w = w / max(w.sum(), 1e-12)
        base_pc = 4 * len(subs)
        remain_pc = max(0, int(comp_targets[ci]) - base_pc)
        add_pc = np.floor(w * remain_pc).astype(np.int64)
        left = remain_pc - int(add_pc.sum())
        if left > 0:
            for k in np.argsort(-(w * remain_pc - add_pc))[:left]:
                add_pc[k] += 1
        for (pv2, pt2), tgt in zip(subs, 4 + add_pc):
            pieces.append((ci, pv2, pt2, _crease_candidates(pv2, pt2), int(tgt)))

    if not pieces:
        raise SystemExit("没有可建笼的连通分量")

    meshes = []
    for ci, pv, pt, cr, tgt in pieces:
        q, t, _st = ribbon.pair_quads(pv, pt, forbid=cr if len(cr) else None)
        m = quadsimp.build_mesh(pv, pt, q, t, crease=cr if len(cr) else None)
        meshes.append((m, ci, tgt))

    out_v, out_q, out_c, out_ce, rows = [], [], [], [], []
    # `ALLOW_SELF_CROSS` 打开时，允许 quadsimp 收缩「自交」的闭弦（Spot 在 393 点后
    # 只剩这种）；实测形状明显变差，默认关闭，抽不动时用逐对角线收缩兜底。
    allow_self = bool(ALLOW_SELF_CROSS)
    old_allow = quadsimp.ALLOW_SELF_CROSS
    if allow_self:
        quadsimp.ALLOW_SELF_CROSS = True
    try:
        _build_cage_meshes(meshes, quadsimp, gc, out_v, out_q, out_c, out_ce, rows)
    finally:
        quadsimp.ALLOW_SELF_CROSS = old_allow
    if not out_v:
        raise SystemExit("弦收缩没有产出四边形")
    V = np.concatenate(out_v, axis=0)
    Q = np.concatenate(out_q, axis=0).astype(np.int64)
    comp = np.concatenate(out_c)
    ce = np.concatenate(out_ce, axis=0) if out_ce else np.zeros((0, 2), np.int64)
    if verbose:
        print(f"[cage] {len(pieces)} pieces -> {len(V)} points / {len(Q)} quads "
              f"(target {target_points})")
    return V, Q, ce, comp, rows


def _build_cage_meshes(meshes, quadsimp, gc, out_v, out_q, out_c, out_ce, rows):
    next_id = 0
    for m, ci, tgt in meshes:
        quadsimp.simplify(m, int(tgt), floor=4)
        quadsimp._compact(m)
        if len(m.quads) == 0:
            continue
        # quadsimp 的弦收缩在低目标上会停住（Spot：393 点 / 391 面），原因是
        # 只剩几条自交的闭弦、整条收缩会让相邻四边形退化。这时改用逐对角线
        # 收缩（每个四边形一个候选，欧拉示性数不变）继续降到目标。
        if int(quadsimp._live_vertices(m)) > int(1.15 * tgt) + 2:
            v2, q2 = coarsen_quads(m.v, m.quads, max(4, int(tgt) - len(m.tris)),
                                   quadric=m.quadric, reps=m.reps)
            m.v = np.asarray(v2, np.float64)
            m.quads = np.asarray(q2, np.int64)
            m.fixed = np.zeros(len(m.v), bool)
            m.soft = np.zeros(len(m.v), bool)
            m.feature = np.zeros(len(m.v), bool)
            m.weight = np.ones(len(m.v), np.float64)
            m.quadric = np.zeros((len(m.v), 4, 4), np.float64)
        quadsimp.fit_limit_to_surface(m)
        res = quadsimp.residual_to_original(m)
        tri = np.asarray(m.tris, np.int64).reshape(-1, 3)
        if len(tri):
            ok = ((tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2])
                  & (tri[:, 0] != tri[:, 2]))
            tri = tri[ok]
            m.tris = tri
        degq = (np.stack([tri[:, 0], tri[:, 1], tri[:, 2], tri[:, 2]], 1)
                if len(tri) else np.zeros((0, 4), np.int64))
        qq = np.concatenate([np.asarray(m.quads, np.int64), degq], axis=0)
        used = np.zeros(len(m.v), bool)
        used[qq.ravel()] = True
        remap = -np.ones(len(m.v), np.int64)
        remap[used] = np.arange(int(used.sum()))
        v = m.v[used]
        q = remap[qq]
        v = gc.fit_open_boundary(v, q, m.orig_v, m.orig_t)
        q = gc.orient_quads_each(v, q, m.orig_v, m.orig_t)
        ce = np.zeros((0, 2), np.int64)
        if m.crease is not None and len(m.crease):
            c2 = remap[np.asarray(m.crease, np.int64)]
            ce = c2[(c2 >= 0).all(1)]
        out_v.append(v)
        out_q.append(q + next_id)
        out_c.append(np.full(len(v), ci, np.int32))
        if len(ce):
            out_ce.append(ce + next_id)
        rows.append({"comp": int(ci), "target": int(tgt), "actual": int(len(v)),
                     "quads": int(len(q)), "tris_as_quads": int(len(tri)),
                     "crease_edges": int(len(ce)),
                     "residual_median_mm": float(res["median_mm"]),
                     "residual_p95_mm": float(res["p95_mm"]),
                     "residual_max_mm": float(res["max_mm"])})
        next_id += len(v)


# --------------------------------------------------------------------------- #
# 组装与烘焙
# --------------------------------------------------------------------------- #


def _make_units(V, Q, ce, comp, mesh: ObjMesh, model):
    """按连通分量切成 CageUnit（bake_asset 的输入约定）。"""
    units = []
    names = []
    for ci in range(int(comp.max()) + 1):
        sel = comp == ci
        if not sel.any():
            continue
        idx = -np.ones(len(V), np.int64)
        idx[sel] = np.arange(int(sel.sum()))
        q = Q[np.all(sel[Q], axis=1)]
        if len(q) == 0:
            continue
        q = idx[q]
        v = V[sel]
        ce_u = ce[np.all(sel[ce], axis=1)] if len(ce) else np.zeros((0, 2), np.int64)
        ce_u = idx[ce_u] if len(ce_u) else np.zeros((0, 2), np.int64)
        # 该分量的原网格：与 build_cage 的 comps 顺序一致（split_components 按面积降序）
        name = f"{mesh.name}_c{ci}"
        units.append(CageUnit(name, "mesh", "mesh", v, q,
                              mesh.positions, mesh.triangles, int(len(v)), [name],
                              np.full(len(v), 0, np.int64),
                              np.zeros(mesh.positions.shape[0], np.int64),
                              False, False, True, ce_u))
        names.append((ci, sel))
    return units


def _patched_probe_cap(cap_max_mm):
    """临时把 `bake.patch_probe_cap_mm` 的搜索半径上限抬高。

    溟月的 16 mm 上限是按「面片弦误差 ≤ 7 mm」定的（bake.DISP_CAP_MAX_MM）。Spot
    这种 40–300 片的粗笼，面片到原曲面的中位误差就有十几到二十 mm，16 mm 的射线
    十有八九打空（实测 40 片 nohit 85%），只能退回「最近点投影」，位移被截短。
    这里只改上限，其余规则（同向命中、对层上限）不变。返回 restore 函数。
    """
    from . import bake as bakemod

    orig = bakemod.patch_probe_cap_mm
    if not cap_max_mm:
        return lambda: None
    hi = float(cap_max_mm)

    def probe(ctrl_pts, frac=bakemod.DISP_CAP_DIAG_FRAC,
              lo=bakemod.DISP_CAP_MIN_MM, hi_default=None):
        return orig(ctrl_pts, frac=frac, lo=lo, hi=hi)

    bakemod.patch_probe_cap_mm = probe

    def restore():
        bakemod.patch_probe_cap_mm = orig
    return restore


def _patched_same_face(enabled: bool):
    """临时关闭 `bake._ray_search` 的 `same_face` 规则（M2.47 第 1 条）。

    那条规则要求「命中面法线与射线同向」，它隐含「控制笼在曲面内侧」——溟月的
    开放/薄壳部件成立，通用闭合网格不成立：笼在凹陷处会落到曲面外侧，射线朝内
    才是最近表面，但命中面法线朝外，`dot > 0.5` 判据把合法命中全丢掉（Spot 180
    片实测：某片面片命中率 100% -> 4%）。M2.47 的另外两条（命中筛
    `validate_hits`、位移 ≤ 到另一层距离）只用几何量，仍然生效。
    """
    from . import bake as bakemod

    orig = bakemod._ray_search
    if enabled:
        return lambda: None

    def search(*args, **kw):
        kw["same_face"] = False
        return orig(*args, **kw)

    bakemod._ray_search = search

    def restore():
        bakemod._ray_search = orig
    return restore


def compile_obj(obj_path, texture_path=None, patches: int = 180, out: Path | None = None,
                target_extent: float = DEFAULT_EXTENT_M, fit: bool = True,
                fit_samples: int = 6, fit_iterations: int = 3,
                disp_edge: str = "shared", level: int = 32,
                level_rule: str = "uniform", verbose: bool = False,
                source_note: str | None = None, cap_max_mm: float = 48.0,
                same_face_hits: bool = False):
    """三角网格 OBJ + 贴图 -> SruAsset（并可选写 .sru 与 .cage.npz）。"""
    from . import bake as bakemod

    obj = load_obj(obj_path, texture_path, target_extent=target_extent)
    model = make_model(obj, texture_path)
    V, Q, ce, comp, cage_rows = build_cage(obj.positions, obj.triangles, patches,
                                           verbose=verbose)
    units = _make_units(V, Q, ce, comp, obj, model)
    if not units:
        raise SystemExit("没有可编译的单元")

    if fit:
        from .fit import fit_unit

        fit_rows = []
        for u in units:
            P, st = fit_unit(u, n_samples=fit_samples, iterations=fit_iterations,
                             verbose=False)
            before = _forward_error(u, u.vertices)
            after = _forward_error(u, P)
            u.vertices = np.asarray(P, np.float64)
            fit_rows.append({"unit": u.safe_name, "before_median_mm": before,
                             "after_median_mm": after, **{k: v for k, v in st.items()
                                                          if isinstance(v, (int, float, bool))}})
        cage_rows = [dict(r, fit=(fit_rows[i] if i < len(fit_rows) else None))
                     for i, r in enumerate(cage_rows)]
    else:
        fit_rows = []

    vs, qs, patch_unit, crease = [], [], [], []
    off = 0
    for i, u in enumerate(units):
        vs.append(u.vertices)
        qs.append(u.quads + off)
        patch_unit.append(np.full(u.quads.shape[0], i, dtype=np.int64))
        if u.crease_edges is not None and len(u.crease_edges):
            crease.append(np.asarray(u.crease_edges, np.int64) + off)
        off += u.vertices.shape[0]
    Vall = np.concatenate(vs, axis=0)
    Qall = np.concatenate(qs, axis=0).astype(np.int64)
    patch_unit = np.concatenate(patch_unit)
    CR = np.concatenate(crease, axis=0) if crease else None

    st = build_stencils(Vall, Qall, crease=CR)
    report = check_patch_geometry(Vall, Qall, st, patch_unit=patch_unit,
                                  unit_names=[u.safe_name for u in units])
    if report["collapsed_count"] or report["corner_bad_count"] or report["nonmanifold_count"]:
        raise SystemExit(f"[generic] 笼拓扑不合格：collapsed={report['collapsed_count']} "
                         f"corner_bad={report['corner_bad_count']} "
                         f"nonmanifold={report['nonmanifold_count']}")
    ctrl_q = np.rint(Vall * (1 << 12)).astype(np.int64)
    P = st.num_patches

    mats = [{"category": "mesh", "color": [190, 190, 195]}]
    mat_ids = np.zeros(P, dtype=np.int32)
    asset = SruAsset(
        ctrl_frac_bits=12,
        control_points=ctrl_q,
        patch_indices=np.zeros((0, 4, 4), dtype=np.int64),
        patch_basis=np.zeros(P, dtype=np.int8),
        patch_material=mat_ids,
        patch_double_sided=np.ones(P, dtype=np.uint8),
        patch_flip=np.zeros(P, dtype=np.uint8),
        patch_texture_slot=np.full(P, -1, dtype=np.int32),
        patch_max_displacement=np.zeros(P, dtype=np.int32),
        materials=mats,
        metadata={
            "source": Path(obj_path).name,
            "source_path": str(obj_path),
            "license": source_note or "see source model license (not bundled)",
            "credit": source_note or "see source model README",
            "generator": "sru.asset.generic (M2.57)",
            "patches": int(P),
            "control_points": int(ctrl_q.shape[0]),
            "scale_obj_to_m": float(obj.scale),
            "target_extent_m": float(target_extent),
            "target_patches": int(patches),
            "texture": Path(texture_path).name if texture_path else None,
            "texture_size": list(obj.texture_size),
            "disp_edge": disp_edge,
            "same_face_hits": bool(same_face_hits),
            "disp_cap_max_mm": float(cap_max_mm),
            "level_rule": f"uniform{int(level)}" if level_rule == "uniform" else level_rule,
            "cage": cage_rows,
        },
        stencil_mode=True,
        patch_neighbors=st.patch_neighbors,
        patch_row_template=st.patch_row_template.astype(np.int64),
        patch_row_local=st.patch_row_local,
        stencil_weights=[np.asarray(w, dtype=np.int64) for w in st.row_template_weights],
        stencil_slots=[np.asarray(x, dtype=np.int64) for x in (st.row_template_slots or [])],
        stencil_frac_bits=14,
    )

    C_all = patch_control_points(Vall, st)
    levels = np.full(P, int(level), dtype=np.int64)
    if level_rule == "intrinsic":
        # M2.55 的内容自适应（compile.py 的 --level-rule intrinsic 走同一条路）。
        # 默认不用：该模块正在被 M2.55 修改。
        from .levels import DEFAULTS

        levels = np.ones(P, dtype=np.int64)
        opts = dict(DEFAULTS)
    else:
        opts = None
    shared = (disp_edge == "shared")
    restore = _patched_probe_cap(cap_max_mm)
    restore_sf = _patched_same_face(same_face_hits)
    try:
        res = bakemod.bake_asset(units, C_all, patch_unit, model, levels=levels,
                                 budget=patches, verbose=verbose,
                                 shared_edges=shared,
                                 cap_mode=("patch" if shared else None),
                                 color_mode="nearest", color_sample="base",
                                 level_rule=("view" if level_rule == "uniform"
                                            else level_rule), level_opts=opts)
    finally:
        restore()
    asset.bake_level_log2 = np.log2(res.levels).astype(np.uint8)
    asset.bake_disp_step_q16 = np.asarray(res.step_q16, dtype=np.int32)
    asset.bake_disp = list(res.disp)
    asset.bake_color = list(res.color)
    asset.bake_alpha = list(res.alpha)
    flags = (np.asarray(res.disp_const, dtype=np.uint8)
             | (np.asarray(res.color_const, dtype=np.uint8) << 1)
             | (np.asarray(res.alpha_const, dtype=np.uint8) << 2))
    asset.bake_flags = flags.astype(np.uint8)
    asset.bake_color_mode = 1
    asset.patch_max_displacement = np.rint(
        np.asarray(res.max_disp_mm, np.float64) * 1e-3 * 4096).astype(np.int32)
    if shared:
        asset.disp_edge = bakemod.disp_edge_payload(res)
        asset.metadata["disp_edge_stats"] = {
            **{k: v for k, v in res.stats.get("disp_edge_stats", {}).items()},
            "edge_reason": dict(res.stats.get("edge_reason", {})),
            "edge_maps_written": int(res.stats.get("edge_maps_written", 0)),
        }
    asset.metadata["bake"] = {
        "levels": {int(k): int((res.levels == int(k)).sum())
                   for k in np.unique(res.levels)},
        "bytes": int(res.total_bytes()),
        "nohit_frac_mean": float(res.stats.get("nohit_frac_mean", 0.0)),
        "level_hist": {int(k): int(v) for k, v in
                       zip(*np.unique(res.levels, return_counts=True))},
    }

    meta = {
        "obj": str(obj_path),
        "patches": int(P),
        "control_points": int(ctrl_q.shape[0]),
        "scale": float(obj.scale),
        "cage_rows": cage_rows,
        "fit_rows": fit_rows,
        "patch_check": {k: report[k] for k in
                        ("area_ratio_min", "area_ratio_median", "area_ratio_max",
                         "corner_err_max_mm", "inflated_count")},
        "bake": asset.metadata["bake"],
        "stencil_rows": len(asset.stencil_weights),
        "disp_edge": disp_edge,
        "level_rule": level_rule,
        "level": int(level),
        "bbox_diag_m": float(obj.diag),
        "texture_size": list(obj.texture_size),
    }

    if out is not None:
        out = Path(out)
        write_sru(out, asset)
        np.savez(out.with_suffix(".cage.npz"),
                 vertices=np.asarray(Vall, np.float64),
                 quads=np.asarray(Qall, np.int64),
                 patch_unit=np.asarray(patch_unit, np.int64),
                 crease=np.asarray(CR if CR is not None else np.zeros((0, 2), np.int64)))
        meta["out"] = str(out)
        meta["size_bytes"] = int(out.stat().st_size)
    return asset, obj, meta


def compile_ideal_cage(obj_path, control_obj, texture_path=None, out=None,
                       target_extent=DEFAULT_EXTENT_M, disp_edge="shared", level=32,
                       verbose=False, cap_max_mm=48.0, same_face_hits=False):
    """把给定控制笼 OBJ 直接当四边形笼编译（对照用，不做拟合）。

    原网格仍是 `obj_path` 的三角网格（取色/位移从它来）；控制笼来自
    `control_obj`。混合 n 边面的处理见 `read_obj_quads`。
    """
    from . import bake as bakemod

    obj = load_obj(obj_path, texture_path, target_extent=target_extent)
    model = make_model(obj, texture_path)
    V, Q = read_obj_quads(control_obj, target_extent=target_extent,
                          scale=obj.scale, center=obj.center)
    # 每个面片一个单元（单连通分量即可）
    uname = f"{obj.name}_c0"
    u = CageUnit(uname, "mesh", "mesh", np.asarray(V, np.float64),
                 np.asarray(Q, np.int64), obj.positions, obj.triangles,
                 int(len(V)), [uname], np.zeros(len(V), np.int64),
                 np.zeros(obj.positions.shape[0], np.int64), False, False, True,
                 np.zeros((0, 2), np.int64))
    units = [u]
    st = build_stencils(u.vertices, u.quads)
    report = check_patch_geometry(u.vertices, u.quads, st, patch_unit=np.zeros(len(u.quads), np.int64),
                                  unit_names=["mesh_c0"])
    if report["collapsed_count"] or report["corner_bad_count"] or report["nonmanifold_count"]:
        raise SystemExit(f"[generic] 理想笼拓扑不合格：{report}")
    ctrl_q = np.rint(u.vertices * (1 << 12)).astype(np.int64)
    P = st.num_patches
    asset = SruAsset(
        ctrl_frac_bits=12, control_points=ctrl_q,
        patch_indices=np.zeros((0, 4, 4), np.int64), patch_basis=np.zeros(P, np.int8),
        patch_material=np.zeros(P, np.int32),
        patch_double_sided=np.ones(P, np.uint8),
        patch_flip=np.zeros(P, np.uint8),
        patch_texture_slot=np.full(P, -1, np.int32),
        patch_max_displacement=np.zeros(P, np.int32),
        materials=[{"category": "mesh", "color": [190, 190, 195]}],
        metadata={"source": Path(obj_path).name, "generator": "sru.asset.generic ideal (M2.57)",
                  "patches": int(P), "control_points": int(len(V)),
                  "disp_edge": disp_edge,
                  "cage_source": Path(control_obj).name},
        stencil_mode=True, patch_neighbors=st.patch_neighbors,
        patch_row_template=st.patch_row_template.astype(np.int64),
        patch_row_local=st.patch_row_local,
        stencil_weights=[np.asarray(w, np.int64) for w in st.row_template_weights],
        stencil_slots=[np.asarray(x, np.int64) for x in (st.row_template_slots or [])],
        stencil_frac_bits=14)
    C_all = patch_control_points(u.vertices, st)
    restore = _patched_probe_cap(cap_max_mm)
    restore_sf = _patched_same_face(same_face_hits)
    try:
        res = bakemod.bake_asset(units, C_all, np.zeros(P, np.int64), model,
                                 levels=np.full(P, int(level), np.int64), budget=P,
                                 verbose=verbose, shared_edges=(disp_edge == "shared"),
                                 cap_mode=("patch" if disp_edge == "shared" else None),
                                 color_mode="nearest", color_sample="base")
    finally:
        restore()
        restore_sf()
    asset.bake_level_log2 = np.log2(res.levels).astype(np.uint8)
    asset.bake_disp_step_q16 = np.asarray(res.step_q16, np.int32)
    asset.bake_disp = list(res.disp)
    asset.bake_color = list(res.color)
    asset.bake_alpha = list(res.alpha)
    asset.bake_flags = (np.asarray(res.disp_const, np.uint8)
                        | (np.asarray(res.color_const, np.uint8) << 1)
                        | (np.asarray(res.alpha_const, np.uint8) << 2))
    asset.bake_color_mode = 1
    asset.patch_max_displacement = np.rint(
        np.asarray(res.max_disp_mm, np.float64) * 1e-3 * 4096).astype(np.int32)
    if disp_edge == "shared":
        asset.disp_edge = bakemod.disp_edge_payload(res)
    asset.metadata["bake"] = {"bytes": int(res.total_bytes()),
                              "nohit_frac_mean": float(res.stats.get("nohit_frac_mean", 0.0))}
    meta = {"patches": int(P), "control_points": int(len(V)),
            "bake": asset.metadata["bake"], "level_rule": f"uniform{int(level)}",
            "disp_edge": disp_edge, "bbox_diag_m": float(obj.diag),
            "cage_rows": [{"quads": int(len(Q)), "points": int(len(V))}]}
    if out is not None:
        out = Path(out)
        write_sru(out, asset)
        np.savez(out.with_suffix(".cage.npz"), vertices=np.asarray(V, np.float64),
                 quads=np.asarray(Q, np.int64),
                 patch_unit=np.zeros(P, np.int64),
                 crease=np.zeros((0, 2), np.int64))
        meta["out"] = str(out)
        meta["size_bytes"] = int(out.stat().st_size)
    return asset, obj, meta


def _forward_error(u, P, n=6):
    """拟合后控制笼导出的面片曲面到该单元原网格的距离中位（mm），仅用于记录。"""
    from .fit import build_M, nearest_targets

    try:
        st = build_stencils(np.asarray(P, np.float64), u.quads)
        M, _S = build_M(st, n_samples=n)
        pts = np.asarray(M @ np.asarray(P, np.float64))
        _cp, dist, _n, keep = nearest_targets(pts, u.orig_vertices, u.orig_tris, normals=None)
        d = dist[np.isfinite(dist)]
        return float(np.median(d) * 1000.0) if d.size else float("nan")
    except Exception:
        return float("nan")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def main(argv=None):
    ap = argparse.ArgumentParser(description="M2.57 通用 OBJ -> .sru 编译入口")
    ap.add_argument("--obj", required=True, help="带 UV 的三角网格 OBJ")
    ap.add_argument("--texture", default=None, help="贴图 PNG/JPG")
    ap.add_argument("--patches", type=int, default=180, help="目标面片数")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--extent", type=float, default=DEFAULT_EXTENT_M,
                    help="归一化后最长轴的米数（默认 1.6）")
    ap.add_argument("--level", type=int, default=32, help="每片贴图等级（统一）")
    ap.add_argument("--level-rule", choices=("uniform", "intrinsic"), default="uniform")
    ap.add_argument("--disp-edge", choices=("zero", "shared"), default="shared")
    ap.add_argument("--no-fit", action="store_true")
    ap.add_argument("--ideal-cage", default=None,
                    help="直接使用这个控制笼 OBJ（混合 n 边面会被转成四边面）")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)
    out = a.out or (REPO / "tmp" / "generic" / f"{Path(a.obj).stem}_{a.patches}.sru")
    if a.ideal_cage:
        asset, obj, meta = compile_ideal_cage(
            a.obj, a.ideal_cage, a.texture, out=out, target_extent=a.extent,
            disp_edge=a.disp_edge, level=a.level, verbose=a.verbose)
    else:
        asset, obj, meta = compile_obj(
            a.obj, a.texture, patches=a.patches, out=out, target_extent=a.extent,
            fit=not a.no_fit, disp_edge=a.disp_edge, level=a.level,
            level_rule=a.level_rule, verbose=a.verbose)
    print(json.dumps(meta, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
