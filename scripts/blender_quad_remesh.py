#!/usr/bin/env python
"""Blender 4.5 无界面控制笼生成器（M2.3）。

主方法：保守清理（焊接、删退化、拆非流形边）→ Decimate(Collapse) 到目标顶点数
→ 三角形两两配对成四边面（tris_convert_to_quads，阈值开到最大）。配不上的
三角形保留。开放曲面不做体素重拓扑。

用法（由 scripts/m2_3_quadrangulate.py 调用）：
  blender.exe --background --factory-startup --python scripts/blender_quad_remesh.py -- \
      --input tmp/m2_3_work/input --output tmp/cage/5000 \
      --manifest tmp/m2_3_work/manifest_5000.json [--pin-loops 1] [--quadriflow 0]

输入 npz：vertices (V,3) float64、triangles (T,3) int32、vertex_component (V,) int32。
输出 npz：vertices (N,3) float64、quads (Q,4) int32、triangles (T2,3) int32、
           orig_vertex_index (N,) int32（最近的原顶点）、component_id (N,) int32。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np


# --------------------------------------------------------------------------- #
# 参数
# --------------------------------------------------------------------------- #


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    args = argv[argv.index("--") + 1:] if "--" in argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--pin-loops", type=int, default=1)
    ap.add_argument("--smooth", type=int, default=1)
    ap.add_argument("--split-components", type=int, default=1)
    ap.add_argument("--quadriflow", type=int, default=0)
    ap.add_argument("--max-iterations", type=int, default=4)
    # M2.3 补充：纯四边笼允许单个分量缩到一个三角形（3 顶点）。
    ap.add_argument("--min-vertices", type=int, default=4)
    # M2.3 补充：先在不拆非流形的网格上减面，减完再拆；避免碎片分量数
    # 在减面之前就把顶点数下限顶死。
    ap.add_argument("--split-after", type=int, default=0)
    return ap.parse_args(args)


# --------------------------------------------------------------------------- #
# 基础操作
# --------------------------------------------------------------------------- #


def reset_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for block in (bpy.data.meshes, bpy.data.objects, bpy.data.materials):
        for b in list(block):
            try:
                block.remove(b)
            except Exception:
                pass


def build_mesh(verts: np.ndarray, tris: np.ndarray, name: str = "cage_work"):
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(verts, dtype=np.float64).tolist(), [],
                   np.asarray(tris, dtype=np.int64).tolist())
    me.update()
    obj = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(obj)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    return obj


def remove_object(obj) -> None:
    try:
        me = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.meshes.remove(me)
    except Exception:
        pass


def activate(obj) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def mesh_stats(me) -> dict:
    """V/E/F、边界边、边界环（L=E_b-V_b+C_b）、非流形边、χ、分量、可定向。"""
    ec = {}
    for p in me.polygons:
        vs = list(p.vertices)
        m = len(vs)
        for i in range(m):
            a, b = vs[i], vs[(i + 1) % m]
            k = (a, b) if a < b else (b, a)
            ec[k] = ec.get(k, 0) + 1
    V = len(me.vertices)
    F = len(me.polygons)
    E = len(ec)
    bedges = [k for k, c in ec.items() if c == 1]
    nonman = sum(1 for c in ec.values() if c > 2)
    if bedges:
        parent = {}
        def find(x):
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
        for a, b in bedges:
            union(a, b)
        bverts = set()
        for a, b in bedges:
            bverts.add(a); bverts.add(b)
        C = len({find(v) for v in bverts})
        loops = len(bedges) - len(bverts) + C
    else:
        loops = 0
    # 连通分量：按共享边连接的面（与 separate(LOOSE) 一致）
    edge_dir = {}
    for fi, p in enumerate(me.polygons):
        vs = list(p.vertices)
        for i in range(len(vs)):
            a, b = int(vs[i]), int(vs[(i + 1) % len(vs)])
            if a == b:
                continue
            k = (a, b) if a < b else (b, a)
            edge_dir.setdefault(k, []).append((fi, a, b))
    fparent = list(range(F))
    def ffind(x):
        while fparent[x] != x:
            fparent[x] = fparent[fparent[x]]
            x = fparent[x]
        return x
    def funion(a, b):
        ra, rb = ffind(a), ffind(b)
        if ra != rb:
            fparent[ra] = rb
    for lst in edge_dir.values():
        if len(lst) >= 2:
            f0 = lst[0][0]
            for (fi, _, _) in lst[1:]:
                funion(f0, fi)
    comps = len({ffind(i) for i in range(F)})
    # 可定向
    orientable = nonman == 0
    if orientable:
        adj = [[] for _ in range(F)]
        for k, lst in edge_dir.items():
            if len(lst) == 2:
                (fi, u1, v1), (fj, u2, v2) = lst
                rel = 0 if (u1 == v2 and v1 == u2) else 1
                adj[fi].append((fj, rel))
                adj[fj].append((fi, rel))
        color = [-1] * F
        for s in range(F):
            if color[s] != -1:
                continue
            color[s] = 0
            stack = [s]
            while stack:
                i = stack.pop()
                for (j, rel) in adj[i]:
                    exp = color[i] ^ rel
                    if color[j] == -1:
                        color[j] = exp
                        stack.append(j)
                    elif color[j] != exp:
                        orientable = False
                        break
                if not orientable:
                    break
            if not orientable:
                break
    return {
        "V": int(V), "E": int(E), "F": int(F), "chi": int(V - E + F),
        "boundary_edges": int(len(bedges)), "boundary_loops": int(loops),
        "nonmanifold_edges": int(nonman), "connected_components": int(comps),
        "orientable": bool(orientable),
    }


def boundary_loop_paths(me):
    ec = {}
    for p in me.polygons:
        vs = list(p.vertices)
        m = len(vs)
        for i in range(m):
            a, b = vs[i], vs[(i + 1) % m]
            k = (a, b) if a < b else (b, a)
            ec[k] = ec.get(k, 0) + 1
    bedges = [k for k, c in ec.items() if c == 1]
    adj = {}
    for a, b in bedges:
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    co = {v.index: np.array(tuple(v.co), dtype=np.float64) for v in me.vertices}
    seen = set()
    loops = []
    for start in adj:
        if start in seen:
            continue
        comp = set()
        stack = [start]
        while stack:
            x = stack.pop()
            if x in comp:
                continue
            comp.add(x)
            seen.add(x)
            stack.extend(adj[x] - comp)
        cur, prev = start, None
        path = []
        for _ in range(len(comp) + 2):
            path.append(cur)
            nxts = [y for y in adj[cur] if y != prev]
            if not nxts:
                break
            nxt = nxts[0]
            prev, cur = cur, nxt
            if cur == start:
                break
        per = 0.0
        for i in range(len(path)):
            per += float(np.linalg.norm(co[path[i]] - co[path[(i + 1) % len(path)]]))
        loops.append((path, per))
    return loops


def split_nonmanifold_edges(obj) -> None:
    """把多面共享的非流形边拆开（不处理边界）。"""
    activate(obj)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="DESELECT")
    try:
        bpy.ops.mesh.select_non_manifold(
            extend=False, use_wire=True, use_boundary=False,
            use_multi_face=True, use_non_contiguous=False, use_verts=False,
        )
        bpy.ops.mesh.edge_split(type="EDGE")
    except Exception:
        pass
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.delete_loose()
    try:
        bpy.ops.mesh.normals_make_consistent(inside=False)
    except Exception:
        pass
    bpy.ops.object.mode_set(mode="OBJECT")


def clean_mesh(obj, split_nonmanifold: bool = True) -> tuple[bool, str]:
    """焊接、删退化/孤立、拆非流形边；返回 (manifold_ok, note)。"""
    activate(obj)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.remove_doubles(threshold=1e-6)
    bpy.ops.mesh.delete_loose()
    bpy.ops.object.mode_set(mode="OBJECT")
    # 只选多面共享的非流形边（不选边界），沿边拆开成两张单层曲面。
    if split_nonmanifold:
        bpy.ops.mesh.select_all(action="DESELECT")
        try:
            bpy.ops.mesh.select_non_manifold(
                extend=False, use_wire=True, use_boundary=False,
                use_multi_face=True, use_non_contiguous=False, use_verts=False,
            )
            bpy.ops.mesh.edge_split(type="EDGE")
        except Exception as e:
            bpy.ops.object.mode_set(mode="OBJECT")
            return False, f"edge_split failed: {e}"
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.delete_loose()
        try:
            bpy.ops.mesh.normals_make_consistent(inside=False)
        except Exception:
            pass
        bpy.ops.object.mode_set(mode="OBJECT")
    st = mesh_stats(obj.data)
    if split_nonmanifold and st["nonmanifold_edges"] > 0:
        # 再拆一次（少数交叠边需要）
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="DESELECT")
        bpy.ops.mesh.select_non_manifold(
            extend=False, use_wire=True, use_boundary=False,
            use_multi_face=True, use_non_contiguous=False, use_verts=False,
        )
        bpy.ops.mesh.edge_split(type="EDGE")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.delete_loose()
        try:
            bpy.ops.mesh.normals_make_consistent(inside=False)
        except Exception:
            pass
        bpy.ops.object.mode_set(mode="OBJECT")
        st = mesh_stats(obj.data)
    return st["nonmanifold_edges"] == 0, ""


def pin_boundary_anchors(obj, max_anchors: int = 12) -> int:
    me = obj.data
    loops = boundary_loop_paths(me)
    anchors = set()
    for path, per_m in loops:
        n = len(path)
        want = int(np.clip(3.0 + per_m * 1000.0 / 30.0, 3, 12))
        want = min(want, max(3, int(max_anchors)), n)
        if n <= want:
            anchors.update(path)
        else:
            step = n / float(want)
            for k in range(want):
                anchors.add(path[int(k * step) % n])
    vg = obj.vertex_groups.new(name="pin_loops")
    others = [i for i in range(len(me.vertices)) if i not in anchors]
    if others:
        vg.add(others, 1.0, "REPLACE")
    return len(anchors)


def decimate_to(obj_ref, target: int, pin_loops: bool, max_iter: int, min_vertices: int = 4):
    """从 obj_ref 的清理后网格反复重建并 Decimate，逼近 target 顶点数。"""
    me0 = obj_ref.data
    v0 = len(me0.vertices)
    target = max(int(min_vertices), int(target))
    ratio = min(1.0, target / max(v0, 1))
    best = None
    best_err = 1e18
    for it in range(max_iter):
        verts = np.array([tuple(v.co) for v in me0.vertices], dtype=np.float64)
        tris = [list(p.vertices) for p in me0.polygons if len(p.vertices) == 3]
        if len(tris) != len(me0.polygons):
            # 清理后应全是三角面；兜底做扇形三角化
            tris = []
            for p in me0.polygons:
                vs = list(p.vertices)
                for k in range(1, len(vs) - 1):
                    tris.append([vs[0], vs[k], vs[k + 1]])
        obj = build_mesh(verts, tris, name=f"dec_{it}")
        mod = obj.modifiers.new("decimate", "DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = float(max(0.00005, min(1.0, ratio)))
        mod.use_collapse_triangulate = True
        if pin_loops:
            pin_boundary_anchors(obj, max_anchors=max(3, min(12, target // 2)))
            mod.vertex_group = "pin_loops"
            mod.invert_vertex_group = False
            mod.vertex_group_factor = 1.0
        activate(obj)
        bpy.ops.object.modifier_apply(modifier=mod.name)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.delete_loose(use_verts=True, use_edges=True, use_faces=False)
        bpy.ops.object.mode_set(mode="OBJECT")
        V = len(obj.data.vertices)
        err = abs(V - target)
        if err < best_err:
            if best is not None:
                remove_object(best)
            best = obj
            best_err = err
        else:
            remove_object(obj)
        # 已经足够接近，或者已经到达 pinned 下限
        if V <= target * 1.10 and V >= target * 0.85:
            break
        if it > 0 and V > target * 1.10 and abs(ratio - 0.00005) < 1e-12:
            break
        ratio = min(1.0, max(0.00005, ratio * target / max(V, 1)))
    return best


def split_loose(obj):
    """把网格按连通分量拆成多个对象；返回对象列表。"""
    activate(obj)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.separate(type="LOOSE")
    bpy.ops.object.mode_set(mode="OBJECT")
    parts = [o for o in bpy.context.selected_objects if o.type == "MESH"]
    # 如果没有分开，selected_objects 仍包含原对象
    if obj not in parts and obj.type == "MESH" and len(obj.data.polygons) > 0:
        parts.append(obj)
    # 去掉空对象
    out = []
    for o in parts:
        if len(o.data.polygons) > 0:
            out.append(o)
        else:
            remove_object(o)
    return out


def _polygon_area(obj) -> float:
    return float(sum(p.area for p in obj.data.polygons))


def decimate_components(obj, target: int, pin_loops: bool, max_iter: int, min_vertices: int = 4):
    """按连通分量分片，面积比例分配目标顶点，再分片减面、合并。

    大面积分量单独减面（保留边界形状）；面积占比很小的碎片合并成一批减面，
    避免「每个碎片至少 4 个顶点」把控制点预算吃光。
    """
    parts = split_loose(obj)
    if len(parts) <= 1:
        if len(parts) == 0:
            return None
        return decimate_to(parts[0], target, pin_loops, max_iter, min_vertices)

    areas = np.array([max(_polygon_area(p), 1e-12) for p in parts], dtype=np.float64)
    total = float(areas.sum())
    target = max(int(min_vertices), int(target))

    # 分量不太多、预算又够时，逐分量减面，保留每个分量。
    if len(parts) <= 24 and target >= min_vertices * len(parts):
        cont = areas / total * max(0, target - min_vertices * len(parts))
        alloc = np.full(len(parts), min_vertices, dtype=np.int64) + np.floor(cont).astype(np.int64)
        left = target - int(alloc.sum())
        frac = cont - np.floor(cont)
        for k in np.argsort(-frac)[:max(0, left)]:
            alloc[k] += 1
        decimated = []
        for p, tgt in zip(parts, alloc):
            d = decimate_to(p, int(tgt), pin_loops, max_iter, min_vertices)
            if d is not None:
                decimated.append(d)
            remove_object(p)
        if not decimated:
            return None
        bpy.ops.object.select_all(action="DESELECT")
        for d in decimated:
            d.select_set(True)
        bpy.context.view_layer.objects.active = decimated[0]
        if len(decimated) > 1:
            bpy.ops.object.join()
        return bpy.context.view_layer.objects.active

    large_threshold = max(1e-4, total * 0.01)
    order = np.argsort(-areas)
    large = [int(i) for i in order if areas[i] >= large_threshold and len(parts[i].data.vertices) >= 8]
    small = [i for i in range(len(parts)) if i not in set(large)]
    # 大面积分量至少要能分到 4 个顶点，否则退回整体减面
    if not large or target < min_vertices * len(large):
        bpy.ops.object.select_all(action="DESELECT")
        for p in parts:
            p.select_set(True)
        bpy.context.view_layer.objects.active = parts[0]
        if len(parts) > 1:
            bpy.ops.object.join()
        joined = bpy.context.view_layer.objects.active
        return decimate_to(joined, target, pin_loops, max_iter, min_vertices)

    large_area = float(sum(areas[i] for i in large))
    small_area = float(sum(areas[i] for i in small))
    small_budget = max(min_vertices, int(round(target * small_area / max(total, 1e-12)))) if small else 0
    large_budget = max(min_vertices * len(large), target - small_budget)
    # 修正到 target
    if large_budget + small_budget != target:
        small_budget = max(0, target - large_budget)

    # 大面积分量按面积分配
    cont = np.array([areas[i] for i in large], dtype=np.float64)
    cont = cont / cont.sum() * max(0, large_budget - min_vertices * len(large))
    alloc = np.full(len(large), min_vertices, dtype=np.int64) + np.floor(cont).astype(np.int64)
    left = large_budget - int(alloc.sum())
    frac = cont - np.floor(cont)
    for k in np.argsort(-frac)[:max(0, left)]:
        alloc[k] += 1

    decimated = []
    for i, tgt in zip(large, alloc):
        p = parts[i]
        d = decimate_to(p, int(tgt), pin_loops, max_iter, min_vertices)
        if d is not None:
            decimated.append(d)
        remove_object(p)

    # 小碎片批：合并后只给一个很小的预算，不再逐片 pin 边界
    if small and small_budget >= 3:
        bpy.ops.object.select_all(action="DESELECT")
        for i in small:
            parts[i].select_set(True)
        bpy.context.view_layer.objects.active = parts[small[0]]
        if len(small) > 1:
            bpy.ops.object.join()
        batch = bpy.context.view_layer.objects.active
        d = decimate_to(batch, int(max(min_vertices, small_budget)), False, max_iter, min_vertices)
        if d is not None:
            decimated.append(d)
        remove_object(batch)
    else:
        for i in small:
            remove_object(parts[i])

    if not decimated:
        return None
    bpy.ops.object.select_all(action="DESELECT")
    for d in decimated:
        d.select_set(True)
    bpy.context.view_layer.objects.active = decimated[0]
    if len(decimated) > 1:
        bpy.ops.object.join()
    return bpy.context.view_layer.objects.active


def to_all_triangles(obj) -> None:
    activate(obj)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.quads_convert_to_tris(quad_method="BEAUTY", ngon_method="BEAUTY")
    bpy.ops.object.mode_set(mode="OBJECT")


def smooth_interior(obj, factor: float = 0.35, iterations: int = 1) -> None:
    """只平滑内部顶点（边界顶点权重 0），改善减面后的瘦长面。"""
    me = obj.data
    bset = set()
    ec = {}
    for p in me.polygons:
        vs = list(p.vertices)
        for i in range(len(vs)):
            a, b = vs[i], vs[(i + 1) % len(vs)]
            k = (a, b) if a < b else (b, a)
            ec[k] = ec.get(k, 0) + 1
    for (a, b), c in ec.items():
        if c == 1:
            bset.add(a); bset.add(b)
    vg = obj.vertex_groups.new(name="smooth_inner")
    inner = [i for i in range(len(me.vertices)) if i not in bset]
    if inner:
        vg.add(inner, 1.0, "REPLACE")
    mod = obj.modifiers.new("smooth", "SMOOTH")
    mod.factor = float(factor)
    mod.iterations = int(iterations)
    mod.vertex_group = "smooth_inner"
    mod.invert_vertex_group = False
    activate(obj)
    bpy.ops.object.modifier_apply(modifier=mod.name)


def tris_to_quads(obj) -> tuple[int, int]:
    activate(obj)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.tris_convert_to_quads(
        face_threshold=3.14159265, shape_threshold=3.14159265,
        uvs=False, vcols=False, seam=False, sharp=False, materials=False,
    )
    bpy.ops.object.mode_set(mode="OBJECT")
    q = sum(1 for p in obj.data.polygons if len(p.vertices) == 4)
    t = sum(1 for p in obj.data.polygons if len(p.vertices) == 3)
    other = sum(1 for p in obj.data.polygons if len(p.vertices) not in (3, 4))
    return q, t + other


def export_cage(obj, path: Path, orig_verts: np.ndarray, vertex_component: np.ndarray,
                target: int, method: str) -> dict:
    me = obj.data
    verts = np.array([tuple(v.co) for v in me.vertices], dtype=np.float64).reshape(-1, 3)
    quads = []
    tris = []
    for p in me.polygons:
        vs = [int(x) for x in p.vertices]
        if len(vs) == 4:
            quads.append(vs)
        elif len(vs) == 3:
            tris.append(vs)
        elif len(vs) > 4:
            # 理论上不会发生：扇形拆成三角形
            for k in range(1, len(vs) - 1):
                tris.append([vs[0], vs[k], vs[k + 1]])
    quads = np.asarray(quads, dtype=np.int32).reshape(-1, 4)
    tris = np.asarray(tris, dtype=np.int32).reshape(-1, 3)

    # 最近原顶点 / 原分量：分块暴力（单位规模小，numpy 足够快）
    ov = np.asarray(orig_verts, dtype=np.float64)
    n = verts.shape[0]
    idx = np.zeros(n, dtype=np.int32)
    comp = np.zeros(n, dtype=np.int32)
    chunk = 512
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        d2 = ((verts[s:e, None, :] - ov[None, :, :]) ** 2).sum(axis=2)
        j = np.argmin(d2, axis=1)
        idx[s:e] = j.astype(np.int32)
        comp[s:e] = vertex_component[j].astype(np.int32)
    np.savez(
        path,
        vertices=verts.astype(np.float64),
        quads=quads,
        triangles=tris,
        orig_vertex_index=idx,
        component_id=comp,
        target_points=np.int32(target),
        method=np.array(method),
    )
    return {"vertices": int(verts.shape[0]), "quads": int(quads.shape[0]),
            "triangles": int(tris.shape[0]), "pure_quad": bool(tris.shape[0] == 0)}


def normal_consistency(obj, orig_verts: np.ndarray, orig_tris: np.ndarray) -> float:
    """笼面法线与最近原三角面法线同向的比例。"""
    me = obj.data
    a = np.array([tuple(me.vertices[p.vertices[0]].co) for p in me.polygons])
    b = np.array([tuple(me.vertices[p.vertices[1]].co) for p in me.polygons])
    c = np.array([tuple(me.vertices[p.vertices[2]].co) for p in me.polygons])
    centers = (a + b + c) / 3.0
    normals = np.cross(b - a, c - a)
    ln = np.linalg.norm(normals, axis=1)
    ln[ln < 1e-30] = 1.0
    normals = normals / ln[:, None]
    ot = np.asarray(orig_tris, dtype=np.int64)
    oa = orig_verts[ot[:, 0]]
    ob = orig_verts[ot[:, 1]]
    oc = orig_verts[ot[:, 2]]
    ocen = (oa + ob + oc) / 3.0
    on = np.cross(ob - oa, oc - oa)
    ln2 = np.linalg.norm(on, axis=1)
    ln2[ln2 < 1e-30] = 1.0
    on = on / ln2[:, None]
    dots = np.zeros(centers.shape[0], dtype=np.float64)
    for s in range(0, centers.shape[0], 512):
        e = min(s + 512, centers.shape[0])
        d2 = ((centers[s:e, None, :] - ocen[None, :, :]) ** 2).sum(axis=2)
        j = np.argmin(d2, axis=1)
        dots[s:e] = (normals[s:e] * on[j]).sum(axis=1)
    return float((dots > 0).mean()) if dots.size else 0.0


def flip_all(obj) -> None:
    activate(obj)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.flip_normals()
    bpy.ops.object.mode_set(mode="OBJECT")


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #


def main() -> None:
    args = parse_args()
    in_dir = Path(args.input)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {}
    if args.manifest and Path(args.manifest).exists():
        data = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        for u in data.get("units", []):
            manifest[u["safe_name"]] = u

    status = {}
    files = sorted(in_dir.glob("*.npz"))
    print(f"blender cage: {len(files)} units -> {out_dir}", flush=True)
    for k, fp in enumerate(files):
        name = fp.stem
        meta = manifest.get(name, {})
        target = int(meta.get("target_points", 64))
        print(f"[{k+1}/{len(files)}] {name} target={target}", flush=True)
        reset_scene()
        d = np.load(fp)
        verts = np.asarray(d["vertices"], dtype=np.float64).reshape(-1, 3)
        tris = np.asarray(d["triangles"], dtype=np.int64).reshape(-1, 3)
        vertex_component = np.asarray(d["vertex_component"], dtype=np.int32) if "vertex_component" in d else np.zeros(len(verts), dtype=np.int32)

        obj = build_mesh(verts, tris, name="src")
        clean_ok, clean_note = clean_mesh(obj, split_nonmanifold=not bool(args.split_after))
        ref = mesh_stats(obj.data)

        method = "decimate_tris2quads"
        done = None
        pre_quad = ref
        if args.quadriflow and meta.get("allow_quadriflow", False) and ref["boundary_edges"] == 0 and ref["nonmanifold_edges"] == 0:
            # 仅封闭干净体：QuadriFlow 作为可选对比
            try:
                activate(obj)
                bpy.ops.object.quadriflow_remesh(
                    target_faces=max(4, target), use_preserve_boundary=True,
                    use_preserve_sharp=False, seed=0,
                )
                method = "quadriflow"
                done = obj
            except Exception as e:
                print(f"  quadriflow failed: {e}", flush=True)
                done = None

        if done is None:
            if args.split_components:
                done = decimate_components(obj, target, bool(args.pin_loops), int(args.max_iterations), int(args.min_vertices))
            else:
                done = decimate_to(obj, target, bool(args.pin_loops), int(args.max_iterations), int(args.min_vertices))
            if done is None:
                status[name] = {"ok": False, "method": "fail", "error": "decimate failed",
                                "reference": ref}
                remove_object(obj)
                continue
            if args.smooth:
                smooth_interior(done, factor=0.35, iterations=1)
            pre_quad = mesh_stats(done.data)
            to_all_triangles(done)
            q, t = tris_to_quads(done)
        else:
            to_all_triangles(done)
            q, t = tris_to_quads(done)
        if args.split_after:
            split_nonmanifold_edges(done)
            q = sum(1 for p in done.data.polygons if len(p.vertices) == 4)
            t = sum(1 for p in done.data.polygons if len(p.vertices) != 4)

        # 法线朝向：以原网格最近面为准；若整体反了，翻转全部面。
        nc = normal_consistency(done, verts, tris)
        if nc < 0.5:
            flip_all(done)
            nc = normal_consistency(done, verts, tris)

        cage = mesh_stats(done.data)
        bbox = np.array([tuple(v.co) for v in done.data.vertices], dtype=np.float64)
        if bbox.size:
            bmin, bmax = bbox.min(0), bbox.max(0)
            orig_min, orig_max = verts.min(0), verts.max(0)
            diag = float(np.linalg.norm(orig_max - orig_min))
            bbox_delta = float(max(np.abs(bmin - orig_min).max(), np.abs(bmax - orig_max).max()))
        else:
            bbox_delta = float("inf")
            diag = 1.0
        out = export_cage(done, out_dir / f"{name}.npz", verts, vertex_component, target, method)
        ok = bool(clean_ok and out["vertices"] >= 4 and cage["nonmanifold_edges"] == 0)
        status[name] = {
            "ok": ok,
            "method": method,
            "error": "" if ok else (clean_note or "nonmanifold cage"),
            "reference": ref,
            "pre_quad": pre_quad,
            "cage": cage,
            "bbox_delta_mm": bbox_delta * 1000.0,
            "bbox_delta_rel": bbox_delta / max(diag, 1e-9),
            "normal_consistency": nc,
            **out,
        }
        print(f"  -> {method} V={out['vertices']} Q={out['quads']} T={out['triangles']} "
              f"loops {cage['boundary_loops']} chi {cage['chi']} nc={nc:.3f}", flush=True)
        remove_object(done)
        remove_object(obj)

    (out_dir / "_status.json").write_text(
        json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("STATUS_WRITTEN", out_dir / "_status.json", flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
