"""在 Blender 里把一份三角网格减面到指定顶点数（M2.26 三角面基线用）。

用法（由 scripts/m2_26_tri_baseline.py 调用）：
    blender -b --python scripts/m2_26_blender_decimate.py -- in.npz out.npz 10000

in.npz：vertices (N,3)、triangles (T,3)、tri_unit (T,)。各单元之间不共用顶点。
减面用 Blender 自带的「塌边」减面修改器（二次误差），对整份网格统一排序，哪里平就先减哪里；
每个面的单元编号存在材质槽序号里，减面后跟着面走。比例按二分法调到顶点数不超过目标。
"""
import sys

import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
src, dst, target = argv[0], argv[1], int(argv[2])
d = np.load(src)
V = np.asarray(d["vertices"], np.float64)
T = np.asarray(d["triangles"], np.int64)
U = np.asarray(d["tri_unit"], np.int64)

bpy.ops.wm.read_factory_settings(use_empty=True)
mesh = bpy.data.meshes.new("m")
mesh.from_pydata(V.tolist(), [], T.tolist())
mesh.update()
for _ in range(int(U.max()) + 1):
    mesh.materials.append(bpy.data.materials.new("u"))
mesh.polygons.foreach_set("material_index", U.astype(np.int32))
obj = bpy.data.objects.new("o", mesh)
bpy.context.scene.collection.objects.link(obj)
bpy.context.view_layer.objects.active = obj


def decimated(ratio):
    for m in list(obj.modifiers):
        obj.modifiers.remove(m)
    mod = obj.modifiers.new("d", "DECIMATE")
    mod.decimate_type = "COLLAPSE"
    mod.ratio = float(ratio)
    mod.use_collapse_triangulate = True
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = bpy.data.meshes.new_from_object(ev)
    return me


lo, hi = 0.0, 1.0
best = None
for _ in range(18):
    mid = 0.5 * (lo + hi)
    me = decimated(mid)
    # 只数被面用到的顶点
    me.calc_loop_triangles()
    tri = np.zeros(len(me.loop_triangles) * 3, np.int64)
    me.loop_triangles.foreach_get("vertices", tri)
    used = np.unique(tri).size
    if used <= target:
        lo = mid
        best = (mid, me, used)
    else:
        hi = mid
ratio, me, used = best
me.calc_loop_triangles()
n = len(me.loop_triangles)
tri = np.zeros(n * 3, np.int64)
me.loop_triangles.foreach_get("vertices", tri)
mat = np.zeros(n, np.int64)
me.loop_triangles.foreach_get("material_index", mat)
co = np.zeros(len(me.vertices) * 3, np.float64)
me.vertices.foreach_get("co", co)
np.savez(dst, vertices=co.reshape(-1, 3), triangles=tri.reshape(-1, 3), tri_unit=mat,
         ratio=ratio, used_vertices=used)
print(f"[decimate] target {target} ratio {ratio:.5f} used vertices {used} triangles {n}")
