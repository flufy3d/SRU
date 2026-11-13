"""Inspect Vita Face shape targets, boundary edges, weights; render Face-only."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs" / "base_family" / "vita_probe"
OUT.mkdir(parents=True, exist_ok=True)


def clear():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for coll in list(bpy.data.collections):
        bpy.data.collections.remove(coll)


clear()
bpy.ops.import_scene.gltf(filepath=str(ROOT / "tmp" / "Vita.glb"))
bpy.context.view_layer.update()
face = bpy.data.objects["Face"]
me = face.data
keys = me.shape_keys.key_blocks
print("face shape keys", len(keys), [k.name for k in keys])
basis = np.empty(len(keys["Basis"].data) * 3)
keys["Basis"].data.foreach_get("co", basis)
basis = basis.reshape(-1, 3)

info = {"targets": {}, "face": {}, "body": {}}
for i, key in enumerate(keys):
    if key.name == "Basis":
        continue
    arr = np.empty(len(key.data) * 3)
    key.data.foreach_get("co", arr)
    delta = arr.reshape(-1, 3) - basis
    mag = np.linalg.norm(delta, axis=1)
    m = mag > 0.0002
    if not m.any():
        info["targets"][key.name] = {"moved": 0}
        continue
    p = basis[m]
    info["targets"][key.name] = {
        "index": i - 1, "moved": int(m.sum()), "max_m": float(mag.max()),
        "centroid": p.mean(axis=0).round(4).tolist(),
        "bbox_min": p.min(axis=0).round(4).tolist(),
        "bbox_max": p.max(axis=0).round(4).tolist(),
        "mean_delta": delta[m].mean(axis=0).round(5).tolist(),
    }

# boundary edges
edge_faces = {}
for poly in me.polygons:
    for ek in poly.edge_keys:
        edge_faces[ek] = edge_faces.get(ek, 0) + 1
boundary = [ek for ek, n in edge_faces.items() if n == 1]
bv = np.array([basis[i] for ek in boundary for i in ek])
info["face"]["boundary_edges"] = len(boundary)
info["face"]["boundary_bbox"] = [bv.min(axis=0).round(4).tolist(), bv.max(axis=0).round(4).tolist()] if len(bv) else None

# vertex groups weights summary
gn = {g.index: g.name for g in face.vertex_groups}
counts = {}
for v in me.vertices:
    for g in v.groups:
        if g.weight > 0.01:
            counts[gn[g.group]] = counts.get(gn[g.group], 0) + 1
info["face"]["weights"] = dict(sorted(counts.items(), key=lambda kv: -kv[1])[:20])

body = bpy.data.objects["Body"]
bme = body.data
bco = np.empty(len(bme.vertices) * 3)
bme.vertices.foreach_get("co", bco)
bco = bco.reshape(-1, 3)
bmw = np.array(body.matrix_world)
bco = bco @ bmw[:3, :3].T + bmw[:3, 3]
# skin material faces in head/neck region
skin_mats = [i for i, m in enumerate(bme.materials) if "SKIN" in m.name]
skin_faces = [p for p in bme.polygons if p.material_index in skin_mats]
sv = np.unique(np.concatenate([np.asarray(p.vertices) for p in skin_faces]))
info["body"]["skin_verts"] = len(sv)
info["body"]["skin_bbox"] = [bco[sv].min(axis=0).round(4).tolist(), bco[sv].max(axis=0).round(4).tolist()]
for lo, hi in [(1.25, 1.30), (1.30, 1.35), (1.35, 1.40), (1.40, 1.45), (1.45, 1.50)]:
    m = (bco[sv, 2] >= lo) & (bco[sv, 2] < hi)
    if m.any():
        info["body"].setdefault("sections", {})[f"{lo}-{hi}"] = {
            "n": int(m.sum()),
            "x": [float(bco[sv][m, 0].min()), float(bco[sv][m, 0].max())],
            "y": [float(bco[sv][m, 1].min()), float(bco[sv][m, 1].max())],
        }

(OUT / "vita_probe2.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
print("wrote", OUT / "vita_probe2.json")
for name, rec in info["targets"].items():
    if rec.get("moved", 0) > 0:
        print(name, rec["index"], rec["moved"], rec["max_m"], rec["centroid"], rec["mean_delta"])
print("boundary", info["face"]["boundary_edges"], info["face"]["boundary_bbox"])
print("weights", info["face"]["weights"])
print("body skin", info["body"]["skin_bbox"], info["body"].get("sections"))

# Render Face only front/side/back with workbench-like EEVEE.
for obj in list(bpy.data.objects):
    if obj.type == "MESH" and obj.name != "Face":
        obj.hide_render = True
    if obj.type == "ARMATURE":
        obj.hide_render = True
scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE_NEXT"
scene.render.resolution_x = scene.render.resolution_y = 512
scene.render.resolution_percentage = 100
scene.render.film_transparent = False
scene.world.color = (0.4, 0.4, 0.4)
cam_data = bpy.data.cameras.new("VCam")
cam = bpy.data.objects.new("VCam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam
cam_data.lens = 50
cam_data.sensor_width = 36
# add area light
ld = bpy.data.lights.new("VLight", type="AREA")
ld.energy = 200
ld.size = 2
lo = bpy.data.objects.new("VLight", ld)
scene.collection.objects.link(lo)
lo.location = (-0.8, -1.5, 2.0)
lo.rotation_euler = (Vector((0, 0, 1.5)) - lo.location).to_track_quat("-Z", "Y").to_euler()
target = Vector((0.0, 0.0, 1.55))
for az, name in ((0, "000"), (30, "030"), (60, "060"), (90, "090"), (180, "180")):
    a = math.radians(az)
    # Vita faces +Y: camera on +Y for front; az rotates around Z
    loc = target + Vector((math.sin(a) * 1.0, math.cos(a) * 1.0, 0.02))
    cam.location = loc
    cam.rotation_euler = (target - loc).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(OUT / f"face_only_{name}.png")
    bpy.ops.render.render(write_still=True)
    print("rendered", name)
