"""Inspect tmp/Vita.glb: meshes, shape keys, UVs, materials, armature."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy
import numpy as np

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

info = {"objects": [], "armatures": [], "materials": [], "images": []}
for obj in bpy.data.objects:
    rec = {"name": obj.name, "type": obj.type,
           "parent": obj.parent.name if obj.parent else None,
           "location": list(obj.location), "scale": list(obj.scale),
           "rotation_euler": list(obj.rotation_euler)}
    if obj.type == "MESH":
        me = obj.data
        co = np.empty(len(me.vertices) * 3, dtype=np.float64)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        mw = np.array(obj.matrix_world, dtype=np.float64)
        wco = co @ mw[:3, :3].T + mw[:3, 3]
        rec.update({
            "verts": len(me.vertices), "faces": len(me.polygons),
            "bbox_min": wco.min(axis=0).tolist(), "bbox_max": wco.max(axis=0).tolist(),
            "uv_layers": [uv.name for uv in me.uv_layers],
            "materials": [m.name for m in me.materials],
            "vertex_groups": [g.name for g in obj.vertex_groups][:80],
            "shape_keys": ([k.name for k in me.shape_keys.key_blocks]
                           if me.shape_keys else []),
        })
        if me.shape_keys:
            rec["shape_key_count"] = len(me.shape_keys.key_blocks)
    if obj.type == "ARMATURE":
        rec["bones"] = [b.name for b in obj.data.bones]
        rec["bone_count"] = len(obj.data.bones)
        info["armatures"].append(rec)
    info["objects"].append(rec)
for mat in bpy.data.materials:
    info["materials"].append({"name": mat.name, "use_nodes": mat.use_nodes})
for img in bpy.data.images:
    info["images"].append({"name": img.name, "size": list(img.size), "packed": bool(img.packed_file)})

(OUT / "vita_probe.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
print("wrote", OUT / "vita_probe.json")
for rec in info["objects"]:
    if rec["type"] == "MESH":
        print("MESH", rec["name"], rec["verts"], rec["faces"], "bbox", rec["bbox_min"], rec["bbox_max"])
        print("  uv", rec["uv_layers"], "mats", rec["materials"])
        print("  shapekeys", rec.get("shape_keys", [])[:40])
        print("  groups", rec["vertex_groups"][:20])
    elif rec["type"] == "ARMATURE":
        print("ARM", rec["name"], rec["bone_count"], rec["bones"][:40])
