"""Render H1 Mingyue head: clay and textured front/3/4/side at 512."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "blender", ROOT / "blender" / "base_family"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from nru.base.export import PAYLOAD_FILES, aggregate_hash  # noqa: E402
from render_vita_clay import (HEAD, HEAD_HASH, RES, render, set_camera_from_json,
                              set_head_pose, setup_scene)  # noqa: E402

H1 = ROOT / "data" / "base_family" / "head_anime_mingyue_h1"
OUT = ROOT / "runs" / "base_family" / "head_anime_mingyue_h1" / "views"
OUT.mkdir(parents=True, exist_ok=True)
CAM = ROOT / "data" / "base_family" / "h3_vita" / "pilot_07_neutral" / "camera.json"


def load_mesh():
    d = np.load(H1 / "mesh.npz")
    verts, faces, uvs, parts = d["verts"], d["faces"], d["uvs"], d["part_id"]
    me = bpy.data.meshes.new("MingyueH1")
    me.from_pydata(verts.tolist(), [], faces.tolist())
    me.update()
    uvl = me.uv_layers.new(name="UVMap")
    uvl.data.foreach_set("uv", uvs[faces.reshape(-1)].astype(np.float32).reshape(-1))
    obj = bpy.data.objects.new("MingyueH1", me)
    bpy.context.scene.collection.objects.link(obj)
    clay = bpy.data.materials.new("Clay_Neutral_Matte")
    clay.use_nodes = True
    b = clay.node_tree.nodes.get("Principled BSDF")
    b.inputs["Base Color"].default_value = (0.82, 0.79, 0.75, 1.0)
    b.inputs["Roughness"].default_value = 0.92
    b.inputs["Specular IOR Level"].default_value = 0.18
    skin = bpy.data.materials.new("H1_Skin")
    skin.use_nodes = True
    bs = skin.node_tree.nodes.get("Principled BSDF")
    meta = json.loads((H1 / "meta.json").read_text(encoding="utf-8"))
    srgb = np.asarray(meta.get("skin_rgb", [210, 195, 185]), dtype=np.float32) / 255.0
    bs.inputs["Base Color"].default_value = (*srgb.tolist(), 1.0)
    bs.inputs["Roughness"].default_value = 0.9
    face = bpy.data.materials.new("H1_FaceTexture")
    face.use_nodes = True
    nt = face.node_tree
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(H1 / "texture.png"), check_existing=True)
    tex.extension = "CLIP"
    bsdf = nt.nodes.get("Principled BSDF")
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.9
    for mat in (clay, skin, face):
        me.materials.append(mat)
    for poly, pid in zip(me.polygons, parts):
        # clay=0, skin=1, face texture=2
        poly.material_index = 2 if int(pid) == 2 else 1
        poly.use_smooth = True
    return obj, me


def set_clay(obj):
    for p in obj.data.polygons:
        p.material_index = 0


def set_textured(obj):
    for p, pid in zip(obj.data.polygons, np.load(H1 / "mesh.npz")["part_id"]):
        p.material_index = 2 if int(pid) == 2 else 1


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    before = aggregate_hash([HEAD / n for n in PAYLOAD_FILES])
    if before != HEAD_HASH:
        raise RuntimeError(f"head hash changed before H1 render: {before}")
    obj, me = load_mesh()
    scene, cam = setup_scene()
    cam_json = json.loads(CAM.read_text(encoding="utf-8"))
    rig = json.loads((ROOT / "data" / "base_family" / "rig_mpfb.json").read_text(encoding="utf-8"))
    pivot = Vector(next(b for b in rig["bones"] if b["name"] == "head")["head"])
    records = []
    for tag in ("clay", "textured"):
        if tag == "clay":
            set_clay(obj)
        else:
            set_textured(obj)
        for yaw in (0, 45, 90):
            set_head_pose(obj, yaw, 0.0, 0.0, pivot)
            set_camera_from_json(scene, cam_json)
            name = f"h1_{tag}_yaw_{yaw:03d}.png"
            path = OUT / name
            render(path)
            records.append({"tag": tag, "file": name, "yaw_deg": yaw,
                            "camera_json": CAM.relative_to(ROOT).as_posix(),
                            "resolution": [RES, RES],
                            "head_hash": before})
    after = aggregate_hash([HEAD / n for n in PAYLOAD_FILES])
    if after != HEAD_HASH:
        raise RuntimeError(f"head hash changed after H1 render: {after}")
    meta = json.loads((H1 / "meta.json").read_text(encoding="utf-8"))
    payload = {"version": "h1-render-v1", "head_id": "head_anime_mingyue_h1",
               "head_hash": before, "asset_hash": meta["hash"],
               "camera_json": CAM.relative_to(ROOT).as_posix(),
               "resolution": [RES, RES], "renders": records,
               "metrics": meta["metrics"], "limitations": meta["limitations"]}
    (OUT / "h1_preview.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                                         encoding="utf-8")
    print("H1 renders", OUT, "head", after, flush=True)


if __name__ == "__main__":
    main()
