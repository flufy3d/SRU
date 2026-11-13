"""Render the prototype Mingyue identity clay base in h3_vita camera space."""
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
from nru.base.identity import apply_identity, load_identity  # noqa: E402
from render_vita_clay import (HEAD, HEAD_HASH, RES, render, set_camera_from_json,
                              set_head_pose, setup_scene)  # noqa: E402

OUT = ROOT / "runs" / "base_family" / "head_anime_vita" / "identity" / "mingyue_clay"
OUT.mkdir(parents=True, exist_ok=True)
IDENT = HEAD / "identity" / "mingyue.npz"
CAM = ROOT / "data" / "base_family" / "h3_vita" / "pilot_07_neutral" / "camera.json"


def make_object(verts, name):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts.tolist(), [], np.load(HEAD / "mesh.npz")["faces"].tolist())
    me.update()
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    clay = bpy.data.materials.new("Clay_Neutral_Matte")
    clay.use_nodes = True
    bsdf = clay.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.82, 0.79, 0.75, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.92
    bsdf.inputs["Specular IOR Level"].default_value = 0.18
    me.materials.append(clay)
    for poly in me.polygons:
        poly.material_index = 0
        poly.use_smooth = True
    return obj


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    before = aggregate_hash([HEAD / n for n in PAYLOAD_FILES])
    if before != HEAD_HASH:
        raise RuntimeError(f"head hash changed before identity render: {before}")
    ident = load_identity(IDENT)
    mesh = np.load(HEAD / "mesh.npz")
    v0 = mesh["verts"].astype(np.float64)
    vid = apply_identity(v0, ident)
    scene, cam = setup_scene()
    cam_json = json.loads(CAM.read_text(encoding="utf-8"))
    rig = json.loads((ROOT / "data" / "base_family" / "rig_mpfb.json").read_text(encoding="utf-8"))
    head_bone = next(b for b in rig["bones"] if b["name"] == "head")
    pivot = Vector(tuple(float(v) for v in head_bone["head"]))

    base = make_object(v0, "VitaClayBaseline")
    obj = make_object(vid, "MingyueIdentityClay")
    base.hide_render = True
    records = []
    for yaw in (0, 20, -20, 30, -30):
        for tag, target in (("baseline", base), ("identity", obj)):
            base.hide_render = tag != "baseline"
            obj.hide_render = tag != "identity"
            set_head_pose(target, yaw, 0.0, 0.0, pivot)
            set_camera_from_json(scene, cam_json)
            name = f"{tag}_yaw_{yaw:+03d}.png".replace("+", "p").replace("-", "m")
            path = OUT / name
            render(path)
            records.append({"tag": tag, "file": name, "yaw_deg": yaw,
                            "camera_json": CAM.relative_to(ROOT).as_posix(),
                            "resolution": [RES, RES],
                            "head_pose_deg": [float(yaw), 0.0, 0.0],
                            "head_hash": before})
    base.hide_render = True
    obj.hide_render = True
    after = aggregate_hash([HEAD / n for n in PAYLOAD_FILES])
    if after != HEAD_HASH:
        raise RuntimeError(f"head hash changed after identity render: {after}")
    ident_metrics = json.loads((IDENT.with_suffix(".json")).read_text(encoding="utf-8"))["metrics"]
    payload = {
        "version": "identity-clay-v1",
        "base_head": "head_anime_vita",
        "head_hash": before,
        "identity": str(IDENT.relative_to(ROOT)).replace("\\", "/"),
        "camera_json": str(CAM.relative_to(ROOT)).replace("\\", "/"),
        "resolution": [RES, RES],
        "renders": records,
        "metrics": ident_metrics,
        "comparison": "comparison_h3_vs_identity.png",
        "views_sheet": "identity_views_sheet.png",
        "note": "identity mesh is a prototype RBF deformation; baseline and identity share camera/material",
    }
    (OUT / "identity_clay.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                                            encoding="utf-8")
    print("identity clay", OUT, "head", after, flush=True)


if __name__ == "__main__":
    main()
