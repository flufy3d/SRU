"""Probe: compare exported rest mesh vs evaluated Blender head in the grey rig."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "blender", ROOT / "blender" / "base_family"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import nru_blender as nb  # noqa: E402
import nru_regions  # noqa: E402
from nru.base.anime_head import build_anime_head  # noqa: E402
from nru.base.h3_proxy import project_points  # noqa: E402
from preview_head import make_head, make_materials, remove_old_character  # noqa: E402


def eval_coords(obj):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        co = np.empty(len(me.vertices) * 3, dtype=np.float32)
        me.vertices.foreach_get("co", co)
    finally:
        ev.to_mesh_clear()
    mw = np.array(obj.matrix_world, dtype=np.float64)
    return co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]


rig = bpy.data.objects["Human.rig"]
print("RIG matrix_world", np.array(rig.matrix_world))
for bn in ("head", "neck01", "neck02", "neck03", "jaw"):
    pb = rig.pose.bones.get(bn)
    print("POSE", bn, "loc", tuple(round(v, 5) for v in pb.location),
          "quat", tuple(round(v, 5) for v in pb.rotation_quaternion),
          "matrix_basis", np.round(np.array(pb.matrix_basis), 5).tolist())

remove_old_character()
mesh = build_anime_head()
head = make_head(mesh, make_materials(), rig)
bpy.context.view_layer.update()
co_rest = eval_coords(head)
print("REST evaluated bbox", co_rest.min(0), co_rest.max(0))
print("RAW mesh bbox", mesh.verts.min(0), mesh.verts.max(0))

nb.reset_pose(rig)
bpy.context.view_layer.update()
co_reset = eval_coords(head)
print("RESET evaluated bbox", co_reset.min(0), co_reset.max(0))
print("RESET-REST mean/max", np.abs(co_reset - co_rest).mean(), np.abs(co_reset - co_rest).max())

# Camera parity: Blender camera vs exported camera.json.
cam = json.loads((ROOT / "data" / "base_family" / "h3" / "pilot_07_neutral" / "camera.json").read_text())
from render_control_maps import set_camera_from_json
set_camera_from_json(bpy.context.scene, cam, 512)
bpy.context.view_layer.update()
for name, co in (("rest", co_rest), ("reset", co_reset)):
    uv_blender = nru_regions.project_points(bpy.context.scene, co) * 512.0
    uv_pure = project_points(co, cam)
    print(name, "bbox blender", np.round(uv_blender.min(0), 2), np.round(uv_blender.max(0), 2))
    print(name, "bbox pure", np.round(uv_pure.min(0), 2), np.round(uv_pure.max(0), 2))
    print(name, "proj err mean/max", np.abs(uv_blender - uv_pure).mean(), np.abs(uv_blender - uv_pure).max())
