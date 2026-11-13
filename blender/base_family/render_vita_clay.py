"""Render the neutral clay preview for head_anime_vita (asset read-only).

This is a review/material pass, not a new asset.  Every head part (skin, brows,
lids, mouth, eyes) uses one matte clay material, so the brow/mouth regions do
not render as dark texture blocks.  The head mesh, weights and shape keys are
read from ``data/base_family/head_anime_vita`` and are never written.

Run:
  blender -b -P blender/base_family/render_vita_clay.py
"""

from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "blender", ROOT / "blender" / "base_family"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import nru_regions  # noqa: E402
from nru.base.export import PAYLOAD_FILES, aggregate_hash  # noqa: E402
from nru.base.h3_proxy import project_points as pure_project  # noqa: E402

HEAD = ROOT / "data" / "base_family" / "head_anime_vita"
HEAD_HASH = "a437f4e0aa2fd8fd6096b99bd248df327efa93f4201d742c7061596f8bedc628"
OUT = ROOT / "runs" / "base_family" / "head_anime_vita" / "clay"
OUT.mkdir(parents=True, exist_ok=True)
RES = 512
B1_LENS = 50.0
B1_SENSOR = 9.5
B1_SHIFT_Y = -0.18
B1_TARGET = Vector((0.0, 0.0, 1.55))
B1_DISTANCE = 2.2


def load_head():
    data = np.load(HEAD / "mesh.npz")
    verts, faces, uvs = data["verts"], data["faces"], data["uvs"]
    me = bpy.data.meshes.new("VitaClay")
    me.from_pydata(verts.tolist(), [], faces.tolist())
    me.update()
    uvl = me.uv_layers.new(name="UVMap")
    uvl.data.foreach_set("uv", uvs[faces.reshape(-1)].astype(np.float32).reshape(-1))
    obj = bpy.data.objects.new("VitaClay", me)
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
    shapes = np.load(HEAD / "blendshapes.npz")
    names = [str(n) for n in shapes["names"]]
    obj.shape_key_add(name="Basis", from_mix=False)
    for name in names:
        key = obj.shape_key_add(name=name, from_mix=False)
        key.data.foreach_set("co", (verts + shapes[name]).astype(np.float32).reshape(-1))
    return obj, names


def setup_scene():
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.render.resolution_x = scene.render.resolution_y = RES
    scene.render.resolution_percentage = 100
    if scene.world is None:
        scene.world = bpy.data.worlds.new("ClayWorld")
    scene.world.color = (0.42, 0.42, 0.44)
    cam_data = bpy.data.cameras.new("ClayCam")
    cam = bpy.data.objects.new("ClayCam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam_data.lens = B1_LENS
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = B1_SENSOR
    cam_data.shift_x = 0.0
    cam_data.shift_y = B1_SHIFT_Y
    for name, loc, energy, size in (("K", (-1.8, -2.2, 2.6), 220, 2.5),
                                    ("F", (2.2, -1.8, 1.9), 100, 3.0),
                                    ("R", (0.5, 2.0, 2.8), 160, 2.0)):
        ld = bpy.data.lights.new("Clay" + name, type="AREA")
        ld.energy = energy
        ld.size = size
        lo = bpy.data.objects.new("Clay" + name, ld)
        scene.collection.objects.link(lo)
        lo.location = loc
        lo.rotation_euler = (B1_TARGET - lo.location).to_track_quat("-Z", "Y").to_euler()
    return scene, cam


def set_b1_camera(cam, azimuth_deg):
    a = math.radians(azimuth_deg)
    loc = B1_TARGET + Vector((math.sin(a) * B1_DISTANCE,
                              -math.cos(a) * B1_DISTANCE, 0.0))
    cam.location = loc
    cam.rotation_euler = (B1_TARGET - loc).to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = B1_LENS
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.sensor_width = B1_SENSOR
    cam.data.shift_x = 0.0
    cam.data.shift_y = B1_SHIFT_Y
    bpy.context.view_layer.update()


def set_camera_from_json(scene, cam_json: dict) -> None:
    r = np.asarray(cam_json["R_wc"], dtype=np.float64)
    t = np.asarray(cam_json["t_wc"], dtype=np.float64)
    loc = -r.T @ t
    rot = Matrix((
        (r[0, 0], r[1, 0], -r[2, 0], float(loc[0])),
        (r[0, 1], r[1, 1], -r[2, 1], float(loc[1])),
        (r[0, 2], r[1, 2], -r[2, 2], float(loc[2])),
        (0.0, 0.0, 0.0, 1.0),
    ))
    cam = scene.camera
    cam.matrix_world = rot
    cam.data.lens = float(cam_json.get("lens_mm", 50.0))
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.sensor_width = float(cam_json["lens_mm"] * RES / cam_json["fx"])
    cam.data.shift_x = float(cam_json["cx"] / RES - 0.5)
    cam.data.shift_y = float(cam_json["cy"] / RES - 0.5)
    pts = np.array([[0.0, 0.0, 1.45], [0.08, 0.0, 1.55], [-0.08, 0.0, 1.55],
                    [0.0, 0.0, 1.65], [0.0, -0.10, 1.55]], dtype=np.float64)
    for _ in range(3):
        uvb = nru_regions.project_points(scene, pts)
        uvp = pure_project(pts, cam_json) / float(RES)
        ex = float(np.mean(uvb[:, 0] - uvp[:, 0]))
        ey = float(np.mean(uvb[:, 1] - uvp[:, 1]))
        cam.data.shift_x += ex
        cam.data.shift_y -= ey
    bpy.context.view_layer.update()


def set_head_pose(obj, yaw_deg: float, pitch_deg: float, roll_deg: float,
                  pivot: Vector) -> None:
    # Match nru_blender.apply_bones: head sign is (-1,-1,-1), world XYZ.
    r = Euler((math.radians(-pitch_deg), math.radians(-roll_deg),
               math.radians(-yaw_deg)), "XYZ").to_matrix().to_4x4()
    obj.matrix_world = Matrix.Translation(pivot) @ r @ Matrix.Translation(-pivot)


def reset_pose(obj, shape_names):
    obj.matrix_world = Matrix.Identity(4)
    for name in shape_names:
        obj.data.shape_keys.key_blocks[name].value = 0.0
    bpy.context.view_layer.update()


def render(path: Path):
    bpy.context.scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def png_size(path: Path) -> tuple[int, int]:
    data = path.read_bytes()[:24]
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"not a PNG: {path}")
    return struct.unpack(">II", data[16:24])


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    head_hash_before = aggregate_hash([HEAD / n for n in PAYLOAD_FILES])
    if head_hash_before != HEAD_HASH:
        raise RuntimeError(f"head hash changed before clay render: {head_hash_before}")
    obj, shape_names = load_head()
    scene, cam = setup_scene()
    for o in list(bpy.data.objects):
        if o not in (obj, cam) and o.type not in {"LIGHT", "CAMERA"}:
            bpy.data.objects.remove(o, do_unlink=True)

    views = []
    for yaw in (0, 20, -20, 30, -30):
        reset_pose(obj, shape_names)
        set_b1_camera(cam, yaw)
        name = f"clay_yaw_{yaw:+03d}.png".replace("+", "p").replace("-", "m")
        path = OUT / name
        render(path)
        views.append({
            "file": name,
            "view_yaw_deg": yaw,
            "head_pose_deg": [0.0, 0.0, 0.0],
            "camera": "b1_closeup",
            "camera_azimuth_deg": yaw,
            "pitch_deg": 0.0,
            "roll_deg": 0.0,
            "png_size": list(png_size(path)),
        })

    # Optional exact-pose review frames from A's control maps.  These use A's
    # calibrated camera so B can composite a CLDA residual over the clean base.
    rig = json.loads((ROOT / "data" / "base_family" / "rig_mpfb.json").read_text(encoding="utf-8"))
    head_bone = next(b for b in rig["bones"] if b["name"] == "head")
    pivot = Vector(tuple(float(v) for v in head_bone["head"]))
    exact = []
    for clip, frame in (("pilot_05_heldout", 0),
                        ("pilot_04_turn_pitch", 13),
                        ("pilot_08_heldout_turn", 33)):
        with np.load(ROOT / "runs" / "base_family" / "control_maps" / clip / "control.npz") as data:
            cp = data["control7"][frame].astype(np.float64)
            mask = data["control_mask"][frame].astype(int).tolist()
        cam_json = json.loads((ROOT / "data" / "base_family" / "h3" / clip / "camera.json")
                              .read_text(encoding="utf-8"))
        reset_pose(obj, shape_names)
        for j, name in enumerate(shape_names):
            obj.data.shape_keys.key_blocks[name].value = float(cp[3 + j])
        yaw, pitch, roll = (float(cp[0]) * 30.0, float(cp[1]) * 20.0,
                            float(cp[2]) * 20.0)
        set_head_pose(obj, yaw, pitch, roll, pivot)
        set_camera_from_json(scene, cam_json)
        name = f"clay_pose_{clip}_f{frame:03d}.png"
        path = OUT / name
        render(path)
        exact.append({
            "file": name,
            "clip": clip,
            "frame": frame,
            "control7": cp.tolist(),
            "control7_names": ["head_yaw", "head_pitch", "head_roll",
                               "eye_blink_l", "eye_blink_r", "mouth_open", "mouth_smile"],
            "control_mask": mask,
            "head_pose_deg": [yaw, pitch, roll],
            "pose_method": "rigid head rotation about MPFB head bone; shape keys from control7",
            "camera": cam_json,
            "png_size": list(png_size(path)),
        })

    payload = {
        "version": "clay-preview-v1",
        "head_id": "head_anime_vita",
        "head_hash": head_hash_before,
        "asset_unchanged": True,
        "resolution": [RES, RES],
        "material": {
            "name": "Clay_Neutral_Matte",
            "base_color": [0.82, 0.79, 0.75],
            "roughness": 0.92,
            "all_head_parts": True,
            "textures": False,
            "note": "single matte clay material on skin, brows, lids, mouth and eyes",
        },
        "b1_closeup": {
            "lens_mm": B1_LENS,
            "sensor_width_mm": B1_SENSOR,
            "shift_y": B1_SHIFT_Y,
            "distance_m": B1_DISTANCE,
            "target_m": list(B1_TARGET),
        },
        "views": views,
        "exact_poses": exact,
        "renderer": "blender/base_family/render_vita_clay.py",
    }
    (OUT / "clay_preview.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    head_hash_after = aggregate_hash([HEAD / n for n in PAYLOAD_FILES])
    if head_hash_after != HEAD_HASH:
        raise RuntimeError(f"head hash changed after clay render: {head_hash_after}")
    print("clay preview", OUT, "head", head_hash_after, flush=True)


if __name__ == "__main__":
    main()
