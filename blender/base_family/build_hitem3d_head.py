"""Build the HiTem3D Mingyue head/shoulders candidate.

Chosen source: ``tmp/rh_3d/hitem3d/model.glb`` (textured full body).  The full
body is kept as provenance; this script crops head/shoulders, aligns the head
to the h3_vita world, decimates while keeping the 4096 UV atlas, assigns MPFB
weights and 7D shape keys, and exports a prototype base asset.

Run:
  blender -b -P blender/base_family/build_hitem3d_head.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
import bmesh
import numpy as np
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "blender", ROOT / "blender" / "base_family"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from nru.base.export import save_mesh, save_parts, save_rig, sha256_file  # noqa: E402

SOURCE = ROOT / "tmp" / "rh_3d" / "hitem3d" / "model.glb"
SOURCE_SHA = "f86e4c523135c56dfc77b7db8c0325439f88adc692ad1e738d199196dd915921"
OUT = ROOT / "data" / "base_family" / "head_anime_mingyue_hitem3d"
RUNS = ROOT / "runs" / "base_family" / "head_anime_mingyue_hitem3d" / "views"
OUT.mkdir(parents=True, exist_ok=True)
RUNS.mkdir(parents=True, exist_ok=True)
TARGET_FACES = 160_000
# Source head top z=0.874; target h3_vita head top z=1.664.
SCALE = 0.62
Z_REF = 1.528
SRC_EYE_Z = 0.720
SRC_HEAD_CX = 0.025
SRC_HEAD_CY = -0.092
TARGET_HEAD_CY = -0.010
CROP_Z = 1.22


def world_arrays(obj):
    me = obj.data
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    mw = np.array(obj.matrix_world)
    co = co @ mw[:3, :3].T + mw[:3, 3]
    faces = np.array([list(p.vertices) for p in me.polygons], dtype=np.int64)
    return co, faces


def sample_uv_image(img, uv):
    w, h = img.size
    x = int(np.clip(uv[0], 0, 0.999) * w)
    y = int(np.clip(uv[1], 0, 0.999) * h)
    # Image pixels are bottom-up; keep UV convention.
    return np.array(img.pixels[(y * w + x) * 4:(y * w + x) * 4 + 3], dtype=np.float32)


def classify_face(z, x, y, rgb):
    r, g, b = float(rgb[0]), float(rgb[1]), float(rgb[2])
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    blue = b > r * 1.12 and b > g * 1.03
    # Automatic face feature regions for the textured face.
    if y < 0.02 and 1.505 < z < 1.550 and 0.012 < abs(x) < 0.072:
        return 6 if x > 0 else 8
    if y < 0.02 and 1.458 < z < 1.497 and abs(x) < 0.042:
        return 12
    if z > 1.60 and lum > 0.45:
        return 23  # headband / bow
    if blue and lum < 0.72:
        if abs(x) > 0.125 and 1.43 < z < 1.62:
            return 21 if x > 0 else 22
        if y > 0.0:
            return 15
        if abs(x) > 0.09:
            return 17 if x > 0 else 18
        return 16
    if z < 1.38:
        return 25 if lum > 0.35 else 26
    if r > g * 1.02 and g > b * 0.95 and lum > 0.40:
        return 2
    return 3


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(SOURCE))
    bpy.context.view_layer.update()
    obj = next(o for o in bpy.data.objects if o.type == "MESH")
    co, faces = world_arrays(obj)
    # Source is Z-up, faces -Y (verified with the RunningHub views).
    co = co.copy()
    co[:, 0] = (co[:, 0] - SRC_HEAD_CX) * SCALE
    co[:, 1] = (co[:, 1] - SRC_HEAD_CY) * SCALE + TARGET_HEAD_CY
    co[:, 2] = Z_REF + (co[:, 2] - SRC_EYE_Z) * SCALE
    obj.matrix_world = Matrix.Identity(4)
    me = obj.data
    me.vertices.foreach_set("co", co.reshape(-1).astype(np.float32))
    me.update()

    # Crop to head/shoulders before decimation.
    bm = bmesh.new()
    bm.from_mesh(me)
    delete = []
    for f in bm.faces:
        c = f.calc_center_median()
        if c.z < CROP_Z:
            delete.append(f)
    bmesh.ops.delete(bm, geom=delete, context="FACES")
    loose = [v for v in bm.verts if not v.link_faces]
    bmesh.ops.delete(bm, geom=loose, context="VERTS")
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(me)
    bm.free()
    n0 = len(me.polygons)
    print("crop faces", n0, "verts", len(me.vertices), flush=True)

    if n0 > TARGET_FACES:
        mod = obj.modifiers.new("decimate", "DECIMATE")
        mod.ratio = TARGET_FACES / n0
        mod.use_collapse_triangulate = True
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.modifier_apply(modifier=mod.name)
    print("decimated", len(me.polygons), "verts", len(me.vertices), flush=True)

    # Preserve the original UV atlas; decimation keeps the active UV layer.
    if not me.uv_layers:
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=0.01)
        bpy.ops.object.mode_set(mode="OBJECT")
    uv_layer = me.uv_layers.active
    print("uv", uv_layer.name if uv_layer else None, len(uv_layer.data) if uv_layer else 0, flush=True)

    # Save the original 4096 PBR textures.
    images = [n.image for n in obj.active_material.node_tree.nodes
              if n.type == "TEX_IMAGE" and n.image is not None]
    diffuse = images[0]
    pbr = images[1] if len(images) > 1 else images[0]
    diffuse.filepath_raw = str(OUT / "texture_diffuse.png")
    diffuse.file_format = "PNG"
    diffuse.save()
    pbr.filepath_raw = str(OUT / "texture_pbr.png")
    pbr.file_format = "PNG"
    pbr.save()
    print("textures", diffuse.size[:], pbr.size[:], flush=True)

    # Sample diffuse texture for automatic parts.
    w, h = diffuse.size
    px = np.empty(w * h * 4, dtype=np.float32)
    diffuse.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)
    vco = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", vco)
    vco = vco.reshape(-1, 3)
    parts = []
    for poly in me.polygons:
        u = v = 0.0
        for li in poly.loop_indices:
            u += uv_layer.data[li].uv[0]
            v += uv_layer.data[li].uv[1]
        u /= poly.loop_total
        v /= poly.loop_total
        x = int(np.clip(u, 0, 0.999) * (w - 1))
        y = int(np.clip(v, 0, 0.999) * (h - 1))
        rgb = px[y, x, :3]
        c = vco[list(poly.vertices)].mean(axis=0)
        parts.append(classify_face(float(c[2]), float(c[0]), float(c[1]), rgb))
    parts = np.asarray(parts, dtype=np.uint8)

    # MPFB weights by height; hair/headband/ear fins follow head.
    weights = {b: np.zeros(len(vco), dtype=np.float32)
               for b in ("head", "neck02", "neck03", "spine01", "neck01")}
    for i, (x, y, z) in enumerate(vco):
        if z >= 1.49:
            weights["head"][i] = 1.0
        elif z >= 1.39:
            t = (z - 1.39) / 0.10
            weights["head"][i] = t
            weights["neck03"][i] = 1.0 - t
        elif z >= 1.32:
            t = (z - 1.32) / 0.07
            weights["neck03"][i] = t
            weights["neck02"][i] = 1.0 - t
        elif z >= 1.26:
            t = (z - 1.26) / 0.06
            weights["neck02"][i] = t
            weights["neck01"][i] = 1.0 - t
        else:
            weights["spine01"][i] = 1.0

    # 7D shape keys: jaw/smile are geometric; blink is an eyelid-region
    # approximation and should be shader/texture-assisted in production.
    eye_l = np.array([0.041, -0.10, 1.528])
    eye_r = np.array([-0.041, -0.10, 1.528])
    mouth = np.array([0.0, -0.10, 1.477])
    deltas = {k: np.zeros_like(vco) for k in ("blink_l", "blink_r", "jaw_open", "smile")}
    for i, p in enumerate(vco):
        # blink: compress the eyelid skin around each eye centre
        for name, c in (("blink_l", eye_l), ("blink_r", eye_r)):
            d = np.linalg.norm(p - c)
            if d < 0.035:
                w = (1.0 - d / 0.035) ** 2
                deltas[name][i, 2] = -0.006 * w
        # jaw: lower face/chin down
        if p[1] < 0.0 and 1.40 < p[2] < 1.50 and abs(p[0]) < 0.10:
            w = np.clip((1.50 - p[2]) / 0.10, 0, 1) * np.clip((0.10 - abs(p[0])) / 0.10, 0, 1)
            deltas["jaw_open"][i, 2] = -0.012 * w
            deltas["jaw_open"][i, 1] = 0.004 * w
        # smile: mouth corners/cheeks up
        if p[1] < 0.0 and abs(p[2] - 1.48) < 0.055 and abs(p[0]) < 0.09:
            w = np.exp(-((abs(p[0]) - 0.03) / 0.035) ** 2) * np.exp(-((p[2] - 1.48) / 0.035) ** 2)
            deltas["smile"][i, 2] = 0.005 * w

    # Split vertices at UV seams so the per-vertex runtime UVs are seam-safe.
    # This duplicates only vertices whose incident loops disagree on UV.
    old_nv = len(vco)
    new_verts = []
    new_uv = []
    new_weights = {b: [] for b in weights}
    new_deltas = {k: [] for k in deltas}
    key_to_new = {}
    new_faces = []
    for poly in me.polygons:
        tri = []
        for li in poly.loop_indices:
            vi = int(me.loops[li].vertex_index)
            u, v = uv_layer.data[li].uv
            key = (vi, round(float(u), 7), round(float(v), 7))
            ni = key_to_new.get(key)
            if ni is None:
                ni = len(new_verts)
                key_to_new[key] = ni
                new_verts.append(vco[vi])
                new_uv.append([float(u), float(v)])
                for b in weights:
                    new_weights[b].append(weights[b][vi])
                for k in deltas:
                    new_deltas[k].append(deltas[k][vi])
            tri.append(ni)
        new_faces.append(tri)
    nv = len(new_verts)
    nf = len(new_faces)
    vco = np.asarray(new_verts, dtype=np.float32)
    faces = np.asarray(new_faces, dtype=np.int64)
    uv_v = np.asarray(new_uv, dtype=np.float32)
    weights = {b: np.asarray(v, dtype=np.float32) for b, v in new_weights.items()}
    deltas = {k: np.asarray(v, dtype=np.float32) for k, v in new_deltas.items()}
    print("seam split", nv, "verts", nf, "faces", flush=True)

    # ----------------------------------------------------------------------
    # --- Eye symmetry overlay ------------------------------------------------
    # The source atlas bakes eyes into a shared face/hair UV layout, so a raw
    # texture mirror corrupts hair.  Instead mirror the better left-eye faces
    # (bright/cyan eye texels only) as a geometry+UV overlay on the right.
    eye_l = np.array([0.041, -0.10, 1.528])
    eye_r = np.array([-0.041, -0.10, 1.528])

    def _face_rgb(fi):
        u = uv_v[faces[fi]].mean(axis=0)
        x = int(np.clip(u[0], 0, 0.999) * (w - 1))
        y = int(np.clip(u[1], 0, 0.999) * (h - 1))
        return px[h - 1 - y, x, :3]

    def _eye_faces(c, bbox):
        out = []
        u0, u1, v0, v1 = bbox
        for fi, tri in enumerate(faces):
            u = uv_v[tri].mean(axis=0)
            if not (u0 - 0.003 < u[0] < u1 + 0.003 and v0 - 0.003 < u[1] < v1 + 0.003):
                continue
            r, g, b = _face_rgb(fi)
            lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
            if lum > 0.40 or (b > r * 1.15 and g > r * 1.05 and lum > 0.36):
                out.append(fi)
        return out

    left_faces = _eye_faces(eye_l, (0.1320, 0.1662, 0.1856, 0.2265))
    right_faces = _eye_faces(eye_r, (0.0206, 0.0526, 0.7487, 0.7847))
    print("eye candidates", len(left_faces), len(right_faces), flush=True)
    if left_faces and right_faces:
        faces_all = faces.copy()
        parts_all = parts.copy()
        luv = uv_v[faces_all[np.asarray(left_faces)]].reshape(-1, 2)
        lu0, lv0 = luv.min(axis=0)
        lu1, lv1 = luv.max(axis=0)
        ruv = uv_v[faces_all[np.asarray(right_faces)]].reshape(-1, 2)
        ru0, rv0 = ruv.min(axis=0)
        ru1, rv1 = ruv.max(axis=0)
        rverts = np.unique(faces_all[np.asarray(right_faces, dtype=np.int64)])
        keep = np.ones(len(faces_all), dtype=bool)
        keep[np.asarray(right_faces, dtype=np.int64)] = False
        face_remap = -np.ones(len(faces_all), dtype=np.int64)
        face_remap[keep] = np.arange(int(keep.sum()))
        faces = faces_all[keep]
        parts = parts_all[keep]
        # Duplicate left-eye faces, mirror x, map UVs to mirrored left island.
        lverts = np.unique(faces_all[np.asarray(left_faces, dtype=np.int64)])
        vmap = {}
        extra_v, extra_uv = [], []
        extra_w = {b: [] for b in weights}
        extra_d = {k: [] for k in deltas}
        for vi in lverts:
            vmap[int(vi)] = len(vco) + len(extra_v)
            q = vco[vi].copy()
            q[0] = -q[0]
            q[1] -= 0.0004
            extra_v.append(q)
            u, v = uv_v[vi]
            extra_uv.append([lu0 + (lu1 - u), v])
            for b in weights:
                extra_w[b].append(weights[b][vi])
            for k in deltas:
                extra_d[k].append(deltas[k][vi])
        extra_faces = []
        for fi in left_faces:
            extra_faces.append([vmap[int(vi)] for vi in faces_all[fi]])
        n_old = len(vco)
        vco = np.concatenate([vco, np.asarray(extra_v, dtype=vco.dtype)])
        uv_v = np.concatenate([uv_v, np.asarray(extra_uv, dtype=uv_v.dtype)])
        faces = np.concatenate([faces, np.asarray(extra_faces, dtype=faces.dtype)])
        parts = np.concatenate([parts, parts_all[np.asarray(left_faces, dtype=np.int64)]])
        for b in weights:
            weights[b] = np.concatenate([weights[b], np.asarray(extra_w[b], dtype=weights[b].dtype)])
        for k in deltas:
            deltas[k] = np.concatenate([deltas[k], np.asarray(extra_d[k], dtype=deltas[k].dtype)])
        # Right overlay uses blink_r from the mirrored left eye.
        deltas["blink_l"][n_old:] = 0.0
        deltas["blink_r"][n_old:] = np.asarray(extra_d["blink_l"], dtype=deltas["blink_r"].dtype)
        used = np.unique(faces)
        remap2 = -np.ones(len(vco), dtype=np.int64)
        remap2[used] = np.arange(len(used))
        vco = vco[used]
        uv_v = uv_v[used]
        for b in weights:
            weights[b] = weights[b][used]
        for k in deltas:
            deltas[k] = deltas[k][used]
        faces = remap2[faces]
        eye_info = {
            "method": "geometry+UV overlay: mirrored bright/cyan left-eye faces; texture atlas unchanged",
            "left_faces": int(len(left_faces)),
            "right_faces_replaced": int(len(right_faces)),
            "geometry_rebuilt": True,
            "blink_mapping": "right overlay uses mirrored left blink as blink_r; eyelid texture remains",
        }
    else:
        eye_info = {"method": "no eye faces found", "geometry_rebuilt": False}
    nf = len(faces)
    nv = len(vco)
    save_mesh(OUT / "mesh.npz", vco, faces, uv_v, parts, weights)
    save_rig(OUT / "rig.json", json.loads((ROOT / "data" / "base_family" / "rig_mpfb.json").read_text()))
    save_parts(OUT / "parts.json")
    control7 = np.zeros((7, nv, 3), dtype=np.float32)
    for j, k in enumerate(("blink_l", "blink_r", "jaw_open", "smile"), start=3):
        control7[j] = deltas[k]
    np.savez(OUT / "blendshapes.npz",
             names=np.asarray(["blink_l", "blink_r", "jaw_open", "smile"], dtype=str),
             blink_l=deltas["blink_l"].astype(np.float32),
             blink_r=deltas["blink_r"].astype(np.float32),
             jaw_open=deltas["jaw_open"].astype(np.float32),
             smile=deltas["smile"].astype(np.float32),
             control7=control7,
             control7_names=np.asarray(["head_yaw", "head_pitch", "head_roll",
                                         "eye_blink_l", "eye_blink_r", "mouth_open", "mouth_smile"], dtype=str))

    # Simple textured render material.
    mat = bpy.data.materials.new("MingyueHiTem3D")
    mat.use_nodes = True
    nt = mat.node_tree
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = diffuse
    bsdf = nt.nodes.get("Principled BSDF")
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.72
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    for poly in obj.data.polygons:
        poly.material_index = 0
        poly.use_smooth = True

    # Camera/lights.
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.render.resolution_x = scene.render.resolution_y = 512
    if scene.world is None:
        scene.world = bpy.data.worlds.new("HiTemWorld")
    scene.world.color = (0.42, 0.42, 0.44)
    cam_data = bpy.data.cameras.new("HiTemCam")
    cam = bpy.data.objects.new("HiTemCam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    target = Vector((0.0, 0.0, 1.48))
    for name, loc, energy, size in (("K", (-1.8, -2.2, 2.6), 260, 2.5),
                                    ("F", (2.2, -1.8, 1.9), 120, 3.0),
                                    ("R", (0.5, 2.0, 2.8), 180, 2.0)):
        ld = bpy.data.lights.new("Hi" + name, type="AREA")
        ld.energy = energy
        ld.size = size
        lo = bpy.data.objects.new("Hi" + name, ld)
        scene.collection.objects.link(lo)
        lo.location = loc
        lo.rotation_euler = (target - lo.location).to_track_quat("-Z", "Y").to_euler()
    cam_data.lens = 50
    cam_data.sensor_width = 14.0
    pivot = Vector((0.0, -0.0415, 1.3495))

    def render(name, yaw):
        a = math.radians(yaw)
        # Camera orbits in front of the h3_vita head; the crop stays in place.
        loc = target + Vector((math.sin(a) * 1.6, -math.cos(a) * 1.6, 0.0))
        cam.location = loc
        cam.rotation_euler = (target - loc).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = str(RUNS / name)
        bpy.ops.render.render(write_still=True)

    for yaw in (0, 30, -30, 45, 90):
        render(f"hitem3d_textured_yaw_{yaw:+03d}.png".replace("+", "p").replace("-", "m"), yaw)

    meta = {
        "version": "hitem3d-head-v1",
        "head_id": "head_anime_mingyue_hitem3d",
        "status": "prototype",
        "source": "tmp/rh_3d/hitem3d/model.glb",
        "source_sha256": SOURCE_SHA,
        "provenance": {
            "app_id": "2032307627018948609",
            "workflow_id": "2032024113782464513",
            "input": "tmp/rh_3d/turnaround/front.png",
            "points_cost": 989.23,
            "render_views": "tmp/rh_3d/hitem3d/views_std",
        },
        "chosen_crop": "head/shoulders from full-body HiTem3D GLB",
        "source_counts": {"verts": 1032851, "faces": 1996708},
        "num_verts": int(nv),
        "num_faces": int(nf),
        "bbox_min": vco.min(0).tolist(),
        "bbox_max": vco.max(0).tolist(),
        "scale": float(SCALE),
        "crop_z": CROP_Z,
        "target_faces": TARGET_FACES,
        "uv": {"layer": uv_layer.name, "loops": int(len(uv_layer.data)),
               "range": [float(uv_v.min()), float(uv_v.max())],
               "per_vertex_seam_safe": True,
               "seam_vertices_added": int(nv - old_nv)},
        "textures": {"diffuse": "texture_diffuse.png", "pbr": "texture_pbr.png",
                     "size": list(diffuse.size[:])},
        "parts_version": "parts-v1",
        "part_ids": [int(x) for x in sorted(set(int(v) for v in parts))],
        "rig": "shared MPFB rig; weights head/neck01/02/03/spine01",
        "eye_symmetry": eye_info,
        "eye_symmetry": eye_info,
        "control7": {"names": ["head_yaw", "head_pitch", "head_roll", "eye_blink_l",
                               "eye_blink_r", "mouth_open", "mouth_smile"],
                     "status": "jaw_open/smile geometric; blink approximate eyelid deformation; shader/texture-assisted eyes recommended"},
        "limitations": [
            "single static textured GLB; no authored eyelids/eyeballs",
            "blink shape keys compress eyelid skin; texture eyes remain open unless shader-painted",
            "parts are automatic UV-colour/height classification, not a hand-authored segmentation",
            "head/shoulders crop only; full body retained in source GLB for later",
        ],
        "renders": sorted(p.name for p in RUNS.glob("*.png")),
    }
    meta["hash"] = sha256_file(OUT / "mesh.npz")
    meta["files"] = {n: sha256_file(OUT / n) for n in
                     ("mesh.npz", "rig.json", "parts.json", "blendshapes.npz",
                      "texture_diffuse.png", "texture_pbr.png")}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("exported", OUT, "faces", nf, "verts", nv, flush=True)
    print("textures", diffuse.size[:], "renders", RUNS, flush=True)


if __name__ == "__main__":
    main()
