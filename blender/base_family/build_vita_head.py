"""Preview Vita head = Face surface + Body skin head/neck (closed skull)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT = ROOT / "runs" / "base_family" / "vita_head2"
OUT.mkdir(parents=True, exist_ok=True)


def world_arrays(obj):
    me = obj.data
    n = len(me.vertices)
    co = np.empty(n * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    mw = np.array(obj.matrix_world)
    co = co @ mw[:3, :3].T + mw[:3, 3]
    uv_layer = me.uv_layers.active
    uv = np.zeros((n, 2))
    cnt = np.zeros(n)
    for poly in me.polygons:
        for li in poly.loop_indices:
            vi = me.loops[li].vertex_index
            uv[vi] += np.array(uv_layer.data[li].uv)
            cnt[vi] += 1
    uv[cnt > 0] /= cnt[cnt > 0, None]
    faces = np.array([list(p.vertices) for p in me.polygons], dtype=np.int64)
    mats = np.array([p.material_index for p in me.polygons], dtype=np.int32)
    return co, faces, uv, mats


bpy.ops.import_scene.gltf(filepath=str(ROOT / "tmp" / "Vita.glb"))
bpy.context.view_layer.update()
face = bpy.data.objects["Face"]
body = bpy.data.objects["Body"]
mat_names = [m.name for m in face.data.materials]
fco, ffaces, fuv, fmats = world_arrays(face)
bco, bfaces, buv, bmats = world_arrays(body)

# Body skin head/neck: material 0, all vertices above the neck, |x|<0.13.
skin_idx = [i for i, m in enumerate(body.data.materials) if "SKIN" in m.name][0]
keep_face = []
for p, mi in zip(bfaces, bmats):
    if mi != skin_idx:
        continue
    pv = bco[p]
    if pv[:, 2].min() >= 1.455 and np.abs(pv[:, 0]).max() < 0.14:
        keep_face.append(p)
keep_face = np.asarray(keep_face, dtype=np.int64)
used = np.unique(keep_face)
remap = -np.ones(len(bco), dtype=np.int64)
remap[used] = np.arange(len(used))
bco2 = bco[used]
buv2 = buv[used]
bfaces2 = remap[keep_face]
print("body head", len(bco2), len(bfaces2), bco2.min(0), bco2.max(0))

# Smooth the low-poly body skull with a subdivision surface before merging.
bme = bpy.data.meshes.new("BodyHead")
bme.from_pydata(bco2.tolist(), [], bfaces2.tolist())
bme.update()
buvl = bme.uv_layers.new(name="UVMap")
buvl.data.foreach_set("uv", buv2[bfaces2.reshape(-1)].astype(np.float32).reshape(-1))
bobj = bpy.data.objects.new("BodyHead", bme)
bpy.context.scene.collection.objects.link(bobj)
bme.materials.append(body.data.materials[skin_idx])
mod = bobj.modifiers.new("sub", "SUBSURF")
mod.levels = 2
mod.render_levels = 2
bpy.context.view_layer.update()
dg = bpy.context.evaluated_depsgraph_get()
ev = bobj.evaluated_get(dg)
em = ev.to_mesh()
try:
    bco2 = np.empty(len(em.vertices) * 3)
    em.vertices.foreach_get("co", bco2)
    bco2 = bco2.reshape(-1, 3)
    tri = []
    for p in em.polygons:
        idx = list(p.vertices)
        for k in range(1, len(idx) - 1):
            tri.append([idx[0], idx[k], idx[k + 1]])
    bfaces2 = np.asarray(tri, dtype=np.int64)
    euv = em.uv_layers.active
    buv2 = np.zeros((len(em.vertices), 2))
    bcnt = np.zeros(len(em.vertices))
    for poly in em.polygons:
        for li in poly.loop_indices:
            vi = em.loops[li].vertex_index
            buv2[vi] += np.array(euv.data[li].uv)
            bcnt[vi] += 1
    buv2[bcnt > 0] /= bcnt[bcnt > 0, None]
finally:
    ev.to_mesh_clear()
print("body head subdiv", len(bco2), len(bfaces2), flush=True)
bpy.data.objects.remove(bobj, do_unlink=True)

# Merge Face + body skin head.
n_face = len(fco)
verts = np.concatenate([fco, bco2])
uvs = np.concatenate([fuv, buv2])
faces = np.concatenate([ffaces, bfaces2 + n_face])
mats = np.concatenate([fmats, np.full(len(bfaces2), len(face.data.materials))])

# 180 turn, scale 0.92, centre to MPFB.
C0 = np.array([0.0, 0.035, 1.550])
s = 0.92
rz = np.array([[-1.0, 0, 0], [0, -1.0, 0], [0, 0, 1.0]])
verts = (verts - C0) @ rz.T * s + C0 + np.array([0.0, -0.080, 0.0])

# Neck tube in final NRU space (under the chin, not rotated with the head).
seg, nrings = 48, 6
z0, z1 = 1.360, 1.475
r0, r1 = (0.038, 0.034), (0.045, 0.040)
cy = -0.015
nstart = len(verts)
neck_v, neck_uv = [], []
for i in range(nrings + 1):
    t = i / nrings
    z = z0 + (z1 - z0) * t
    rx = r0[0] + (r1[0] - r0[0]) * t
    ry = r0[1] + (r1[1] - r0[1]) * t
    for j in range(seg + 1):
        a = 2 * math.pi * (j % seg) / seg
        neck_v.append([rx * math.cos(a), cy + ry * math.sin(a), z])
        neck_uv.append([j / seg, t])
neck_f = []
for i in range(nrings):
    r0i = nstart + i * (seg + 1)
    r1i = r0i + seg + 1
    for j in range(seg):
        neck_f.append((r0i + j, r0i + j + 1, r1i + j + 1))
        neck_f.append((r0i + j, r1i + j + 1, r1i + j))
bc = nstart + len(neck_v)
neck_v.append([0.0, cy, z0])
neck_uv.append([0.5, 0.5])
for j in range(seg):
    neck_f.append((bc, nstart + j + 1, nstart + j))
verts = np.concatenate([verts, np.asarray(neck_v)])
uvs = np.concatenate([uvs, np.asarray(neck_uv)])
faces = np.concatenate([faces, np.asarray(neck_f)])
mats = np.concatenate([mats, np.full(len(neck_f), len(face.data.materials))])

me2 = bpy.data.meshes.new("VitaHead2")
me2.from_pydata(verts.tolist(), [], faces.tolist())
me2.update()
uv2 = me2.uv_layers.new(name="UVMap")
uv2.data.foreach_set("uv", uvs[faces.reshape(-1)].astype(np.float32).reshape(-1))
obj = bpy.data.objects.new("VitaHead2", me2)
bpy.context.scene.collection.objects.link(obj)
for m in face.data.materials:
    me2.materials.append(m)
skin_plain = bpy.data.materials.new("Vita_SkinNeutral")
skin_plain.use_nodes = True
sbsdf = skin_plain.node_tree.nodes.get("Principled BSDF")
sbsdf.inputs["Base Color"].default_value = (0.94, 0.81, 0.77, 1.0)
sbsdf.inputs["Roughness"].default_value = 0.78
me2.materials.append(skin_plain)
skin_slot = len(me2.materials) - 1
face_skin_idx = next((i for i, m in enumerate(me2.materials) if "Face_00_SKIN" in m.name), None)
extra_idx0 = next((i for i, m in enumerate(me2.materials) if "EyeExtra" in m.name), None)
for p, mi in zip(me2.polygons, mats):
    mi = int(mi)
    if mi >= len(face.data.materials):  # body head / neck
        mi = skin_slot
    elif face_skin_idx is not None and mi == face_skin_idx:
        mi = skin_slot
    elif extra_idx0 is not None and mi == extra_idx0:
        mi = skin_slot
    p.material_index = mi
    p.use_smooth = True
me2.validate()

# Neutralize identity colours: desaturate the iris texture and remove the
# cyan face markings (EyeExtra) by assigning the face-skin material.
iris_idx = next((i for i, m in enumerate(me2.materials) if "EyeIris" in m.name), None)
if iris_idx is not None:
    mat = me2.materials[iris_idx]
    if mat.use_nodes:
        nt = mat.node_tree
        tex = next((n for n in nt.nodes if n.type == "TEX_IMAGE"), None)
        if tex is not None:
            hs = nt.nodes.new("ShaderNodeHueSaturation")
            hs.inputs["Saturation"].default_value = 0.05
            hs.inputs["Value"].default_value = 0.90
            for link in list(nt.links):
                if link.from_node == tex:
                    to_socket = link.to_socket
                    nt.links.remove(link)
                    nt.links.new(tex.outputs["Color"], hs.inputs["Color"])
                    mix = nt.nodes.new("ShaderNodeMixRGB")
                    mix.blend_type = "MULTIPLY"
                    mix.inputs[2].default_value = (0.35, 0.60, 1.0, 1.0)
                    nt.links.new(hs.outputs["Color"], mix.inputs[1])
                    nt.links.new(mix.outputs["Color"], to_socket)
                    break

me2.update()

# Shape keys.
basis = np.empty(len(face.data.vertices) * 3)
face.data.shape_keys.key_blocks["Basis"].data.foreach_get("co", basis)
basis = basis.reshape(-1, 3)
deltas = {}
for name, idx in (("blink_l", 14), ("blink_r", 13), ("jaw_open", 29), ("smile", 21)):
    key = face.data.shape_keys.key_blocks[f"target_{idx}"]
    arr = np.empty(len(face.data.vertices) * 3)
    key.data.foreach_get("co", arr)
    d = arr.reshape(-1, 3) - basis
    d = d @ (rz.T * s).T
    full = np.zeros((len(verts), 3))
    full[:n_face] = d
    deltas[name] = full.astype(np.float32)
obj.shape_key_add(name="Basis", from_mix=False)
for name, d in deltas.items():
    key = obj.shape_key_add(name=name, from_mix=False)
    key.data.foreach_set("co", (verts + d).astype(np.float32).reshape(-1))

# Remove imported objects.
for o in list(bpy.data.objects):
    if o is not obj:
        bpy.data.objects.remove(o, do_unlink=True)

# Scene/camera/lights.
scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE_NEXT"
scene.render.resolution_x = scene.render.resolution_y = 512
scene.render.resolution_percentage = 100
scene.world.color = (0.42, 0.42, 0.44)
cam_data = bpy.data.cameras.new("VCam")
cam = bpy.data.objects.new("VCam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam
cam_data.lens = 50
cam_data.sensor_width = 8.0
for name, loc, energy, size in (("K", (-1.8, -2.2, 2.6), 220, 2.5),
                                ("F", (2.2, -1.8, 1.9), 100, 3.0),
                                ("R", (0.5, 2.0, 2.8), 160, 2.0)):
    ld = bpy.data.lights.new("V" + name, type="AREA")
    ld.energy = energy
    ld.size = size
    lo = bpy.data.objects.new("V" + name, ld)
    scene.collection.objects.link(lo)
    lo.location = loc
    lo.rotation_euler = (Vector((0, 0, 1.55)) - lo.location).to_track_quat("-Z", "Y").to_euler()

target = Vector((0.0, 0.0, 1.550))
def render(az, path):
    a = math.radians(az)
    loc = target + Vector((math.sin(a) * 2.2, -math.cos(a) * 2.2, 0.0))
    cam.location = loc
    cam.rotation_euler = (target - loc).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)

for az in (0, 30, 60, 90):
    render(az, OUT / f"vita_neutral_{az:03d}.png")
for name in ("blink_l", "blink_r", "jaw_open", "smile"):
    for key in obj.data.shape_keys.key_blocks:
        key.value = 1.0 if key.name == name else 0.0
    bpy.context.view_layer.update()
    render(25, OUT / f"vita_expr_{name}.png")
for key in obj.data.shape_keys.key_blocks:
    key.value = 0.0

# --- export Base Family branch -------------------------------------------------
from nru.base.export import save_mesh, save_blendshapes, save_rig, save_parts, save_meta
import json as _json

# Parts per face from material + position.
fcenter = verts[faces].mean(axis=1)
part = np.full(len(faces), 2, dtype=np.uint8)
for i, (mi, c) in enumerate(zip(mats, fcenter)):
    name = mat_names[mi] if mi < len(mat_names) else "skin"
    x, y, z = float(c[0]), float(c[1]), float(c[2])
    if "FaceMouth" in name:
        part[i] = 12
    elif "EyeWhite" in name:
        part[i] = 6 if x > 0 else 8
    elif "EyeIris" in name or "EyeHighlight" in name:
        part[i] = 7 if x > 0 else 9
    elif "FaceBrow" in name:
        part[i] = 10 if x > 0 else 11
    elif "FaceEyeline" in name or "FaceEyelash" in name or "EyeExtra" in name:
        part[i] = 2
    elif "Face_00_SKIN" in name:
        if z > 1.60:
            part[i] = 3
        elif abs(x) > 0.085 and 1.48 < z < 1.60:
            part[i] = 4 if x > 0 else 5
        else:
            part[i] = 2
    else:  # body skull / neck skin
        part[i] = 1 if z < 1.47 else 3

# Weights in MPFB bone names.
N = len(verts)
weights = {b: np.zeros(N) for b in ("head", "neck02", "neck03", "eye.L", "eye.R", "jaw")}
face_n = int(n_face)
body_n = int(len(bco2))
neck_start = face_n + body_n
# Face: head by default; eye materials to eye bones.
weights["head"][:face_n] = 1.0
for i, (mi, f) in enumerate(zip(mats, faces)):
    if mi >= len(mat_names):
        continue
    name = mat_names[mi]
    if any(k in name for k in ("EyeWhite", "EyeIris", "EyeHighlight")):
        for vi in f:
            if vi < face_n:
                weights["head"][vi] = 0.0
                weights["eye.L" if verts[vi, 0] > 0 else "eye.R"][vi] = 1.0
# Body skull: head.
weights["head"][face_n:neck_start] = 1.0
# Neck: blend neck02/neck03/head by z.
for vi in range(neck_start, N):
    z = verts[vi, 2]
    h = np.clip((z - 1.440) / 0.030, 0.0, 1.0)
    n3 = np.clip((z - 1.385) / 0.055, 0.0, 1.0) * (1.0 - h)
    n2 = (1.0 - np.clip((z - 1.385) / 0.055, 0.0, 1.0)) * (1.0 - h)
    weights["head"][vi] = h
    weights["neck03"][vi] = n3
    weights["neck02"][vi] = n2

rig = _json.loads((ROOT / "data" / "base_family" / "rig_mpfb.json").read_text(encoding="utf-8"))
out_dir = ROOT / "data" / "base_family" / "head_anime_vita"
out_dir.mkdir(parents=True, exist_ok=True)
save_mesh(out_dir / "mesh.npz", verts, faces, uvs, part, weights)
control7 = np.zeros((7, N, 3), dtype=np.float32)
for i, k in enumerate(("blink_l", "blink_r", "jaw_open", "smile"), start=3):
    control7[i] = deltas[k]
save_blendshapes(out_dir / "blendshapes.npz", deltas, control7)
save_rig(out_dir / "rig.json", rig)
save_parts(out_dir / "parts.json")
meta = save_meta(
    out_dir / "meta.json", head_id="head_anime_vita", out_dir=out_dir,
    source="Vita.vrm / Vita.glb (VRoid Studio 0.8.1, UniGLTF-1.24)",
    license="CC0 (VRM meta: licenseName=CC0, allowedUserName=Everyone, commercialUssageName=Allow)",
    bbox_min=verts.min(axis=0), bbox_max=verts.max(axis=0),
    num_verts=N, num_faces=len(faces),
    blendshape_names=list(deltas), control7=control7,
    extra={
        "branch": "head_anime",
        "variant": "vita",
        "asset_title": "Vita",
        "source_url": "tmp/Vita.vrm (local, verified CC0)",
        "source_sha256": "f2bf78f28a24e2f75f5ca0b6c3b646654c394e4b03592dfaa0d0633ef0972b4d",
        "source_glb_sha256": "f2bf78f28a24e2f75f5ca0b6c3b646654c394e4b03592dfaa0d0633ef0972b4d",
        "license_name": "CC0",
        "license_meta": {"allowedUserName": "Everyone", "commercialUssageName": "Allow",
                         "violentUssageName": "Allow", "sexualUssageName": "Allow"},
        "face_verts": face_n,
        "body_head_verts": body_n,
        "neck_verts": int(N - neck_start),
        "shape_targets": {"blink_l": "Fcl_EYE_Close_L (target 14)",
                          "blink_r": "Fcl_EYE_Close_R (target 13)",
                          "jaw_open": "Fcl_MTH_A (target 29)",
                          "smile": "Fcl_MTH_Up (target 21)"},
        "retarget_map": {"head": "head", "neck": "neck03", "eye.L": "eye.L",
                         "eye.R": "eye.R", "note": "weights are authored directly in MPFB bone names"},
        "neck_attachment": {"ring_z_m": [1.360, 1.475],
                            "radii_m": [[0.038, 0.034], [0.045, 0.040]],
                            "seam_note": "neck tube overlaps MPFB body neck; B collar/hair hides it"},
        "material_note": "render materials are not part of the asset; source CC0 textures retained for preview only",
    },
)
print("exported", out_dir, meta["hash"], flush=True)

# b1_closeup renders for the required validation set.
for az in (0, 30, 60, 90):
    a = math.radians(az)
    loc = target + Vector((math.sin(a) * 2.2, -math.cos(a) * 2.2, 0.0))
    cam.location = loc
    cam.rotation_euler = (target - loc).to_track_quat("-Z", "Y").to_euler()
    cam.data.sensor_width = 9.5
    cam.data.shift_y = -0.18
    scene.render.filepath = str(OUT / f"vita_b1_{az:03d}.png")
    bpy.ops.render.render(write_still=True)
# b1 expressions at 25 degrees
a = math.radians(25)
loc = target + Vector((math.sin(a) * 2.2, -math.cos(a) * 2.2, 0.0))
cam.location = loc
cam.rotation_euler = (target - loc).to_track_quat("-Z", "Y").to_euler()
for name in ("blink_l", "blink_r", "jaw_open", "smile"):
    for key in obj.data.shape_keys.key_blocks:
        key.value = 1.0 if key.name == name else 0.0
    bpy.context.view_layer.update()
    scene.render.filepath = str(OUT / f"vita_b1_expr_{name}.png")
    bpy.ops.render.render(write_still=True)
for key in obj.data.shape_keys.key_blocks:
    key.value = 0.0
cam.data.shift_y = 0.0
cam.data.sensor_width = 8.0

np.savez(OUT / "vita_head_arrays.npz",
         verts=verts.astype(np.float32), faces=faces.astype(np.int32),
         uvs=uvs.astype(np.float32), material=mats.astype(np.int32),
         face_count=np.asarray(n_face),
         **{f"delta_{k}": v for k, v in deltas.items()})
# Publish the official view directory used by the report.
import shutil
views = ROOT / "runs" / "base_family" / "head_anime_vita" / "views"
views.mkdir(parents=True, exist_ok=True)
for src in OUT.glob("vita_*.png"):
    shutil.copyfile(src, views / src.name)
print("wrote", OUT, "->", views)
