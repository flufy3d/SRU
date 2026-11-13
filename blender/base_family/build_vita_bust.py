"""Build the optional Vita upper-body bust (CLDA base asset).

The bust is extracted from the CC0 Vita Body skin in the same final head space
as ``head_anime_vita``.  It is a separate base asset, not a residual card or a
patch.  The Vita head asset is only read (never written).

Run:
  blender -b -P blender/base_family/build_vita_bust.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
import bmesh
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "blender", ROOT / "blender" / "base_family"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from nru.base.bust import save_bust  # noqa: E402
from nru.base.export import PAYLOAD_FILES, aggregate_hash  # noqa: E402

DATA = ROOT / "data" / "base_family"
HEAD_DIR = DATA / "head_anime_vita"
OUT_DIR = DATA / "body_anime_vita_bust"
RUNS = ROOT / "runs" / "base_family" / "body_anime_vita_bust" / "views"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RUNS.mkdir(parents=True, exist_ok=True)

SOURCE_SHA = "f2bf78f28a24e2f75f5ca0b6c3b646654c394e4b03592dfaa0d0633ef0972b4d"
HEAD_HASH = "a437f4e0aa2fd8fd6096b99bd248df327efa93f4201d742c7061596f8bedc628"
Z_MIN, Z_MAX, X_MAX = 1.270, 1.475, 0.175
WELD = 1e-6
# Same transform as build_vita_head.py.
C0 = np.array([0.0, 0.035, 1.550])
SCALE = 0.92
RZ = np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
OFFSET = np.array([0.0, -0.080, 0.0])


def world_arrays(obj):
    me = obj.data
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    mw = np.array(obj.matrix_world)
    co = co @ mw[:3, :3].T + mw[:3, 3]
    faces = np.array([list(p.vertices) for p in me.polygons], dtype=np.int64)
    mats = np.array([p.material_index for p in me.polygons], dtype=np.int32)
    uv_layer = me.uv_layers.active
    uv = np.zeros((len(co), 2))
    cnt = np.zeros(len(co))
    for poly in me.polygons:
        for li in poly.loop_indices:
            vi = me.loops[li].vertex_index
            uv[vi] += np.array(uv_layer.data[li].uv)
            cnt[vi] += 1
    uv[cnt > 0] /= cnt[cnt > 0, None]
    return co, faces, uv, mats


def boundary_loops(bm):
    edges = [e for e in bm.edges if e.is_boundary]
    adj = {}
    for e in edges:
        a, b = e.verts
        adj.setdefault(a, []).append((b, e))
        adj.setdefault(b, []).append((a, e))
    used = set()
    loops = []
    for e0 in edges:
        if e0 in used:
            continue
        a, b = e0.verts
        loop = [a, b]
        used.add(e0)
        cur = b
        while cur != loop[0]:
            nxt = None
            for nb, ee in adj.get(cur, []):
                if ee not in used:
                    nxt = (nb, ee)
                    break
            if nxt is None:
                break
            nb, ee = nxt
            used.add(ee)
            if nb == loop[0]:
                break
            loop.append(nb)
            cur = nb
        if len(loop) >= 3:
            loops.append(loop)
    return loops


def smoothstep(x, a, b):
    t = np.clip((float(x) - a) / (b - a), 0.0, 1.0)
    return float(t * t * (3.0 - 2.0 * t))


def bust_weights(v):
    n = len(v)
    w = {b: np.zeros(n, dtype=np.float32) for b in ("spine01", "neck01", "neck02", "neck03")}
    for i, (x, _, z) in enumerate(v):
        central = 1.0 - smoothstep(abs(float(x)), 0.055, 0.085)
        neck = central * smoothstep(float(z), 1.290, 1.400)
        if z <= 1.340:
            n1, n2, n3 = 1.0, 0.0, 0.0
        elif z < 1.390:
            u = smoothstep(float(z), 1.340, 1.390)
            n1, n2, n3 = 1.0 - u, u, 0.0
        else:
            u = smoothstep(float(z), 1.390, 1.450)
            n1, n2, n3 = 0.0, 1.0 - u, u
        w["spine01"][i] = 1.0 - neck
        w["neck01"][i] = neck * n1
        w["neck02"][i] = neck * n2
        w["neck03"][i] = neck * n3
    return w


def extract_bust():
    bpy.ops.import_scene.gltf(filepath=str(ROOT / "tmp" / "Vita.glb"))
    bpy.context.view_layer.update()
    body = bpy.data.objects["Body"]
    co, faces, uv, mats = world_arrays(body)
    co = (co - C0) @ RZ.T * SCALE + C0 + OFFSET
    skin_idx = next(i for i, m in enumerate(body.data.materials) if "Body_00_SKIN" in m.name)
    skin = mats == skin_idx
    used = np.unique(faces[skin])
    remap = -np.ones(len(co), dtype=np.int64)
    remap[used] = np.arange(len(used))
    v = co[used]
    f = remap[faces[skin]]
    uvs = uv[used]

    me = bpy.data.meshes.new("BustRaw")
    me.from_pydata(v.tolist(), [], f.tolist())
    me.update()
    uvl = me.uv_layers.new(name="UVMap")
    uvl.data.foreach_set("uv", uvs[f.reshape(-1)].astype(np.float32).reshape(-1))
    bm = bmesh.new()
    bm.from_mesh(me)
    # Merge duplicated VRM seam vertices; this makes the torso one clean shell.
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=WELD)
    for plane_co, plane_no in (((0, 0, Z_MIN), (0, 0, 1)),
                               ((0, 0, Z_MAX), (0, 0, 1)),
                               ((-X_MAX, 0, 0), (1, 0, 0)),
                               ((X_MAX, 0, 0), (1, 0, 0))):
        bmesh.ops.bisect_plane(
            bm, geom=list(bm.verts) + list(bm.edges) + list(bm.faces),
            plane_co=plane_co, plane_no=plane_no)
    del_faces = []
    for face in bm.faces:
        c = face.calc_center_median()
        if (c.z < Z_MIN - 1e-6 or c.z > Z_MAX + 1e-6
                or c.x < -X_MAX - 1e-6 or c.x > X_MAX + 1e-6):
            del_faces.append(face)
    bmesh.ops.delete(bm, geom=del_faces, context="FACES")
    loose = [vert for vert in bm.verts if not vert.link_faces]
    bmesh.ops.delete(bm, geom=loose, context="VERTS")

    loops = boundary_loops(bm)
    print("cut boundary loops", [len(loop) for loop in loops], flush=True)
    for loop in loops:
        center = bm.verts.new(sum((vert.co for vert in loop), Vector((0, 0, 0))) / len(loop))
        for i, a in enumerate(loop):
            b = loop[(i + 1) % len(loop)]
            try:
                bm.faces.new((a, b, center))
            except ValueError:
                pass
    bmesh.ops.triangulate(bm, faces=list(bm.faces))
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    if any(e.is_boundary for e in bm.edges):
        raise RuntimeError("bust has open boundary after fan caps")
    bm.to_mesh(me)
    bm.free()
    bpy.data.objects.remove(body, do_unlink=True)

    verts = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", verts)
    verts = verts.reshape(-1, 3).astype(np.float64)
    tris = []
    for p in me.polygons:
        ids = list(p.vertices)
        for k in range(1, len(ids) - 1):
            tris.append((ids[0], ids[k], ids[k + 1]))
    tris = np.asarray(tris, dtype=np.int64)
    uv_out = np.zeros((len(verts), 2))
    cnt = np.zeros(len(verts))
    uvl = me.uv_layers.active
    for p in me.polygons:
        for li in p.loop_indices:
            vi = me.loops[li].vertex_index
            uv_out[vi] += np.array(uvl.data[li].uv)
            cnt[vi] += 1
    uv_out[cnt > 0] /= cnt[cnt > 0, None]
    return verts, tris, uv_out


def make_material(name, color, roughness=0.78):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    return mat


def make_head_object():
    data = np.load(HEAD_DIR / "mesh.npz")
    verts, faces, uvs, part_id = data["verts"], data["faces"], data["uvs"], data["part_id"]
    me = bpy.data.meshes.new("Head")
    me.from_pydata(verts.tolist(), [], faces.tolist())
    me.update()
    uvl = me.uv_layers.new(name="UVMap")
    uvl.data.foreach_set("uv", uvs[faces.reshape(-1)].astype(np.float32).reshape(-1))
    obj = bpy.data.objects.new("Head", me)
    bpy.context.scene.collection.objects.link(obj)
    skin = make_material("NeutralSkin", (0.94, 0.81, 0.77), 0.78)
    white = make_material("EyeWhite", (0.95, 0.95, 0.95), 0.4)
    iris = make_material("Iris", (0.38, 0.45, 0.55), 0.35)
    mouth = make_material("Mouth", (0.35, 0.12, 0.12), 0.6)
    for mat in (skin, white, iris, mouth):
        me.materials.append(mat)
    for p, pid in zip(me.polygons, part_id):
        p.material_index = 1 if pid in (6, 8) else 2 if pid in (7, 9) else 3 if pid == 12 else 0
        p.use_smooth = True
    return obj, skin


def make_bust_object(verts, faces, uvs, skin):
    me = bpy.data.meshes.new("Bust")
    me.from_pydata(verts.tolist(), [], faces.tolist())
    me.update()
    uvl = me.uv_layers.new(name="UVMap")
    uvl.data.foreach_set("uv", uvs[faces.reshape(-1)].astype(np.float32).reshape(-1))
    obj = bpy.data.objects.new("Bust", me)
    bpy.context.scene.collection.objects.link(obj)
    me.materials.append(skin)
    for p in me.polygons:
        p.material_index = 0
        p.use_smooth = True
    return obj


def setup_scene():
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.render.resolution_x = scene.render.resolution_y = 512
    scene.render.resolution_percentage = 100
    scene.world.color = (0.42, 0.42, 0.44)
    cam_data = bpy.data.cameras.new("Cam")
    cam = bpy.data.objects.new("Cam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam_data.lens = 50
    cam_data.sensor_width = 14.0
    target = Vector((0.0, 0.0, 1.45))
    for name, loc, energy, size in (("K", (-1.8, -2.2, 2.6), 220, 2.5),
                                    ("F", (2.2, -1.8, 1.9), 100, 3.0),
                                    ("R", (0.5, 2.0, 2.8), 160, 2.0)):
        ld = bpy.data.lights.new("L" + name, type="AREA")
        ld.energy = energy
        ld.size = size
        lo = bpy.data.objects.new("L" + name, ld)
        scene.collection.objects.link(lo)
        lo.location = loc
        lo.rotation_euler = (target - lo.location).to_track_quat("-Z", "Y").to_euler()
    return scene, cam, target


def render_views(scene, cam, target):
    for az in (0, 45, 90):
        a = math.radians(az)
        loc = target + Vector((math.sin(a) * 1.9, -math.cos(a) * 1.9, 0.0))
        cam.location = loc
        cam.rotation_euler = (target - loc).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = str(RUNS / f"bust_head_{az:03d}.png")
        bpy.ops.render.render(write_still=True)
    # Neck seam closeup at a slight 3/4 angle.
    target2 = Vector((0.0, 0.0, 1.43))
    a = math.radians(20)
    loc = target2 + Vector((math.sin(a) * 0.9, -math.cos(a) * 0.9, 0.0))
    cam.location = loc
    cam.rotation_euler = (target2 - loc).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(RUNS / "bust_head_neck_020.png")
    bpy.ops.render.render(write_still=True)


def main():
    head_hash_before = aggregate_hash([HEAD_DIR / n for n in PAYLOAD_FILES])
    if head_hash_before != HEAD_HASH:
        raise RuntimeError(f"head hash changed before bust build: {head_hash_before}")

    verts, faces, uvs = extract_bust()
    weights = bust_weights(verts)
    part_id = np.ones(len(faces), dtype=np.uint8)

    head = np.load(HEAD_DIR / "mesh.npz")
    head_neck_verts = np.unique(head["faces"][head["part_id"] == 1])
    head_neck = head["verts"][head_neck_verts]
    top = verts[verts[:, 2] >= 1.44]
    if len(top) == 0:
        raise RuntimeError("bust has no neck top vertices")
    dist = np.linalg.norm(top[:, None, :] - head_neck[None, :, :], axis=2)
    nearest = dist.min(axis=1)
    neck_seam = {
        "head_ring_z_m": [1.36, 1.475],
        "bust_top_z_m": float(verts[:, 2].max()),
        "overlap_z_m": [1.40, 1.475],
        "bust_neck_z_m": [float(top[:, 2].min()), float(top[:, 2].max())],
        "nearest_head_neck_m": {
            "min": float(nearest.min()),
            "mean": float(nearest.mean()),
            "max": float(nearest.max()),
        },
        "top_ring_x_m": [float(top[:, 0].min()), float(top[:, 0].max())],
        "top_ring_y_m": [float(top[:, 1].min()), float(top[:, 1].max())],
        "seam_note": "bust neck overlaps the head_anime_vita neck ring; "
                     "top cap sits inside the head neck/skull; B collar hides the seam",
    }

    rig = json.loads((ROOT / "data" / "base_family" / "rig_mpfb.json").read_text(encoding="utf-8"))
    meta = save_bust(
        OUT_DIR, verts, faces, uvs, part_id, weights, rig=rig,
        source="Vita.vrm / Vita.glb (VRoid Studio 0.8.1, UniGLTF-1.24) Body skin",
        license="CC0 (VRM meta: licenseName=CC0, allowedUserName=Everyone, commercialUssageName=Allow)",
        extra={
            "asset_title": "Vita",
            "base_head": "head_anime_vita",
            "head_asset_hash": HEAD_HASH,
            "source_url": "tmp/Vita.vrm (local, verified CC0)",
            "source_sha256": SOURCE_SHA,
            "source_glb_sha256": SOURCE_SHA,
            "license_name": "CC0",
            "license_meta": {"allowedUserName": "Everyone", "commercialUssageName": "Allow",
                             "violentUssageName": "Allow", "sexualUssageName": "Allow"},
            "extraction": {
                "source_object": "Body",
                "source_material": "F00_002_02_Body_00_SKIN",
                "coordinate_transform": "same 180deg Z turn, 0.92 scale about C0=(0,0.035,1.550), +Y -0.080 as head_anime_vita",
                "z_cut_m": [Z_MIN, Z_MAX],
                "x_cut_m": [-X_MAX, X_MAX],
                "weld_m": WELD,
                "subdivision": 0,
                "caps": "fan-filled top/bottom/arm cut loops",
                "excluded": ["arms below deltoid", "hands", "hair", "clothes", "face"],
            },
            "neck_seam": neck_seam,
            "material_note": "source CC0 UVs retained; renders use a neutral skin material "
                             "matching head_anime_vita; textures are not part of the asset",
            "render_views": [str(RUNS / f"bust_head_{a:03d}.png") for a in (0, 45, 90)]
                            + [str(RUNS / "bust_head_neck_020.png")],
        },
    )
    print("exported", OUT_DIR, meta["hash"], "verts", meta["num_verts"],
          "faces", meta["num_faces"], flush=True)

    head_obj, skin = make_head_object()
    bust_obj = make_bust_object(verts, faces, uvs, skin)
    for o in list(bpy.data.objects):
        if o not in (head_obj, bust_obj):
            bpy.data.objects.remove(o, do_unlink=True)
    scene, cam, target = setup_scene()
    render_views(scene, cam, target)
    head_hash_after = aggregate_hash([HEAD_DIR / n for n in PAYLOAD_FILES])
    if head_hash_after != HEAD_HASH:
        raise RuntimeError(f"head hash changed after bust build: {head_hash_after}")
    print("head unchanged", head_hash_after, flush=True)
    print("renders", RUNS, flush=True)


if __name__ == "__main__":
    main()
