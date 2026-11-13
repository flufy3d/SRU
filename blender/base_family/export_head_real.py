"""Extract the MPFB realistic head branch (head_real) from grey_model.blend.

Writes:
  data/base_family/rig_mpfb.json          shared MPFB rig (raw)
  data/base_family/head_real/{mesh,blendshapes,rig,parts,meta}.*

The branch is a head + neck + small shoulder shelf (z >= 1.30, |x| < 0.16) so
it is comparable to head_anime; the full body is not duplicated.  52 ARKit
deltas are exported plus a composed 7D control7 tensor.

Run:
  blender -b assets/grey_model.blend -P blender/base_family/export_head_real.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nru.base.export import (  # noqa: E402
    ARKIT_7D_MAP,
    compose_control7_arkit,
    save_blendshapes,
    save_mesh,
    save_meta,
    save_parts,
    save_rig,
)
from nru.motion import ARKIT_52  # noqa: E402

OUT = ROOT / "data" / "base_family"
Z_MIN = 1.30
X_ABS_MAX = 0.16


def main() -> None:
    human = bpy.data.objects["Human"]
    arm = bpy.data.objects["Human.rig"]
    me = human.data
    mw = np.array(human.matrix_world, dtype=np.float64)
    if not np.allclose(mw, np.eye(4), atol=1e-9):
        print("WARNING: Human matrix_world is not identity; applying it")
        mw_rot = mw[:3, :3]
    else:
        mw_rot = np.eye(3)

    # --- rest vertices --------------------------------------------------
    co = np.empty(len(me.vertices) * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    verts = co.reshape(-1, 3) @ mw_rot.T + mw[:3, 3]

    # --- bone weights ---------------------------------------------------
    group_names = {g.index: g.name for g in human.vertex_groups}
    bone_names = [b.name for b in arm.data.bones]
    bone_set = set(bone_names)
    n = len(verts)
    weights = np.zeros((n, len(bone_names)), dtype=np.float64)
    bone_index = {name: i for i, name in enumerate(bone_names)}
    for i, v in enumerate(me.vertices):
        for g in v.groups:
            name = group_names[g.group]
            if name in bone_set:
                weights[i, bone_index[name]] += g.weight
    sums = weights.sum(axis=1)
    zero = sums <= 1e-9
    if zero.any():
        # Fallback: neck/head for the head region, spine01 for the shelf.
        for i in np.flatnonzero(zero):
            target = "head" if verts[i, 2] > 1.42 else "spine01"
            weights[i, bone_index[target]] = 1.0
        sums = weights.sum(axis=1)
    weights = weights / sums[:, None]

    # --- subset to the bust --------------------------------------------
    keep_v = (verts[:, 2] >= Z_MIN) & (np.abs(verts[:, 0]) <= X_ABS_MAX)
    # Keep only faces fully inside the subset.
    faces = []
    for poly in me.polygons:
        idx = np.asarray(poly.vertices, dtype=np.int64)
        if not keep_v[idx].all():
            continue
        # Contract: triangle faces only; fan-triangulate MPFB quads.
        for k in range(1, len(idx) - 1):
            faces.append([idx[0], idx[k], idx[k + 1]])
    faces = np.asarray(faces, dtype=np.int64)
    used = np.unique(faces)
    remap = -np.ones(n, dtype=np.int64)
    remap[used] = np.arange(len(used))
    verts = verts[used]
    weights = weights[used]
    faces = remap[faces]
    print(f"head_real subset: {len(verts)} verts, {len(faces)} tris "
          f"(from {n}/{len(me.polygons)})")

    # --- UVs (per-vertex average of loop UVs) ---------------------------
    uvs = np.zeros((n, 2), dtype=np.float64)
    counts = np.zeros(n, dtype=np.float64)
    uv_layer = me.uv_layers.active
    if uv_layer is not None:
        for poly in me.polygons:
            for li in poly.loop_indices:
                vi = me.loops[li].vertex_index
                uvs[vi] += np.asarray(uv_layer.data[li].uv, dtype=np.float64)
                counts[vi] += 1.0
        nz = counts > 0
        uvs[nz] /= counts[nz, None]
        # Fill unused vertices from the mean.
        if (~nz).any():
            uvs[~nz] = uvs[nz].mean(axis=0)
        uvs = uvs[used]
        uv_source = f"MPFB UV layer {uv_layer.name!r}"
    else:
        lo = verts.min(axis=0)
        hi = verts.max(axis=0)
        uvs = (verts[:, :2] - lo[:2]) / np.maximum(hi[:2] - lo[:2], 1e-9)
        uv_source = "generated bbox UV (no MPFB UV layer)"

    # --- part IDs -------------------------------------------------------
    head_bones = set()

    def walk(b):
        head_bones.add(b.name)
        for c in b.children:
            walk(c)
    walk(arm.data.bones["head"])
    head_cols = [bone_index[b] for b in head_bones if b in bone_index]
    total_w = weights.sum(axis=1)
    head_w = weights[:, head_cols].sum(axis=1) if head_cols else np.zeros(len(verts))
    head_region = head_w >= 0.5 * np.maximum(total_w, 1e-12)
    part_names = np.full(len(verts), "body_skin", dtype=object)
    part_names[head_region] = "face_skin"
    scalp = head_region & (((verts[:, 2] > 1.605) & (verts[:, 1] > -0.03))
                           | (verts[:, 1] > 0.015))
    part_names[scalp] = "scalp"
    ears = head_region & (np.abs(verts[:, 0]) > 0.082) & (verts[:, 2] > 1.45) & (verts[:, 2] < 1.60)
    part_names[ears] = np.where(verts[ears, 0] > 0, "ear_base_L", "ear_base_R")
    from nru.base.parts import PART_INDEX
    part_id = np.zeros(len(faces), dtype=np.uint8)
    for i, f in enumerate(faces):
        names, counts_f = np.unique(part_names[f], return_counts=True)
        part_id[i] = PART_INDEX[names[np.argmax(counts_f)]]

    # --- shape keys -----------------------------------------------------
    keys = me.shape_keys.key_blocks
    basis = np.empty(len(keys["Basis"].data) * 3, dtype=np.float64)
    keys["Basis"].data.foreach_get("co", basis)
    basis = basis.reshape(-1, 3) @ mw_rot.T
    deltas = {}
    for name in ARKIT_52:
        key = keys.get(name)
        if key is None:
            raise RuntimeError(f"Human is missing ARKit shape key {name!r}")
        arr = np.empty(len(key.data) * 3, dtype=np.float64)
        key.data.foreach_get("co", arr)
        arr = arr.reshape(-1, 3) @ mw_rot.T
        deltas[name] = (arr - basis)[used].astype(np.float32)
    control7 = compose_control7_arkit(deltas)

    # --- rig ------------------------------------------------------------
    rig_bones = []
    for bone in arm.data.bones:
        rig_bones.append({
            "name": bone.name,
            "parent": bone.parent.name if bone.parent else None,
            "head": list(bone.head_local),
            "tail": list(bone.tail_local),
            "length": bone.length,
            "matrix_local": np.array(bone.matrix_local, dtype=np.float64).reshape(-1).tolist(),
        })
    rig = {
        "rig": "mpfb-default",
        "rig_version": "mpfb-2.0.18-default",
        "root": "root",
        "bones": rig_bones,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rig_mpfb.json").write_text(json.dumps(rig, indent=2) + "\n", encoding="utf-8")

    # --- write branch ---------------------------------------------------
    out_dir = OUT / "head_real"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_mesh(out_dir / "mesh.npz", verts, faces, uvs, part_id,
              {bone_names[i]: weights[:, i] for i in range(len(bone_names))})
    save_blendshapes(out_dir / "blendshapes.npz", deltas, control7)
    save_rig(out_dir / "rig.json", rig)
    save_parts(out_dir / "parts.json")
    meta = save_meta(
        out_dir / "meta.json", head_id="head_real", out_dir=out_dir,
        source="MPFB 2.0.18 grey_model.blend Human (head+neck+shoulder shelf)",
        license="MPFB/MakeHuman system asset already in the project; see assets/",
        bbox_min=verts.min(axis=0), bbox_max=verts.max(axis=0),
        num_verts=len(verts), num_faces=len(faces),
        blendshape_names=sorted(deltas), control7=control7,
        extra={
            "control_set": "arkit52+control7",
            "shape_key_count": 52,
            "uv_source": uv_source,
            "subset": {"z_min": Z_MIN, "abs_x_max": X_ABS_MAX},
            "control7_map": {k: list(v) for k, v in ARKIT_7D_MAP.items()},
            "note": "head_yaw/pitch/roll are bone-driven; control7 rows 0-2 are zero",
        },
    )
    print("wrote", out_dir, "hash", meta["hash"])
    print("bbox", meta["bbox_min"], meta["bbox_max"])


main()
