"""Read-only probe of assets/grey_model.blend: head/neck/eye geometry.

Writes runs/base_family/probe/grey_probe.json.  Does not save the blend.
Run:
  blender -b assets/grey_model.blend -P blender/base_family/probe_grey.py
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

OUT = ROOT / "runs" / "base_family" / "probe"
OUT.mkdir(parents=True, exist_ok=True)


def obj_world_verts(obj) -> np.ndarray:
    me = obj.data
    n = len(me.vertices)
    co = np.empty(n * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    mw = np.array(obj.matrix_world, dtype=np.float64)
    return co @ mw[:3, :3].T + mw[:3, 3]


def main() -> None:
    info = {"scene": bpy.data.filepath}
    human = bpy.data.objects.get("Human")
    rig = bpy.data.objects.get("Human.rig")
    if human is None or rig is None:
        raise RuntimeError("grey scene missing Human/Human.rig")

    verts = obj_world_verts(human)
    info["human"] = {
        "verts": int(len(verts)),
        "bbox_min": verts.min(axis=0).tolist(),
        "bbox_max": verts.max(axis=0).tolist(),
    }

    # Bone rest geometry.
    bones = {}
    for name in ("root", "neck01", "neck02", "neck03", "head", "jaw", "eye.L", "eye.R"):
        b = rig.data.bones.get(name)
        if b is None:
            bones[name] = None
            continue
        bones[name] = {
            "head_local": list(b.head_local),
            "tail_local": list(b.tail_local),
            "head_world": list(rig.matrix_world @ b.head_local),
            "tail_world": list(rig.matrix_world @ b.tail_local),
            "parent": b.parent.name if b.parent else None,
            "length": float(b.length),
        }
    info["bones"] = bones

    # Vertex-group weight summary for head-related groups.
    group_names = {g.index: g.name for g in human.vertex_groups}
    head_bones = set()
    def walk(bone):
        head_bones.add(bone.name)
        for c in bone.children:
            walk(c)
    walk(rig.data.bones["head"])
    head_w = np.zeros(len(verts))
    neck_w = {n: np.zeros(len(verts)) for n in ("neck01", "neck02", "neck03")}
    total_w = np.zeros(len(verts))
    bone_names = {b.name for b in rig.data.bones}
    for i, v in enumerate(human.data.vertices):
        for g in v.groups:
            name = group_names[g.group]
            if name in bone_names:
                total_w[i] += g.weight
                if name in head_bones:
                    head_w[i] += g.weight
                if name in neck_w:
                    neck_w[name][i] += g.weight
    sel_head = head_w >= 0.5 * np.maximum(total_w, 1e-12)
    info["head_region"] = {
        "verts": int(sel_head.sum()),
        "bbox_min": verts[sel_head].min(axis=0).tolist() if sel_head.any() else None,
        "bbox_max": verts[sel_head].max(axis=0).tolist() if sel_head.any() else None,
    }
    # Neck cross sections: vertices with neck01-03 weight > 0.5, by z band.
    neck_any = np.maximum.reduce([neck_w[n] for n in neck_w])
    sel_neck = neck_any >= 0.5 * np.maximum(total_w, 1e-12)
    zs = verts[:, 2]
    sections = {}
    for lo, hi in [(1.35, 1.38), (1.38, 1.41), (1.41, 1.44), (1.44, 1.47), (1.47, 1.50), (1.50, 1.53)]:
        m = sel_neck & (zs >= lo) & (zs < hi)
        if not m.any():
            sections[f"{lo}-{hi}"] = None
            continue
        p = verts[m]
        sections[f"{lo}-{hi}"] = {
            "n": int(m.sum()),
            "x_min": float(p[:, 0].min()), "x_max": float(p[:, 0].max()),
            "y_min": float(p[:, 1].min()), "y_max": float(p[:, 1].max()),
            "cx": float(0.5 * (p[:, 0].min() + p[:, 0].max())),
            "cy": float(0.5 * (p[:, 1].min() + p[:, 1].max())),
            "rx": float(0.5 * (p[:, 0].max() - p[:, 0].min())),
            "ry": float(0.5 * (p[:, 1].max() - p[:, 1].min())),
        }
    info["neck"] = {"verts": int(sel_neck.sum()), "sections": sections}

    # Eye meshes.
    eyes = {}
    for name in ("Human.low-poly",):
        o = bpy.data.objects.get(name)
        if o is None:
            continue
        ev = obj_world_verts(o)
        left = ev[:, 0] > 0
        eyes[name] = {
            "verts": int(len(ev)),
            "left_center": ev[left].mean(axis=0).tolist() if left.any() else None,
            "left_bbox_min": ev[left].min(axis=0).tolist() if left.any() else None,
            "left_bbox_max": ev[left].max(axis=0).tolist() if left.any() else None,
            "right_center": ev[~left].mean(axis=0).tolist() if (~left).any() else None,
            "right_bbox_min": ev[~left].min(axis=0).tolist() if (~left).any() else None,
            "right_bbox_max": ev[~left].max(axis=0).tolist() if (~left).any() else None,
        }
    info["eyes"] = eyes

    # Camera raw state.
    cam = bpy.data.objects.get("NRU_Camera")
    if cam:
        info["camera"] = {
            "matrix_world": [list(r) for r in cam.matrix_world],
            "lens": float(cam.data.lens),
            "sensor_width": float(cam.data.sensor_width),
            "shift_x": float(cam.data.shift_x),
            "shift_y": float(cam.data.shift_y),
            "resolution": [int(bpy.context.scene.render.resolution_x),
                           int(bpy.context.scene.render.resolution_y)],
        }

    # Head front surface profile (y min per z band near x=0) for neck/chin fit.
    prof = {}
    for lo in np.arange(1.40, 1.66, 0.01):
        m = sel_head & (np.abs(verts[:, 0]) < 0.006) & (zs >= lo) & (zs < lo + 0.01)
        if m.any():
            prof[f"{lo:.2f}"] = float(verts[m, 1].min())
    info["midline_front_y_by_z"] = prof

    (OUT / "grey_probe.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("wrote", OUT / "grey_probe.json")


main()
