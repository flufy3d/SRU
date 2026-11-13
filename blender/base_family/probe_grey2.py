"""Second read-only probe: neck cross sections and head front shape."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs" / "base_family" / "probe"


def coords(obj):
    me = obj.data
    co = np.empty(len(me.vertices) * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    mw = np.array(obj.matrix_world, dtype=np.float64)
    return co @ mw[:3, :3].T + mw[:3, 3]


human = bpy.data.objects["Human"]
v = coords(human)
rig = bpy.data.objects["Human.rig"]
gn = {g.index: g.name for g in human.vertex_groups}
bone_names = {b.name for b in rig.data.bones}

info = {"bands": {}}
for lo in np.arange(1.30, 1.56, 0.02):
    m = (v[:, 2] >= lo) & (v[:, 2] < lo + 0.02)
    p = v[m]
    if len(p) == 0:
        continue
    # dominant bone group per vertex in this band
    counts = {}
    for i in np.flatnonzero(m):
        best = None
        bestw = 0.0
        for g in human.data.vertices[i].groups:
            nm = gn[g.group]
            if nm in bone_names and g.weight > bestw:
                best, bestw = nm, g.weight
        counts[best] = counts.get(best, 0) + 1
    info["bands"][f"{lo:.2f}"] = {
        "n": int(m.sum()),
        "x_min": float(p[:, 0].min()), "x_max": float(p[:, 0].max()),
        "y_min": float(p[:, 1].min()), "y_max": float(p[:, 1].max()),
        "dominant": dict(sorted(counts.items(), key=lambda kv: -kv[1])[:6]),
    }

# Cross-section of only the neck-ish verts: all verts with abs(x)<0.06 in band.
info["neck_ring"] = {}
neck_ids = {human.vertex_groups[n].index for n in ("neck01","neck02","neck03") if n in human.vertex_groups}
jaw_ids = {human.vertex_groups[n].index for n in ("jaw","head") if n in human.vertex_groups}
neckw = np.zeros(len(v)); jaww = np.zeros(len(v))
for i, vv in enumerate(human.data.vertices):
    for g in vv.groups:
        if g.group in neck_ids: neckw[i] += g.weight
        if g.group in jaw_ids: jaww[i] += g.weight
for lo in np.arange(1.34, 1.48, 0.01):
    m = (v[:, 2] >= lo) & (v[:, 2] < lo + 0.01) & (neckw > 0.3) & (jaww < 0.2)
    p = v[m]
    if len(p) == 0:
        continue
    info["neck_ring"][f"{lo:.2f}"] = {
        "n": int(m.sum()),
        "x_min": float(p[:, 0].min()), "x_max": float(p[:, 0].max()),
        "y_min": float(p[:, 1].min()), "y_max": float(p[:, 1].max()),
        "cx": float(p[:, 0].mean()), "cy": float(p[:, 1].mean()),
    }

# Front-most y per z at x=0 for head.
info["front_profile"] = {}
for lo in np.arange(1.42, 1.66, 0.005):
    m = (v[:, 2] >= lo) & (v[:, 2] < lo + 0.005) & (np.abs(v[:, 0]) < 0.004)
    if m.any():
        info["front_profile"][f"{lo:.3f}"] = float(v[m, 1].min())

# Side profile: max |x| per z.
info["side_profile"] = {}
for lo in np.arange(1.42, 1.66, 0.01):
    m = (v[:, 2] >= lo) & (v[:, 2] < lo + 0.01)
    if m.any():
        info["side_profile"][f"{lo:.2f}"] = float(np.abs(v[m, 0]).max())

(OUT / "grey_probe2.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
print("wrote", OUT / "grey_probe2.json")
