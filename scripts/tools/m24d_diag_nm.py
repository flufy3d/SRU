"""诊断清理后仍非流形的原因：超价边 / 顶点面数>价。"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from sru.asset import gridcage as gc
from sru.asset.cage import load_units
from sru.asset.stencil import build_topology, check_patch_geometry

for budget in (5000,):
    units = load_units(budget)
    tot_bad_edges = 0
    for u in units:
        V, Q, s = gc.clean_cage_topology(u.vertices, u.quads)
        if Q.shape[0] == 0:
            continue
        topo = build_topology(V, Q)
        bad_edges = {k: len(v) for k, v in topo.edge_faces.items() if len(v) > 2}
        bad_v = []
        for vi in range(V.shape[0]):
            n = int(topo.valence[vi])
            faces = topo.vertex_faces.get(vi, [])
            edges = topo.vertex_edges.get(vi, [])
            if n and faces and not topo.boundary[vi]:
                if len(edges) != n or len(set(faces)) > n:
                    bad_v.append((vi, n, len(edges), len(set(faces))))
        if bad_edges or bad_v:
            r = check_patch_geometry(V, Q)
            print(u.safe_name, "Q", Q.shape[0], "bad_edges", len(bad_edges),
                  Counter(bad_edges.values()), "bad_v", len(bad_v),
                  "nm_patches", r["nonmanifold_count"], "inflated", r["inflated_count"])
            print("  sample bad_v", bad_v[:5])
            tot_bad_edges += len(bad_edges)
    print("total bad edges", tot_bad_edges)
