from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from sru.asset.bake import patch_grid  # noqa: E402
from sru.asset.compile import load_fitted_units  # noqa: E402
from sru.asset.dispedge import build_edge_table  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.stencil import build_stencils, patch_control_points  # noqa: E402
import m247_hand as H  # noqa: E402
from m247_normals import side_normal, angle_deg  # noqa: E402

units = load_fitted_units(5000)
voff = 0
qg, vs, cre = [], [], []
for u in units:
    qg.append(np.asarray(u.quads, np.int64) + voff)
    vs.append(np.asarray(u.vertices, np.float64))
    c = getattr(u, "crease_edges", None)
    if c is not None and len(c):
        cre.append(np.asarray(c, np.int64) + voff)
    voff += len(u.vertices)
Q = np.concatenate(qg)
V = np.concatenate(vs)
CRE = np.concatenate(cre) if cre else None
st = build_stencils(V, Q, crease=CRE)
C = patch_control_points(V, st)
tab = build_edge_table(Q, C, crease_edges=CRE, n_vertices=voff)

# 自检：平面网格
Cp = np.zeros((4, 4, 3))
for j in range(4):
    for i in range(4):
        Cp[j, i] = (i / 3.0, j / 3.0, 0.0)
for s in range(4):
    n = side_normal(Cp, s, 0.5)
    print("flat side", s, np.round(n / np.linalg.norm(n), 4))
# 与 patch_grid 中心法线比
for p in (0, 5, 100, 5000):
    S, du, dv = patch_grid(C[p], 3)
    nb = np.cross(du, dv)[1, 1]
    nb /= np.linalg.norm(nb)
    ds = []
    for s in range(4):
        n = side_normal(C[p], s, 0.5)
        n = n / max(np.linalg.norm(n), 1e-30)
        ds.append(round(float(n @ nb), 3))
    print("patch", p, "side dots vs patch_grid centre", ds)

code = np.asarray(tab["edge_angle_deg"], np.float64)
reason = np.asarray(tab["edge_reason"])
sides = tab["edge_sides"]
TS = (0.25, 0.5, 0.75)
E = len(sides)
clean = np.zeros(E)
for e, sl in enumerate(sides):
    if reason[e] in (1, 2):
        continue
    mx = 0.0
    for i in range(len(sl)):
        for j in range(i + 1, len(sl)):
            for t in TS:
                a = side_normal(C[sl[i][0]], sl[i][1], t)
                b = side_normal(C[sl[j][0]], sl[j][1], t)
                mx = max(mx, angle_deg(a, b))
    clean[e] = mx

ok = reason != 1
print("--- asset-wide ---")
print("code : p50 %.1f p95 %.1f max %.1f  >45 %d (%.1f%%)" % (
    np.percentile(code[ok], 50), np.percentile(code[ok], 95), code[ok].max(),
    int((code[ok] > 45).sum()), 100 * np.mean(code[ok] > 45)))
print("clean: p50 %.1f p95 %.1f max %.1f  >45 %d (%.1f%%)" % (
    np.percentile(clean[ok], 50), np.percentile(clean[ok], 95), clean[ok].max(),
    int((clean[ok] > 45).sum()), 100 * np.mean(clean[ok] > 45)))
print("both %d  only-code %d  only-clean %d" % (
    int(((code > 45) & (clean > 45)).sum()), int(((code > 45) & (clean <= 45)).sum()),
    int(((code <= 45) & (clean > 45)).sum())))

patch_unit, patch_comp = H.unit_tables(units)
hand_p = np.nonzero((patch_unit == H.HAND_UNIT) & (patch_comp == H.HAND_COMP))[0]
peid = np.asarray(tab["patch_edge_id"], np.int64)
he = np.unique(peid[hand_p][peid[hand_p] >= 0])
print("--- hand (%d edges) ---" % he.size)
print("code >45 %d, clean >45 %d, only-code %d, only-clean %d" % (
    int((code[he] > 45).sum()), int((clean[he] > 45).sum()),
    int(((code[he] > 45) & (clean[he] <= 45)).sum()),
    int(((code[he] <= 45) & (clean[he] > 45)).sum())))
print("hand code p50/p95", np.round(np.percentile(code[he], [50, 95]), 1),
      "clean", np.round(np.percentile(clean[he], [50, 95]), 1))
np.savez(REPO / "tmp" / "m247_angles.npz", code=code, clean=clean, reason=reason, hand=he)
