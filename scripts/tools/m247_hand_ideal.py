"""M2.47-A：手部逐顶点的「实际位移 vs 理想位移」，并按射线类别分组。

ideal = dot(最近点 - 位移前点, n)；actual = dot(位移后点 - 位移前点, n)。
actual - ideal > 0 表示位移过量（推向原曲面外侧）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from sru.asset.bake import PILOT_N, bake_asset  # noqa: E402
from sru.asset.compile import load_fitted_units  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.quadcheck import _closest_points_multi  # noqa: E402
from sru.asset.stencil import build_stencils, patch_control_points  # noqa: E402
import m247_hand as H  # noqa: E402
from sru.asset.parts import load_model  # noqa: E402

z = np.load(REPO / "tmp" / "m247_hand_resid.npz")
pv, d0, d1, signed = z["pv"], z["d0"], z["d1"], z["signed"]
onb, ys, W0, W1 = z["onb"], z["ys"], z["w0"], z["w1"]
vu, vv = z["vu"], z["vv"]
a = read_sru(REPO / "tmp" / "m246_shared.sru")
units = load_fitted_units(5000)
cam, hb = H.hand_camera(units)

# 位移前点的法线：用最近三角形的法线（与原曲面同向）
u = units[H.HAND_UNIT]
oc = np.asarray(u.orig_comp, np.int64) == H.HAND_COMP
ov = np.asarray(u.orig_vertices, np.float64)
ot = np.asarray(u.orig_tris, np.int64)
ot = ot[oc[ot[:, 0]]]
otr = ov[ot]
tree = cKDTree(otr.mean(axis=1))


def nearest(pts, k=16):
    N = pts.shape[0]
    d = np.zeros(N); cp = np.zeros((N, 3)); tt = np.zeros(N, np.int64)
    for s in range(0, N, 20000):
        e = min(s + 20000, N)
        p = pts[s:e]
        _dd, ii = tree.query(p, k=k)
        best = np.full(p.shape[0], np.inf); bp = np.zeros((p.shape[0], 3)); bt = np.zeros(p.shape[0], np.int64)
        for j in range(ii.shape[1]):
            c = ii[:, j]
            q, dj = _closest_points_multi(p, otr[c, 0], otr[c, 1], otr[c, 2])
            t = dj < best
            best[t] = dj[t]; bp[t] = q[t]; bt[t] = c[t]
        d[s:e] = best; cp[s:e] = bp; tt[s:e] = bt
    return d, cp, tt


d_b, cp_b, tt_b = nearest(W0)
n_b = np.cross(otr[tt_b, 1] - otr[tt_b, 0], otr[tt_b, 2] - otr[tt_b, 0])
n_b /= np.maximum(np.linalg.norm(n_b, axis=1, keepdims=True), 1e-30)
ideal = np.einsum("nc,nc->n", cp_b - W0, n_b)
actual = np.einsum("nc,nc->n", W1 - W0, n_b)
err = actual - ideal
corner = ((vu <= 0) | (vu >= 65535)) & ((vv <= 0) | (vv >= 65535))
edge = onb & ~corner
print("n", pv.size)
for name, m in (("interior", ~onb), ("edge", edge), ("corner", corner)):
    print(f"{name:9s} n={int(m.sum()):5d} |ideal| p50 {np.percentile(np.abs(ideal[m]),50)*1000:.3f} "
          f"p95 {np.percentile(np.abs(ideal[m]),95)*1000:.2f} |actual| p50 "
          f"{np.percentile(np.abs(actual[m]),50)*1000:.3f} p95 {np.percentile(np.abs(actual[m]),95)*1000:.2f} "
          f"err p50 {np.percentile(err[m],50)*1000:+.3f} p95 {np.percentile(err[m],95)*1000:+.3f} "
          f"over>0.3mm {100*np.mean(err[m]>0.3e-3):.1f}%")

# ---- 重新烘焙 body_skin 单元（带诊断）拿射线类别 ----
model = load_model(H.DEFAULT_MODEL)
tab_pu, tab_pc = H.unit_tables(units)
vo = 0
qg = []
for uu in units:
    qg.append(np.asarray(uu.quads, np.int64) + vo)
    vo += len(uu.vertices)
qg = np.concatenate(qg)
st = build_stencils(np.concatenate([np.asarray(x.vertices) for x in units]), qg)
C = patch_control_points(np.concatenate([np.asarray(x.vertices) for x in units]), st)
print("rebaking body skin with diag ...", flush=True)
res = bake_asset(units, C, tab_pu, model, levels=1 << np.asarray(a.bake_level_log2, np.int64),
                 budget=5000, verbose=False,
                 only_units={units[H.HAND_UNIT].safe_name}, shared_edges=True,
                 cap_mode="patch", diag_rays=True)
np.savez(REPO / "tmp" / "m247_raydiag.npz", ray_cls=res.ray_cls,
         ray_d16=res.ray_d16, probe_cap=res.probe_cap_mm, cap_patch=res.disp_cap_mm,
         nohit=res.nohit)
rc = res.ray_cls
iu = np.clip(np.rint(vu / 65535.0 * (PILOT_N - 1)).astype(np.int64), 0, PILOT_N - 1)
iv = np.clip(np.rint(vv / 65535.0 * (PILOT_N - 1)).astype(np.int64), 0, PILOT_N - 1)
cls = rc[pv, iv, iu]
print("--- by ray class (vertices) ---")
for c in (0, 1, 2, 3, 4):
    m = cls == c
    if not m.any():
        continue
    print(f"cls {c}: n={int(m.sum()):5d} ({100*m.mean():4.1f}%) |ideal| p50 "
          f"{np.percentile(np.abs(ideal[m]),50)*1000:.3f} |actual| p50 "
          f"{np.percentile(np.abs(actual[m]),50)*1000:.3f} err p50 {np.percentile(err[m],50)*1000:+.3f} "
          f"p95 {np.percentile(err[m],95)*1000:+.3f} over>0.3mm {100*np.mean(err[m]>0.3e-3):.1f}%")
bad = (err > 0.3e-3)
print("--- overshoot >0.3mm by ray class ---")
for c in (0, 1, 2, 3, 4):
    m = bad & (cls == c)
    print(f"cls {c}: {int(m.sum())} / {int(bad.sum())} = {100*m.sum()/max(bad.sum(),1):.0f}%")
print("cap_patch mm p50 %.2f p95 %.2f   probe_cap p50 %.2f p95 %.2f" % (
    np.percentile(res.disp_cap_mm[tab_pu == H.HAND_UNIT], 50),
    np.percentile(res.disp_cap_mm[tab_pu == H.HAND_UNIT], 95),
    np.percentile(res.probe_cap_mm[tab_pu == H.HAND_UNIT], 50),
    np.percentile(res.probe_cap_mm[tab_pu == H.HAND_UNIT], 95)))
