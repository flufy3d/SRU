"""M2.47-A：手部顶点位移后的三维残差（到原网格），按「钉 0 边 / 共享边 / 片内」分组。

判据：如果位移后顶点落在原曲面上（残差 < 0.1 mm），那么轮廓外扩就是原曲面的真实形状
被更准确地画出来了；如果残差为正（在外侧），那就是位移过量。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from sru import fill, golden, quantize  # noqa: E402
from sru.asset.compile import load_fitted_units  # noqa: E402
from sru.asset.dispedge import SIDE_NAMES, build_edge_table  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.quadcheck import _closest_points_multi  # noqa: E402
import m2_5_eval as E  # noqa: E402
import m247_hand as H  # noqa: E402

units = load_fitted_units(5000)
patch_unit, patch_comp = H.unit_tables(units)
cam, hb = H.hand_camera(units)
a = read_sru(REPO / "tmp" / "m246_shared.sru")
P = int(a.num_patches)
hand_p = np.nonzero((patch_unit == H.HAND_UNIT) & (patch_comp == H.HAND_COMP))[0]
u = units[H.HAND_UNIT]
oc = np.asarray(u.orig_comp, np.int64) == H.HAND_COMP
ov = np.asarray(u.orig_vertices, np.float64)
ot = np.asarray(u.orig_tris, np.int64)
ot = ot[oc[ot[:, 0]]]
otr = ov[ot]
tree = cKDTree(otr.mean(axis=1))


def nearest(pts, k=16):
    N = pts.shape[0]
    d = np.zeros(N)
    cp = np.zeros((N, 3))
    tt = np.zeros(N, np.int64)
    for s in range(0, N, 20000):
        e = min(s + 20000, N)
        p = pts[s:e]
        dd, ii = tree.query(p, k=k)
        best = np.full(p.shape[0], np.inf)
        bp = np.zeros((p.shape[0], 3))
        bt = np.zeros(p.shape[0], np.int64)
        for j in range(ii.shape[1]):
            c = ii[:, j]
            q, dj = _closest_points_multi(p, otr[c, 0], otr[c, 1], otr[c, 2])
            t = dj < best
            best[t] = dj[t]
            bp[t] = q[t]
            bt[t] = c[t]
        d[s:e] = best
        cp[s:e] = bp
        tt[s:e] = bt
    return d, cp, tt


def prep(disp):
    dm, cm, am = E.dense_maps(a)
    ti, tw, _ = golden.build_stencil_terms(a.patch_neighbors, a.patch_row_template,
                                           a.patch_row_local, a.stencil_weights)
    Cb = golden.apply_stencils(np.asarray(a.control_points, np.int64), ti, tw,
                               frac_bits=int(a.stencil_frac_bits))
    return fill.prepare(Cb.reshape(-1, 3), np.arange(P * 16, dtype=np.int64).reshape(P, 4, 4),
                        "bezier", quantize.quantize_camera(cam, rate=1.0),
                        fill.density_from_g(4 * 16, 0),
                        disp_map=(dm if disp else None),
                        disp_step_q16=(np.asarray(a.bake_disp_step_q16, np.int64) if disp else None),
                        disp_edge=(a.disp_edge if disp else None))


def world(p):
    vx = p.vx.astype(np.float64) / 16.0
    vy = p.vy.astype(np.float64) / 16.0
    vd = p.vd.astype(np.float64) / 65536.0
    xv = (vx - cam.width / 2.0) * vd / float(cam.focal)
    yv = -(vy - cam.height / 2.0) * vd / float(cam.focal)
    R = np.asarray(cam.view, np.float64)[:3, :3]
    t = np.asarray(cam.view, np.float64)[:3, 3]
    return (np.stack([xv, yv, -vd], 1) - t) @ R


p0 = prep(False)
p1 = prep(True)
ok = (p0.vpatch == p1.vpatch) & p0.vvalid & p1.vvalid
pv = p0.vpatch[ok]
sel = np.isin(pv, hand_p)
W0 = world(p0)[ok][sel]
W1 = world(p1)[ok][sel]
pv = pv[sel]
d0, cp0, tt0 = nearest(W0)
d1, cp1, tt1 = nearest(W1)
n1 = np.cross(otr[tt1, 1] - otr[tt1, 0], otr[tt1, 2] - otr[tt1, 0])
n1 /= np.maximum(np.linalg.norm(n1, axis=1, keepdims=True), 1e-30)
signed = np.einsum("nc,nc->n", W1 - cp1, n1)
vu = p0.vu[ok][sel]
vv = p0.vv[ok][sel]
onb = (vu <= 0) | (vu >= 65535) | (vv <= 0) | (vv >= 65535)
corner = ((vu <= 0) | (vu >= 65535)) & ((vv <= 0) | (vv >= 65535))
ys = p0.vy[ok][sel] / 16.0

print("hand vertices", pv.size)
for name, m in (("all", np.ones_like(onb)), ("interior", ~onb), ("edge", onb & ~corner),
                ("corner", corner)):
    print(f"{name:9s} n={int(m.sum()):5d} before |r| p50 {np.percentile(d0[m],50)*1000:.3f} "
          f"p95 {np.percentile(d0[m],95)*1000:.2f}  after |r| p50 {np.percentile(d1[m],50)*1000:.3f} "
          f"p95 {np.percentile(d1[m],95)*1000:.2f}  signed after p50 "
          f"{np.percentile(signed[m],50)*1000:+.3f} p95 {np.percentile(signed[m],95)*1000:+.3f} mm")

# 下缘带：屏幕 y 大的、且在原轮廓外侧的顶点
for lo, hi in ((0.55, 0.7), (0.7, 0.85), (0.85, 1.0)):
    m = (ys / cam.height > lo) & (ys / cam.height <= hi)
    if not m.any():
        continue
    print(f"y {lo}-{hi}: n={int(m.sum())} after |r| p50 {np.percentile(d1[m],50)*1000:.3f} "
          f"p95 {np.percentile(d1[m],95)*1000:.2f} signed p50 {np.percentile(signed[m],50)*1000:+.3f} "
          f"p95 {np.percentile(signed[m],95)*1000:+.3f}")
    mm = m & onb & ~corner
    if mm.any():
        print(f"   edge only n={int(mm.sum())} after |r| p50 {np.percentile(d1[mm],50)*1000:.3f} "
              f"p95 {np.percentile(d1[mm],95)*1000:.2f}")
    mi = m & ~onb
    if mi.any():
        print(f"   interior n={int(mi.sum())} after |r| p50 {np.percentile(d1[mi],50)*1000:.3f} "
              f"p95 {np.percentile(d1[mi],95)*1000:.2f}")

# 「过量」：signed > 0.15 mm 且位移前不在外侧的顶点占比
over = signed > 0.15e-3
print("overshoot (>0.15 mm 外侧) interior %.1f%%  edge %.1f%%" % (
    100 * np.mean(over & ~onb), 100 * np.mean(over & onb)))
np.savez(REPO / "tmp" / "m247_hand_resid.npz", pv=pv, d0=d0, d1=d1, signed=signed,
         onb=onb, ys=ys, w0=W0, w1=W1, vu=vu, vv=vv)
print("saved")
