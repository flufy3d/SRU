from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from sru import fill, golden, quantize  # noqa: E402
from sru.asset.bake import patch_probe_cap_mm, PILOT_N  # noqa: E402
from sru.asset.compile import load_fitted_units  # noqa: E402
from sru.asset.dispedge import build_edge_table  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.stencil import patch_control_points, build_stencils  # noqa: E402
import m2_5_eval as E  # noqa: E402
import m2_43_disp as M43  # noqa: E402
import m247_hand as H  # noqa: E402

units = load_fitted_units(5000)
patch_unit, patch_comp = H.unit_tables(units)
cam, hb = H.hand_camera(units)
a = read_sru(REPO / "tmp" / "m246_shared.sru")
P = int(a.num_patches)
hand_p = np.nonzero((patch_unit == H.HAND_UNIT) & (patch_comp == H.HAND_COMP))[0]
print("hand patches", hand_p.size, "camera", cam.width, cam.height, "focal", cam.focal)
mmpp = 1.0  # 后面算
# 每毫米多少像素：在手的中心深度上
cen = 0.5 * (np.asarray(hb[0]) + np.asarray(hb[1]))
vh = np.append(cen, 1.0) @ np.asarray(cam.view, np.float64).T
depth = -vh[2]
print("hand center depth mm", depth * 1000, "px/mm", cam.focal / depth)

C = M43.patch_C(a)
levels = 1 << np.asarray(a.bake_level_log2, np.int64).reshape(-1)
step = np.asarray(a.bake_disp_step_q16, np.float64).reshape(-1) / 65536.0 * 1000.0
de = a.disp_edge
print("disp_edge keys", None if de is None else list(de))
peid = np.asarray(de["patch_edge_id"], np.int64)
ppin = np.asarray(de["patch_edge_pinned"], bool)
pflip = np.asarray(de["patch_edge_flip"], bool)
pdeg = np.asarray(de["patch_degenerate"], bool)
# 重建边表拿 reason / 角度
voff = 0
qg = []
creases = []
for i, u in enumerate(units):
    qg.append(np.asarray(u.quads, np.int64) + voff)
    c = getattr(u, "crease_edges", None)
    if c is not None and len(c):
        creases.append(np.asarray(c, np.int64) + voff)
    voff += len(u.vertices)
qg = np.concatenate(qg)
tab = build_edge_table(qg, C, crease_edges=(np.concatenate(creases) if creases else None),
                       n_vertices=voff)
reason = tab["edge_reason"]
ang = tab["edge_angle_deg"]
from sru.asset.dispedge import SIDE_NAMES, REASON_NAMES  # noqa: E402

rows = []
for p in hand_p:
    L = int(levels[p])
    d = (np.asarray(a.bake_disp[p], np.float64) - 128.0) * step[p]
    ring = np.concatenate([d[0], d[-1], d[1:-1, 0], d[1:-1, -1]])
    ring2 = np.concatenate([d[1], d[-2], d[2:-2, 1], d[2:-2, -2]]) if L >= 4 else ring
    corners = np.asarray(units[H.HAND_UNIT].vertices)[
        np.asarray(units[H.HAND_UNIT].quads, np.int64)[p - int(np.sum([len(u.quads) for u in units[:H.HAND_UNIT]]))]]
    cap = patch_probe_cap_mm(corners)
    sides = []
    for s in range(4):
        e = int(peid[p, s])
        sides.append({"side": SIDE_NAMES[s], "eid": e,
                      "pinned": bool(ppin[p, s]),
                      "reason": (REASON_NAMES[int(reason[e])] if e >= 0 else "none"),
                      "angle": (float(ang[e]) if e >= 0 else -1.0)})
    rows.append({"patch": int(p), "level": L, "cap_mm": round(cap, 2),
                 "d_p50": round(float(np.percentile(np.abs(d), 50)), 3),
                 "d_p95": round(float(np.percentile(np.abs(d), 95)), 3),
                 "d_max": round(float(np.max(np.abs(d))), 3),
                 "ring_abs_mean": round(float(np.mean(np.abs(ring))), 3),
                 "ring2_abs_mean": round(float(np.mean(np.abs(ring2))), 3),
                 "degenerate": bool(pdeg[p]),
                 "n_pinned_sides": int(ppin[p].sum()),
                 "sides": sides,
                 "bbox": [np.round(corners.min(0), 4).tolist(),
                          np.round(corners.max(0), 4).tolist()]})
(REPO / "tmp" / "m247_hand_patches.json").write_text(
    json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")

# 统计
lv = np.array([r["level"] for r in rows])
dp95 = np.array([r["d_p95"] for r in rows])
cap = np.array([r["cap_mm"] for r in rows])
npin = np.array([r["n_pinned_sides"] for r in rows])
print("level hist", {int(k): int((lv == k).sum()) for k in np.unique(lv)})
print("pinned sides hist", {int(k): int((npin == k).sum()) for k in np.unique(npin)})
print("d p95 (mm) of patches: p50 %.2f p95 %.2f max %.2f" % (
    np.percentile(dp95, 50), np.percentile(dp95, 95), dp95.max()))
print("cap (mm): p50 %.2f p95 %.2f max %.2f" % (
    np.percentile(cap, 50), np.percentile(cap, 95), cap.max()))
print("ring vs ring2 mean |d|: %.3f vs %.3f" % (
    np.mean([r["ring_abs_mean"] for r in rows]), np.mean([r["ring2_abs_mean"] for r in rows])))
opp = [e["angle"] for r in rows for e in r["sides"] if e["eid"] >= 0]
print("edge angle p50/p95/max", np.percentile(opp, [50, 95, 99]), max(opp))
from collections import Counter
print("edge reasons", Counter(e["reason"] for r in rows for e in r["sides"]))

# ---- 逐顶点屏幕位移（no disp vs disp）----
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

p0 = prep(False)
p1 = prep(True)
print("prep verts", p0.vx.size, p1.vx.size)
# 顶点顺序在两次 prepare 中应一致（同一 camera/density）
ok = (p0.vpatch == p1.vpatch) & p0.vvalid & p1.vvalid
dpx = (p1.vx[ok].astype(np.float64) - p0.vx[ok]) / 16.0
dpy = (p1.vy[ok].astype(np.float64) - p0.vy[ok]) / 16.0
pv = p0.vpatch[ok]
onb = ((p0.vu[ok] <= 0) | (p0.vu[ok] >= 65535) | (p0.vv[ok] <= 0) | (p0.vv[ok] >= 65535))
corner = (((p0.vu[ok] <= 0) | (p0.vu[ok] >= 65535)) &
          ((p0.vv[ok] <= 0) | (p0.vv[ok] >= 65535)))
hand_m = np.isin(pv, hand_p)
mag = np.hypot(dpx, dpy)
print("hand verts", int(hand_m.sum()))
for name, m in (("interior", hand_m & ~onb), ("edge", hand_m & onb & ~corner),
                ("corner", hand_m & corner)):
    if m.any():
        print(f"  {name:9s} n={int(m.sum()):5d} |dpxy| p50 {np.percentile(mag[m],50):.2f} "
              f"p95 {np.percentile(mag[m],95):.2f} max {np.max(mag[m]):.2f} px")
# 屏幕下缘（y 最大的）顶点的位移
ys = p0.vy[ok] / 16.0
for band in [(0.6, 0.75), (0.75, 0.9), (0.9, 1.01)]:
    m = hand_m & (ys / cam.height > band[0]) & (ys / cam.height <= band[1])
    if m.any():
        print(f"  y band {band}: n={int(m.sum())} mag p50 {np.percentile(mag[m],50):.2f} "
              f"p95 {np.percentile(mag[m],95):.2f} px, dy p50 {np.median(dpy[m]):+.2f} "
              f"dy p95 {np.percentile(dpy[m],95):+.2f}")
np.savez(REPO / "tmp" / "m247_hand_vertdisp.npz", pv=pv, dpx=dpx, dpy=dpy, onb=onb,
         y=ys, vu=p0.vu[ok], vv=p0.vv[ok])
print("saved")
