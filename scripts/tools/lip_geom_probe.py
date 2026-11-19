#!/usr/bin/env python
"""上唇正中角上那个孔的几何诊断（中性姿态，读控制笼 npz）。

打印：
  1. 嘴唇外圈、脸皮嘴部开口在 |x|<4 mm 的边界控制点位置；
  2. 两侧的「极限边界曲线」（(4V+N1+N2)/6）离原网格公共边界的距离（mm）；
  3. 若再对嘴唇做一次 underlap（同样的 width/depth/tol），这些点是否被选中、
     外扩方向与「原边界指向孔内」的方向夹角。

用法：.venv/Scripts/python.exe tmp/lip_geom_probe.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sru.asset import gridcage as gc  # noqa: E402

CAGE = REPO / "tmp" / "cage_grid" / "5000"
LIP = "mouth_lip_Head_p4"
FACE = "face_skin_Head_p0"
RMM = 4.0


def load_cage(name):
    d = np.load(CAGE / f"{name}.npz")
    o = np.load(CAGE / "orig" / f"{name}.npz")
    return (np.asarray(d["vertices"], np.float64), np.asarray(d["quads"], np.int64),
            np.asarray(o["vertices"], np.float64), np.asarray(o["triangles"], np.int64))


def boundary_edges(t):
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)
    ue, cnt = np.unique(e, axis=0, return_counts=True)
    return ue[cnt == 1]


def quad_boundary(q):
    qe = np.sort(np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]]), 1)
    ue, cnt = np.unique(qe, axis=0, return_counts=True)
    return ue[cnt == 1]


def loops_from_edges(edges):
    adj = {}
    for a, b in edges:
        adj.setdefault(int(a), []).append(int(b))
        adj.setdefault(int(b), []).append(int(a))
    seen = set()
    loops = []
    for s in adj:
        if s in seen:
            continue
        seq = [s]
        seen.add(s)
        prev, cur = -1, s
        while True:
            nb = [x for x in adj[cur] if x != prev and x not in seen] or \
                 [x for x in adj[cur] if x != prev]
            if not nb:
                break
            nxt = nb[0]
            if nxt == s:
                break
            seq.append(nxt)
            seen.add(nxt)
            prev, cur = cur, nxt
        loops.append(np.asarray(seq, np.int64))
    return loops


def perim(v, loop):
    p = v[loop]
    return float(np.linalg.norm(np.diff(np.vstack([p, p[:1]]), axis=0), axis=1).sum())


def limit_points(v, be, loop):
    """每条边界环上顶点的极限位置 (4V+N1+N2)/6；返回 (idx, limit, dense_curve)。"""
    adj = {}
    for a, b in be:
        adj.setdefault(int(a), []).append(int(b))
        adj.setdefault(int(b), []).append(int(a))
    idx = np.array([i for i in loop if len(adj[int(i)]) == 2], np.int64)
    n1 = np.array([adj[int(i)][0] for i in idx], np.int64)
    n2 = np.array([adj[int(i)][1] for i in idx], np.int64)
    lim = (4.0 * v[idx] + v[n1] + v[n2]) / 6.0
    # B 样条边界曲线（控制点 = 环上顶点）稠密采样
    ctrl = v[loop]
    P = np.vstack([ctrl[-1], ctrl, ctrl[0], ctrl[1]])
    dense = []
    n = len(ctrl)
    for i in range(n):
        p0, p1, p2, p3 = P[i], P[i + 1], P[i + 2], P[i + 3]
        for t in np.linspace(0.0, 1.0, 8, endpoint=False):
            t2, t3 = t * t, t * t * t
            b0 = (1 - t) ** 3 / 6.0
            b1 = (3 * t ** 3 - 6 * t ** 2 + 4) / 6.0
            b2 = (-3 * t ** 3 + 3 * t ** 2 + 3 * t + 1) / 6.0
            b3 = t ** 3 / 6.0
            dense.append(b0 * p0 + b1 * p1 + b2 * p2 + b3 * p3)
    return idx, lim, np.asarray(dense)


def nearest_on_polyline(pts, poly):
    """点到折线（闭合）的最近距离与最近点。"""
    A = poly
    B = np.vstack([poly[1:], poly[:1]])
    AB = B - A
    den = np.maximum((AB * AB).sum(1), 1e-18)
    out_d = np.empty(len(pts))
    out_p = np.empty((len(pts), 3))
    for i, p in enumerate(pts):
        t = np.clip(((p - A) * AB).sum(1) / den, 0, 1)
        Q = A + t[:, None] * AB
        d = np.linalg.norm(Q - p[None], axis=1)
        j = int(np.argmin(d))
        out_d[i] = d[j]
        out_p[i] = Q[j]
    return out_d, out_p


def main():
    lv, lq, lov, lot = load_cage(LIP)
    fv, fq, fov, fot = load_cage(FACE)
    lbe = quad_boundary(lq)
    fbe = quad_boundary(fq)
    lloops = loops_from_edges(lbe)
    floops = loops_from_edges(fbe)
    lloops = sorted(lloops, key=lambda l: perim(lv, l), reverse=True)
    lip_centroid = lov.mean(axis=0)
    # 脸皮：嘴部开口环 = 中心离嘴唇质心最近的环
    fmouth = min(floops, key=lambda l: np.linalg.norm(fov[l].mean(0) - lip_centroid))
    print("lip loops:", [(len(l), round(perim(lv, l) * 1000, 2)) for l in lloops])
    print("face loops near mouth:", len(fmouth), round(perim(fv, fmouth) * 1000, 2),
          "center", np.round(fv[fmouth].mean(0) * 1000, 2))
    # 原网格公共边界：脸皮原边界上离嘴唇最近的一圈
    fob = boundary_edges(fot)
    foloops = loops_from_edges(fob)
    foloops = [l for l in foloops if len(l) > 8]
    ocommon = min(foloops, key=lambda l: np.linalg.norm(fov[l].mean(0) - lip_centroid))
    print("orig shared loop:", len(ocommon), round(perim(fov, ocommon) * 1000, 2))
    orig_poly = fov[ocommon]
    # 嘴唇外圈（大环）与原公共边界的对应：原网格里嘴唇也有同一圈
    lio = boundary_edges(lot)
    lilooops = [l for l in loops_from_edges(lio) if len(l) > 8]
    lilooops = sorted(lilooops, key=lambda l: perim(lov, l), reverse=True)
    print("lip orig loops:", [(len(l), round(perim(lov, l) * 1000, 2)) for l in lilooops])
    lip_orig_poly = lov[lilooops[0]]
    dd, _ = nearest_on_polyline(lip_orig_poly, orig_poly)
    print("orig lip outer vs orig face opening: max %.3f mm, mean %.3f mm"
          % (dd.max() * 1000, dd.mean() * 1000))

    for name, v, be, loop in (("lip", lv, lbe, lloops[0]),
                              ("face", fv, fbe, fmouth)):
        idx, lim, dense = limit_points(v, be, loop)
        dl, _ = nearest_on_polyline(lim, orig_poly)
        ddense, _ = nearest_on_polyline(dense, orig_poly)
        sel = np.abs(lim[:, 0]) < RMM * 1e-3
        print(f"\n== {name}: boundary loop {len(loop)} pts, |x|<{RMM} mm has "
              f"{int(sel.sum())} limit pts")
        print(f"   limit pts to orig shared boundary: max {dl.max()*1000:.3f} mm, "
              f"mean {dl.mean()*1000:.3f} mm; dense curve max {ddense.max()*1000:.3f} mm")
        order = np.argsort(lim[sel, 1])[::-1]
        for k in order:
            i = int(idx[sel][k])
            lp = lim[sel][k]
            print(f"   bp {i:4d} ctrl=({v[i,0]*1000:7.2f},{v[i,1]*1000:7.2f},{v[i,2]*1000:7.2f})"
                  f" lim=({lp[0]*1000:7.2f},{lp[1]*1000:7.2f},{lp[2]*1000:7.2f})"
                  f" d_orig={dl[sel][k]*1000:6.3f} mm")

    # ---- 屏幕空间：这些曲线在 800x600 胸像机位（无姿态）下落在哪些像素 ----
    from sru.raster import Camera, look_at
    cam = Camera(width=800, height=600, fov_y_deg=30.0,
                 view=look_at((0.0, 1.35, 1.45), (0.0, 1.30, 0.0)))

    def proj(P):
        P = np.asarray(P, np.float64).reshape(-1, 3)
        vh = np.concatenate([P, np.ones((P.shape[0], 1))], 1)
        vv = (vh @ np.asarray(cam.view, np.float64).T)[:, :3]
        dep = -vv[:, 2]
        f = float(cam.focal)
        safe = np.where(dep > cam.near, dep, 1.0)
        return np.stack([800 / 2 + f * vv[:, 0] / safe,
                         600 / 2 - f * vv[:, 1] / safe], 1), dep

    print("\n== 屏幕空间（中性姿态，800x600）")
    lip_idx, lip_lim, lip_dense = limit_points(lv, lbe, lloops[0])
    _, _, face_dense = limit_points(fv, fbe, fmouth)
    # 原公共边界的稠密折线
    orig_dense = []
    for i in range(len(orig_poly)):
        a, b = orig_poly[i], orig_poly[(i + 1) % len(orig_poly)]
        for t in np.linspace(0, 1, 8, endpoint=False):
            orig_dense.append(a + t * (b - a))
    orig_dense = np.asarray(orig_dense)
    po, depo = proj(orig_dense)
    near = np.nonzero((np.abs(po[:, 0] - 400) < 8) & (po[:, 1] > 125) & (po[:, 1] < 165))[0]
    print("orig shared boundary pixels near x=400:")
    for k in near[np.argsort(po[near, 1])]:
        print(f"   px=({po[k,0]:7.2f},{po[k,1]:7.2f}) world=({orig_dense[k,0]*1000:7.2f},"
              f"{orig_dense[k,1]*1000:7.2f},{orig_dense[k,2]*1000:7.2f}) depth={depo[k]:.4f}")
    for name, dense in (("lip", lip_dense), ("face", face_dense)):
        pp, _ = proj(dense)
        m = (np.abs(pp[:, 0] - 400) < 10) & (pp[:, 1] > 125) & (pp[:, 1] < 165)
        # 到原边界投影的二维最近距离
        d2 = np.sqrt(((pp[:, None, :] - po[None, :, :]) ** 2).sum(2)).min(1)
        print(f"{name} limit curve pixels near x=400 (2D dist to orig boundary px):")
        for k in np.nonzero(m)[0][np.argsort(pp[m, 1])]:
            print(f"   px=({pp[k,0]:7.2f},{pp[k,1]:7.2f}) d2={d2[k]:5.3f} px")

    # underlap 复算：嘴唇笼上用同样的参数，看这些点是否被选中、方向如何
    print("\n== underlap 复算（width=1.0, depth=0.3, tol=2.0 mm）")
    fod = np.load(CAGE / "orig" / f"{FACE}.npz")
    face_pts = fov[boundary_edges(fot).reshape(-1)]
    # 去重
    face_pts = np.unique(np.round(face_pts, 9), axis=0)
    from scipy.spatial import cKDTree
    tree = cKDTree(face_pts)
    _, lim, _ = limit_points(lv, lbe, lloops[0])
    idx, _, _ = limit_points(lv, lbe, lloops[0])
    d, _ = tree.query(lv[idx], k=1)
    near = (np.abs(lv[idx][:, 0]) < RMM * 1e-3) & (d < 4e-3)
    print(f"   lip boundary control pts with |x|<4mm: {int((np.abs(lv[idx][:,0])<RMM*1e-3).sum())}, "
          f"of which within tol=2mm of face orig boundary: "
          f"{int(((np.abs(lv[idx][:,0])<RMM*1e-3) & (d<=2e-3)).sum())}")
    for k in np.nonzero(near)[0]:
        i = int(idx[k])
        p = lv[i]
        print(f"   bp {i:4d} ctrl=({p[0]*1000:7.2f},{p[1]*1000:7.2f},{p[2]*1000:7.2f})"
              f" dist_face_orig={d[k]*1000:6.3f} mm"
              f" lim=({lim[k,0]*1000:7.2f},{lim[k,1]*1000:7.2f},{lim[k,2]*1000:7.2f})")

    # 复算 underlap 后的位移方向（对嘴唇笼再做一次）
    out, moved = gc.underlap_boundary(lv, lq, face_pts, 1e-3, 0.3e-3, 2e-3)
    dv = out - lv
    mv = np.linalg.norm(dv, axis=1) > 1e-12
    print(f"   recompute: moved {moved} of {len(lv)} cage verts; "
          f"{int((mv & (np.abs(lv[:,0])<RMM*1e-3)).sum())} of them with |x|<4mm")
    for i in np.nonzero(mv & (np.abs(lv[:, 0]) < RMM * 1e-3))[0]:
        print(f"   moved {i:4d} at x={lv[i,0]*1000:6.2f} y={lv[i,1]*1000:7.2f}"
              f" delta=({dv[i,0]*1000:6.3f},{dv[i,1]*1000:6.3f},{dv[i,2]*1000:6.3f}) mm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
