"""M2.15 诊断：荷叶边单元/分量的褶子幅度 vs 烘焙位移、分级、未命中/多层。"""
import sys
sys.path.insert(0, r"D:\Projects\SRU")
import numpy as np
from scipy.spatial import cKDTree
from sru.asset.compile import load_fitted_units
from sru.asset.stencil import build_stencils, patch_control_points
from sru.asset import bake as bk
from sru.asset.format import read_sru

UNITS = ["upper_body_Body_p0", "lower_body_Body_p1", "head_back_Head_p0",
         "skirt_Spring_59_skirt_p0"]
CAP = 30.0

units = load_fitted_units(5000)
a = read_sru(r"D:\Projects\SRU\tmp\mingyue_5000.sru")
P = int(a.num_patches)
offsets = np.cumsum([0] + [len(u.quads) for u in units])
patch_unit = np.zeros(P, dtype=np.int64)
for i, u in enumerate(units):
    patch_unit[offsets[i]:offsets[i + 1]] = i


def dec_col(p):
    v = np.asarray(a.bake_color[p]).reshape(-1)
    return v


def disp_mm(p, n=None):
    L = int(1 << int(a.bake_level_log2[p]))
    q = np.asarray(a.bake_disp[p]).reshape(-1).astype(np.int64)
    step = int(a.bake_disp_step_q16[p])
    return (q - 128) * step / 65536.0 * 1000.0


for uname in UNITS:
    ui = next(i for i, u in enumerate(units) if u.safe_name == uname)
    u = units[ui]
    st = build_stencils(u.vertices, u.quads)
    C = patch_control_points(u.vertices, st)
    tris = np.asarray(u.orig_tris, dtype=np.int64).reshape(-1, 3)
    ov = np.asarray(u.orig_vertices)
    tri_pos = ov[tris]
    tree = cKDTree(tri_pos.mean(axis=1))
    comp = np.asarray(u.cage_comp, dtype=np.int64) if u.cage_comp is not None else np.zeros(len(u.vertices), np.int64)
    q = np.asarray(u.quads, dtype=np.int64)
    print(f"\n=== {uname}  comps={len(np.unique(comp))} patches={len(q)} ===")
    rows = []
    for ci in np.unique(comp):
        sel = np.nonzero(q[:, 0] == q[:, 0])[0]
        pids = [p for p in range(offsets[ui], offsets[ui + 1]) if
                all(comp[q[p - offsets[ui], k]] == ci for k in range(4))]
        if not pids:
            continue
        ds = []
        both = 0
        ntot = 0
        miss = 0
        for p in pids:
            Cp = C[p - offsets[ui]]
            S, du, dv = bk.patch_grid(Cp, 9)
            nrm = bk._unit_normals(du, dv)
            pts = S.reshape(-1, 3)
            dirs = nrm.reshape(-1, 3)
            center = Cp.reshape(-1, 3).mean(0)
            radius = float(np.linalg.norm(Cp.reshape(-1, 3).max(0) - Cp.reshape(-1, 3).min(0))) / 2 + CAP * 1e-3
            idx = np.asarray(tree.query_ball_point(center, radius), dtype=np.int64)
            if idx.size == 0:
                miss += pts.shape[0]
                ntot += pts.shape[0]
                continue
            sub = tri_pos[idx]
            t1, b1, h1 = bk.ray_triangles(pts, dirs, sub)
            t2, b2, h2 = bk.ray_triangles(pts, -dirs, sub)
            cap = CAP * 1e-3
            ok1 = h1 & (t1 <= cap) & (t1 >= -1e-6)
            ok2 = h2 & (t2 <= cap) & (t2 >= -1e-6)
            best = np.full(pts.shape[0], np.inf)
            a1 = np.where(ok1, np.abs(t1), np.inf).min(1)
            a2 = np.where(ok2, np.abs(t2), np.inf).min(1)
            best = np.minimum(a1, a2)
            nn = np.isfinite(best)
            ds.append(np.where(nn, best, 0.0))
            both += int((ok1.any(1) & ok2.any(1)).sum())
            miss += int((~nn).sum())
            ntot += pts.shape[0]
        ds = np.concatenate(ds) if ds else np.zeros(0)
        pos = ds[ds > 0]
        qd = np.concatenate([disp_mm(p) for p in pids])
        rows.append((float(np.percentile(pos, 95)) if pos.size else 0.0, ci, len(pids),
                     np.percentile(pos, 5) if pos.size else 0, np.median(pos) if pos.size else 0,
                     np.percentile(pos, 95) if pos.size else 0, pos.max() if pos.size else 0,
                     np.percentile(qd, 95) if qd.size else 0, qd.max() if qd.size else 0,
                     both / max(ntot, 1), miss / max(ntot, 1),
                     int(np.median([1 << int(a.bake_level_log2[p]) for p in pids]))))
    rows.sort(reverse=True)
    for p95, ci, npch, p5, p50, p95b, pmax, q95, qmax, both, miss, lvl in rows[:8]:
        print(f"  comp {ci:3d} 片 {npch:4d} L={lvl:2d}  原网格褶幅 p5/p50/p95/max = "
              f"{p5*1000:.1f}/{p50*1000:.1f}/{p95b*1000:.1f}/{pmax*1000:.1f} mm  "
              f"贴图 p95/max = {q95:.1f}/{qmax:.1f} mm  "
              f"多层 {both*100:.1f}%  未命中 {miss*100:.1f}%")
