import sys, numpy as np
sys.path.insert(0, '.')
from sru.asset import meshpatch, quadsimp as qs, gridcage as gc
from sru.asset.ribbon import pair_quads
o = np.load('tmp/cage_grid/5000/orig/skirt_Spring_59_skirt_p0.npz')
V, T, oc = o['vertices'], o['triangles'], o['orig_comp']
for comp in (2, 0):
    sel = oc[T[:, 0]] == comp
    idx = np.unique(T[sel]); rm = -np.ones(len(V), int); rm[idx] = np.arange(len(idx))
    pv0, pt0 = V[idx], rm[T[sel]]
    area = 0.5 * np.linalg.norm(np.cross(pv0[pt0[:, 1]] - pv0[pt0[:, 0]], pv0[pt0[:, 2]] - pv0[pt0[:, 0]]), axis=1).sum()
    print('comp', comp, 'V', len(pv0), 'T', len(pt0), 'area m2', round(area, 3), 'patches', [(len(a), len(b)) for a, b in meshpatch.split_all(pv0, pt0)])
    for pv, pt in meshpatch.split_all(pv0, pt0):
        if len(pt) < 4: continue
        q, t, _ = pair_quads(pv, pt)
        for tg in (120, 60, 30):
            m = qs.build_mesh(pv, pt, q, t)
            qs.simplify(m, tg); qs._compact(m); qs.fit_limit_to_surface(m)
            r = qs.residual_to_original(m)
            print(f'   patch V {len(pv)} quads {len(q)} tris {len(t)} -> target {tg}: V {len(m.v)} Q {len(m.quads)} p95 {r["p95_mm"]:.1f} max {r["max_mm"]:.1f} mm')
