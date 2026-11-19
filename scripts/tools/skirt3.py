import sys, numpy as np
sys.path.insert(0, '.')
from sru.asset import meshpatch, quadsimp as qs
from sru.asset.ribbon import pair_quads
o = np.load('tmp/cage_grid/5000/orig/skirt_Spring_59_skirt_p0.npz')
V, T, oc = o['vertices'], o['triangles'], o['orig_comp']
sel = oc[T[:, 0]] == 0
idx = np.unique(T[sel]); rm = -np.ones(len(V), int); rm[idx] = np.arange(len(idx))
pv, pt = V[idx], rm[T[sel]]
q, t, _ = pair_quads(pv, pt)
for tg in (1000, 700, 500, 350, 250):
    m = qs.build_mesh(pv, pt, q, t)
    qs.simplify(m, tg); qs._compact(m); qs.fit_limit_to_surface(m)
    r = qs.residual_to_original(m)
    print(f'target {tg}: V {len(m.v)} Q {len(m.quads)} tris {len(m.tris)} p50 {r["median_mm"]:.1f} p95 {r["p95_mm"]:.1f} max {r["max_mm"]:.1f} mm')
