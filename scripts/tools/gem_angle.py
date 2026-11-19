"""宝石：不同折痕角度阈值、减不减面，极限曲面的着色图（正面 x-y 投影）。"""
import sys, numpy as np
sys.path.insert(0, '.')
from sru.asset import quadsimp as qs, meshpatch
from sru.asset.ribbon import pair_quads
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection, LineCollection

unit, comp = 'upper_body_Body_p0', 13
o = np.load(f"tmp/cage_grid/5000/orig/{unit}.npz")
V, T, oc = o["vertices"], o["triangles"], o["orig_comp"]
sel = oc[T[:, 0]] == comp
idx = np.unique(T[sel]); rm = -np.ones(len(V), int); rm[idx] = np.arange(len(idx))
pv, pt = V[idx], rm[T[sel]]
# 二面角分布
e = {}
n = np.cross(pv[pt[:, 1]] - pv[pt[:, 0]], pv[pt[:, 2]] - pv[pt[:, 0]]); n /= np.linalg.norm(n, axis=1, keepdims=True)
for fi, t in enumerate(pt):
    for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
        e.setdefault((min(a, b), max(a, b)), []).append(fi)
ang = np.array([np.degrees(np.arccos(np.clip(n[f[0]] @ n[f[1]], -1, 1))) for f in e.values() if len(f) == 2])
print('edges', len(e), 'dihedral histogram (deg):', np.histogram(ang, bins=[0, 1, 5, 10, 20, 30, 40, 50, 70, 90, 181])[0])

cases = [(50, 3, 24), (50, 3, 999), (25, 1, 999), (10, 1, 999), (3, 1, 999)]
fig, axs = plt.subplots(1, len(cases) + 1, figsize=(5 * (len(cases) + 1), 6))
def shade(ax, v, polys, title):
    p = v[polys]
    nn = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]); nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-12
    front = nn[:, 2] > 0
    if front.sum() < len(p) / 4:
        front = nn[:, 2] < 0
    L = np.array([0.4, 0.5, 0.77])
    s = np.clip(np.abs(nn @ L), 0, 1)
    order = np.argsort(p[:, :, 2].mean(1))
    col = np.stack([0.35 * s + .1, 0.47 * s + .1, 0.86 * s + .1], 1)
    ax.add_collection(PolyCollection(p[order][:, :, :2], facecolors=col[order], edgecolors='none'))
    ax.set_title(title, fontsize=9); ax.autoscale(); ax.set_aspect('equal'); ax.axis('off')
shade(axs[0], pv, pt, f'original {len(pv)} verts')
for k, (a, mc, tg) in enumerate(cases):
    cr = qs.detect_creases(pv, pt, angle_deg=float(a), min_chain=mc)
    quads, tris, st = pair_quads(pv, pt, forbid=cr if len(cr) else None)
    m = qs.build_mesh(pv, pt, quads, tris, crease=cr if len(cr) else None)
    if tg < len(pv):
        qs.simplify(m, tg)
    qs._compact(m)
    nt = len(m.tris)
    q = m.quads
    if nt:
        q = np.concatenate([q, np.concatenate([m.tris, m.tris[:, 2:3]], 1)])
    r = qs.residual_to_original(m)
    print(f"angle {a} chain {mc} target {tg}: creases {len(cr)} V {len(m.v)} Q {len(m.quads)} tris {nt} max {r['max_mm']:.2f} mm")
    # 细分看极限形状（三角形当退化四边面画不了细分，这里只细分四边面）
    sv, sq, par, c2, sh = m.v, m.quads, None, (m.fixed | m.feature), (m.crease if m.crease is not None and len(m.crease) else None)
    for _ in range(3):
        sv, sq, par, c2, sh = qs._subdivide(sv, sq, c2, par, sh)
    tri = np.concatenate([sq[:, [0, 1, 2]], sq[:, [0, 2, 3]]])
    shade(axs[k + 1], sv, tri, f'angle {a} target {tg}: V {len(m.v)} tris {nt} max {r["max_mm"]:.2f}mm')
plt.tight_layout(); plt.savefig('tmp/gem_angle.png', dpi=60)
