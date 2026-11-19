import sys, numpy as np
from pathlib import Path
sys.path.insert(0, '.')
from sru.asset.parts import build_unit_set, load_model
from sru.asset import bake as bk
model = load_model(Path('../deepseek-chan-vrm/DeepSeek-chan.vrm'))
u = next(x for x in build_unit_set(model).units if x.safe_name == 'skirt_Spring_59_skirt_p0')
ov = np.asarray(u.positions, np.float64); tris = np.asarray(u.triangles, np.int64).reshape(-1, 3)
print('unit', u.mesh_name, u.node_name, u.prim_index, 'V', len(ov), 'T', len(tris))
tri_uv, m = bk._prim_uv_tris(model, u.mesh_name, u.node_name, int(u.prim_index), ov, tris)
print('matched', m.mean())
mi = next(i for i, mm in enumerate(model.meshes) if mm.name == u.mesh_name)
tex = bk._material_texture(model, model.meshes[mi].primitives[int(u.prim_index)].material, {})
rgb, _ = bk._sample_tex(tex, tri_uv.mean(1))
c = np.load('tmp/cage_grid/5000/skirt_Spring_59_skirt_p0.npz'); o = np.load('tmp/cage_grid/5000/orig/skirt_Spring_59_skirt_p0.npz')
oc = o['orig_comp']; ot = o['triangles']
print('orig npz V', len(o['vertices']), 'T', len(ot), 'same order as unit:', len(ot) == len(tris) and np.array_equal(ot, tris))
tc = oc[ot[:, 0]]
cc = c['cage_comp']
for k in np.unique(tc):
    s = tc == k
    col = rgb[s].reshape(-1, 3).mean(0).round(0) if len(ot) == len(tris) else None
    v = o['vertices'][oc == k]
    print(f"comp {k}: tris {int(s.sum())} mean tex colour {col} bbox y {v[:,1].min():.2f}..{v[:,1].max():.2f} r {np.hypot(v[:,0], v[:,2]).max():.2f} cage pts {int((cc == k).sum())}")
