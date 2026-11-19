"""脸皮改走弦收缩的离线实测（不进流水线）：1000 / 1200 / 1387 点，残差与折痕。

对比对象：现在 keep+pin 的脸皮笼（tmp/fit/5000/face_skin_Head_p0.npz 拟合后位置）。
残差用 quadsimp.residual_to_original（到原曲面的距离，毫米）。
"""
import copy
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path('.').resolve()))
from sru.asset import quadsimp, ribbon, meshpatch
from sru.asset.parts import build_unit_set, load_model

m = load_model(Path('../deepseek-chan-vrm/DeepSeek-chan.vrm'))
u = {x.safe_name: x for x in build_unit_set(m).units}['face_skin_Head_p0']
c = u.components[0]
v, t = np.asarray(c.positions), np.asarray(c.triangles)
q, tr, info = ribbon.pair_quads(v, t)
print('face skin v', len(v), 'tris', len(t), 'quad ratio', round(info.get('quad_ratio', 0), 3),
      'tris left', len(tr))
meshes = []
for pv, pt in meshpatch.split_all(v, t):
    if len(pt) < 2:
        continue
    qq, tt, _ = ribbon.pair_quads(pv, pt)
    meshes.append(quadsimp.build_mesh(pv, pt, qq, tt))
n0 = sum(len(x.v) for x in meshes)
print('patches', len(meshes), 'v0', n0)

out = {}
for tgt in (1000, 1200, 1387):
    ms = copy.deepcopy(meshes)
    quadsimp.simplify_group(ms, tgt)
    act = 0
    med = p95 = 0.0
    ws, vals = [], []
    for x in ms:
        quadsimp._compact(x)
        quadsimp.fit_limit_to_surface(x)
        used = np.zeros(len(x.v), bool)
        used[x.quads.ravel()] = True
        act += int(used.sum())
        r = quadsimp.residual_to_original(x)
        ws.append(int(used.sum()))
        vals.append((r['median_mm'], r['p95_mm']))
    med = float(np.average([a for a, _ in vals], weights=ws))
    p95 = float(np.average([b for _, b in vals], weights=ws))
    out[tgt] = {'actual': act, 'median_mm': round(med, 3), 'p95_mm': round(p95, 3)}
    print(f'target {tgt}: actual {act} med {med:.3f} p95 {p95:.3f}', flush=True)

# 现状：keep+pin 拟合后的笼到原曲面的距离
f = Path('tmp/fit/5000/face_skin_Head_p0.npz')
if f.exists():
    d = np.load(f)
    cv = np.asarray(d['vertices'])
    from scipy.spatial import cKDTree
    dist, _ = cKDTree(v).query(cv, k=1)
    print(f'current keep+pin cage: {len(cv)} verts, nearest-original median '
          f'{np.median(dist) * 1000:.3f} mm p95 {np.percentile(dist, 95) * 1000:.3f} mm')
    out['current_keep_pin'] = {'vertices': len(cv),
                               'nearest_median_mm': round(float(np.median(dist) * 1000), 3),
                               'nearest_p95_mm': round(float(np.percentile(dist, 95) * 1000), 3)}
Path('tmp/m2_4f_faceskin.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
print('wrote tmp/m2_4f_faceskin.json')
