"""宝石放大对照：原网格（平直着色）/ M2.9 / M2.10，相机对准宝石。"""
import sys, json
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
import m2_4b_eval as ev
from sru.asset.format import read_sru
from sru.asset.parts import build_unit_set, load_model
from sru.raster import Camera, look_at

def _dense(asset, stride=64):
    P = int(asset.num_patches)
    lv = (1 << np.asarray(asset.bake_level_log2, dtype=np.int64)).reshape(P)
    dm = np.zeros((P, stride, stride), dtype=np.int64)
    cm = np.zeros((P, stride, stride), dtype=np.int64)
    am = np.full((P, stride, stride), 255, dtype=np.int64)
    for p in range(P):
        L = int(lv[p]); li = (np.arange(stride) * L) // stride
        dm[p] = np.asarray(asset.bake_disp[p]).reshape(L, L)[li][:, li]
        cm[p] = np.asarray(asset.bake_color[p]).reshape(L, L)[li][:, li]
        am[p] = np.asarray(asset.bake_alpha[p]).reshape(L, L)[li][:, li]
    return dm, cm, am


model = load_model(Path('../deepseek-chan-vrm/DeepSeek-chan.vrm'))
units = list(build_unit_set(model).units)
UN, CI, TAG = sys.argv[1], int(sys.argv[2]), sys.argv[3]
u = next(x for x in units if x.safe_name == UN)
c = next(x for x in u.components if x.index == CI)
v = np.asarray(c.positions, np.float64)
ctr = (v.min(0) + v.max(0)) / 2
ext = float(np.linalg.norm(v.max(0) - v.min(0)))
print('bbox', v.min(0).round(4), v.max(0).round(4))
eye0, tgt0, fov0 = ev.PRESETS['upper']
d = np.asarray(eye0, float) - np.asarray(tgt0, float)
d /= np.linalg.norm(d)
out = []
side = np.sign(ctr[0]) if abs(ctr[0]) > 0.03 else 1.0
for tag, dirv in (('front', d), ('side', d + np.array([1.5 * side, 0.3, 0.0]))):
    dirv = dirv / np.linalg.norm(dirv)
    cam = Camera(width=400, height=400, fov_y_deg=8.0, view=look_at(tuple(ctr + dirv * ext * 12), tuple(ctr)))
    cats, colors = ev.category_table()
    # 原网格：只画上衣单元，按面法线着色
    x, y, dep = ev.project(cam, np.concatenate([np.asarray(cc.positions) for cc in u.components]))
    V = np.concatenate([np.asarray(cc.positions, np.float64) for cc in u.components])
    off = np.cumsum([0] + [cc.positions.shape[0] for cc in u.components])
    T = np.concatenate([np.asarray(cc.triangles, np.int64) + off[k] for k, cc in enumerate(u.components)])
    img = np.full((400, 400, 3), 255, np.uint8); zb = np.full((400, 400), 1e9)
    n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    sh = np.abs(n @ dirv)
    tcomp = np.concatenate([np.full(len(cc.triangles), cc.index) for cc in u.components])
    for ti, t in enumerate(T):
        px, py, pz = x[t], y[t], dep[t]
        x0, x1 = int(max(0, np.floor(px.min()))), int(min(399, np.ceil(px.max())))
        y0, y1 = int(max(0, np.floor(py.min()))), int(min(399, np.ceil(py.max())))
        if x1 < x0 or y1 < y0:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + .5, np.arange(y0, y1 + 1) + .5)
        den = (py[1] - py[2]) * (px[0] - px[2]) + (px[2] - px[1]) * (py[0] - py[2])
        if abs(den) < 1e-9:
            continue
        a = ((py[1] - py[2]) * (gx - px[2]) + (px[2] - px[1]) * (gy - py[2])) / den
        b = ((py[2] - py[0]) * (gx - px[2]) + (px[0] - px[2]) * (gy - py[2])) / den
        w = 1 - a - b
        ins = (a >= 0) & (b >= 0) & (w >= 0)
        z = a * pz[0] + b * pz[1] + w * pz[2]
        sub = zb[y0:y1 + 1, x0:x1 + 1]; m = ins & (z < sub)
        sub[m] = z[m]
        img[y0:y1 + 1, x0:x1 + 1][m] = (np.array([90, 120, 220] if tcomp[ti] == CI else [150, 150, 150]) * (0.35 + 0.65 * sh[ti])).astype(np.uint8)
    row = [img]
    for p in ('tmp/m2_16_base.sru', 'tmp/mingyue_5000.sru'):
        asset = read_sru(Path(p))
        fr = ev.render_golden(asset, cam, rate=1.0)
        row.append(np.asarray(ev.recolor(fr, asset))[:, :, :3])
    out.append(np.concatenate(row, 1))
Image.fromarray(np.concatenate(out, 0)).save(f'tmp/zoom_{TAG}.png')
print('ok')
