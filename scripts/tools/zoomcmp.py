"""局部放大对照：原网格（按面法线着色）| 我们（类别色+明暗）。用法: zoomcmp.py <asset> <unit> <comp|-1> <tag> [fov]"""
import sys
sys.path.insert(0, r"D:\Projects\SRU"); sys.path.insert(0, r"D:\Projects\SRU\scripts")
from pathlib import Path
import numpy as np
from PIL import Image
import m2_4b_eval as ev
import m2_26_tri_baseline as tb
from sru.asset.format import read_sru
from sru.asset.parts import build_unit_set, load_model
from sru.raster import Camera, look_at
m = load_model(Path(r"D:\Projects\deepseek-chan-vrm\DeepSeek-chan.vrm"))
units = list(build_unit_set(m).units)
cats, _ = ev.category_table()
asset, UN, CI, TAG = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
u = next(x for x in units if x.safe_name == UN)
v = np.asarray(u.positions if CI < 0 else next(c for c in u.components if c.index == CI).positions, float)
ctr = (v.min(0) + v.max(0)) / 2; ext = float(np.linalg.norm(v.max(0) - v.min(0)))
print("center", ctr.round(4), "ext mm", round(ext * 1000, 1), "verts", len(v))
fov = float(sys.argv[5]) if len(sys.argv) > 5 else 8.0
a = read_sru(Path(asset))
rows = []
for dirv in (np.array([0, 0, 1.0]), np.array([0.8 * (np.sign(ctr[0]) or 1), 0.2, 0.6])):
    dirv = dirv / np.linalg.norm(dirv)
    cam = Camera(width=360, height=360, fov_y_deg=fov, view=look_at(tuple(ctr + dirv * ext * 9), tuple(ctr)))
    fr = ev.render_golden(a, cam, rate=1.0)
    rows.append(np.concatenate([tb.shade(units, cam, cats), np.asarray(ev.recolor(fr, a))[:, :, :3]], 1))
Image.fromarray(np.concatenate(rows, 0)).save(f"D:/Projects/SRU/tmp/zoom_{TAG}.png")
