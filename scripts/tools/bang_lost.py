"""脸部镜头：参考是主发块、金模型不是的像素里，原网格刘海的深度与金模型深度谁在前。"""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
import m2_4b_eval as ev
from sru.asset.format import read_sru
from sru.asset.parts import build_unit_set, load_model
from PIL import Image

model = load_model(Path('../deepseek-chan-vrm/DeepSeek-chan.vrm'))
units = list(build_unit_set(model).units)
cats, colors = ev.category_table()
cam = ev.make_camera('face')
asset = read_sru(Path('tmp/mingyue_5000.sru'))
frame = ev.render_golden(asset, cam, rate=1.0)
gd = np.asarray(frame.depth, np.float64) / 65536.0
gcat = ev.golden_cat(frame, asset, cats)
rmask, rcat, rdepth = ev.rasterize_ref(units, cam, cats)
ci = {c: i for i, c in enumerate(cats)}
main, swing, skin = ci['头发-主发块'], ci['头发-摇摆束'], ci['脸皮']
for tgt, tname in ((skin, '脸皮'), (swing, '摇摆束')):
    L = (rcat == main) & (gcat == tgt)
    dd = (gd[L] - rdepth[L]) * 1000
    print(f"参考=主发块 金模型={tname}: {int(L.sum())} px; 金模型深度-参考深度 mm p5 {np.percentile(dd,5):.1f} p25 {np.percentile(dd,25):.1f} p50 {np.median(dd):.1f} p75 {np.percentile(dd,75):.1f} p95 {np.percentile(dd,95):.1f}")
# 参考里这些像素下方（被刘海挡住的）是什么无从得知；看金模型在这些像素的深度是否比参考刘海更远（刘海缺失）还是更近（别的东西挡在前面）
L = (rcat == main) & (gcat == skin)
img = np.zeros(L.shape + (3,), np.uint8); img[rcat == main] = (90, 90, 90); img[(rcat == main) & (gcat == main)] = (200, 160, 80)
img[L] = (255, 60, 60); img[(rcat == main) & (gcat == swing)] = (60, 120, 255)
Image.fromarray(img).save('tmp/bang_lost.png')

R = (rcat == main); G = (gcat == main)
print('ref main px', int(R.sum()), 'golden main px', int(G.sum()), 'ref&~gold', int((R & ~G).sum()), 'gold&~ref', int((G & ~R).sum()))
best = []
for dy in range(-12, 13, 2):
    for dx in range(-12, 13, 2):
        S = np.roll(np.roll(G, dy, 0), dx, 1)
        best.append(((R & S).sum() / max((R | S).sum(), 1), dx, dy))
best.sort(reverse=True); print('best shifts (IoU, dx, dy) of golden mask:', [(round(float(a), 4), b, c) for a, b, c in best[:4]], 'no shift', [round(float(a), 4) for a, b, c in best if b == 0 and c == 0])
img2 = np.zeros(R.shape + (3,), np.uint8); img2[R & G] = (200, 160, 80); img2[R & ~G] = (255, 60, 60); img2[G & ~R] = (60, 255, 60)
Image.fromarray(img2).save('tmp/bang_lost2.png')
