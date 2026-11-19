"""脸部镜头：参考的「主发块」与我们画出来的「脸皮/未覆盖」的差，按连通块列出来。

输出 tmp/m2_4f_hairdiff.png（左：参考主发块；中：我们的主发块；右：缺失块标色）+ 终端表。
"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

sys.path.insert(0, str(Path('.').resolve()))
sys.path.insert(0, str(Path('scripts').resolve()))
import m2_4b_eval as ev
from sru.asset.parts import build_unit_set, load_model
from sru.asset.format import read_sru

BUDGET = 5000
m = load_model(Path('../deepseek-chan-vrm/DeepSeek-chan.vrm'))
units = list(build_unit_set(m).units)
cats, colors = ev.category_table()
cam = ev.make_camera('face')
ref_mask, ref_cat, ref_depth = ev.rasterize_ref(units, cam, cats)
asset = read_sru(Path(f'tmp/mingyue_{BUDGET}.sru'))
frame = ev.render_golden(asset, cam, rate=1.0)
gold_mask = np.asarray(frame.depth) != -1
gcat = ev.golden_cat(frame, asset, cats)
cat_id = {c: i for i, c in enumerate(cats)}

hair = cat_id['头发-主发块']
skin = cat_id['脸皮']
swing = cat_id['头发-摇摆束']

ref_hair = ref_mask & (ref_cat == hair)
gold_hair = gold_mask & (gcat == hair)
lost = ref_hair & ~gold_hair                       # 参考是主发块、我们没画成主发块
print('ref hair px', int(ref_hair.sum()), 'gold hair px', int(gold_hair.sum()),
      'lost', int(lost.sum()))
lab_gold = np.bincount(gcat[lost & gold_mask].astype(np.int64), minlength=len(cats))
lab_ref = np.bincount(ref_cat[lost].astype(np.int64), minlength=len(cats))
for i, c in enumerate(cats):
    if lab_ref[i] or lab_gold[i]:
        print(f'  lost-> ref {c:12s} {int(lab_ref[i]):6d}   gold {c:12s} {int(lab_gold[i]):6d}')

# 连通块
lab, n = ndimage.label(lost)
print('lost components', n)
rows = []
for k in range(1, n + 1):
    ys, xs = np.nonzero(lab == k)
    if len(ys) < 40:
        continue
    # 这块在参考里是什么类别（多数票）
    rl = np.bincount(ref_cat[ys, xs].astype(np.int64), minlength=len(cats)).argmax()
    gl = np.bincount(gcat[ys, xs][gold_mask[ys, xs]].astype(np.int64),
                     minlength=len(cats)).argmax() if gold_mask[ys, xs].any() else -1
    rows.append((len(ys), int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max()),
                 cats[rl], '未覆盖' if gl < 0 else cats[gl]))
rows.sort(reverse=True)
for r in rows:
    print(f'  {r[0]:6d} px  x[{r[1]}:{r[2]}] y[{r[3]}:{r[4]}]  ref {r[5]:12s} -> {r[6]}')

# 图：左参考主发块，中我们主发块，右把「缺失块」涂红叠在参考类别图上
img = np.zeros((600, 800 * 3, 3), np.uint8)
base = ev.colorize_cat(ref_cat, cats)
img[:, :800] = base
img[:, 800:1600] = np.where(gold_mask[..., None], base, 0)
right = base.copy()
right[lost] = (255, 0, 0)
img[:, 1600:] = right
im = Image.fromarray(img)
d = ImageDraw.Draw(im)
d.text((6, 6), 'reference cat map (hair brown)', fill=(255, 255, 255))
d.text((806, 6), 'our cat map (same ref colors)', fill=(255, 255, 255))
d.text((1606, 6), f'lost main-hair pixels in red: {int(lost.sum())}', fill=(255, 255, 255))
im.save('tmp/m2_4f_hairdiff.png')
print('wrote tmp/m2_4f_hairdiff.png')
