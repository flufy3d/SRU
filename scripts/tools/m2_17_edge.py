"""刘海下缘位置：参考 vs 金模型，按列取最下面一个「主发块」像素的行号，统计中位差（像素/毫米）。"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path('.').resolve())); sys.path.insert(0, str(Path('scripts').resolve()))
import m2_4b_eval as ev
from sru.asset.format import read_sru
from sru.asset.parts import build_unit_set, load_model

path = sys.argv[1] if len(sys.argv) > 1 else 'tmp/mingyue_5000.sru'
model = load_model(Path('../deepseek-chan-vrm/DeepSeek-chan.vrm'))
units = list(build_unit_set(model).units)
cats, _ = ev.category_table()
cam = ev.make_camera('face')
ref_mask, ref_cat, ref_depth = ev.rasterize_ref(units, cam, cats)
asset = read_sru(Path(path))
fr = ev.render_golden(asset, cam, rate=1.0)
gold_mask = np.asarray(fr.depth) != -1
gcat = ev.golden_cat(fr, asset, cats)
hair = cats.index('头发-主发块')
rows = []
for name, cat in (('ref', ref_cat), ('gold', gcat)):
    m = (ref_mask if name == 'ref' else gold_mask) & (cat == hair)
    ys = np.arange(m.shape[0])[:, None] * np.ones_like(m)
    low = np.where(m.any(0), (ys * m).max(0), -1)
    rows.append(low)
lp, lg = rows
cols = (lp >= 0) & (lg >= 0)
d = (lg[cols] - lp[cols]).astype(float)
print(path, 'cols compared', int(cols.sum()), 'median row delta', float(np.median(d)),
      'p95', float(np.percentile(d, 95)), 'mean', float(d.mean()))
print('negative = 我们的下缘更高（退了一截）；正 = 更低')
