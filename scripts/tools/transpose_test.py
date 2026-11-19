import sys
sys.path.insert(0, r"D:\Projects\SRU")
import numpy as np
from PIL import Image
from sru.asset.format import read_sru
from sru.asset.parts import build_unit_set, load_model
import scripts.m2_5_eval as ev
a = read_sru(r"D:\Projects\SRU\tmp\mingyue_5000.sru")
m = load_model(r"D:\Projects\deepseek-chan-vrm\DeepSeek-chan.vrm")
units = build_unit_set(m).units
cats, _ = ev.category_table()
uvtex = ev._unit_uv_and_tex(units, m)
dm, cm, am = ev.dense_maps(a)
print('cm', type(cm), getattr(cm, 'shape', None), getattr(cm, 'dtype', None))
cam = ev.make_camera('face')
rmask, rcat, rdepth, rrgb = ev.rasterize_ref(units, cam, cats, uvtex)
frame = ev.render(a, cam, disp_map=dm, alpha_map=None)
gcat = ev.golden_cat(frame, a, cats)
variants = {'as-is': cm, 'transpose': np.swapaxes(cm, 1, 2), 'flip-u': cm[:, ::-1], 'flip-v': cm[:, :, ::-1], 'transpose+flip-u': np.swapaxes(cm, 1, 2)[:, ::-1], 'transpose+flip-v': np.swapaxes(cm, 1, 2)[:, :, ::-1]}
for name, c in variants.items():
    rgb, keep = ev.golden.deferred_color(frame, color_map=np.ascontiguousarray(c), ambient=255, diffuse=0)
    match = keep & rmask & (gcat == rcat)
    diff = np.abs(rgb.astype(np.int64) - rrgb.astype(np.int64)).mean(-1)
    out = [f'{name}: MAE {diff[match].mean():.2f}']
    for cn in ('眼睛-虹膜', '脸皮', '头发-主发块', '眼睛-眼白'):
        s = match & (rcat == cats.index(cn)); out.append(f'{cn} {diff[s].mean():.1f}')
    print(' | '.join(out))
    if name in ('as-is', 'transpose'):
        Image.fromarray(np.concatenate([rrgb, rgb], 1)).save(f'tmp/transpose_{name}.png')
