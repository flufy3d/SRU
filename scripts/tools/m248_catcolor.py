"""按类别的颜色误差（某个镜头），用来定位「换档后颜色变差」落在哪个零件。"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, r"D:\Projects\SRU")
sys.path.insert(0, r"D:\Projects\SRU\scripts")
from sru import golden  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.parts import build_unit_set, load_model  # noqa: E402
import m2_5_eval as E  # noqa: E402

MODEL = Path(r"D:\Projects\SRU").parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"
shot = sys.argv[1] if len(sys.argv) > 1 else "full"
assets = sys.argv[2:]
model = load_model(MODEL)
units = list(build_unit_set(model).units)
cats, _ = E.category_table()
uvtex = E._unit_uv_and_tex(units, model)
cam = E.make_camera(shot, 800, 600)
rmask, rcat, rdepth, rrgb = E.rasterize_ref(units, cam, cats, uvtex)
rows = {}
for a in assets:
    asset = read_sru(a)
    dm, cm, am = E.dense_maps(asset)
    fr = golden.render_stencil(
        np.asarray(asset.control_points, dtype=np.int64),
        asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
        asset.stencil_weights, __import__("sru.quantize", fromlist=["x"]).quantize_camera(cam, rate=1.0),
        stencil_frac_bits=int(asset.stencil_frac_bits),
        double_sided=np.asarray(asset.patch_double_sided),
        flip=np.asarray(asset.patch_flip), visibility="microquad",
        disp_map=dm, disp_step_q16=np.asarray(asset.bake_disp_step_q16, np.int64),
        alpha_map=am, alpha_threshold=128, normal_after_disp="keep",
        disp_edge=asset.disp_edge)
    gcat = E.golden_cat(fr, asset, cats)
    rgb, keep = golden.deferred_color(fr, color_map=cm, alpha_map=None, ambient=255, diffuse=0)
    rgb = np.asarray(rgb, np.uint8)
    both = np.asarray(keep) & rmask & (gcat == rcat)
    r = {}
    for i, c in enumerate(cats):
        m = both & (rcat == i)
        if m.sum() < 300:
            continue
        r[c] = (int(m.sum()),
                float(np.abs(rgb[m].astype(float) - rrgb[m].astype(float)).mean()),
                E.color_mae_shift(rgb, rrgb, m, rmask, radius=1))
    rows[Path(a).stem] = r
    print(f"[{Path(a).stem}] total 1px "
          f"{E.color_mae_shift(rgb, rrgb, both, rmask, radius=1):.3f}", flush=True)
names = sorted({c for r in rows.values() for c in r})
print(f"{'category':<20}" + "".join(f"{k:>26s}" for k in rows))
for c in names:
    cells = []
    for k, r in rows.items():
        if c in r:
            px, mae, mae1 = r[c]
            cells.append(f"{px:7d} {mae:7.2f} {mae1:7.2f}")
        else:
            cells.append(" " * 23)
    print(f"{c:<20}" + "".join(f"{v:>26s}" for v in cells))
