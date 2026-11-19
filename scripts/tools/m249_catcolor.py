"""M2.49：按类别的颜色误差与孤立色点（某个镜头 / 近景），用来定位取色变化落在哪个零件。

    python tmp/m249_catcolor.py <shot> <asset> [asset...]

`shot` 可以是 full / upper / face / face_closeup / mouth_closeup。
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, r"D:\Projects\SRU")
sys.path.insert(0, r"D:\Projects\SRU\scripts")
from sru import golden, quantize  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.parts import build_unit_set, load_model  # noqa: E402
from sru.raster import Camera, look_at  # noqa: E402
import m2_5_eval as E  # noqa: E402
import m2_46_cmp as C46  # noqa: E402

MODEL = Path(r"D:\Projects\SRU").parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"
shot = sys.argv[1] if len(sys.argv) > 1 else "full"
assets = sys.argv[2:]
model = load_model(MODEL)
units = list(build_unit_set(model).units)
cats, _ = E.category_table()
uvtex = E._unit_uv_and_tex(units, model)
if shot == "face_closeup":
    cam = C46.cameras(units, model, 420)["face"]
elif shot == "mouth_closeup":
    cam = Camera(width=480, height=480, fov_y_deg=4.0,
                 view=look_at((0.0, 1.45, 1.45), (0.0, 1.45, 0.0)))
else:
    cam = E.make_camera(shot, 800, 600)
rmask, rcat, rdepth, rrgb = E.rasterize_ref(units, cam, cats, uvtex)
rows = {}
for a in assets:
    asset = read_sru(a)
    dm, cm, am = E.dense_maps(asset)
    fr = golden.render_stencil(
        np.asarray(asset.control_points, dtype=np.int64),
        asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
        asset.stencil_weights, quantize.quantize_camera(cam, rate=1.0),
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
    from m2_48_eval import isolated_color_dots
    _n, bycat_dots = isolated_color_dots(rgb, rrgb, both, rmask, gcat, cats)
    r = {}
    for i, c in enumerate(cats):
        m = both & (rcat == i)
        if m.sum() < 300:
            continue
        r[c] = (int(m.sum()),
                float(np.abs(rgb[m].astype(float) - rrgb[m].astype(float)).mean()),
                E.color_mae_shift(rgb, rrgb, m, rmask, radius=1),
                int(bycat_dots.get(c, 0)))
    rows[Path(a).stem] = r
    print(f"[{Path(a).stem}] total 1px "
          f"{E.color_mae_shift(rgb, rrgb, both, rmask, radius=1):.3f} "
          f"dots {sum(bycat_dots.values())}", flush=True)
names = sorted({c for r in rows.values() for c in r})
print(f"{'category':<20}" + "".join(f"{k:>30s}" for k in rows))
for c in names:
    cells = []
    for k, r in rows.items():
        if c in r:
            px, mae, mae1, dots = r[c]
            cells.append(f"{px:7d} {mae:7.2f} {mae1:7.2f} {dots:5d}")
        else:
            cells.append(" " * 27)
    print(f"{c:<20}" + "".join(f"{v:>30s}" for v in cells))
Path(f"tmp/m249_catcolor_{shot}.json").write_text(
    json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote", f"tmp/m249_catcolor_{shot}.json")
