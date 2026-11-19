"""带贴图对照：原网格（加表情位移）| 我们的资产。用法: exprcmp.py <expr|neutral> <tag> <fov> <cy> [cx] [w h] [asset]"""
import sys, types
sys.path.insert(0, "D:/Projects/SRU"); sys.path.insert(0, "D:/Projects/SRU/scripts")
import numpy as np
from PIL import Image
from sru import xp; xp.set_backend("cuda")
from sru import golden, quantize
from sru.asset.format import read_sru
from sru.asset.parts import build_unit_set, load_model
from sru.asset.rig import expression_control_points
from sru.raster import Camera, look_at
import m2_5_eval as E, m2_6_rig as R
name, tag, fov, cy = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
cx = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
w, h = (int(sys.argv[6]), int(sys.argv[7])) if len(sys.argv) > 7 else (480, 480)
asset = read_sru(sys.argv[8] if len(sys.argv) > 8 else "tmp/mingyue_5000.sru")
model = load_model("D:/Projects/deepseek-chan-vrm/DeepSeek-chan.vrm")
units = list(build_unit_set(model).units)
cam = Camera(width=w, height=h, fov_y_deg=fov, view=look_at((cx, cy, 1.45), (cx, cy, 0.0)))
uvtex = E._unit_uv_and_tex(units, model)
cats, _ = E.category_table()
if name != "neutral":
    rig = R.build_rig(model, R.load_fitted_units(5000), verbose=False)
    e = rig.expression_index(name)
    byname = {getattr(u, "safe_name", getattr(u, "name", None)): u for u in rig.units}
    shim = []
    for u in units:
        ru = byname.get(u.safe_name)
        pos = np.asarray(u.positions, float)
        if ru is not None and ru.expr_target is not None and np.asarray(ru.orig_vertices).shape == pos.shape:
            pos = np.asarray(ru.orig_vertices, float) + ru.expr_target[e]
        elif ru is None: print("no rig unit for", u.safe_name)
        s = types.SimpleNamespace(positions=pos, triangles=u.triangles, category=u.category)
        shim.append(s)
    cp = np.asarray(expression_control_points(asset, name), np.int64)
else:
    shim = units; cp = np.asarray(asset.control_points, np.int64)
res = E.rasterize_ref(shim, cam, cats, uvtex)
rmask, rgb_ref = res[0], res[3]
ref = np.full((h, w, 3), 235, np.uint8); ref[rmask] = rgb_ref[rmask]
dm, cm, _ = E.dense_maps(asset)
from sru.asset.render import render_kwargs
fr = golden.render_stencil(cp, asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local, asset.stencil_weights,
    quantize.quantize_camera(cam, rate=1.0), stencil_frac_bits=int(asset.stencil_frac_bits), double_sided=np.asarray(asset.patch_double_sided),
    flip=np.asarray(asset.patch_flip), visibility="microquad", **render_kwargs(asset, disp_map=dm))
rgb, keep = golden.deferred_color(fr, color_map=cm, ambient=255, diffuse=0)
ours = np.full((h, w, 3), 235, np.uint8); ours[np.asarray(keep)] = np.asarray(rgb, np.uint8)[np.asarray(keep)]
Image.fromarray(np.concatenate([ref, ours], 1)).save(f"tmp/expr_{tag}.png")
np.save(f"tmp/expr_{tag}_pid.npy", np.asarray(fr.patch_id))
print("saved", f"tmp/expr_{tag}.png")
