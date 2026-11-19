"""默认模式逐位不变的对照：同一份资产、同一相机，渲染后存 npz。"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))          # 用当前工作目录里的 sru
sys.path.insert(0, str(Path.cwd() / "scripts"))

from sru import golden, quantize  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.raster import Camera, look_at  # noqa: E402
import m2_5_eval as E  # noqa: E402

tag = sys.argv[1]
backend = sys.argv[2] if len(sys.argv) > 2 else "cpu"
from sru import xp  # noqa: E402
xp.set_backend(backend)

a = read_sru("D:/Projects/SRU/tmp/mingyue_5000.sru")
dm, cm, am = E.dense_maps(a)
out = {}
cams = (((0, 1.40, 1.75), (0, 1.40, 0), 30.0, (320, 240)),
        ((0, 1.50, 0.55), (0, 1.50, 0), 25.0, (240, 240)))
for i, (eye, tgt, fov, wh) in enumerate(cams):
    cam = Camera(width=wh[0], height=wh[1], fov_y_deg=fov, view=look_at(eye, tgt))
    f = golden.render_stencil(
        np.asarray(a.control_points, dtype=np.int64), a.patch_neighbors,
        a.patch_row_template, a.patch_row_local, a.stencil_weights,
        quantize.quantize_camera(cam, rate=1.0),
        stencil_frac_bits=int(a.stencil_frac_bits),
        double_sided=np.asarray(a.patch_double_sided),
        flip=np.asarray(a.patch_flip), visibility="microquad",
        disp_map=dm, disp_step_q16=np.asarray(a.bake_disp_step_q16, np.int64),
        alpha_map=am, alpha_threshold=128)
    rgb, keep = golden.deferred_color(f, color_map=cm, ambient=255, diffuse=0)
    out[f"depth{i}"] = np.asarray(f.depth)
    out[f"pid{i}"] = np.asarray(f.patch_id)
    out[f"u{i}"] = np.asarray(f.u)
    out[f"v{i}"] = np.asarray(f.v)
    out[f"gb{i}"] = np.asarray(f.gbuffer)
    out[f"rgb{i}"] = np.asarray(rgb)
    out[f"keep{i}"] = np.asarray(keep)
np.savez(f"D:/Projects/SRU/tmp/cmp44_{tag}.npz", **out)
print("saved", tag)
