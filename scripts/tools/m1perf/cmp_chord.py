import sys
root, tag = sys.argv[1], sys.argv[2]
sys.path.insert(0, root); sys.path.insert(0, root + "/scripts")
import numpy as np
from sru import golden, quantize, scenes
from sru.raster import Camera, look_at
out = {}
for nm, sc, cam in (
    ("teapot", scenes.teapot(), Camera(width=200, height=150, fov_y_deg=30.0, view=look_at((0.9,0.9,2.6),(0.0,0.25,0.0)))),
    ("torus", scenes.torus(), Camera(width=160, height=160, fov_y_deg=30.0, view=look_at((0.0,2.4,2.4),(0.0,0.0,0.0)))),
):
    ctrl_q, index, basis = quantize.quantize_scene(sc)
    camq = quantize.quantize_camera(cam, rate=1.0)
    fr = golden.render(ctrl_q, index, basis, camq, visibility="microquad", g_px=6,
                       chord_px=0.07, double_sided=sc.double_sided, flip=sc.flip)
    for k in ("depth", "patch_id", "u", "v", "normal", "gbuffer"):
        out[f"{nm}_{k}"] = np.asarray(getattr(fr, k))
    out[f"{nm}_q"] = np.array([fr.stats["quads"], fr.stats["vertices"], fr.stats["subpatches"],
                               fr.stats["chord_raised_patches"], fr.stats["writes"]], np.int64)
np.savez(f"D:/Projects/SRU/tmp/m1perf/chord_{tag}.npz", **out)
print(tag, {k: out[k].tolist() for k in out if k.endswith("_q")})
