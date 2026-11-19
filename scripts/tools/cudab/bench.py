"""单帧计时（3 机位，第 16 帧，带贴图）。用法：
    python tmp/cudab/bench.py <cpu|cuda> <cam 0|1|2> [reps]

输出：首帧秒数（GPU 含贴图上传与内核编译）与预热后 reps 次的秒数。
"""
import sys
import time

sys.path.insert(0, "D:/Projects/SRU")
sys.path.insert(0, "D:/Projects/SRU/scripts")

import numpy as np

from sru import clips, control_update as C, motion as M, spring as SP
from sru import golden, quantize, xp
from sru.asset.format import read_sru
from sru.raster import Camera, look_at

import m2_5_eval as E

CAMS = (
    ((0, 1.35, 1.45), (0, 1.30, 0), 30.0, (400, 300)),
    ((0, 1.44, 1.45), (0, 1.44, 0), 3.2, (480, 480)),
    ((0, 0.9, 3.2), (0, 0.9, 0), 30.0, (300, 400)),
)
backend = sys.argv[1] if len(sys.argv) > 1 else "cpu"
cam_i = int(sys.argv[2]) if len(sys.argv) > 2 else 0
reps = int(sys.argv[3]) if len(sys.argv) > 3 else 3

asset = read_sru("tmp/mingyue_5000.sru")
dm, cm, _am = E.dense_maps(asset)
data = C.ControlUpdateData.from_asset(asset)
pose = M.PoseRig.from_asset(asset)
rig = SP.SpringRig(pose, asset.spring_data, asset.bone_nodes)
motion, fps, _ = clips.clip_argument("expression_combo")
sim = SP.SpringSimulator(rig)
m = np.asarray(motion[16], float)
for _ in range(30):
    sim.advance(m, 1 / 60)
rot, tr = M.quantize_skin_matrices(pose.skin_matrices_float(m, sim, 1 / 24))
ctrl = np.asarray(C.update(
    data, M.quantize_expression_weights(
        M.expression_weight_vector(m, asset.expression_names)), rot, tr), np.int64)
eye, tgt, fov, wh = CAMS[cam_i]
camq = quantize.quantize_camera(
    Camera(width=wh[0], height=wh[1], fov_y_deg=fov, view=look_at(eye, tgt)),
    rate=1.0)
dmq = np.asarray(asset.bake_disp_step_q16, dtype=np.int64)


def one():
    t = time.perf_counter()
    f = golden.render_stencil(
        ctrl, asset.patch_neighbors, asset.patch_row_template,
        asset.patch_row_local, asset.stencil_weights, camq,
        stencil_frac_bits=int(asset.stencil_frac_bits),
        double_sided=np.asarray(asset.patch_double_sided),
        flip=np.asarray(asset.patch_flip), visibility="microquad",
        disp_map=dm, disp_step_q16=dmq)
    rgb, keep = golden.deferred_color(f, color_map=cm, ambient=255, diffuse=0)
    xp.sync()
    return f, rgb, keep, time.perf_counter() - t


xp.set_backend(backend)
xp.sync()
xp.clear_cache()
f, rgb, keep, first = one()
ts = []
for _ in range(reps):
    f, rgb, keep, dt = one()
    ts.append(dt)
print("%s cam%d first %.2f reps %s min %.2f" % (
    backend, cam_i, first, " ".join("%.2f" % t for t in ts), min(ts)),
    {k: f.stats.get(k) for k in ("writes", "quads", "subpatches")}, flush=True)
np.save(f"tmp/cudab/depth_{backend}_{cam_i}.npy", f.depth)
np.save(f"tmp/cudab/rgb_{backend}_{cam_i}.npy", rgb)
