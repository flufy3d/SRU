"""分阶段计时（CPU 与 GPU 后端）。用法：
    python tmp/cudab/prof.py <cam 0|1|2> <cpu|cuda> [reps]

cam: 0 胸像 400x300 / 1 脸部近景 480x480 / 2 全身 300x400（第 16 帧，带贴图）。
GPU 首帧（含贴图上传与内核编译）单独计时。
"""
import collections
import sys
import time

sys.path.insert(0, "D:/Projects/SRU")
sys.path.insert(0, "D:/Projects/SRU/scripts")

import numpy as np

from sru import clips, control_update as C, motion as M, spring as SP
from sru import fill as F, golden, quantize, xp
from sru.asset.format import read_sru
from sru.raster import Camera, look_at

import m2_5_eval as E

CAMS = (
    ((0, 1.35, 1.45), (0, 1.30, 0), 30.0, (400, 300)),
    ((0, 1.44, 1.45), (0, 1.44, 0), 3.2, (480, 480)),
    ((0, 0.9, 3.2), (0, 0.9, 0), 30.0, (300, 400)),
)

cam_i = int(sys.argv[1]) if len(sys.argv) > 1 else 0
backend = sys.argv[2] if len(sys.argv) > 2 else "cpu"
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
cam = Camera(width=wh[0], height=wh[1], fov_y_deg=fov, view=look_at(eye, tgt))
camq = quantize.quantize_camera(cam, rate=1.0)
dmq = np.asarray(asset.bake_disp_step_q16, dtype=np.int64)
term_idx, term_w, Kmax = golden.build_stencil_terms(
    asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
    asset.stencil_weights)
P = int(term_idx.shape[0])
index = np.arange(P * 16, dtype=np.int64).reshape(P, 4, 4)

times = collections.Counter()


def wrap(name, fn):
    def inner(*a, **k):
        xp.sync()
        t = time.perf_counter()
        r = fn(*a, **k)
        xp.sync()
        times[name] += time.perf_counter() - t
        return r
    return inner


for nm in ("_fill_quads", "_resolve", "hiz_cull", "_pack_frame"):
    setattr(F, nm, wrap(nm[1:], getattr(F, nm)))


def one():
    times.clear()
    t = time.perf_counter()
    Cq = golden.apply_stencils(ctrl, term_idx, term_w,
                               frac_bits=int(asset.stencil_frac_bits))
    times["apply"] += time.perf_counter() - t
    t = time.perf_counter()
    prep = F.prepare(Cq.reshape(P * 16, 3), index, "bezier", camq,
                     F.density_from_g(64, 0), disp_map=dm, disp_step_q16=dmq)
    times["prepare"] += time.perf_counter() - t
    t = time.perf_counter()
    F.stitch_prepared(prep)
    times["stitch"] += time.perf_counter() - t
    t = time.perf_counter()
    fr = F.render_prepared(prep, rule="exact_interp", normal_mode="interp",
                           hiz_block=8)
    times["render_prepared"] += time.perf_counter() - t
    t = time.perf_counter()
    rgb, keep = golden.deferred_color(fr, color_map=cm, ambient=255, diffuse=0)
    times["deferred_color"] += time.perf_counter() - t
    xp.sync()
    return fr, prep, rgb, keep, time.perf_counter() - t


best = {}
xp.set_backend(backend)
if backend == "cuda":
    xp.sync()
    xp.clear_cache()
    t = time.perf_counter()
    fr, prep, rgb, keep, _ = fn_first = one()
    print("FIRST %.2f" % (time.perf_counter() - t),
          {k: round(v, 3) for k, v in times.items()}, flush=True)
for _ in range(reps):
    fr, prep, rgb, keep, total = one()
    for k, v in times.items():
        best[k] = min(best.get(k, 1e9), v)
    print("rep", {k: round(v, 3) for k, v in times.items()},
          "sum", round(sum(times.values()), 2), flush=True)
print("BEST", {k: round(v, 3) for k, v in best.items()},
      "sum", round(sum(best.values()), 2))
print("stats", {k: fr.stats.get(k) for k in
                ("vertices", "quads", "writes", "subpatches", "covered_pixels")})
