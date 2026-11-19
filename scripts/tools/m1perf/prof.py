"""分阶段计时 + cProfile（胸像机位 400x300，带贴图）。用法：
    python tmp/m1perf_prof.py [reps] [--prof]
"""
import sys, time, cProfile, pstats, io
sys.path.insert(0, "D:/Projects/SRU"); sys.path.insert(0, "D:/Projects/SRU/scripts")
import numpy as np
from sru import clips, control_update as C, motion as M, spring as SP, golden, quantize, fill
from sru.asset.format import read_sru
from sru.raster import Camera, look_at
import m2_5_eval as E

reps = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 3
prof = "--prof" in sys.argv

asset = read_sru("tmp/mingyue_5000.sru")
data = C.ControlUpdateData.from_asset(asset); pose = M.PoseRig.from_asset(asset)
rig = SP.SpringRig(pose, asset.spring_data, asset.bone_nodes)
motion, fps, meta = clips.clip_argument("expression_combo")
sim = SP.SpringSimulator(rig)
for _ in range(120):
    sim.advance(np.asarray(motion[0], float), 1 / 60)
m = np.asarray(motion[16], float)
skin = pose.skin_matrices_float(m, sim, 1 / 60)
wq = M.quantize_expression_weights(M.expression_weight_vector(m, asset.expression_names))
rot, tr = M.quantize_skin_matrices(skin)
ctrl = np.asarray(C.update(data, wq, rot, tr), dtype=np.int64)
dm, cm, am = E.dense_maps(asset)
cam = Camera(width=400, height=300, fov_y_deg=30.0, view=look_at((0.0, 1.35, 1.45), (0.0, 1.30, 0.0)))
camq = quantize.quantize_camera(cam, rate=1.0)
dmq = np.asarray(asset.bake_disp_step_q16, dtype=np.int64)

TW = {}
def tw(name, fn):
    t0 = time.perf_counter(); out = fn(); TW[name] = time.perf_counter() - t0; return out

best = {}
for rep in range(reps):
    TW.clear()
    term_idx, term_w, Kmax = tw("stencil_terms", lambda: golden.build_stencil_terms(
        asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local, asset.stencil_weights))
    Cq = tw("apply_stencils", lambda: golden.apply_stencils(ctrl, term_idx, term_w, frac_bits=int(asset.stencil_frac_bits)))
    P = int(Cq.shape[0]); index = np.arange(P * 16, dtype=np.int64).reshape(P, 4, 4)
    prep = tw("prepare", lambda: fill.prepare(Cq.reshape(P * 16, 3), index, "bezier", camq,
        fill.density_from_g(64, 0), attr_map=None, disp_map=dm, disp_step_q16=dmq))
    tw("stitch", lambda: fill.stitch_prepared(prep))
    fr = tw("render_prepared", lambda: fill.render_prepared(prep, rule="exact_interp", normal_mode="interp",
        hiz_block=8))
    tw("deferred_color", lambda: golden.deferred_color(fr, color_map=cm, ambient=255, diffuse=0))
    for k, v in TW.items():
        best[k] = min(best.get(k, 1e9), v)
    print(rep, {k: round(v, 3) for k, v in TW.items()}, "sum", round(sum(TW.values()), 2), flush=True)
print("BEST", {k: round(v, 3) for k, v in best.items()}, "sum", round(sum(best.values()), 2))
print("stats", {k: fr.stats.get(k) for k in ("vertices", "quads", "writes", "subpatches", "covered_pixels")})

if prof:
    pr = cProfile.Profile()
    pr.enable()
    prep = fill.prepare(Cq.reshape(P * 16, 3), index, "bezier", camq,
        fill.density_from_g(64, 0), attr_map=None, disp_map=dm, disp_step_q16=dmq)
    fill.stitch_prepared(prep)
    fill.render_prepared(prep, rule="exact_interp", normal_mode="interp", hiz_block=8)
    golden.deferred_color(fr, color_map=cm, ambient=255, diffuse=0)
    pr.disable()
    s = io.StringIO(); ps = pstats.Stats(pr, stream=s).sort_stats("tottime"); ps.print_stats(22)
    print(s.getvalue())
