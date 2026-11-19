"""溟月胸像机位：prepare + stitch 的中间结果对照（q 数组、缝合统计、seam_pairs）。"""
import sys, json, time
root, tag = sys.argv[1], sys.argv[2]
ci = int(sys.argv[3]) if len(sys.argv) > 3 else 0
sys.path.insert(0, root); sys.path.insert(0, root + "/scripts")
import numpy as np
from sru import clips, control_update as C, motion as M, spring as SP, golden, quantize, fill
from sru.asset.format import read_sru
from sru.raster import Camera, look_at
import m2_5_eval as E
a = read_sru("D:/Projects/SRU/tmp/mingyue_5000.sru"); dm, cm, _ = E.dense_maps(a)
data = C.ControlUpdateData.from_asset(a); pose = M.PoseRig.from_asset(a)
rig = SP.SpringRig(pose, a.spring_data, a.bone_nodes)
motion, fps, _ = clips.clip_argument("expression_combo"); sim = SP.SpringSimulator(rig)
m = np.asarray(motion[16], float)
for _ in range(30): sim.advance(m, 1/60)
rot, tr = M.quantize_skin_matrices(pose.skin_matrices_float(m, sim, 1/24))
ctrl = np.asarray(C.update(data, M.quantize_expression_weights(M.expression_weight_vector(m, a.expression_names)), rot, tr), np.int64)
CAMS = (((0,1.35,1.45),(0,1.30,0),30.0,(400,300)), ((0,1.44,1.45),(0,1.44,0),3.2,(480,480)), ((0,0.9,3.2),(0,0.9,0),30.0,(300,400)))
_e,_t,_f,_w = CAMS[ci]
cam = Camera(width=_w[0], height=_w[1], fov_y_deg=_f, view=look_at(_e,_t))
term_idx, term_w, Kmax = golden.build_stencil_terms(a.patch_neighbors, a.patch_row_template, a.patch_row_local, a.stencil_weights)
Cq = golden.apply_stencils(ctrl, term_idx, term_w, frac_bits=int(a.stencil_frac_bits))
P = int(Cq.shape[0]); index = np.arange(P*16, dtype=np.int64).reshape(P,4,4)
dmq = np.asarray(a.bake_disp_step_q16, dtype=np.int64)
tw = {}
for rep in range(3):
    t0 = time.perf_counter()
    prep = fill.prepare(Cq.reshape(P*16,3), index, "bezier", quantize.quantize_camera(cam, rate=1.0),
                        fill.density_from_g(64, 0), disp_map=dm, disp_step_q16=dmq)
    tw["prepare"] = time.perf_counter() - t0
    t0 = time.perf_counter(); st = fill.stitch_prepared(prep); tw["stitch"] = time.perf_counter() - t0
print(tag, "best", {k: round(v,3) for k,v in tw.items()})
out = {k: np.asarray(getattr(prep, k)) for k in ("q0","q1","q2","q3","qpatch","qsub","qlocal","qseam","qpad")}
out["sp0"] = np.zeros(0, np.int64) if prep.seam_pairs is None else prep.seam_pairs[0]
out["sp1"] = np.zeros(0, np.int64) if prep.seam_pairs is None else prep.seam_pairs[1]
out["subs"] = np.array([[s[k] for k in ("rank","orig","sub","iu","iv","su","sv","ku","kv","vbase","nu1","nv1")] for s in prep.subs], np.int64)
np.savez(f"D:/Projects/SRU/tmp/m1perf/prep{ci}_{tag}.npz", **out)
json.dump(dict(prep.stitch, prep_stats=prep.stats), open(f"D:/Projects/SRU/tmp/m1perf/prep{ci}_{tag}.json","w",encoding="utf-8"), indent=1, sort_keys=True, ensure_ascii=False)
