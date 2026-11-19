import sys, os, time
root, tag = sys.argv[1], sys.argv[2]
sys.path.insert(0, root); sys.path.insert(0, root + "/scripts")
import numpy as np
if len(sys.argv) > 3:
    from sru import xp; xp.set_backend(sys.argv[3])
from sru import golden, quantize, clips, control_update as C, motion as M, spring as SP
from sru.asset.format import read_sru
from sru.raster import Camera, look_at
import m2_5_eval as E
a = read_sru("D:/Projects/SRU/tmp/mingyue_5000.sru"); dm, cm, _ = E.dense_maps(a)
data = C.ControlUpdateData.from_asset(a); pose = M.PoseRig.from_asset(a); rig = SP.SpringRig(pose, a.spring_data, a.bone_nodes)
motion, fps, _ = clips.clip_argument("expression_combo"); sim = SP.SpringSimulator(rig)
m = np.asarray(motion[45], float)
for _ in range(30): sim.advance(m, 1 / 60)
rot, tr = M.quantize_skin_matrices(pose.skin_matrices_float(m, sim, 1 / 24))
ctrl = np.asarray(C.update(data, M.quantize_expression_weights(M.expression_weight_vector(m, a.expression_names)), rot, tr), np.int64)
out = {}
for i, (eye, tgt, fov, wh) in enumerate((((0, 1.35, 1.45), (0, 1.30, 0), 30.0, (400, 300)), ((0, 1.44, 1.45), (0, 1.44, 0), 3.2, (480, 480)), ((0, 0.9, 3.2), (0, 0.9, 0), 30.0, (300, 400)))):
    cam = Camera(width=wh[0], height=wh[1], fov_y_deg=fov, view=look_at(eye, tgt))
    for rep in range(2):
        t = time.perf_counter()
        f = golden.render_stencil(ctrl, a.patch_neighbors, a.patch_row_template, a.patch_row_local, a.stencil_weights,
            quantize.quantize_camera(cam, rate=1.0), stencil_frac_bits=int(a.stencil_frac_bits), double_sided=np.asarray(a.patch_double_sided),
            flip=np.asarray(a.patch_flip), visibility="microquad", disp_map=dm, disp_step_q16=np.asarray(a.bake_disp_step_q16, np.int64))
        rgb, keep = golden.deferred_color(f, color_map=cm, ambient=255, diffuse=0)
        dt = time.perf_counter() - t
    print(tag, i, "sec %.2f" % dt, flush=True)
    for k in ("patch_id", "depth", "u", "v"): out[f"{k}{i}"] = np.asarray(getattr(f, k))
    out[f"rgb{i}"] = np.asarray(rgb); out[f"keep{i}"] = np.asarray(keep)
np.savez(f"D:/Projects/SRU/tmp/bitcmp45_{tag}.npz", **out)
