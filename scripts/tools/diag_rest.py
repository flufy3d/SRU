"""剩下的裂缝点是否在脸皮/嘴唇材质边界上（而非脸皮-脸皮公共边）。"""
import sys
sys.path.insert(0, "D:/Projects/SRU"); sys.path.insert(0, "D:/Projects/SRU/scripts")
import numpy as np
from scipy.ndimage import uniform_filter, label
from sru import clips, control_update as C, motion as M, spring as SP, golden, quantize
from sru.asset.format import read_sru
from sru.raster import Camera, look_at
import m2_5_eval as E

asset = read_sru("tmp/mingyue_5000.sru")
data = C.ControlUpdateData.from_asset(asset); pose = M.PoseRig.from_asset(asset)
rig = SP.SpringRig(pose, asset.spring_data, asset.bone_nodes)
motion, fps, meta = clips.clip_argument("expression_combo")
dm, cm, _ = E.dense_maps(asset)
cam = Camera(width=480, height=480, fov_y_deg=3.2,
             view=look_at((0.0, 1.44, 1.45), (0.0, 1.44, 0.0)))
sim = SP.SpringSimulator(rig)
for _ in range(60):
    sim.advance(np.asarray(motion[0], float), 1 / 60)
m = np.asarray(motion[16], float)
skin = pose.skin_matrices_float(m, sim, 1 / 24)
wq = M.quantize_expression_weights(M.expression_weight_vector(m, asset.expression_names))
rot, tr = M.quantize_skin_matrices(skin)
ctrl = C.update(data, wq, rot, tr)
camq = quantize.quantize_camera(cam, rate=1.0)
step = np.asarray(asset.bake_disp_step_q16, np.int64)
fr = golden.render_stencil(ctrl, asset.patch_neighbors, asset.patch_row_template,
                           asset.patch_row_local, asset.stencil_weights, camq,
                           stencil_frac_bits=int(asset.stencil_frac_bits),
                           double_sided=np.asarray(asset.patch_double_sided),
                           flip=np.asarray(asset.patch_flip), visibility="microquad",
                           disp_map=dm, disp_step_q16=step)
print("stitch", {k: fr.stats[k] for k in ("seam_interfaces", "seam_triangles") if k in fr.stats})
pid = np.asarray(fr.patch_id)
mat = np.asarray(asset.patch_material, np.int32)
mpix = np.where(pid >= 0, mat[np.maximum(pid, 0)], -1)
face = mpix == 12
crack = (~face) & (uniform_filter(face.astype(float), 7, mode="constant") > 0.6)
lab, n = label(crack)
print("裂缝", int(crack.sum()), "像素", n, "处")
for i in range(1, n + 1):
    ys, xs = np.nonzero(lab == i)
    y, x = ys[0], xs[0]
    w = pid[max(0, y - 1):y + 2, max(0, x - 1):x + 2].ravel()
    w = w[w >= 0]
    v, c = np.unique(w, return_counts=True)
    top = [(int(a), int(mat[a]), int(b)) for a, b in
           zip(v[np.argsort(-c)][:4], c[np.argsort(-c)][:4])]
    print(f"  spot{i} ({y},{x}) n={len(ys)} 邻域(面片,材质,票数)={top}")
