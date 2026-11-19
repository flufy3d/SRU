"""诊断脸皮公共边单像素裂缝（临时脚本，不进仓库）。"""
import sys
sys.path.insert(0, "D:/Projects/SRU"); sys.path.insert(0, "D:/Projects/SRU/scripts")
import numpy as np
from sru import clips, control_update as C, motion as M, spring as SP, golden, quantize, fill
from sru.asset.format import read_sru
from sru.raster import Camera, look_at
import m2_5_eval as E

ASSET = sys.argv[1] if len(sys.argv) > 1 else "tmp/mingyue_5000.sru"
FRAME = int(sys.argv[2]) if len(sys.argv) > 2 else 16
FOV = float(sys.argv[3]) if len(sys.argv) > 3 else 3.2
CAMH = float(sys.argv[4]) if len(sys.argv) > 4 else 1.44
FACE = 12

asset = read_sru(ASSET)
data = C.ControlUpdateData.from_asset(asset); pose = M.PoseRig.from_asset(asset)
rig = SP.SpringRig(pose, asset.spring_data, asset.bone_nodes)
motion, fps, meta = clips.clip_argument("expression_combo")
dm, cm, _ = E.dense_maps(asset)
cam = Camera(width=480, height=480, fov_y_deg=FOV,
             view=look_at((0.0, CAMH, 1.45), (0.0, CAMH, 0.0)))
sim = SP.SpringSimulator(rig)
for _ in range(60):
    sim.advance(np.asarray(motion[0], float), 1 / 60)

m = np.asarray(motion[FRAME], float)
skin = pose.skin_matrices_float(m, sim, 1 / 24)
wq = M.quantize_expression_weights(M.expression_weight_vector(m, asset.expression_names))
rot, tr = M.quantize_skin_matrices(skin)
ctrl_posed = C.update(data, wq, rot, tr)
ctrl_neutral = np.asarray(asset.control_points, np.int64)

camq = quantize.quantize_camera(cam, rate=1.0)
common = dict(stencil_frac_bits=int(asset.stencil_frac_bits),
              double_sided=np.asarray(asset.patch_double_sided),
              flip=np.asarray(asset.patch_flip),
              visibility="microquad")


def render(ctrl, disp):
    return golden.render_stencil(ctrl, asset.patch_neighbors, asset.patch_row_template,
                                asset.patch_row_local, asset.stencil_weights, camq,
                                disp_map=disp,
                                disp_step_q16=(np.asarray(asset.bake_disp_step_q16, np.int64)
                                               if disp is not None else None),
                                **common)


from scipy.ndimage import uniform_filter, label

mat = np.asarray(asset.patch_material, np.int32)


def crack_stats(fr, name):
    pid = np.asarray(fr.patch_id)
    covered = np.asarray(fr.depth) >= 0
    m_pix = np.where(pid >= 0, mat[np.maximum(pid, 0)], -1)
    face = covered & (m_pix == FACE)
    nonface = ~face
    frac = uniform_filter(face.astype(np.float64), size=7, mode="constant")
    crack = nonface & (frac > 0.6)
    lab, n = label(crack)
    sizes = np.bincount(lab.ravel())[1:] if n else np.array([], int)
    # 裂缝像素的面片归属（邻域里出现最多的面片号）
    print(f"[{name}] face_px={int(face.sum())} crack_px={int(crack.sum())} spots={int(n)} "
          f"sizes={sorted(sizes.tolist(), reverse=True)[:8]} "
          f"uncovered={int((~covered).sum())}")
    return dict(name=name, pid=pid, depth=np.asarray(fr.depth), face=face,
                crack=crack, lab=lab, n=n, stats=fr.stats)


def neigh_patches(pid, ys, xs):
    out = []
    for y, x in zip(ys, xs):
        win = pid[max(0, y - 1):y + 2, max(0, x - 1):x + 2].ravel()
        win = win[win >= 0]
        v, c = np.unique(win, return_counts=True)
        out.append([(int(a), int(b)) for a, b in zip(v[np.argsort(-c)], c[np.argsort(-c)])])
    return out


fr_a = render(ctrl_posed, dm)
ra = crack_stats(fr_a, "A posed+disp")
fr_b = render(ctrl_posed, None)
rb = crack_stats(fr_b, "B posed nodisp")
fr_c = render(ctrl_neutral, dm)
rc = crack_stats(fr_c, "C neutral+disp")
fr_d = render(ctrl_neutral, None)
rd = crack_stats(fr_d, "D neutral nodisp")

# 裂缝位置、邻域面片
for r in (ra, rc):
    ys, xs = np.nonzero(r["crack"])
    print(r["name"], "cracks at", list(zip(ys.tolist(), xs.tolist()))[:40])
    print("  neighbours", neigh_patches(r["pid"], ys, xs)[:40])

np.save(f"tmp/diag_pid_{FRAME}.npy", ra["pid"])
np.save(f"tmp/diag_crack_{FRAME}.npy", ra["crack"])
