"""诊断 (d)(e): 裂缝像素与公共边折线、相邻四边形的关系。"""
import sys
sys.path.insert(0, "D:/Projects/SRU"); sys.path.insert(0, "D:/Projects/SRU/scripts")
import numpy as np
from sru import clips, control_update as C, motion as M, spring as SP, golden, quantize, fill, stitch
from sru.asset.format import read_sru
from sru.raster import Camera, look_at
import m2_5_eval as E

asset = read_sru("tmp/mingyue_5000.sru")
FRAME = 16
data = C.ControlUpdateData.from_asset(asset); pose = M.PoseRig.from_asset(asset)
rig = SP.SpringRig(pose, asset.spring_data, asset.bone_nodes)
motion, fps, meta = clips.clip_argument("expression_combo")
dm, cm, _ = E.dense_maps(asset)
cam = Camera(width=480, height=480, fov_y_deg=3.2,
             view=look_at((0.0, 1.44, 1.45), (0.0, 1.44, 0.0)))
sim = SP.SpringSimulator(rig)
for _ in range(60):
    sim.advance(np.asarray(motion[0], float), 1 / 60)
m = np.asarray(motion[FRAME], float)
skin = pose.skin_matrices_float(m, sim, 1 / 24)
wq = M.quantize_expression_weights(M.expression_weight_vector(m, asset.expression_names))
rot, tr = M.quantize_skin_matrices(skin)
ctrl_posed = C.update(data, wq, rot, tr)
camq = quantize.quantize_camera(cam, rate=1.0)
ti, tw, _ = golden.build_stencil_terms(asset.patch_neighbors, asset.patch_row_template,
                                       asset.patch_row_local, asset.stencil_weights)
C_all = golden.apply_stencils(np.asarray(ctrl_posed, np.int64), ti, tw,
                              frac_bits=int(asset.stencil_frac_bits))
P = C_all.shape[0]
index = np.arange(P * 16, dtype=np.int64).reshape(P, 4, 4)
step = np.asarray(asset.bake_disp_step_q16, np.int64)
prep = fill.prepare(C_all.reshape(P * 16, 3), index, "bezier", camq,
                    fill.density_from_g(64), disp_map=dm, disp_step_q16=step)
sti = fill.stitch_prepared(prep)

vx, vy = prep.vx, prep.vy
pieces = stitch._collect_pieces(prep)
groups = {}
for p in pieces:
    groups.setdefault(p["key"], []).append(p)

print("=== (d) 裂缝像素附近的公共边 ===")
cases = [((1, 225), 6776, 6779), ((4, 227), 6776, 6779), ((21, 255), 6803, 6804),
         ((50, 254), 6803, 6804), ((55, 101), 7129, 7397), ((179, 25), 6919, 6922),
         ((206, 45), 8810, 6225), ((222, 178), 8798, 7019), ((243, 151), 6226, 6227)]
for (py, px), a, b in cases:
    xc, yc = px * 16 + 8, py * 16 + 8
    # 该对的两条公共边
    es = [key for key, pl in groups.items()
          if key[0] == "E" and a in {p["orig"] for p in pl} and b in {p["orig"] for p in pl}]
    best = None
    for key in es:
        pl = groups[key]
        for p in pl:
            V = np.asarray(p["V"])
            for i in range(len(V) - 1):
                ax, ay = int(vx[V[i]]), int(vy[V[i]])
                bx, by = int(vx[V[i + 1]]), int(vy[V[i + 1]])
                dx, dy = bx - ax, by - ay
                L2 = dx * dx + dy * dy
                t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((xc - ax) * dx + (yc - ay) * dy) / L2))
                qx, qy = ax + t * dx, ay + t * dy
                d2 = (xc - qx) ** 2 + (yc - qy) ** 2
                if best is None or d2 < best[0]:
                    best = (d2, p["side"], p["E"], p["orig"], (ax, ay), (bx, by), t)
    if best is None:
        print(f"({py},{px}) 面片对({a},{b}) 无 E 公共边")
        continue
    d2, side, Ev, orig, pt0, pt1, t = best
    D = float(np.sqrt(d2))
    # 两侧的四边形，含共享边两端
    qloc = (prep.qpatch == orig)
    print(f"({py},{px}) 面片({a},{b}) 公共边 side={side} E={Ev} 最近段 {pt0}->{pt1} "
          f"t={t:.3f} 像素中心到该段距离={D:.3f} Q4")

# 逐像素：检查最靠近的公共边是否恰过像素中心（距离 0）
print("\n=== (e) 裂缝像素中心与公共边的距离分布（所有裂缝像素） ===")
from scipy.ndimage import uniform_filter
mat = np.asarray(asset.patch_material, np.int32)
fr = golden.render_stencil(np.asarray(ctrl_posed, np.int64), asset.patch_neighbors,
                           asset.patch_row_template, asset.patch_row_local,
                           asset.stencil_weights, camq, disp_map=dm, disp_step_q16=step,
                           stencil_frac_bits=int(asset.stencil_frac_bits),
                           double_sided=np.asarray(asset.patch_double_sided),
                           flip=np.asarray(asset.patch_flip), visibility="microquad")
pid = np.asarray(fr.patch_id)
mpix = np.where(pid >= 0, mat[np.maximum(pid, 0)], -1)
face = mpix == 12
frac = uniform_filter(face.astype(np.float64), size=7, mode="constant")
crack = (~face) & (frac > 0.6)
ys, xs = np.nonzero(crack)
print("裂缝像素数", len(ys), "脸皮像素", int(face.sum()))

# 收集所有公共边的折线段（来自 E 键，两侧 orig 不同）
segs = []
for key, pl in groups.items():
    if key[0] != "E":
        continue
    origs = {p["orig"] for p in pl}
    if len(origs) < 2:
        continue
    for p in pl:
        V = np.asarray(p["V"])
        for i in range(len(V) - 1):
            segs.append((int(vx[V[i]]), int(vy[V[i]]), int(vx[V[i + 1]]), int(vy[V[i + 1]])))
print("公共边折线段数", len(segs))
ax = np.array([s[0] for s in segs]); ay = np.array([s[1] for s in segs])
bx = np.array([s[2] for s in segs]); by = np.array([s[3] for s in segs])
dx = bx - ax; dy = by - ay
L2 = np.maximum(dx * dx + dy * dy, 1)
dist = []
for py, px in zip(ys, xs):
    xc, yc = px * 16 + 8, py * 16 + 8
    t = np.clip(((xc - ax) * dx + (yc - ay) * dy) / L2, 0, 1)
    qx = ax + t * dx; qy = ay + t * dy
    d = np.sqrt((xc - qx) ** 2 + (yc - qy) ** 2)
    i = int(np.argmin(d))
    dist.append((round(float(d[i]), 2), int(t[i] * 1000), py, px,
                 (int(ax[i]), int(ay[i]), int(bx[i]), int(by[i]))))
dist.sort()
for row in dist:
    print("   dist(Q4)=%7.2f t=%4d px=(%d,%d) seg=%s" % row)
