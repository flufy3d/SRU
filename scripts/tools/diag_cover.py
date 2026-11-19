"""诊断 (d)(e)：裂缝像素处的覆盖判定。临时脚本。"""
import sys
sys.path.insert(0, "D:/Projects/SRU"); sys.path.insert(0, "D:/Projects/SRU/scripts")
import numpy as np
from sru import clips, control_update as C, motion as M, spring as SP, golden, quantize, fill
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
flat = C_all.reshape(P * 16, 3)
prep = fill.prepare(flat, index, "bezier", camq, fill.density_from_g(64),
                    disp_map=dm, disp_step_q16=step)
sti = fill.stitch_prepared(prep)

x0, y0 = prep.vx[prep.q0], prep.vy[prep.q0]
x1, y1 = prep.vx[prep.q1], prep.vy[prep.q1]
x2, y2 = prep.vx[prep.q2], prep.vy[prep.q2]
x3, y3 = prep.vx[prep.q3], prep.vy[prep.q3]
s1 = np.sign((x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0))
s2 = np.sign((x2 - x0) * (y3 - y0) - (y2 - y0) * (x3 - x0))
minx = np.minimum(np.minimum(x0, x1), np.minimum(x2, x3))
maxx = np.maximum(np.maximum(x0, x1), np.maximum(x2, x3))
miny = np.minimum(np.minimum(y0, y1), np.minimum(y2, y3))
maxy = np.maximum(np.maximum(y0, y1), np.maximum(y2, y3))


def qedge(ax, ay, bx, by, xc, yc):
    return (bx - ax) * (yc - ay) - (by - ay) * (xc - ax)


def inside(v, s, ax, ay, bx, by, dil):
    inc = ((by - ay) > 0) | (((by - ay) == 0) & ((bx - ax) < 0))
    ok = (v > 0) | ((v == 0) & inc)
    if dil > 0:
        ok = ok | (v >= -dil * (abs(bx - ax) + abs(by - ay)))
    return ok


mat = np.asarray(asset.patch_material, np.int32)
targets = [(1, 225), (4, 227), (21, 255), (50, 254), (55, 101), (179, 25),
           (206, 45), (222, 178), (243, 151)]

for (py, px) in targets:
    xc = px * 16 + 8
    yc = py * 16 + 8
    hit = np.nonzero((minx <= xc) & (maxx >= xc) & (miny <= yc) & (maxy >= yc))[0]
    print(f"\n### 像素 (y={py},x={px}) center=({xc},{yc}) 候选四边形 {len(hit)}")
    info = []
    for qi in hit:
        e01 = qedge(x0[qi], y0[qi], x1[qi], y1[qi], xc, yc)
        e12 = qedge(x1[qi], y1[qi], x2[qi], y2[qi], xc, yc)
        e23 = qedge(x2[qi], y2[qi], x3[qi], y3[qi], xc, yc)
        e30 = qedge(x3[qi], y3[qi], x0[qi], y0[qi], xc, yc)
        ed = qedge(x0[qi], y0[qi], x2[qi], y2[qi], xc, yc)
        dil = int(prep.qpad[qi]) if prep.qpad is not None else 0
        t1 = (inside(e01, s1[qi], x0[qi], y0[qi], x1[qi], y1[qi], dil) and
              inside(e12, s1[qi], x1[qi], y1[qi], x2[qi], y2[qi], dil) and
              inside(-ed, s1[qi], x2[qi], y2[qi], x0[qi], y0[qi], dil) and s1[qi] != 0)
        t2 = (inside(ed, s2[qi], x0[qi], y0[qi], x2[qi], y2[qi], dil) and
              inside(e23, s2[qi], x2[qi], y2[qi], x3[qi], y3[qi], dil) and
              inside(e30, s2[qi], x3[qi], y3[qi], x0[qi], y0[qi], dil) and s2[qi] != 0)
        info.append((bool(t1 or t2), int(prep.qpatch[qi]), bool(prep.qseam[qi]), dil,
                     int(s1[qi]), int(s2[qi]),
                     (int(e01), int(e12), int(e23), int(e30), int(ed)), qi))
    hits = [t for t in info if t[0]]
    print("  覆盖本像素的四边形:",
          [(p, m, dil, s1, s2) for (_c, p, m, dil, s1, s2, _e, _q) in hits])
    # 面片材质
    print("  覆盖者材质:", [(p, int(mat[p]) if p >= 0 else -1) for (_c, p, _m, _d, _s1, _s2, _e, _q) in hits])
    # 边函数恰好为 0 的候选（像素中心落在边界上）
    zero = [t for t in info if 0 in t[6]]
    print("  有边函数恰为 0 的四边形:", [(p, m, s1, s2, e) for (_c, p, m, dil, s1, s2, e, _q) in zero][:8])
