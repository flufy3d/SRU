"""改动前后全字段对照：茶壶 / 圆环 / 溟月(模板路径) 各帧的 depth/patch/u/v/normal/gbuffer/color + stats。

用法: python tmp/m1perf/cmp_full.py <root> <tag>
按 root 导入那一份 sru/，把结果存到 tmp/m1perf/cmp_<tag>.npz / .json。
"""
import sys, json, time
root, tag = sys.argv[1], sys.argv[2]
sys.path.insert(0, root); sys.path.insert(0, root + "/scripts")
import numpy as np
from sru import golden, quantize, scenes, xp
xp.set_backend(sys.argv[3] if len(sys.argv)>3 else "cpu")
from sru.raster import Camera, look_at

out = {}
stats = {}

def grab(name, fr):
    for k in ("depth", "patch_id", "u", "v", "normal", "gbuffer", "color"):
        out[f"{name}_{k}"] = np.asarray(getattr(fr, k))
    stats.setdefault(name, {}).update(dict(fr.stats))
    stats[name]["common_dev_hist"] = fr.stats.get("common_dev_hist", None)

t0 = time.perf_counter()
# ---- 茶壶（B 样条，非模板路径） ----
sc = scenes.teapot()
ctrl_q, index, basis = quantize.quantize_scene(sc)
cam = Camera(width=400, height=300, fov_y_deg=30.0,
             view=look_at((0.9, 0.9, 2.6), (0.0, 0.25, 0.0)))
camq = quantize.quantize_camera(cam, rate=1.0)
fr = golden.render(ctrl_q, index, basis, camq, visibility="microquad", g_px=4,
                   double_sided=sc.double_sided, flip=sc.flip)
grab("teapot", fr)
stats["teapot"]["sec"] = time.perf_counter() - t0

t0 = time.perf_counter()
# ---- 圆环 ----
sc = scenes.torus()
ctrl_q, index, basis = quantize.quantize_scene(sc)
cam = Camera(width=300, height=300, fov_y_deg=30.0,
             view=look_at((0.0, 2.4, 2.4), (0.0, 0.0, 0.0)))
camq = quantize.quantize_camera(cam, rate=1.0)
fr = golden.render(ctrl_q, index, basis, camq, visibility="microquad", g_px=4,
                   double_sided=sc.double_sided, flip=sc.flip)
grab("torus", fr)
stats["torus"]["sec"] = time.perf_counter() - t0

# ---- 溟月（模板路径，胸像机位，第 16 帧） ----
from sru import clips, control_update as C, motion as M, spring as SP
from sru.asset.format import read_sru
import m2_5_eval as E
a = read_sru("D:/Projects/SRU/tmp/mingyue_5000.sru"); dm, cm, _ = E.dense_maps(a)
data = C.ControlUpdateData.from_asset(a); pose = M.PoseRig.from_asset(a)
rig = SP.SpringRig(pose, a.spring_data, a.bone_nodes)
motion, fps, _ = clips.clip_argument("expression_combo"); sim = SP.SpringSimulator(rig)
m = np.asarray(motion[16], float)
for _ in range(30): sim.advance(m, 1 / 60)
rot, tr = M.quantize_skin_matrices(pose.skin_matrices_float(m, sim, 1 / 24))
ctrl = np.asarray(C.update(data, M.quantize_expression_weights(M.expression_weight_vector(m, a.expression_names)), rot, tr), np.int64)
cam = Camera(width=400, height=300, fov_y_deg=30.0, view=look_at((0, 1.35, 1.45), (0, 1.30, 0)))
for rep in range(3):
    t0 = time.perf_counter()
    fr = golden.render_stencil(ctrl, a.patch_neighbors, a.patch_row_template, a.patch_row_local,
        a.stencil_weights, quantize.quantize_camera(cam, rate=1.0),
        stencil_frac_bits=int(a.stencil_frac_bits), double_sided=np.asarray(a.patch_double_sided),
        flip=np.asarray(a.patch_flip), visibility="microquad", disp_map=dm,
        disp_step_q16=np.asarray(a.bake_disp_step_q16, np.int64))
    rgb, keep = golden.deferred_color(fr, color_map=cm, ambient=255, diffuse=0)
    stats.setdefault("mingyue", {})["sec%d" % rep] = time.perf_counter() - t0
grab("mingyue", fr)
out["mingyue_rgb"] = np.asarray(rgb)
out["mingyue_keep"] = np.asarray(keep)

np.savez(f"D:/Projects/SRU/tmp/m1perf/cmp_{tag}.npz", **out)
with open(f"D:/Projects/SRU/tmp/m1perf/cmp_{tag}.json", "w", encoding="utf-8") as f:
    json.dump(stats, f, indent=1, sort_keys=True, ensure_ascii=False, default=str)
print(tag, "keys", len(out), "teapot", round(stats["teapot"]["sec"], 2),
      "torus", round(stats["torus"]["sec"], 2), {k: (round(v, 2) if isinstance(v, float) else "stats") for k, v in stats["mingyue"].items()})
