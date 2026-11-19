"""M2.49 A：脸部近景「红褐色小点」的定向检测与归因。

红点判据（比通用孤立色点更窄，专门抓皮肤上的深红笔画）：
  我们 = 红偏（r − (g+b)/2 > 25）且比参考暗（亮度差 < −25）；
  参考同位置 = 皮肤（不红偏、亮）。
统计连通块、可见面片号、类别；对类别脸皮的块算理想取色。
"""
import sys, json
sys.path.insert(0, "D:/Projects/SRU")
sys.path.insert(0, "D:/Projects/SRU/scripts")
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from sru.asset import bake
from sru.asset.format import read_sru
from sru.asset.parts import build_unit_set, load_model
from sru.asset.render import render_kwargs
from sru import golden, quantize
import m2_5_eval as E
import m2_46_cmp as C46

MODEL = "D:/Projects/deepseek-chan-vrm/DeepSeek-chan.vrm"
model = load_model(MODEL)
units = list(build_unit_set(model).units)
cats, _ = E.category_table()
uvtex = E._unit_uv_and_tex(units, model)
cam = C46.cameras(units, model, 420)["face"]
rmask, rcat, rdepth, rrgb = E.rasterize_ref(units, cam, cats, uvtex)
h, w = rmask.shape

ctx = {}
for ui, u in enumerate(units):
    tris = np.asarray(u.triangles, np.int64).reshape(-1, 3)
    if not tris.size or uvtex[ui][1] is None:
        continue
    ov = np.asarray(u.positions, np.float64)
    vuv = uvtex[ui][0]; tuv3 = uvtex[ui][2]
    ctx.setdefault(u.category, []).append(
        (ov[tris], (tuv3 if tuv3 is not None else vuv[tris]),
         cKDTree(ov[tris].mean(1)), uvtex[ui][1]))


def lookup(points, cat, k=8):
    rgb = np.zeros((len(points), 3)); best = np.full(len(points), np.inf)
    for tp_all, tuv, tree, tex in ctx.get(cat, []):
        kk = min(k, len(tp_all))
        for s in range(0, len(points), 4096):
            p = points[s:s + 4096]
            _d, idx = tree.query(p, k=kk)
            idx = np.asarray(idx).reshape(len(p), kk)
            tp = tp_all[idx]
            bary = bake._closest_bary(p[:, None, :], tp[:, :, 0], tp[:, :, 1], tp[:, :, 2])
            q = (bary[..., 0:1] * tp[:, :, 0] + bary[..., 1:2] * tp[:, :, 1]
                 + bary[..., 2:3] * tp[:, :, 2])
            d2 = ((q - p[:, None, :]) ** 2).sum(-1)
            pick = d2.argmin(1); rows = np.arange(len(p))
            uv = np.einsum("nc,ncd->nd", bary[rows, pick], tuv[idx[rows, pick]])
            c, _ = bake._sample_tex(tex, uv)
            better = d2[rows, pick] < best[s:s + len(p)]
            sl = np.arange(s, s + len(p))[better]
            best[sl] = d2[rows, pick][better]; rgb[sl] = c.reshape(-1, 3)[better]
    return rgb


out = {}
for path in sys.argv[1:]:
    a = read_sru(path)
    dm, cm, am = E.dense_maps(a)
    fr = golden.render_stencil(
        np.asarray(a.control_points, np.int64), a.patch_neighbors,
        a.patch_row_template, a.patch_row_local, a.stencil_weights,
        quantize.quantize_camera(cam, rate=1.0),
        stencil_frac_bits=int(a.stencil_frac_bits),
        double_sided=np.asarray(a.patch_double_sided), flip=np.asarray(a.patch_flip),
        visibility="microquad", **render_kwargs(a, disp_map=dm, alpha_map=am))
    rgb, keep = golden.deferred_color(fr, color_map=cm, ambient=255, diffuse=0)
    rgb = np.asarray(rgb, np.int32); keep = np.asarray(keep, bool)
    gcat = E.golden_cat(fr, a, cats)
    pid = np.asarray(fr.patch_id)
    both = keep & rmask & (gcat == rcat)
    R = rrgb.astype(np.int32)
    redness_o = rgb[..., 0] - (rgb[..., 1] + rgb[..., 2]) / 2.0
    redness_r = R[..., 0] - (R[..., 1] + R[..., 2]) / 2.0
    bright_o = rgb.mean(-1); bright_r = R.mean(-1)
    cand = both & (redness_o > 25) & (redness_r < 25) & (bright_o < bright_r - 25)
    lab, n = ndimage.label(cand)
    rows = []
    for i in range(1, n + 1):
        ys, xs = np.nonzero(lab == i)
        cc = gcat[ys, xs]
        rows.append({"size": int(len(ys)), "x": [int(xs.min()), int(xs.max())],
                     "y": [int(ys.min()), int(ys.max())],
                     "patches": sorted({int(v) for v in pid[ys, xs]}),
                     "cats": sorted({cats[int(c)] for c in cc}),
                     "ours_mean": [int(v) for v in rgb[ys, xs].mean(0)],
                     "ref_mean": [int(v) for v in R[ys, xs].mean(0)]})
    # 理想取色：所有红点像素（类别脸皮的）
    allpix = np.nonzero(cand)
    ys, xs = allpix
    face = gcat[ys, xs] == cats.index("脸皮")
    ideal_note = None
    if face.any():
        depth = np.asarray(fr.depth, np.float64) / 65536.0
        d = depth[ys[face], xs[face]]; f = float(cam.focal)
        vv = np.stack([(xs[face] + 0.5 - w / 2) * d / f,
                       -(ys[face] + 0.5 - h / 2) * d / f, -d, np.ones_like(d)], 1)
        world = (vv @ np.linalg.inv(np.asarray(cam.view, np.float64)).T)[:, :3]
        orc = np.clip(np.rint(lookup(world, "脸皮")), 0, 255)
        ideal_note = {
            "pixels": int(face.sum()),
            "bake_vs_ideal": round(float(np.abs(rgb[ys[face], xs[face]] - orc).mean()), 1),
            "ideal_vs_ref": round(float(np.abs(orc - R[ys[face], xs[face]]).mean()), 1),
            "bake_vs_ref": round(float(np.abs(rgb[ys[face], xs[face]] - R[ys[face], xs[face]]).mean()), 1),
            "ideal_redness_mean": round(float((orc[:, 0] - (orc[:, 1] + orc[:, 2]) / 2).mean()), 1),
            "bake_redness_mean": round(float(redness_o[ys[face], xs[face]].mean()), 1),
            "ref_redness_mean": round(float(redness_r[ys[face], xs[face]].mean()), 1),
        }
    out[path] = {"blobs": rows, "total_px": int(cand.sum()), "ideal": ideal_note}
    print(f"== {path}: 红点连通块 {len(rows)}，像素 {int(cand.sum())}")
    for r in rows:
        print("  ", r)
    print("  理想取色:", ideal_note)
from pathlib import Path
Path("D:/Projects/SRU/tmp/m249_face_red.json").write_text(
    json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote tmp/m249_face_red.json")
