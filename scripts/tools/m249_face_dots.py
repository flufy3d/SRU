"""M2.49 A：脸部近景红点的逐像素归因。

对每份资产在 `m2_48_cmp.py` 的 face 机位下渲染，找「与参考图同位置三通道平均差 > 40
且 3x3 邻域里大多数像素不超阈」的孤立色点，输出：像素、我们的颜色、参考颜色、
可见面片的类别（脸皮 / 口内-唇 / ...）、面片号；并对类别是脸皮的像素算「理想取色」
（该像素曲面点直接到原网格同类别最近点取色），看是取色还是几何。

    python tmp/m249_face_dots.py tmp/m248_reduced.sru tmp/m247_zero.sru tmp/m248_d1.sru
"""
import sys, json
sys.path.insert(0, "D:/Projects/SRU")
sys.path.insert(0, "D:/Projects/SRU/scripts")
import numpy as np
from sru.asset import bake
from sru.asset.format import read_sru
from sru.asset.parts import build_unit_set, load_model
from sru.asset.render import render_kwargs
from sru import golden, quantize
from scipy.spatial import cKDTree
import m2_5_eval as E
import m2_46_cmp as C46

MODEL = "D:/Projects/deepseek-chan-vrm/DeepSeek-chan.vrm"
asset_paths = sys.argv[1:]
model = load_model(MODEL)
units = list(build_unit_set(model).units)
cats, _ = E.category_table()
uvtex = E._unit_uv_and_tex(units, model)
cam = C46.cameras(units, model, 420)["face"]
rmask, rcat, rdepth, rrgb = E.rasterize_ref(units, cam, cats, uvtex)
h, w = rmask.shape

# 理想取色：按类别聚合原网格三角形 + 贴图（与 tmp/face_orc.py 同写法）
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
    rgb = np.zeros((len(points), 3))
    best = np.full(len(points), np.inf)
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
            best[sl] = d2[rows, pick][better]
            rgb[sl] = c.reshape(-1, 3)[better]
    return rgb


def isolated(err, thr=40.0):
    bad = err > thr
    # 3x3 邻域（含自己）里多数不超阈 -> 孤立点
    e = bad.astype(np.int32)
    pad = np.pad(e, 1)
    cnt = sum(pad[dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3))
    return bad & (cnt * 2 <= 9)


report = {}
for path in asset_paths:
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
    # 颜色口径只在「我们与参考都有覆盖、且类别一致」的像素上算（与 m2_48_eval 一致），
    # 不然轮廓/遮挡差 1 像素的地方会混进成片的「孤立点」。
    both = keep & rmask & (gcat == rcat)
    err = np.zeros((h, w)); err[both] = np.abs(
        rgb[both].astype(float) - rrgb[both].astype(float)).mean(1)
    iso = isolated(err)
    ys, xs = np.nonzero(iso)
    rows = []
    # 脸皮像素的理想取色（一次性算所有孤立点，只对类别脸皮的入表）
    face_sel = (gcat[ys, xs] == cats.index("脸皮"))
    ideal = np.full((len(ys), 3), -1, np.int32)
    if face_sel.any():
        depth = np.asarray(fr.depth, np.float64) / 65536.0
        d = depth[ys[face_sel], xs[face_sel]]
        f = float(cam.focal)
        vv = np.stack([(xs[face_sel] + 0.5 - w / 2) * d / f,
                       -(ys[face_sel] + 0.5 - h / 2) * d / f,
                       -d, np.ones_like(d)], 1)
        world = (vv @ np.linalg.inv(np.asarray(cam.view, np.float64)).T)[:, :3]
        ideal[face_sel] = np.clip(np.rint(lookup(world, "脸皮")), 0, 255)
    for i, (y, x) in enumerate(zip(ys, xs)):
        ci = int(gcat[y, x]); ri = int(rcat[y, x])
        rows.append({"x": int(x), "y": int(y), "err": round(float(err[y, x]), 1),
                     "patch": int(pid[y, x]),
                     "cat": cats[ci] if ci >= 0 else "-",
                     "ref_cat": cats[ri] if ri >= 0 else "-",
                     "ours": [int(v) for v in rgb[y, x]],
                     "ref": [int(v) for v in rrgb[y, x]],
                     "ideal": [int(v) for v in ideal[i]] if ideal[i, 0] >= 0 else None})
    by_cat = {}
    for r in rows:
        by_cat.setdefault(r["cat"], []).append(r)
    report[path] = {"dots": len(rows), "by_cat": by_cat,
                    "patches": sorted({r["patch"] for r in rows})}
    print(f"== {path}: 孤立点 {len(rows)}")
    for c, rs in sorted(by_cat.items()):
        print(f"  {c}: {len(rs)} 个，面片 {sorted({r['patch'] for r in rs})[:20]}")
        for r in rs[:12]:
            print("   ", r)
    # 脸皮类别的理想取色 vs 烘焙 vs 参考
    face = [r for r in rows if r["cat"] == "脸皮"]
    if face:
        e_b = np.mean([np.abs(np.array(r["ours"]) - np.array(r["ideal"])).mean()
                       for r in face])
        e_r = np.mean([np.abs(np.array(r["ideal"]) - np.array(r["ref"])).mean()
                       for r in face])
        print(f"  脸皮孤立点 {len(face)}：烘焙vs理想 {e_b:.1f}，理想vs参考 {e_r:.1f}")

out = "D:/Projects/SRU/tmp/m249_face_dots.json"
import pathlib
pathlib.Path(out).write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote", out)
