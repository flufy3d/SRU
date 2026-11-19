"""M2.40 表面噪点诊断：(a) 几何还是颜色。

用法: m2_40_probe.py <tag> <fov> <cy> [cx] [w h] [asset] [cats...]

对指定的类别（默认 头部-后脑皮肤 / 头发-主发块 / 头发-摇摆束）算四组颜色误差：
  A 现状（位移 + 烘焙颜色）
  B 无位移 + 烘焙颜色
  C 位移 + 理想取色（渲染出的表面点 -> 原网格同类别最近点 -> 原贴图双线性）
  D 无位移 + 理想取色
口径：参考图 scripts/m2_5_eval.rasterize_ref（无光照、sRGB）；误差 = 每像素 RGB 三通道绝对差
的平均；>30 = 该平均值超过 30 的像素数。

同时存 tmp/m2_40_<tag>_panes.npz（参考 / 烘焙 / 理想 / 掩码 / 最近点距离）。
"""
import sys
sys.path.insert(0, "D:/Projects/SRU")
sys.path.insert(0, "D:/Projects/SRU/scripts")
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from sru import xp
xp.set_backend("cuda")
from sru import golden
from sru.asset import bake
from sru.asset.format import read_sru
from sru.asset.parts import build_unit_set, load_model
from sru.asset.cage import load_units
from sru.raster import Camera, look_at
import m2_5_eval as E

tag = sys.argv[1]
fov = float(sys.argv[2]); cy = float(sys.argv[3])
cx = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
w, h = (int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (600, 450)
asset_path = sys.argv[7] if len(sys.argv) > 7 else "tmp/mingyue_5000.sru"
want = sys.argv[8:] if len(sys.argv) > 8 else ["头部-后脑皮肤", "头发-主发块", "头发-摇摆束"]

asset = read_sru(asset_path)
model = load_model("D:/Projects/deepseek-chan-vrm/DeepSeek-chan.vrm")
units = list(build_unit_set(model).units)
cats, _ = E.category_table()
uvtex = E._unit_uv_and_tex(units, model)
cam = Camera(width=w, height=h, fov_y_deg=fov, view=look_at((cx, cy, 1.45), (cx, cy, 0.0)))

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
    items = ctx.get(cat)
    if not items:
        return np.full((len(points), 3), 255.0), np.zeros(len(points))
    best = np.full(len(points), np.inf)
    rgb = np.zeros((len(points), 3))
    for tp_all, tuv, tree, tex in items:
        kk = min(k, len(tp_all))
        for s in range(0, len(points), 4096):
            p = points[s:s + 4096]
            _d, idx = tree.query(p, k=kk)
            idx = np.asarray(idx).reshape(len(p), kk)
            tp = tp_all[idx]
            bary = bake._closest_bary(p[:, None, :], tp[:, :, 0], tp[:, :, 1], tp[:, :, 2])
            q = bary[..., 0:1] * tp[:, :, 0] + bary[..., 1:2] * tp[:, :, 1] + bary[..., 2:3] * tp[:, :, 2]
            d2 = ((q - p[:, None, :]) ** 2).sum(-1)
            pick = d2.argmin(1); rows = np.arange(len(p))
            uv = np.einsum("nc,ncd->nd", bary[rows, pick], tuv[idx[rows, pick]])
            c, _ = bake._sample_tex(tex, uv)
            better = d2[rows, pick] < best[s:s + 4096]
            sl = np.arange(s, s + len(p))[better]
            best[sl] = d2[rows, pick][better]; rgb[sl] = c.reshape(-1, 3)[better]
    return rgb, np.sqrt(best)


rmask, rcat, rdepth, rrgb = E.rasterize_ref(units, cam, cats, uvtex)
dm, cm, am = E.dense_maps(asset)
res = {}
for use_disp in (True, False):
    fr = E.render(asset, cam, disp_map=(dm if use_disp else None))
    rgb, keep = golden.deferred_color(fr, color_map=cm, ambient=255, diffuse=0)
    keep = np.asarray(keep)
    gcat = E.golden_cat(fr, asset, cats)
    depth = np.asarray(fr.depth, np.float64) / 65536.0
    ys, xs = np.nonzero(keep)
    d = depth[ys, xs]
    f = float(cam.focal)
    vv = np.stack([(xs + 0.5 - w / 2) * d / f, -(ys + 0.5 - h / 2) * d / f, -d, np.ones_like(d)], 1)
    world = (vv @ np.linalg.inv(np.asarray(cam.view, np.float64)).T)[:, :3]
    orc = np.full((len(ys), 3), 235.0); dist = np.zeros(len(ys))
    sel = rmask[ys, xs]
    rc = rcat[ys, xs]
    for c2 in np.unique(rc[sel]):
        s2 = sel & (rc == c2)
        orc[s2], dist[s2] = lookup(world[s2], cats[c2])
    panel = np.full((h, w, 3), 235.0); panel[ys, xs] = orc
    dimg = np.zeros((h, w)); dimg[ys, xs] = dist * 1000.0
    res[use_disp] = dict(rgb=np.asarray(rgb)[:, :, :3].astype(np.float64), keep=keep,
                         gcat=gcat, ys=ys, xs=xs, world=world, orc=orc,
                         dist=dist, panel=panel, dimg=dimg)

print("== 画面像素（我们覆盖 / 参考覆盖）", int(res[True]["keep"].sum()), int(rmask.sum()))
for cat in want:
    ci = cats.index(cat)
    print(f"\n== 类别 {cat}")
    print("  disp  px      MAE烘焙  >30    MAE理想  >30   最近点距离mm p50/p95/p99  烘焙vs理想")
    for use_disp in (True, False):
        r = res[use_disp]
        ys, xs = r["ys"], r["xs"]
        sel = r["keep"][ys, xs] & rmask[ys, xs] & (r["gcat"][ys, xs] == ci) & (rcat[ys, xs] == ci)
        n = int(sel.sum())
        if not n:
            print("  ", use_disp, "无像素"); continue
        bk = r["rgb"][ys[sel], xs[sel]]
        orc = r["orc"][sel]
        ref = rrgb[ys[sel], xs[sel]].astype(np.float64)
        ea = np.abs(bk - ref).mean(1); ec = np.abs(orc - ref).mean(1)
        dst = r["dist"][sel]
        print(f"  {str(use_disp):5s} {n:7d} {ea.mean():8.2f} {int((ea>30).sum()):5d} "
              f"{ec.mean():9.2f} {int((ec>30).sum()):5d}   {np.percentile(dst*1000,[50,95,99]).round(2)}"
              f"   {np.abs(bk-orc).mean():.2f}")

refimg = np.full((h, w, 3), 235.0); refimg[rmask] = rrgb[rmask]
np.savez_compressed(f"tmp/m2_40_{tag}_panes.npz",
                    ref=refimg.astype(np.uint8),
                    baked=res[True]["rgb"].astype(np.uint8), baked_nodisp=res[False]["rgb"].astype(np.uint8),
                    ideal=res[True]["panel"].astype(np.uint8), ideal_nodisp=res[False]["panel"].astype(np.uint8),
                    keep=res[True]["keep"], keep_nodisp=res[False]["keep"], rmask=rmask,
                    gcat=res[True]["gcat"], rcat=rcat,
                    dist_mm=res[True]["dimg"])
print("\nsaved", f"tmp/m2_40_{tag}_panes.npz")
