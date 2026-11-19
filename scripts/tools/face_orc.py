"""理想取色对照：我们画面上每个像素的曲面点，直接到原模型同类别最近点取贴图颜色（不经过烘焙贴图）。"""
import sys
sys.path.insert(0, r"D:\Projects\SRU")
import numpy as np
from scipy.spatial import cKDTree
from sru.asset import bake
from sru.asset.format import read_sru
from sru.asset.parts import build_unit_set, load_model
import scripts.m2_5_eval as ev

a = read_sru(r"D:\Projects\SRU\tmp\mingyue_5000.sru")
m = load_model(r"D:\Projects\deepseek-chan-vrm\DeepSeek-chan.vrm")
units = build_unit_set(m).units
cats, _ = ev.category_table()
uvtex = ev._unit_uv_and_tex(units, m)
dm, cm, am = ev.dense_maps(a)
ctx = {}
for ui, u in enumerate(units):
    tris = np.asarray(u.triangles, np.int64).reshape(-1, 3)
    if not tris.size or uvtex[ui][1] is None:
        continue
    ov = np.asarray(u.positions, np.float64)
    vuv = uvtex[ui][0]; tuv3 = uvtex[ui][2]
    ctx.setdefault(u.category if u.category in cats else "其它", []).append(
        (ov[tris], (tuv3 if tuv3 is not None else vuv[tris]), cKDTree(ov[tris].mean(1)), uvtex[ui][1]))

def lookup(points, items, k=8):
    best = np.full(len(points), np.inf); rgb = np.zeros((len(points), 3))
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

for shot in ("face",):
    cam = ev.make_camera(shot)
    rmask, rcat, rdepth, rrgb = ev.rasterize_ref(units, cam, cats, uvtex)
    frame = ev.render(a, cam, disp_map=dm, alpha_map=None)
    rgb, keep = ev.golden.deferred_color(frame, color_map=cm, ambient=255, diffuse=0)
    gcat = ev.golden_cat(frame, a, cats)
    match = keep & rmask & (gcat == rcat)
    h, w = match.shape
    depth = np.asarray(frame.depth, np.float64) / 65536.0
    ys, xs = np.nonzero(match)
    d = depth[ys, xs]; f = float(cam.focal)
    vv = np.stack([(xs + 0.5 - w / 2) * d / f, -(ys + 0.5 - h / 2) * d / f, -d, np.ones_like(d)], 1)
    world = (vv @ np.linalg.inv(np.asarray(cam.view, np.float64)).T)[:, :3]
    orc = np.zeros((len(ys), 3)); dist = np.zeros(len(ys))
    cc = rcat[ys, xs]
    for ci in np.unique(cc):
        sel = cc == ci
        items = ctx.get(cats[ci])
        if not items:
            orc[sel] = rrgb[ys[sel], xs[sel]]; continue
        orc[sel], dist[sel] = lookup(world[sel], items)
    from PIL import Image
    A = np.full((h, w, 3), 255, np.uint8); A[ys, xs] = np.clip(orc, 0, 255)
    B = np.asarray(rgb)[:, :, :3].astype(np.uint8)
    D = np.zeros((h, w), np.float64); D[ys, xs] = dist * 1000
    print("dist mm pct", np.percentile(dist * 1000, [50, 90, 99]).round(3))
    Image.fromarray(np.concatenate([np.asarray(rrgb)[:, :, :3].astype(np.uint8), B, A], 1)).save("D:/Projects/SRU/tmp/face_orc.png")
    sk = cc == cats.index("脸皮")
    R = rrgb[ys, xs].astype(np.float64)
    print("脸皮 px", int(sk.sum()), "烘焙vs参考", np.abs(rgb[ys, xs][sk].astype(float) - R[sk]).mean().round(2), "理想vs参考", np.abs(orc[sk] - R[sk]).mean().round(2), "烘焙vs理想", np.abs(rgb[ys, xs][sk].astype(float) - orc[sk]).mean().round(2))
    pid = np.asarray(frame.patch_id)[ys, xs]
    fl = None
    for nm in ("bake_flags", "patch_bake_flags", "bake_const"):
        if hasattr(a, nm): fl = np.asarray(getattr(a, nm)); print("flags attr", nm)
    q = orc.astype(np.int64); q565 = np.stack([(q[:,0]>>3)*255//31, (q[:,1]>>2)*255//63, (q[:,2]>>3)*255//31], 1)
    print("脸皮 565 量化本身的误差", np.abs(q565[sk] - orc[sk]).mean().round(2))
    bk = rgb[ys, xs].astype(float)
    # 每片内烘焙色的标准差为 0 的片当作常数片
    import collections
    e = np.abs(bk - orc).mean(1)
    up, inv = np.unique(pid[sk], return_inverse=True)
    sd = np.array([bk[sk][inv == i].std(0).max() for i in range(len(up))])
    cnt = np.bincount(inv); pe = np.bincount(inv, e[sk]) / cnt
    const = sd < 1e-6
    print("脸皮片数", len(up), "常数片", int(const.sum()), "常数片像素占比", (cnt[const].sum()/cnt.sum()).round(3))
    print("常数片 烘焙vs理想", (np.bincount(inv, e[sk])[const].sum()/max(cnt[const].sum(),1)).round(2), "非常数片", (np.bincount(inv, e[sk])[~const].sum()/max(cnt[~const].sum(),1)).round(2))
