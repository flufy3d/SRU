"""用「精确最近点理想取色」在每片自己的格点上重建颜色贴图，替换进内存资产后渲染，
判断烘焙的取色（格点内容）与重建/量化各占多少。
用法: m2_40_oracle_map.py <tag> <fov> <cy> [cx] --units u1 u2 [--asset p] [--crop x y w h] [--k 8]
"""
import argparse, sys, types
sys.path.insert(0, "D:/Projects/SRU"); sys.path.insert(0, "D:/Projects/SRU/scripts")
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from sru import xp
xp.set_backend("cuda")
from sru import golden
from sru.asset import bake
from sru.asset.format import read_sru
from sru.asset import format as F
from sru.asset.parts import build_unit_set, load_model
from sru.asset.compile import load_fitted_units
from sru.asset.stencil import patch_control_points
from sru.raster import Camera, look_at
import m2_5_eval as E

ap = argparse.ArgumentParser()
ap.add_argument("tag"); ap.add_argument("fov", type=float); ap.add_argument("cy", type=float)
ap.add_argument("cx", type=float, nargs="?", default=0.0)
ap.add_argument("--units", nargs="+", required=True)
ap.add_argument("--asset", default="tmp/mingyue_5000.sru")
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--nobc1", action="store_true")
ap.add_argument("--center", action="store_true")
ap.add_argument("--conv", default="")
ap.add_argument("--level", type=int, default=0)
ap.add_argument("--save", default="")
a = ap.parse_args()
w, h = 600, 450
asset = read_sru(a.asset)
model = load_model("D:/Projects/deepseek-chan-vrm/DeepSeek-chan.vrm")
units = list(build_unit_set(model).units)
cats, _ = E.category_table()
uvtex = E._unit_uv_and_tex(units, model)
cam = Camera(width=w, height=h, fov_y_deg=a.fov, view=look_at((a.cx, a.cy, 1.45), (a.cx, a.cy, 0.0)))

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
    best = np.full(len(points), np.inf)
    rgb = np.zeros((len(points), 3))
    for tp_all, tuv, tree, tex in ctx[cat]:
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
    return rgb

st = types.SimpleNamespace(num_patches=asset.num_patches, patch_neighbors=asset.patch_neighbors,
                           patch_row_template=asset.patch_row_template,
                           patch_row_local=asset.patch_row_local,
                           row_template_weights=asset.stencil_weights)
C_all = patch_control_points(np.asarray(asset.control_points) / 4096.0, st)
fitted = load_fitted_units(5000)
offs = np.cumsum([0] + [len(u.quads) for u in fitted])
name_to_i = {u.safe_name: i for i, u in enumerate(fitted)}
newcol = list(asset.bake_color)
sel_units = []
for nm in a.units:
    if nm.startswith("cat:"):
        sel_units += [u.safe_name for u in fitted if u.category == nm[4:]]
    else:
        sel_units.append(nm)
print("units", len(sel_units))
for nm in sel_units:
    i = name_to_i[nm]; cat = fitted[i].category
    for p in range(int(offs[i]), int(offs[i + 1])):
        L = int(1 << asset.bake_level_log2[p])
        if a.level:
            L0 = int(1 << asset.bake_level_log2[p])
            L = a.level
            asset.bake_level_log2[p] = int(np.log2(L))
            li = (np.arange(L) * L0) // L
            asset.bake_disp[p] = np.asarray(asset.bake_disp[p]).reshape(L0, L0)[li][:, li]
            asset.bake_alpha[p] = np.asarray(asset.bake_alpha[p]).reshape(L0, L0)[li][:, li]
        t = None
        if a.conv == "at":
            t = np.arange(L) / L
        elif a.center:
            t = (np.arange(L) + 0.5) / L
        if t is not None:
            bu = np.stack([t ** i for i in range(4)], axis=-1) @ bake._MB
            S = np.einsum("vb,ua,bac->vuc", bu, bu, np.asarray(C_all[p], float))
        else:
            S, _, _ = bake.patch_grid(C_all[p], L)
        rgb = lookup(S.reshape(-1, 3), cat, a.k)
        codes = bake.rgb_to_565(np.clip(np.rint(rgb), 0, 255).astype(np.int64)).reshape(L, L)
        codes = np.ascontiguousarray(codes.T)   # 内部 (v,u) -> 存储 (v,u)=(第二下标,第一下标)
        if not a.nobc1:
            codes = F._bc1_decode(F._bc1_encode(codes), L)
        newcol[p] = codes.astype(np.uint16)
    print("done", nm)
asset.bake_color = newcol

rmask, rcat, rdepth, rrgb = E.rasterize_ref(units, cam, cats, uvtex)
dm, cm, am = E.dense_maps(asset)
fr = E.render(asset, cam, disp_map=dm)
rgb, keep = golden.deferred_color(fr, color_map=cm, ambient=255, diffuse=0)
rgb = np.asarray(rgb)[:, :, :3].astype(np.float64); keep = np.asarray(keep)
gcat = E.golden_cat(fr, asset, cats)
print("类别            px      MAE   >30")
tot = np.zeros(0)
for cat in ("头部-后脑皮肤", "头发-主发块", "头发-摇摆束"):
    ci = cats.index(cat)
    m = keep & rmask & (gcat == ci) & (rcat == ci)
    if not m.sum():
        continue
    e = np.abs(rgb[m] - rrgb[m].astype(np.float64)).mean(1)
    print(f"{cat:10s} {int(m.sum()):7d} {e.mean():7.2f} {int((e>30).sum()):6d}")
if a.save:
    refimg = np.full((h, w, 3), 235, np.uint8); refimg[rmask] = rrgb[rmask]
    ours = np.full((h, w, 3), 235, np.uint8); ours[keep] = np.clip(rgb[keep], 0, 255).astype(np.uint8)
    Image.fromarray(np.concatenate([refimg, ours], 1)).save(a.save)
    np.savez_compressed(a.save.replace(".png", "_panes.npz"), ref=refimg, baked=np.asarray(ours, np.uint8))
    print("saved", a.save)
