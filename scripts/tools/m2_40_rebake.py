"""M2.40 快速迭代：只重烘指定单元，替换进内存资产，按给定镜头量颜色误差。

用法: m2_40_rebake.py <tag> <fov> <cy> [cx] [w h] [asset] --units name1 name2 ... --minlevel 32
      [--level 64] [--nobc1] [--down] [--onlycolor]

--minlevel 只升不降；--down 表示用 64 级烘焙后箱式平均降级（预滤波）。
"""
import argparse
import sys
sys.path.insert(0, "D:/Projects/SRU")
sys.path.insert(0, "D:/Projects/SRU/scripts")
import numpy as np
from PIL import Image
from sru import xp
xp.set_backend("cuda")
from sru import golden
from sru.asset import bake
from sru.asset import format as F
from sru.asset.compile import load_fitted_units
from sru.asset.format import read_sru
from sru.asset.parts import build_unit_set, load_model
from sru.asset.stencil import patch_control_points
from sru.raster import Camera, look_at
import m2_5_eval as E

ap = argparse.ArgumentParser()
ap.add_argument("tag"); ap.add_argument("fov", type=float); ap.add_argument("cy", type=float)
ap.add_argument("cx", type=float, nargs="?", default=0.0)
ap.add_argument("--wh", nargs=2, type=int, default=[600, 450])
ap.add_argument("--asset", default="tmp/mingyue_5000.sru")
ap.add_argument("--units", nargs="+", required=True)
ap.add_argument("--minlevel", type=int, default=0)
ap.add_argument("--level", type=int, default=0)
ap.add_argument("--nobc1", action="store_true")
ap.add_argument("--down", action="store_true")
ap.add_argument("--cats", nargs="+", default=["头部-后脑皮肤", "头发-主发块", "头发-摇摆束"])
ap.add_argument("--save", default="")
ap.add_argument("--nocomp", action="store_true")
a = ap.parse_args()
if a.nocomp:
    bake.COLOR_BY_COMPONENT = False
w, h = a.wh

asset = read_sru(a.asset)
model = load_model("D:/Projects/deepseek-chan-vrm/DeepSeek-chan.vrm")
units = list(build_unit_set(model).units)
cats, _ = E.category_table()
uvtex = E._unit_uv_and_tex(units, model)
cam = Camera(width=w, height=h, fov_y_deg=a.fov, view=look_at((a.cx, a.cy, 1.45), (a.cx, a.cy, 0.0)))
fitted = load_fitted_units(5000)
P = int(asset.num_patches)
offs = np.cumsum([0] + [len(u.quads) for u in fitted])
pu = []
for i, u in enumerate(fitted):
    pu.append(np.full(len(u.quads), i, dtype=np.int64))
pu = np.concatenate(pu)
name_to_i = {u.safe_name: i for i, u in enumerate(fitted)}
sel_p = np.zeros(P, bool)
for nm in a.units:
    i = name_to_i[nm]
    sel_p[offs[i]:offs[i + 1]] = True
print("选中片", int(sel_p.sum()), "单元", a.units, "资产片数", P, "pu", len(pu))

# 直接用资产自己的控制点与模板导出 16 个控制点（与编译时的几何逐点一致）
import types
st = types.SimpleNamespace(num_patches=P, patch_neighbors=asset.patch_neighbors,
                           patch_row_template=asset.patch_row_template,
                           patch_row_local=asset.patch_row_local,
                           row_template_weights=asset.stencil_weights)
C_all = patch_control_points(np.asarray(asset.control_points) / 4096.0, st)

lv0 = 1 << np.asarray(asset.bake_level_log2, np.int64).reshape(-1)
lv = lv0.copy()
if a.minlevel:
    lv[sel_p] = np.maximum(lv[sel_p], a.minlevel)
if a.level:
    lv[sel_p] = a.level
bake_level = min(64, max(int(lv[sel_p].max()), int(a.level or 0))) if a.down else lv
if a.down:
    bake_level = np.where(sel_p, 64, lv)

t0 = __import__("time").time()
res = bake.bake_asset(fitted, C_all, pu, model, levels=bake_level, budget=5000,
                      verbose=True, only_units=set(u.safe_name for u in fitted
                                                  if u.safe_name in a.units))
print("bake 用时 %.1fs" % (__import__("time").time() - t0))

# 写入内存资产
newcol = list(asset.bake_color); newdisp = list(asset.bake_disp)
for p in range(P):
    if not sel_p[p]:
        continue
    L64 = int(bake_level[p])
    L = int(lv[p])
    c = res.color[p]
    d = res.disp[p]
    if a.down and L != L64:
        f = L64 // L
        c = bake._downsample(c.astype(np.float64).reshape(L64, L64), f)
        c = np.clip(np.rint(c), 0, 65535).astype(np.uint16)
        d = bake._downsample(d.astype(np.float64).reshape(L64, L64), f)
        d = np.clip(np.rint(d), 0, 255).astype(np.uint8)
    newcol[p] = np.asarray(c).reshape(L, L).copy()
    newdisp[p] = np.asarray(d).reshape(L, L).copy()
    asset.bake_level_log2[p] = int(np.log2(L))
    asset.bake_disp_step_q16[p] = int(res.step_q16[p])
    asset.bake_alpha[p] = np.asarray(res.alpha[p]).reshape(L, L).copy()
    fl = int(asset.bake_flags[p]) & ~7
    fl |= 1 if bool(res.disp_const[p]) else 0
    fl |= 2 if bool(res.color_const[p]) else 0
    fl |= 4 if bool(res.alpha_const[p]) else 0
    asset.bake_flags[p] = fl

if not a.nobc1:
    for p in range(P):
        if not sel_p[p]:
            continue
        L = int(1 << asset.bake_level_log2[p])
        raw = F._bc1_encode(np.asarray(newcol[p]).reshape(L, L))
        newcol[p] = F._bc1_decode(raw, L)
asset.bake_color = newcol
asset.bake_disp = newdisp

# 误差
rmask, rcat, rdepth, rrgb = E.rasterize_ref(units, cam, cats, uvtex)
dm, cm, am = E.dense_maps(asset)
fr = E.render(asset, cam, disp_map=dm)
rgb, keep = golden.deferred_color(fr, color_map=cm, ambient=255, diffuse=0)
rgb = np.asarray(rgb)[:, :, :3].astype(np.float64); keep = np.asarray(keep)
gcat = E.golden_cat(fr, asset, cats)
pid = np.asarray(fr.patch_id, np.int64)
print("\n类别            px      MAE   >30   中位差")
for cat in a.cats:
    ci = cats.index(cat)
    m = keep & rmask & (gcat == ci) & (rcat == ci)
    n = int(m.sum())
    if not n:
        continue
    e = np.abs(rgb[m] - rrgb[m].astype(np.float64)).mean(1)
    print(f"{cat:10s} {n:7d} {e.mean():7.2f} {int((e>30).sum()):6d}  {np.median(e):6.2f}")
m = keep & rmask & np.isin(gcat, [cats.index(c) for c in a.cats]) & np.isin(
    rcat, [cats.index(c) for c in a.cats])
e = np.abs(rgb[m] - rrgb[m].astype(np.float64)).mean(1)
print(f"合计       {int(m.sum()):7d} {e.mean():7.2f} {int((e>30).sum()):6d}")

# 按等级统计（目标类别）
print("\n按等级：")
for Lv in (1, 2, 4, 8, 16, 32, 64):
    m = keep & rmask & np.isin(gcat, [cats.index(c) for c in a.cats]) & np.isin(
        rcat, [cats.index(c) for c in a.cats]) & (lv[pid] == Lv)
    n = int(m.sum())
    if not n:
        continue
    e = np.abs(rgb[m] - rrgb[m].astype(np.float64)).mean(1)
    print(f"  L={Lv:2d} px {n:7d} MAE {e.mean():6.2f} >30 {int((e>30).sum()):6d}")

lvls = 1 << np.asarray(asset.bake_level_log2, np.int64)
b = (np.where((np.asarray(asset.bake_flags) & 1) != 0, 1, lvls ** 2)
     + np.where((np.asarray(asset.bake_flags) & 2) != 0, 2, lvls ** 2 * (1 if a.nobc1 else 0.5) * 2)
     + np.where((np.asarray(asset.bake_flags) & 4) != 0, 0, lvls ** 2))
print("\n存储（本内存变体，BC1 %s）: %.2f MB; 选中单元 %.2f MB" % (
    "off" if a.nobc1 else "on", b.sum() / 1e6,
    (b * sel_p).sum() / 1e6))
print("选中单元片数", int(sel_p.sum()), "等级直方图",
      {int(k): int(v) for k, v in zip(*np.unique(lv[sel_p], return_counts=True))})

if a.save:
    refimg = np.full((h, w, 3), 235, np.uint8); refimg[rmask] = rrgb[rmask]
    ours = np.full((h, w, 3), 235, np.uint8); ours[np.asarray(keep)] = np.clip(rgb[keep], 0, 255)
    Image.fromarray(np.concatenate([refimg, ours.astype(np.uint8)], 1)).save(a.save)
    np.savez_compressed(a.save.replace(".png", "_panes.npz"), ref=refimg, baked=ours.astype(np.uint8))
    print("saved", a.save)
