"""M2.40 误差分布：按片内/片边界、按等级、按片分类。
用法: m2_40_err.py <tag> <fov> <cy> [cx] [--wh w h] [--asset path] <cat...>"""
import sys
sys.path.insert(0, "D:/Projects/SRU"); sys.path.insert(0, "D:/Projects/SRU/scripts")
import numpy as np
from sru import xp
xp.set_backend("cuda")
from sru import golden
from sru.asset.format import read_sru
from sru.asset.parts import build_unit_set, load_model
from sru.asset.compile import load_fitted_units
from sru.raster import Camera, look_at
import m2_5_eval as E

tag = sys.argv[1]; fov = float(sys.argv[2]); cy = float(sys.argv[3])
rest = [a for a in sys.argv[4:] if not a.startswith("--")]
cx = float(rest[0]) if rest and not rest[0].startswith("0.") or True else 0.0
cx = float(rest[0]) if rest else 0.0
cats_want = rest[1:] or ["头部-后脑皮肤", "头发-主发块", "头发-摇摆束"]
w, h = 600, 450
asset_path = "tmp/mingyue_5000.sru"
if "--asset" in sys.argv:
    asset_path = sys.argv[sys.argv.index("--asset") + 1]
asset = read_sru(asset_path)
model = load_model("D:/Projects/deepseek-chan-vrm/DeepSeek-chan.vrm")
units = list(build_unit_set(model).units)
cats, _ = E.category_table()
uvtex = E._unit_uv_and_tex(units, model)
cam = Camera(width=w, height=h, fov_y_deg=fov, view=look_at((cx, cy, 1.45), (cx, cy, 0.0)))
rmask, rcat, rdepth, rrgb = E.rasterize_ref(units, cam, cats, uvtex)
dm, cm, am = E.dense_maps(asset)
fr = E.render(asset, cam, disp_map=dm)
rgb, keep = golden.deferred_color(fr, color_map=cm, ambient=255, diffuse=0)
rgb = np.asarray(rgb)[:, :, :3].astype(np.float64); keep = np.asarray(keep)
gcat = E.golden_cat(fr, asset, cats)
pid = np.asarray(fr.patch_id, np.int64)
err = np.abs(rgb - rrgb.astype(np.float64)).mean(2)

fitted = load_fitted_units(5000)
offs = np.cumsum([0] + [len(u.quads) for u in fitted])
unit_of_p = np.zeros(asset.num_patches, np.int64)
for i, u in enumerate(fitted):
    unit_of_p[offs[i]:offs[i + 1]] = i
lv = 1 << np.asarray(asset.bake_level_log2, np.int64).reshape(-1)
flags = np.asarray(asset.bake_flags, np.int64).reshape(-1)

for cat in cats_want:
    ci = cats.index(cat)
    m = keep & rmask & (gcat == ci) & (rcat == ci)
    e = err[m]
    print(f"\n== {cat}: px {int(m.sum())} MAE {e.mean():.2f} >30 {int((e>30).sum())} "
          f"p50 {np.median(e):.2f} p95 {np.percentile(e,95):.2f} p99 {np.percentile(e,99):.2f}")
    # 片边界附近 vs 片内部（同一片 3x3 邻域）
    p = pid.copy()
    same = np.ones_like(m)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            q = np.roll(np.roll(p, dy, 0), dx, 1)
            same &= (q == p)
    edge = m & ~same
    inner = m & same
    print(f"   片内部 px {int(inner.sum())} MAE {err[inner].mean():.2f} >30 {int((err[inner]>30).sum())}"
          f" | 片边界1px px {int(edge.sum())} MAE {err[edge].mean():.2f} >30 {int((err[edge]>30).sum())}")
    # 按等级
    for L in (1, 2, 4, 8, 16, 32, 64):
        q = m & (lv[pid.clip(0)] == L)
        if q.sum():
            print(f"   L={L:2d} px {int(q.sum()):6d} MAE {err[q].mean():6.2f} >30 {int((err[q]>30).sum()):5d}")
    # 最差的片
    pids = pid[m]
    up, inv = np.unique(pids, return_inverse=True)
    cnt = np.bincount(inv)
    sumerr = np.bincount(inv, e)
    order = np.argsort(-(sumerr / np.maximum(cnt, 1)))[:8]
    print("   最差片（平均误差）：")
    for k in order:
        pp = up[k]
        ui = unit_of_p[pp]
        print(f"     patch {pp} unit {fitted[ui].safe_name} cat {fitted[ui].category} "
              f"L={lv[pp]} px {cnt[k]} mean {sumerr[k]/cnt[k]:.1f} "
              f"constcolor={bool(flags[pp]&2)}")
