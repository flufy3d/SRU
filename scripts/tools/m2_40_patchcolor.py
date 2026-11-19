"""检查单片的烘焙颜色与「同格点理想取色」的关系（4 种方向）。
用法: m2_40_patchcolor.py <patch> [<patch> ...]  [--asset path]
"""
import sys
sys.path.insert(0, "D:/Projects/SRU"); sys.path.insert(0, "D:/Projects/SRU/scripts")
import numpy as np
from scipy.spatial import cKDTree
from sru import golden
from sru.asset import bake
from sru.asset.format import read_sru
from sru.asset.parts import build_unit_set, load_model
from sru.asset.compile import load_fitted_units
from sru.asset.stencil import patch_control_points
from sru.asset import parts as P
import m2_5_eval as E
import types

args = [a for a in sys.argv[1:] if not a.startswith("--")]
patches = [int(a) for a in args]
asset_path = "tmp/mingyue_5000.sru"
if "--asset" in sys.argv:
    asset_path = sys.argv[sys.argv.index("--asset") + 1]
asset = read_sru(asset_path)
model = load_model("D:/Projects/deepseek-chan-vrm/DeepSeek-chan.vrm")
units = list(build_unit_set(model).units)
cats, _ = E.category_table()
uvtex = E._unit_uv_and_tex(units, model)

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


def lookup_uv(points, cat, k=16):
    """返回最近点 UV 与颜色。"""
    items = ctx[cat]
    best = np.full(len(points), np.inf); uv = np.zeros((len(points), 2)); rgb = np.zeros((len(points), 3))
    for tp_all, tuv, tree, tex in items:
        kk = min(k, len(tp_all))
        _d, idx = tree.query(points, k=kk)
        idx = np.asarray(idx).reshape(len(points), kk)
        tp = tp_all[idx]
        bary = bake._closest_bary(points[:, None, :], tp[:, :, 0], tp[:, :, 1], tp[:, :, 2])
        q = bary[..., 0:1] * tp[:, :, 0] + bary[..., 1:2] * tp[:, :, 1] + bary[..., 2:3] * tp[:, :, 2]
        d2 = ((q - points[:, None, :]) ** 2).sum(-1)
        pick = d2.argmin(1); rows = np.arange(len(points))
        uv[:, :] = np.einsum("nc,ncd->nd", bary[rows, pick], tuv[idx[rows, pick]])
        c, _ = bake._sample_tex(tex, uv)
        rgb = c.reshape(-1, 3)
    return uv, rgb


def dec565(c):
    c = np.asarray(c, np.int64)
    return np.stack([bake._R5_DEC[(c >> 11) & 31], bake._G6_DEC[(c >> 5) & 63],
                     bake._R5_DEC[c & 31]], -1).astype(np.float64)


st = types.SimpleNamespace(num_patches=asset.num_patches, patch_neighbors=asset.patch_neighbors,
                           patch_row_template=asset.patch_row_template,
                           patch_row_local=asset.patch_row_local,
                           row_template_weights=asset.stencil_weights)
C_all = patch_control_points(np.asarray(asset.control_points) / 4096.0, st)
fitted = load_fitted_units(5000)
offs = np.cumsum([0] + [len(u.quads) for u in fitted])
for p in patches:
    L = int(1 << asset.bake_level_log2[p])
    S, _, _ = bake.patch_grid(C_all[p], L)
    pts = S.reshape(-1, 3)
    ui = int(np.searchsorted(offs, p, side="right") - 1)
    cat = fitted[ui].category
    uv, rgb = lookup_uv(pts, cat)
    # 存储顺序 -> 内部顺序
    stored = dec565(np.asarray(asset.bake_color[p]).reshape(L, L)).transpose(1, 0, 2)
    ig = rgb.reshape(L, L, 3)
    print(f"patch {p} unit {fitted[ui].safe_name} cat {cat} L={L}  点距 {np.linalg.norm(pts - pts.mean(0), axis=1).mean():.4f} m")
    for nm, cand in (("identity", ig), ("transpose", ig.transpose(1, 0, 2)),
                     ("flipu", ig[:, ::-1]), ("flipv", ig[::-1, :])):
        d = np.abs(stored - cand).mean()
        print(f"   存储 vs {nm:9s} MAE {d:.2f}")
    # UV 场的方向检查：第一下标（内部 v）应沿哪个方向变化
    uvf = uv.reshape(L, L, 2)
    print("   UV 场：内部 i 方向 dUV %.5f，j 方向 dUV %.5f"
          % (np.abs(np.diff(uvf, axis=0)).mean(), np.abs(np.diff(uvf, axis=1)).mean()))
    print("   UV 范围", uv.min(0).round(5), uv.max(0).round(5))
    print("   颜色范围 ideal", rgb.min(0).round(1), rgb.max(0).round(1),
          " stored", dec565(asset.bake_color[p]).reshape(-1, 3).min(0),
          dec565(asset.bake_color[p]).reshape(-1, 3).max(0))
