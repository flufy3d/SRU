#!/usr/bin/env python
"""M2.50：单零件的「取色位置 / 贴图分辨率」拆分。

对同一个零件、同一档、同一组视角，量四种颜色：

  ``base``        烘焙颜色（未位移曲面点 S 上取色），资产用 ``--color-sample base`` 编译
  ``displaced``   烘焙颜色（位移后的点 P 上取色），资产用 ``--color-sample displaced`` 编译
  ``ideal_s``     理想取色 · 旧：不用贴图，每个渲染像素的三维点直接到原网格取最近点
                  （几何**不带位移**，即像素落在 S 上）
  ``ideal_p``     理想取色 · 新：同上，但几何带位移（像素落在 P 上）

``ideal`` 两条都绕过烘焙贴图（不经过 RGB565、不经过每片 L×L 格点），所以

  base − ideal_s     = 「取色位置 + 贴图分辨率/压缩」的总和
  displaced − ideal_p = 只剩「贴图分辨率/压缩」
  ideal_s − ideal_p  = 纯粹由「取色位置」造成的差

口径与 `scripts/m2_42_rd.py` 的单零件视图完全一致（同一 views.json、同一参考图缓存、
同一相机、同一 1 像素错位口径与孤立色点判据）。

    python scripts/m2_50_ideal.py --part 衣服-裙摆 --ratio 0.8 \
        --asset-base tmp/rd50/base/衣服-裙摆/0.8/asset.sru \
        --asset-displaced tmp/rd50/displaced/衣服-裙摆/0.8/asset.sru
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from sru import golden, quantize  # noqa: E402
from sru.asset import bake  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.parts import build_unit_set, load_model  # noqa: E402
from sru.raster import Camera, look_at  # noqa: E402

import m2_42_rd as RD  # noqa: E402
import m2_48_eval as E48  # noqa: E402
import m2_5_eval as E  # noqa: E402


def view_camera(view):
    w = int(view.get("width", RD.VIEW_SIZE)); h = int(view.get("height", RD.VIEW_SIZE))
    return Camera(width=w, height=h, fov_y_deg=float(view["fov"]),
                  view=look_at(tuple(view["eye"]), tuple(view["target"])))


def world_points(frame, cam):
    """G-buffer 的深度 -> 每个覆盖像素的三维点（与 scripts/tools/m2_40_probe.py 同一公式）。"""
    h, w = np.asarray(frame.depth).shape
    keep = np.asarray(frame.depth) != -1
    depth = np.asarray(frame.depth, np.float64) / 65536.0
    ys, xs = np.nonzero(keep)
    d = depth[ys, xs]
    f = float(cam.focal)
    vv = np.stack([(xs + 0.5 - w / 2.0) * d / f,
                   -(ys + 0.5 - h / 2.0) * d / f,
                   -d, np.ones_like(d)], axis=1)
    world = (vv @ np.linalg.inv(np.asarray(cam.view, np.float64)).T)[:, :3]
    return ys, xs, world


def build_ctx(units, model):
    """每个类别的原网格三角形 + UV + 贴图（与 scripts/tools/m2_40_probe.py 相同）。"""
    uvtex = E._unit_uv_and_tex(units, model)
    ctx = {}
    for ui, u in enumerate(units):
        tris = np.asarray(u.triangles, np.int64).reshape(-1, 3)
        if not tris.size or uvtex[ui][1] is None:
            continue
        ov = np.asarray(u.positions, np.float64)
        vuv = uvtex[ui][0]
        tuv3 = uvtex[ui][2]
        ctx.setdefault(u.category, []).append(
            (ov[tris], (tuv3 if tuv3 is not None else vuv[tris]),
             cKDTree(ov[tris].mean(1)), uvtex[ui][1]))
    return ctx


def lookup(points, cat, ctx, k=8):
    items = ctx.get(cat)
    if not items:
        return np.full((len(points), 3), 235.0), np.zeros(len(points))
    best = np.full(len(points), np.inf)
    rgb = np.zeros((len(points), 3))
    for tp_all, tuv, tree, tex in items:
        kk = min(k, len(tp_all))
        for s in range(0, len(points), 4096):
            p = points[s:s + 4096]
            _d, idx = tree.query(p, k=kk)
            idx = np.asarray(idx).reshape(len(p), kk)
            tp = tp_all[idx]
            bary = bake._closest_bary(p[:, None, :], tp[:, :, 0], tp[:, :, 1],
                                      tp[:, :, 2])
            q = (bary[..., 0:1] * tp[:, :, 0] + bary[..., 1:2] * tp[:, :, 1]
                 + bary[..., 2:3] * tp[:, :, 2])
            d2 = ((q - p[:, None, :]) ** 2).sum(-1)
            pick = d2.argmin(1)
            rows = np.arange(len(p))
            uv = np.einsum("nc,ncd->nd", bary[rows, pick], tuv[idx[rows, pick]])
            c, _ = bake._sample_tex(tex, uv)
            better = d2[rows, pick] < best[s:s + len(p)]
            sl = np.arange(s, s + len(p))[better]
            best[sl] = d2[rows, pick][better]
            rgb[sl] = c.reshape(-1, 3)[better]
    return rgb, np.sqrt(best)


def variants(asset, cam, ctx, cats, ref):
    """四种颜色图 + 各自的覆盖掩码。"""
    rmask, rcat, _rd, rrgb = ref
    dm, cm, am = E.dense_maps(asset)
    out = {}
    for tag, disp in (("disp", True), ("nodisp", False)):
        fr = golden.render_stencil(
            np.asarray(asset.control_points, dtype=np.int64),
            asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
            asset.stencil_weights,
            quantize.quantize_camera(cam, rate=1.0),
            stencil_frac_bits=int(asset.stencil_frac_bits),
            double_sided=np.asarray(asset.patch_double_sided),
            flip=np.asarray(asset.patch_flip), visibility="microquad",
            disp_map=(dm if disp else None),
            disp_step_q16=(np.asarray(asset.bake_disp_step_q16, np.int64) if disp else None),
            alpha_map=am, alpha_threshold=128, normal_after_disp="keep",
            disp_edge=(asset.disp_edge if disp else None))
        rgb_b, keep_b = golden.deferred_color(fr, color_map=cm, alpha_map=None,
                                              ambient=255, diffuse=0)
        ys, xs, w = world_points(fr, cam)
        gcat = E.golden_cat(fr, asset, cats)
        orc = np.full((len(ys), 3), 235.0)
        dist = np.zeros(len(ys))
        sel = rmask[ys, xs] & (gcat[ys, xs] == rcat[ys, xs])
        rc = rcat[ys, xs]
        for c2 in np.unique(rc[sel]):
            s2 = sel & (rc == c2)
            orc[s2], dist[s2] = lookup(w[s2], cats[int(c2)], ctx)
        oc = np.full(keep_b.shape + (3,), 235, np.uint8)
        oc[ys, xs] = np.clip(orc + 0.5, 0, 255).astype(np.uint8)
        out[tag] = dict(baked=np.asarray(rgb_b, np.uint8),
                        ideal=oc,
                        keep=np.asarray(keep_b, bool) & (gcat == rcat),
                        gcat=gcat,
                        dist=dist, ys=ys, xs=xs)
    return out


def metrics_for(rgb, v, ref, cats):
    rmask, rcat, _rd, rrgb = ref
    bothc = v["keep"] & rmask
    if not bothc.any():
        return {}
    m = {"color_mae": float(np.abs(rgb[bothc].astype(np.float64)
                                  - rrgb[bothc].astype(np.float64)).mean())}
    m["color_mae_1px"] = E.color_mae_shift(rgb, rrgb, bothc, rmask, radius=1)
    dots, _by = E48.isolated_color_dots(rgb, rrgb, bothc, rmask,
                                        np.zeros(bothc.shape, np.int32), ["part"])
    m["color_dots"] = int(dots)
    m["pixels"] = int(bothc.sum())
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(description="M2.50 取色位置 / 贴图分辨率的拆分")
    ap.add_argument("--part", required=True)
    ap.add_argument("--ratio", type=float, required=True)
    ap.add_argument("--view-root", type=Path, default=REPO / "tmp" / "rd50" / "base")
    ap.add_argument("--asset-base", type=Path, required=True)
    ap.add_argument("--asset-displaced", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)

    part_dir = Path(a.view_root) / RD.part_key(a.part)
    views = json.loads((part_dir / "views.json").read_text(encoding="utf-8"))
    model = load_model(RD.DEFAULT_MODEL)
    units, _kind = RD.select_units(list(build_unit_set(model).units), a.part)
    ctx = build_ctx(units, model)
    cats, _ = E.category_table()
    asset_b = read_sru(a.asset_base)
    asset_d = read_sru(a.asset_displaced)
    cat_idx = cats.index(units[0].category)
    rows = []
    for view in views:
        cam = view_camera(view)
        mask, depth, rgb = RD.ref_for_view(part_dir, view, units, model, cats,
                                           E._unit_uv_and_tex(units, model), cam)
        # 单零件参考图没有类别图：覆盖处都算本零件的类别
        rcat = np.where(mask, cat_idx, -1)
        ref = (mask, rcat, depth, rgb)
        vb = variants(asset_b, cam, ctx, cats, ref)
        vd = variants(asset_d, cam, ctx, cats, ref)
        row = {"view": view["name"]}
        row["base"] = metrics_for(vb["disp"]["baked"], vb["disp"], ref, cats)
        row["displaced"] = metrics_for(vd["disp"]["baked"], vd["disp"], ref, cats)
        row["ideal_s"] = metrics_for(vb["nodisp"]["ideal"], vb["nodisp"], ref, cats)
        row["ideal_p"] = metrics_for(vd["disp"]["ideal"], vd["disp"], ref, cats)
        # 最近点距离（像素口径）：位移前后
        row["dist_p_mm"] = float(np.median(vd["disp"]["dist"]) * 1000.0)
        row["dist_s_mm"] = float(np.median(vb["nodisp"]["dist"]) * 1000.0)
        rows.append(row)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v)
                          for k, v in row.items() if k != "view"}, ensure_ascii=False),
              view["name"], flush=True)
    agg = {k: float(np.mean([r[k]["color_mae_1px"] for r in rows]))
           for k in ("base", "displaced", "ideal_s", "ideal_p")}
    agg.update({k + "_mae": float(np.mean([r[k]["color_mae"] for r in rows]))
                for k in ("base", "displaced", "ideal_s", "ideal_p")})
    agg.update({k + "_dots": float(np.mean([r[k]["color_dots"] for r in rows]))
                for k in ("base", "displaced", "ideal_s", "ideal_p")})
    res = {"part": a.part, "ratio": a.ratio, "views": rows, "agg": agg,
           "asset_base": str(a.asset_base), "asset_displaced": str(a.asset_displaced)}
    out = a.out or (REPO / "tmp" / "m250_ideal"
                    / f"{RD.part_key(a.part)}_{a.ratio:g}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("AGG", json.dumps({k: round(v, 3) for k, v in agg.items()},
                            ensure_ascii=False))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
