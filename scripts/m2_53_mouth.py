#!/usr/bin/env python
"""M2.53：嘴部近景的暗红短划归因 + 张嘴 aa 帧的颜色指标。

对一张资产在 `mouth_closeup` 机位（闭嘴）与同一机位 + `aa` 表情：
- 闭嘴帧：把「我们渲染成暗红、参考图是亮肤色」的像素按 (我们的类别, 参考类别)
  分类，回答暗红短划是脸皮贴图上画的口缝、还是口内/嘴唇从脸皮下面穿出来；
- 两帧都打印颜色误差（1 像素口径）与孤立色点数（`m2_48_eval` 的口径），
  便于新旧规则并排。

    python scripts/m2_53_mouth.py --asset tmp/m252_reduced.sru --tag z2
"""

from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import m2_5_eval as E  # noqa: E402
import m2_48_eval as E48  # noqa: E402
from sru import golden, quantize  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.parts import build_unit_set, load_model  # noqa: E402
from sru.asset.render import render_kwargs  # noqa: E402
from sru.asset.rig import expression_control_points  # noqa: E402

DEFAULT_MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"


def expr_units(units, model, name):
    import m2_6_rig as R
    rig = R.build_rig(model, R.load_fitted_units(5000), verbose=False)
    e = rig.expression_index(name)
    byname = {getattr(u, "safe_name", getattr(u, "name", None)): u for u in rig.units}
    out = []
    for u in units:
        ru = byname.get(u.safe_name)
        pos = np.asarray(u.positions, float)
        if ru is not None and ru.expr_target is not None and \
                np.asarray(ru.orig_vertices).shape == pos.shape:
            pos = np.asarray(ru.orig_vertices, float) + ru.expr_target[e]
        out.append(types.SimpleNamespace(positions=pos, triangles=u.triangles,
                                         category=u.category))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset", type=Path, required=True)
    ap.add_argument("--baseline", type=Path, default=None,
                    help="对照资产（例如 tmp/m247_shared.sru）：把「只在 --asset 上出现」的暗红像素单独计数")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--expr", default="aa")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    a = ap.parse_args(argv)
    tag = a.tag or a.asset.stem
    model = load_model(a.model)
    units = list(build_unit_set(model).units)
    cats, _ = E.category_table()
    uvtex = E._unit_uv_and_tex(units, model)
    asset = read_sru(a.asset)
    cam = E48.closeup_camera("mouth_closeup", units, model)
    patch_cat = [str(m.get("category", "其它")) for m in asset.materials]
    patch_cat = [patch_cat[int(i)] if int(i) < len(patch_cat) else "其它"
                 for i in np.asarray(asset.patch_material, np.int64)]
    dm, cm, am = E.dense_maps(asset)
    report = {"asset": str(a.asset), "frames": {}}

    def render(ast, cp, maps):
        dmm, cmm, amm = maps
        fr = golden.render_stencil(
            np.asarray(cp, np.int64), ast.patch_neighbors, ast.patch_row_template,
            ast.patch_row_local, ast.stencil_weights,
            quantize.quantize_camera(cam, rate=1.0),
            stencil_frac_bits=int(ast.stencil_frac_bits),
            double_sided=np.asarray(ast.patch_double_sided),
            flip=np.asarray(ast.patch_flip), visibility="microquad",
            **render_kwargs(ast, disp_map=dmm, alpha_map=amm))
        rgb, keep = golden.deferred_color(fr, color_map=cmm, alpha_map=None,
                                          ambient=255, diffuse=0)
        return fr, np.asarray(rgb, np.uint8), np.asarray(keep, bool)

    def dark_red_mask(rgb, mask):
        g = rgb.astype(np.float64)
        return (mask & (g[..., 0] > g[..., 1] + 18) & (g[..., 0] > g[..., 2] + 18)
                & (g[..., 0] < 190) & (g.mean(axis=-1) < 130))

    base_dark = None
    if a.baseline is not None:
        b = read_sru(a.baseline)
        bm = E.dense_maps(b)
        bfr, brgb, bkeep = render(b, np.asarray(b.control_points, np.int64), bm)
        base_dark = dark_red_mask(brgb, bkeep & (np.asarray(bfr.depth) != -1))

    shim_expr = None
    if a.expr:
        shim_expr = expr_units(units, model, a.expr)

    for frame in ("neutral", a.expr):
        src = units if frame == "neutral" else shim_expr
        cp = (np.asarray(asset.control_points, np.int64) if frame == "neutral"
              else np.asarray(expression_control_points(asset, a.expr), np.int64))
        rmask, rcat, _rd, rrgb = E.rasterize_ref(src, cam, cats, uvtex)
        fr, rgb, keep = render(asset, cp, (dm, cm, am))
        gmask = np.asarray(fr.depth) != -1
        pid = np.asarray(fr.patch_id, np.int64)
        both = keep & rmask
        bothc = both & (E.golden_cat(fr, asset, cats) == rcat)
        rec = {
            "color_mae_1px": E.color_mae_shift(rgb, rrgb, bothc, rmask, radius=1),
            "color_mae": float(np.abs(rgb[bothc].astype(np.float64)
                                      - rrgb[bothc].astype(np.float64)).mean())
            if bothc.any() else 0.0,
            "pixels_both": int(bothc.sum()),
        }
        if frame == "neutral":
            r = np.asarray(rrgb, np.float64)
            dark_red = dark_red_mask(rgb, both)
            ref_skin = r[..., 0] > 150
            sel = dark_red & ref_skin

            def pairs_of(mask):
                o = np.array([patch_cat[int(p)] if int(p) >= 0 else "其它"
                              for p in pid[mask]], dtype=object) if mask.any() else []
                rr = np.array([cats[int(c)] if int(c) >= 0 else "其它"
                               for c in rcat[mask]], dtype=object) if mask.any() else []
                d = {}
                for x, y in zip(o, rr):
                    d[(str(x), str(y))] = d.get((str(x), str(y)), 0) + 1
                return {f"{x} <- {y}": n for (x, y), n in sorted(d.items(),
                                                                key=lambda kv: -kv[1])}, d
            rec["dark_red_pixels"] = int(sel.sum())
            p_all, _ = pairs_of(sel)
            rec["dark_red_by_category_pair"] = p_all
            if base_dark is not None:
                sel_new = sel & ~base_dark
                rec["dark_red_new_vs_baseline"] = int(sel_new.sum())
                p_new, _ = pairs_of(sel_new)
                rec["dark_red_new_by_category_pair"] = p_new
            # 只差类别（两边类别不同）的像素：几何穿透/遮挡
            rec["category_diff_pixels"] = int((both & (E.golden_cat(fr, asset, cats) != rcat)).sum())
        report["frames"][frame] = rec
        print(f"[{tag}] {frame:8s} color1px {rec['color_mae_1px']:.3f} "
              f"({rec['pixels_both']} px)", flush=True)
        if frame == "neutral":
            print("  暗红像素", rec["dark_red_pixels"], rec["dark_red_by_category_pair"])
            if "dark_red_new_vs_baseline" in rec:
                print("  只在 --asset 上新增", rec["dark_red_new_vs_baseline"],
                      rec["dark_red_new_by_category_pair"])
    out = a.out or (REPO / "tmp" / f"m253_mouth_{tag}.json")
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print("saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
