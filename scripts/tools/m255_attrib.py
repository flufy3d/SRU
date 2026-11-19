#!/usr/bin/env python
"""M2.55 B：脸部验收镜头颜色误差 +4.9% 的逐像素归因。

拿 M2.53 的新规则资产（`tmp/m253_int_shared.sru`）对旧规则资产
（`tmp/m247_shared.sru`），在同一个脸部验收机位上：

- 两边都渲染、都算 1 像素错位口径的逐像素颜色误差（`m2_48_eval.color_shift_map`）；
- 只统计两边「都覆盖、类别都与参考一致、落在同一片」的像素（同一集合保证可比）；
- 颜色误差**变大**的像素按类别、按「该片旧等级 -> 新等级」分组，给像素数、
  误差总和与平均，以及该组占全部正增量的比例。

    .venv/Scripts/python.exe -X utf8 tmp/m255_attrib.py
"""

from __future__ import annotations

import argparse
import json
import sys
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

DEFAULT_MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"


def render_asset(asset, cam):
    dm, cm, am = E.dense_maps(asset)
    fr = golden.render_stencil(
        np.asarray(asset.control_points, np.int64), asset.patch_neighbors,
        asset.patch_row_template, asset.patch_row_local,
        asset.stencil_weights, quantize.quantize_camera(cam, rate=1.0),
        stencil_frac_bits=int(asset.stencil_frac_bits),
        double_sided=np.asarray(asset.patch_double_sided),
        flip=np.asarray(asset.patch_flip), visibility="microquad",
        **render_kwargs(asset, disp_map=dm, alpha_map=am))
    rgb, keep = golden.deferred_color(fr, color_map=cm, alpha_map=None,
                                      ambient=255, diffuse=0)
    return fr, np.asarray(rgb, np.uint8), np.asarray(keep, bool)


def levels_of(asset):
    return (1 << np.asarray(asset.bake_level_log2, np.int64)).reshape(-1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", type=Path, default=REPO / "tmp" / "m253_int_shared.sru")
    ap.add_argument("--old", type=Path, default=REPO / "tmp" / "m247_shared.sru")
    ap.add_argument("--shot", default="face")
    ap.add_argument("--out", type=Path, default=REPO / "tmp" / "m255_attrib.json")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    a = ap.parse_args(argv)

    model = load_model(a.model)
    units = list(build_unit_set(model).units)
    cats, _ = E.category_table()
    uvtex = E._unit_uv_and_tex(units, model)
    new = read_sru(a.new)
    old = read_sru(a.old)
    print("patch counts", new.num_patches, old.num_patches)
    print("control points identical:",
          np.array_equal(np.asarray(new.control_points), np.asarray(old.control_points)))
    cam = E.make_camera(a.shot, 800, 600)
    rmask, rcat, _rd, rrgb = E.rasterize_ref(units, cam, cats, uvtex)

    out = {"new": str(a.new), "old": str(a.old), "shot": a.shot}
    per = {}
    for tag, ast in (("old", old), ("new", new)):
        fr, rgb, keep = render_asset(ast, cam)
        gmask = np.asarray(fr.depth) != -1
        gcat = E.golden_cat(fr, ast, cats)
        pid = np.asarray(fr.patch_id, np.int64)
        both = keep & rmask
        bothc = both & (gcat == rcat)
        err = E48.color_shift_map(rgb, rrgb, rmask, radius=1)
        per[tag] = dict(fr=fr, rgb=rgb, keep=keep, gmask=gmask, gcat=gcat, pid=pid,
                        bothc=bothc, err=err)
        m = bothc & np.isfinite(err)
        print(f"[{tag}] color_mae_1px {err[m].mean():.4f} pixels {int(m.sum())}")

    # 同一像素集合：两边都类别一致、都落在同一片
    o, n = per["old"], per["new"]
    same_patch = o["pid"] == n["pid"]
    sel = (o["bothc"] & n["bothc"] & same_patch & np.isfinite(o["err"])
           & np.isfinite(n["err"]))
    print("same-patch comparable pixels", int(sel.sum()),
          "of old", int((o["bothc"] & np.isfinite(o["err"])).sum()),
          "new", int((n["bothc"] & np.isfinite(n["err"])).sum()))
    e0 = o["err"][sel].astype(np.float64)
    e1 = n["err"][sel].astype(np.float64)
    d = e1 - e0
    pid = o["pid"][sel]
    lv0 = levels_of(old)[pid]
    lv1 = levels_of(new)[pid]
    mat_cat = [str(mm.get("category", "其它")) for mm in new.materials]
    pmat = np.asarray(new.patch_material, np.int64)
    pcat = np.array([mat_cat[int(i)] if int(i) < len(mat_cat) else "其它" for i in pmat],
                    dtype=object)[pid]

    up = d > 0.0
    out["overall"] = {
        "pixels": int(sel.sum()),
        "mean_old": float(e0.mean()), "mean_new": float(e1.mean()),
        "mean_delta": float(d.mean()),
        "pixels_up": int((d > 1.0).sum()), "pixels_up_ge2": int((d > 2.0).sum()),
        "sum_delta": float(d.sum()), "sum_delta_pos": float(d[d > 0].sum()),
        "sum_delta_neg": float(d[d < 0].sum()),
        "mean_delta_old_vs_new_all_pixels": float(per["new"]["err"][per["new"]["bothc"]
                                                               & np.isfinite(per["new"]["err"])].mean()
                                                  - per["old"]["err"][per["old"]["bothc"]
                                                                      & np.isfinite(per["old"]["err"])].mean()),
    }

    def group(keys, label, dd=None):
        dd = d if dd is None else dd
        b0 = e0 if dd is d else e0[chg]
        b1 = e1 if dd is d else e1[chg]
        rows = {}
        for k in np.unique(keys):
            m = keys == k
            if not m.any():
                continue
            rows[str(k)] = {
                "pixels": int(m.sum()),
                "pixels_up": int((m & (dd > 1.0)).sum()),
                "sum_delta": float(dd[m].sum()),
                "sum_delta_pos": float(dd[m & (dd > 0)].sum()),
                "mean_old": float(b0[m].mean()), "mean_new": float(b1[m].mean()),
            }
        out[label] = dict(sorted(rows.items(), key=lambda kv: -kv[1]["sum_delta_pos"]))
        return rows

    up_m = d > 1.0
    out["up_pixels"] = int(up_m.sum())
    by_cat = group(pcat, "by_category")
    pair = np.array([f"{int(x)}->{int(y)}" for x, y in zip(lv0, lv1)], dtype=object)
    by_lv = group(pair, "by_level_pair")
    # 只在「等级变了」的像素上再分组，避免 16->16 这种大组淹没信息
    chg = lv0 != lv1
    out["level_changed"] = {
        "pixels": int(chg.sum()),
        "pixels_up": int((chg & up_m).sum()),
        "sum_delta_pos": float(d[chg & (d > 0)].sum()),
        "sum_delta_neg": float(d[chg & (d < 0)].sum()),
        "sum_delta_pos_of_all": float(d[d > 0].sum()),
    }
    group(pair[chg], "by_level_pair_changed", dd=d[chg])
    del up

    # 按「新等级 < 旧等级」细分（这是 (3) 假设的核心）
    lowered = lv1 < lv0
    out["lowered"] = {
        "pixels": int(lowered.sum()),
        "sum_delta_pos": float(d[lowered & (d > 0)].sum()),
        "sum_delta": float(d[lowered].sum()),
        "mean_old": float(e0[lowered].mean()) if lowered.any() else 0.0,
        "mean_new": float(e1[lowered].mean()) if lowered.any() else 0.0,
    }
    raised = lv1 > lv0
    out["raised"] = {
        "pixels": int(raised.sum()),
        "sum_delta_pos": float(d[raised & (d > 0)].sum()),
        "sum_delta": float(d[raised].sum()),
        "mean_old": float(e0[raised].mean()) if raised.any() else 0.0,
        "mean_new": float(e1[raised].mean()) if raised.any() else 0.0,
    }
    out["unchanged"] = {
        "pixels": int((~chg).sum()),
        "sum_delta_pos": float(d[(~chg) & (d > 0)].sum()),
        "sum_delta": float(d[~chg].sum()),
    }

    # 每片汇总：误差增量最大的片（片号 / 类别 / 旧新等级 / 像素 / 增量）
    rows = []
    for p in np.unique(pid):
        m = pid == p
        rows.append((float(d[m].sum()), int(p), str(pcat[m][0]), int(lv0[m][0]),
                     int(lv1[m][0]), int(m.sum()), float(e0[m].mean()),
                     float(e1[m].mean())))
    rows.sort(reverse=True)
    out["worst_patches"] = [
        {"patch": p, "category": c, "level_old": lo, "level_new": ln, "pixels": n,
         "sum_delta": s, "mean_old": a0, "mean_new": a1}
        for s, p, c, lo, ln, n, a0, a1 in rows[:40]]
    out["best_patches"] = [
        {"patch": p, "category": c, "level_old": lo, "level_new": ln, "pixels": n,
         "sum_delta": s, "mean_old": a0, "mean_new": a1}
        for s, p, c, lo, ln, n, a0, a1 in rows[-10:]]

    a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("overall", "level_changed", "lowered",
                                         "raised", "unchanged")},
                     indent=1, ensure_ascii=False))
    print("\n按类别（正增量排序）：")
    for k, v in by_cat.items():
        if v["sum_delta_pos"] <= 0:
            continue
        print(f"  {k:14s} px {v['pixels']:6d} up {v['pixels_up']:5d} "
              f"正增量 {v['sum_delta_pos']:9.1f} 净 {v['sum_delta']:9.1f} "
              f"旧 {v['mean_old']:.3f} 新 {v['mean_new']:.3f}")
    print("\n按等级对（正增量排序）：")
    for k, v in out["by_level_pair"].items():
        if v["sum_delta_pos"] <= 0:
            continue
        print(f"  {k:10s} px {v['pixels']:6d} up {v['pixels_up']:5d} "
              f"正增量 {v['sum_delta_pos']:9.1f} 净 {v['sum_delta']:9.1f} "
              f"旧 {v['mean_old']:.3f} 新 {v['mean_new']:.3f}")
    print("\n最差 20 片：")
    for r in out["worst_patches"][:20]:
        print(f"  p{r['patch']:5d} {r['category']:10s} {r['level_old']:2d}->"
              f"{r['level_new']:2d} px {r['pixels']:5d} 增量 {r['sum_delta']:8.1f} "
              f"旧 {r['mean_old']:.2f} 新 {r['mean_new']:.2f}")
    print("saved", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
