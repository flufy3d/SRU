#!/usr/bin/env python
"""M2.46 D：主发块在单零件实验台里「深蓝平面 + 灰发梢」的来源。

同一相机（`tmp/rd45/头发-主发块/views.json` 的 h000）分别渲染：
1. 单零件小资产 `tmp/rd45/头发-主发块/1.0/asset.sru`（实验台）；
2. 正式资产 `tmp/m2_40_base.sru`（旧模式）；
3. 正式资产但只允许发块类别的面片写入（其余面片按类别遮掉后看发块自己的颜色）。

对实验台里「暗」的那一片像素，取它的面片号、等级、常数色标志和烘焙码值，
再在正式资产里找同一个面片（按 4 个角点控制点位置匹配），比较两者的烘焙颜色。

    .venv/Scripts/python.exe -X utf8 scripts/m2_46_hair.py --out tmp/m246_hair.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from sru import golden, quantize  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.render import render_kwargs  # noqa: E402
import m2_5_eval as E  # noqa: E402
import m2_42_rd as RD  # noqa: E402


def render_rgb(asset, cam, dm, cm):
    fr = golden.render_stencil(
        np.asarray(asset.control_points, dtype=np.int64),
        asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
        asset.stencil_weights, quantize.quantize_camera(cam, rate=1.0),
        stencil_frac_bits=int(asset.stencil_frac_bits),
        double_sided=np.asarray(asset.patch_double_sided),
        flip=np.asarray(asset.patch_flip), visibility="microquad",
        **render_kwargs(asset, disp_map=dm))
    rgb, keep = golden.deferred_color(fr, color_map=cm, ambient=255, diffuse=0)
    img = np.full(rgb.shape, 235, np.uint8)
    img[keep] = np.asarray(rgb, np.uint8)[keep]
    return fr, img


def patch_key(asset, p):
    """面片的角点位置（Q12 四舍五入），用于跨资产匹配同一个面片。"""
    return tuple(np.rint(np.asarray(asset.control_points, np.float64)[p]).astype(int))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--part-root", type=Path,
                    default=REPO / "tmp" / "rd45" / "头发-主发块")
    ap.add_argument("--ratio", default="1.0")
    ap.add_argument("--full", type=Path, default=REPO / "tmp" / "m2_40_base.sru")
    ap.add_argument("--out", type=Path, default=REPO / "tmp" / "m246_hair.json")
    a = ap.parse_args(argv)
    views = json.loads((a.part_root / "views.json").read_text(encoding="utf-8"))
    cam = RD.view_camera(views[0])
    sub = read_sru(a.part_root / a.ratio / "asset.sru")
    full = read_sru(a.full)
    dm_s, cm_s, _ = E.dense_maps(sub)
    dm_f, cm_f, _ = E.dense_maps(full)
    fr_s, img_s = render_rgb(sub, cam, dm_s, cm_s)
    fr_f, img_f = render_rgb(full, cam, dm_f, cm_f)

    pid_s = np.asarray(fr_s.patch_id, np.int64)
    pid_f = np.asarray(fr_f.patch_id, np.int64)
    # M2.58：颜色比较用颜色等级表（旧资产两张表相同）
    from sru.asset.render import patch_levels
    lv_s = patch_levels(sub)[0]
    lv_f = patch_levels(full)[0]
    cs = np.asarray(sub.bake_flags, np.int64) & 2 > 0
    cf = np.asarray(full.bake_flags, np.int64) & 2 > 0

    cov = pid_s >= 0
    lum = img_s.astype(np.float64).mean(axis=-1)
    # 「暗」= 实验台覆盖像素里亮度低于 90 的（原模型的刘海是浅蓝，亮度 130+）
    dark = cov & (lum < 90)
    dark_ids, dark_cnt = np.unique(pid_s[dark], return_counts=True)
    order = np.argsort(-dark_cnt)
    # 实验台里的暗面片 -> 正式资产里的同一个面片
    fkey = {}
    for p in range(full.num_patches):
        fkey.setdefault(patch_key(full, p), p)
    rows = []
    for k in order[:24]:
        p = int(dark_ids[k])
        # 面片的 4 个角点全局编号
        corners = [int(np.asarray(full.patch_neighbors[0])[0])] if False else None
        qkey = patch_key(sub, p)
        pf = None
        # 用角点控制点值匹配：patch_key 返回 4 个角点的 3 维坐标拼成的元组
        cand = fkey.get(qkey)
        if cand is not None:
            pf = int(cand)
        else:
            # 角点顺序可能不同，按集合匹配
            want = {tuple(x) for x in np.rint(np.asarray(sub.control_points, np.float64)[
                np.asarray(sub.patch_neighbors[p], np.int64)]).astype(int)}
            for q in range(full.num_patches):
                got = {tuple(x) for x in np.rint(np.asarray(full.control_points, np.float64)[
                    np.asarray(full.patch_neighbors[q], np.int64)]).astype(int)}
                if want == got:
                    pf = q
                    break
        row = {"sub_patch": p, "pixels": int(dark_cnt[k]),
               "sub_level": int(lv_s[p]), "sub_color_const": bool(cs[p]),
               "sub_rgb": np.asarray(cm_s[p]).reshape(-1)[0].tolist(),
               "sub_rgb_mean": np.asarray(img_s[pid_s == p], np.float64).mean(axis=0).round(2).tolist(),
               "full_patch": pf}
        if pf is not None:
            row.update({"full_level": int(lv_f[pf]), "full_color_const": bool(cf[pf]),
                        "full_rgb": np.asarray(cm_f[pf]).reshape(-1)[0].tolist()})
            vis = int((pid_f == pf).sum())
            row["full_visible_pixels_same_cam"] = vis
            if vis:
                row["full_rgb_mean"] = np.asarray(img_f[pid_f == pf], np.float64).mean(
                    axis=0).round(2).tolist()
        rows.append(row)
    # 类别：正式资产在这些「暗」像素上看到的是什么
    cats, _ = E.category_table()
    gcat = E.golden_cat(fr_f, full, cats)
    vis_cat = {}
    if cov.any():
        vv = gcat[dark & (pid_f >= 0)]
        for i, c in enumerate(cats):
            n = int((vv == i).sum())
            if n:
                vis_cat[c] = n
    out = {
        "camera": views[0],
        "pixels_sub_covered": int(cov.sum()),
        "pixels_dark_in_sub": int(dark.sum()),
        "dark_frac": float(dark.sum() / max(int(cov.sum()), 1)),
        "sub_dark_patches": int(dark_ids.size),
        "full_categories_behind_dark_pixels": vis_cat,
        "rows": rows,
    }
    a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    Image.fromarray(np.concatenate([img_s, img_f], 1)).save(REPO / "tmp" / "m246_hair_cmp.png")
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1,
                     ensure_ascii=False))
    for r in rows[:10]:
        print(json.dumps(r, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
