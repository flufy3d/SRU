#!/usr/bin/env python
"""M2.47-C：每个零件的对比图与线框。

    .venv/Scripts/python.exe -X utf8 scripts/m2_47_rd_cmp.py --parts 脸皮 头发-主发块 ...

每张 `tmp/rd47/<零件>/cmp.png`：两行（正面 0° / 侧面 60°），五列
原模型 | 旧模式 1.0 | 新模式 1.0 | 新模式最低可用档 | 新模式再低一档。
`wire.png`：上面这几档的面片线框并排（画法同 scripts/m2_41_wireframe.py）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import m2_42_rd as RD  # noqa: E402
import m2_41_wireframe as W  # noqa: E402
import m2_5_eval as E  # noqa: E402
from sru import golden  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402

ROOT = REPO / "tmp" / "rd47"


def ratio_label(r):
    return f"{float(r):.1f}"


def load_asset(part, mode, label):
    p = ROOT / mode / part / str(label) / "asset.sru"
    if not p.exists():
        return None
    a = read_sru(p)
    q = p.parent / "edge_disp.npz"
    if q.exists():
        z = np.load(q)
        a._disp_edge = {k: np.asarray(z[k]) for k in z.files}
    return a


def img_of(asset, cam, maps):
    fr = RD.render_subset(asset, cam, disp=True, maps=maps)
    if maps is None:
        return fr
    dm, cm, am = maps
    rgb, keep = golden.deferred_color(fr, color_map=cm, ambient=255, diffuse=0)
    img = np.full((int(cam.height), int(cam.width), 3), 235, np.uint8)
    k = np.asarray(keep, bool)
    img[k] = np.asarray(rgb, np.uint8)[k]
    return img


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", required=True)
    ap.add_argument("--model", type=Path, default=RD.DEFAULT_MODEL)
    a = ap.parse_args(argv)
    table = json.loads((ROOT / "table.json").read_text(encoding="utf-8"))
    model = RD.load_model(a.model)
    RD.MODEL_G = model
    all_units = list(RD.build_unit_set(model).units)
    RD.CATS, _ = E.category_table()
    for part in a.parts:
        rec = table["parts"].get(part)
        if not rec:
            print("skip", part)
            continue
        units, _kind = RD.select_units(all_units, part)
        RD.SEL_UNITS_G = units
        RD.PART_G = part
        RD.UVTEX_G[part] = E._unit_uv_and_tex(units, model)
        part_dir = ROOT / part
        part_dir.mkdir(parents=True, exist_ok=True)
        src_dir = ROOT / "zero" / part
        views = json.loads((src_dir / "views.json").read_text(encoding="utf-8"))
        v_front, v_side = views[0], views[1]
        sr = rec["rows"]
        lowest = rec["lowest_ok_shared"]["ratio"] if rec["lowest_ok_shared"] else 1.0
        i = next((k for k, r in enumerate(sr) if abs(r["ratio"] - lowest) < 1e-9), 0)
        lower = sr[i + 1] if i + 1 < len(sr) else sr[i]
        picks = [("zero", 1.0, "旧模式 1.0"),
                 ("shared", 1.0, "新模式 1.0"),
                 ("shared", lowest, f"新模式 {lowest:g}（最低可用）"),
                 ("shared", lower["ratio"], f"新模式 {lower['ratio']:g}（再低一档）")]
        rows_img = []
        for ki, view in enumerate((v_front, v_side)):
            cam = RD.view_camera(view)
            ref_mask, _d, ref_rgb = RD.ref_for_view(
                src_dir, view, units, model, RD.CATS, RD.UVTEX_G[part], cam)
            ref = np.full((int(cam.height), int(cam.width), 3), 235, np.uint8)
            ref[ref_mask] = ref_rgb[ref_mask]
            row = [(ref, "原模型", "参考（原网格 + 贴图）")]
            for mode, ratio, label in picks:
                asset = load_asset(part, mode, ratio_label(ratio))
                if asset is None:
                    continue
                maps = E.dense_maps(asset)
                im = img_of(asset, cam, maps)
                rr = next((r for r in sr if abs(r["ratio"] - ratio) < 1e-9), {})
                row.append((im, label,
                            f"{asset.num_patches} 片 · IoU {rr.get('iou_mean', 0):.3f}"
                            if rr else f"{asset.num_patches} 片"))
            rows_img.append(row)
        pad, cap = 8, 44
        nc = max(len(r) for r in rows_img)
        cw = max(im[0].shape[1] for r in rows_img for im in r)
        chh = max(im[0].shape[0] for r in rows_img for im in r) + cap
        canvas = Image.new("RGB", (nc * cw + pad * (nc + 1), chh * len(rows_img) + pad),
                           (28, 28, 32))
        dr = ImageDraw.Draw(canvas)
        f1, _ = W.load_font(15)
        for ri, row in enumerate(rows_img):
            for ci, (im, title, detail) in enumerate(row):
                x = pad + ci * (cw + pad)
                y = pad + ri * chh
                canvas.paste(Image.fromarray(im), (x, y))
                dr.text((x + 2, y + im.shape[0] + 3), W.elide(dr, title, f1, cw - 4),
                        font=f1, fill=(240, 240, 245))
                dr.text((x + 2, y + im.shape[0] + 21), W.elide(dr, detail, f1, cw - 4),
                        font=f1, fill=(196, 196, 208))
        canvas.save(part_dir / "cmp.png")
        print("wrote", part_dir / "cmp.png")
        # 线框
        wp = []
        cam = RD.view_camera(v_front)
        for mode, ratio, label in picks:
            asset = load_asset(part, mode, RD.ratio_label(ratio))
            if asset is None:
                continue
            maps = E.dense_maps(asset)
            fr = RD.render_subset(asset, cam, disp=True, maps=maps)
            pid = np.asarray(fr.patch_id, np.int64)
            keep = np.asarray(fr.depth) != -1
            pid = np.where(keep, pid, -1)
            img = np.full((int(cam.height), int(cam.width), 3), 235, np.uint8)
            img[pid >= 0] = np.array([176, 196, 220], np.uint8)
            W.draw_wire(img, pid)
            wp.append((img, label, f"{asset.num_patches} 片 / {asset.num_control_points} 点"))
        W.compose_strip(wp, part_dir / "wire.png", f"{part} 线框（正面 0°）", W.load_font(16)[1])
        print("wrote", part_dir / "wire.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
