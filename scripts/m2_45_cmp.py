#!/usr/bin/env python
"""M2.45：每个零件的对比图（原模型 | 旧 1.0 | 新 1.0 | 旧 0.5 | 新 0.5 | 新 0.35）。

正面（0°）与侧面（60°）各一行，两行拼成一张 `tmp/rd45/check/<零件>/cmp.png`。
带贴图（与 M2.42 的 shots 同一口径），不覆盖 tmp/rd、tmp/rd44。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from sru import golden  # noqa: E402

import m2_41_wireframe as W  # noqa: E402
import m2_42_rd as RD  # noqa: E402
import m2_5_eval as E  # noqa: E402

OLD = REPO / "tmp" / "rd"
NEW = REPO / "tmp" / "rd45"


def shot(asset, cam, part_dir, view, units, model, cats, uvtex):
    ref_mask, _rd, ref_rgb = RD.ref_for_view(part_dir, view, units, model, cats, uvtex, cam)
    ref = np.full((int(cam.height), int(cam.width), 3), 235, np.uint8)
    ref[ref_mask] = ref_rgb[ref_mask]
    dm, cm, am = E.dense_maps(asset)
    fr = RD.render_subset(asset, cam, maps=(dm, cm, am))
    rgb, keep = golden.deferred_color(fr, color_map=cm, ambient=255, diffuse=0)
    img = np.full((int(cam.height), int(cam.width), 3), 235, np.uint8)
    k = np.asarray(keep, bool)
    img[k] = np.asarray(rgb, np.uint8)[k]
    return ref, img


def main(argv=None):
    ap = argparse.ArgumentParser(description="M2.45 对比图")
    ap.add_argument("--parts", nargs="+", required=True)
    ap.add_argument("--ratios", nargs="+", default=["1.0", "0.5", "0.35"])
    ap.add_argument("--out", type=Path, default=REPO / "tmp" / "rd45" / "check")
    a = ap.parse_args(argv)
    model = RD.load_model(RD.DEFAULT_MODEL)
    RD.MODEL_G = model
    all_units = list(RD.build_unit_set(model).units)
    RD.CATS, _cols = E.category_table()
    for part in a.parts:
        units, _k = RD.select_units(all_units, part)
        RD.SEL_UNITS_G = units
        RD.PART_G = part
        RD.UVTEX_G[part] = E._unit_uv_and_tex(units, model)
        vp = NEW / RD.part_key(part) / "views.json"
        views = json.loads(vp.read_text(encoding="utf-8"))
        front, side = views[0], views[1]
        r_lo, r_mid, r_hi = a.ratios[0], a.ratios[1], a.ratios[2]
        old_lo = RD.read_back(OLD / RD.part_key(part), r_lo)
        old_mid = RD.read_back(OLD / RD.part_key(part), r_mid)
        new_lo = RD.read_back(NEW / RD.part_key(part), r_lo)
        new_mid = RD.read_back(NEW / RD.part_key(part), r_mid)
        new_hi = RD.read_back(NEW / RD.part_key(part), r_hi)
        if new_hi is None:   # 笼已抽到地板（例如脸皮 0.35 与 0.5 逐位相同）
            new_hi, r_hi = new_mid, r_mid + "（笼同）"
        if any(x is None for x in (old_lo, old_mid, new_lo, new_mid, new_hi)):
            print("skip", part)
            continue
        panels = []
        for label, view in (("正面 0°", front), ("侧面 60°", side)):
            cam = RD.view_camera(view)
            ref, new1 = shot(new_lo, cam, OLD / RD.part_key(part), view, units, model,
                             RD.CATS, RD.UVTEX_G[part])
            _, old1 = shot(old_lo, cam, OLD / RD.part_key(part), view, units, model,
                           RD.CATS, RD.UVTEX_G[part])
            _, old05 = shot(old_mid, cam, OLD / RD.part_key(part), view, units, model,
                            RD.CATS, RD.UVTEX_G[part])
            _, new05 = shot(new_mid, cam, NEW / RD.part_key(part), view, units, model,
                            RD.CATS, RD.UVTEX_G[part])
            _, new035 = shot(new_hi, cam, NEW / RD.part_key(part), view, units, model,
                             RD.CATS, RD.UVTEX_G[part])
            for img, tag in ((ref, f"原模型（{label}）"), (old1, f"旧 {r_lo}"),
                             (new1, f"新 {r_lo}"), (old05, f"旧 {r_mid}"),
                             (new05, f"新 {r_mid}"), (new035, f"新 {r_hi}")):
                panels.append((img, tag, ""))
        out = a.out / RD.part_key(part) / "cmp.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        W.compose_strip(panels, out, f"{part}：原模型 | 旧 {r_lo} | 新 {r_lo} | "
                                    f"旧 {r_mid} | 新 {r_mid} | 新 {r_hi}",
                        W.load_font(14)[1])
        print("wrote", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
