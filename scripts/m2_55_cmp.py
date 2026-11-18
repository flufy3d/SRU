#!/usr/bin/env python
"""M2.55：三格对照「原模型 | 旧规则 | 本轮推荐」，八个部位 + 单眼特写。

部位：脸部近景、嘴部近景、张嘴 aa 嘴部近景、单眼特写、胸像、背面全身、
侧面胸像、裙摆。单眼特写是新加的机位：用「眼睛-虹膜」单元的包围盒取景，
400×400 里一只眼占满画面。

    python scripts/m2_55_cmp.py --old tmp/m247_shared.sru --new tmp/m255_a.sru \
        --old-tag old_rule --new-tag m255
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import m2_5_eval as E  # noqa: E402
import m2_46_cmp as C46  # noqa: E402
import m2_52_cmp as C52  # noqa: E402
from sru import golden, quantize  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.parts import build_unit_set, load_model  # noqa: E402
from sru.asset.rig import expression_control_points  # noqa: E402

DEFAULT_MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"
PARTS = ("face", "mouth", "mouth_aa", "eye", "bust", "back_full", "side_bust", "skirt")


def eye_camera(units, size=400):
    """单眼特写：虹膜 + 眼白 + 高光 + 睫毛 + 眉毛 的包围盒（左眼，x < 0），
    400×400 里一只眼占满（含眼睑/睫毛，不只是一颗虹膜）。"""
    pts = [np.asarray(u.positions, np.float64)
           for u in units if u.category in ("眼睛-虹膜", "眼睛-眼白", "眼睛-高光",
                                            "睫毛", "眉毛")]
    p = np.concatenate(pts)
    left = p[p[:, 0] < 0.0]
    p = left if left.shape[0] > 20 else p
    bmin = p.min(0)
    bmax = p.max(0)
    return C46._cam_from_bbox(bmin, bmax, size, fov=25.0, margin=1.05)


def render_cp(asset, cp, cam, dm, cm, am):
    fr = golden.render_stencil(
        np.asarray(cp, dtype=np.int64),
        asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
        asset.stencil_weights, quantize.quantize_camera(cam, rate=1.0),
        stencil_frac_bits=int(asset.stencil_frac_bits),
        double_sided=np.asarray(asset.patch_double_sided),
        flip=np.asarray(asset.patch_flip), visibility="microquad",
        **C46.render_kwargs(asset, disp_map=dm, alpha_map=am))
    rgb, keep = golden.deferred_color(fr, color_map=cm, ambient=255, diffuse=0)
    img = np.full(rgb.shape, 235, np.uint8)
    img[np.asarray(keep)] = np.asarray(rgb, np.uint8)[np.asarray(keep)]
    return img


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", type=Path, required=True)
    ap.add_argument("--new", type=Path, required=True)
    ap.add_argument("--old-tag", default="old_rule")
    ap.add_argument("--new-tag", default="m255")
    ap.add_argument("--size", type=int, default=420)
    ap.add_argument("--parts", nargs="+", default=list(PARTS))
    ap.add_argument("--expr", default="aa")
    ap.add_argument("--out-dir", type=Path, default=REPO / "tmp")
    ap.add_argument("--prefix", default="m255_cmp")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    a = ap.parse_args(argv)
    model = load_model(a.model)
    units = list(build_unit_set(model).units)
    cats, _ = E.category_table()
    uvtex = E._unit_uv_and_tex(units, model)
    cams = C52.cameras(units, model, a.size)
    cams["mouth_aa"] = cams["mouth"]
    cams["eye"] = eye_camera(units, 400)
    assets = {"old": read_sru(a.old), "new": read_sru(a.new)}
    maps = {k: E.dense_maps(v) for k, v in assets.items()}
    report = {}

    shim = units
    if a.expr:
        import m2_6_rig as R
        rig = R.build_rig(model, R.load_fitted_units(5000), verbose=False)
        e = rig.expression_index(a.expr)
        byname = {getattr(u, "safe_name", getattr(u, "name", None)): u for u in rig.units}
        shim = []
        for u in units:
            ru = byname.get(u.safe_name)
            pos = np.asarray(u.positions, float)
            if ru is not None and ru.expr_target is not None and \
                    np.asarray(ru.orig_vertices).shape == pos.shape:
                pos = np.asarray(ru.orig_vertices, float) + ru.expr_target[e]
            shim.append(types.SimpleNamespace(positions=pos, triangles=u.triangles,
                                             category=u.category))

    for part in a.parts:
        if part not in cams:
            print("skip (no camera):", part)
            continue
        cam = cams[part]
        t0 = time.time()
        src = shim if part == "mouth_aa" else units
        rmask, _rcat, _rd, rrgb = E.rasterize_ref(src, cam, cats, uvtex)
        ref = np.full((int(cam.height), int(cam.width), 3), 235, np.uint8)
        ref[rmask] = rrgb[rmask]
        panels = [(ref, "original mesh" + (f" ({a.expr})" if part == "mouth_aa" else ""),
                   "reference")]
        for tag, label in (("old", a.old_tag), ("new", a.new_tag)):
            asset = assets[tag]
            cp = (np.asarray(expression_control_points(asset, a.expr), np.int64)
                  if part == "mouth_aa" else np.asarray(asset.control_points, np.int64))
            dm, cm, am = maps[tag]
            panels.append((render_cp(asset, cp, cam, dm, cm, am), label,
                           f"{int(asset.num_patches)} patches"))
        gap = 6
        w = int(cam.width)
        h = int(cam.height)
        canvas = Image.new("RGB", (w * len(panels) + gap * (len(panels) - 1), h + 22),
                           (255, 255, 255))
        d = ImageDraw.Draw(canvas)
        for i, (img, label, sub) in enumerate(panels):
            x = i * (w + gap)
            canvas.paste(Image.fromarray(img), (x, 22))
            d.text((x + 4, 4), f"{label}  {sub}", fill=(20, 20, 20))
        out = a.out_dir / f"{a.prefix}_{part}.png"
        canvas.save(out)
        report[part] = str(out)
        print(f"[{part}] {out}  {time.time() - t0:.1f}s", flush=True)
    (a.out_dir / f"{a.prefix}.json").write_text(
        json.dumps({"old": str(a.old), "new": str(a.new), "parts": report},
                   indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
