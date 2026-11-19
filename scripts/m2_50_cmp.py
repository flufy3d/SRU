#!/usr/bin/env python
"""M2.50：三格对照「原模型 | base 取色 | displaced 取色」。

部位：胸像、脸部近景、嘴部近景、头饰褶边近景、裙摆正面、裙摆侧面、丝带、手。
相机与 `scripts/m2_46_cmp.py` / `scripts/m2_48_eval.py` 的近景一致（同一个自动取景
规则，不按零件名写颜色/渲染例外；近景只决定相机）。裙摆/丝带的相机按该类别原网格的
包围盒取景（正面 + 绕 Y 轴 90° 的侧面），与 M2.49 的对照图同机位口径。

    python scripts/m2_50_cmp.py --base tmp/m247_shared.sru \
        --displaced tmp/m250_disp.sru --tag 1.0 --parts mouth face
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import m2_46_cmp as C46  # noqa: E402
import m2_5_eval as E  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.parts import build_unit_set, load_model  # noqa: E402
from sru.raster import Camera, look_at  # noqa: E402

DEFAULT_MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"


def _cat_camera(units, cats, cat, size, fov=25.0, margin=1.15, azimuth=0.0):
    pts = np.concatenate([np.asarray(u.positions, np.float64)
                          for u in units if u.category == cat])
    bmin, bmax = C46._bbox(pts)
    c = 0.5 * (bmin + bmax)
    r = float(np.linalg.norm(bmax - bmin)) * 0.5
    d = max(2.2 * r * float(margin), 0.05)
    a = np.radians(float(azimuth))
    eye = np.array([c[0] + d * np.sin(a), c[1], c[2] + d * np.cos(a)])
    return Camera(width=int(size), height=int(size), fov_y_deg=fov,
                  view=look_at(tuple(eye), (float(c[0]), float(c[1]), float(c[2]))))


def mouth_camera(size):
    """嘴部近景：`scripts/tools/exprcmp.py` 的机位（fov 4°、cy 1.45）。"""
    return Camera(width=int(size), height=int(size), fov_y_deg=4.0,
                  view=look_at((0.0, 1.45, 1.45), (0.0, 1.45, 0.0)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--displaced", type=Path, required=True)
    ap.add_argument("--tag", default="1.0")
    ap.add_argument("--size", type=int, default=420)
    ap.add_argument("--parts", nargs="+",
                    default=["bust", "face", "mouth", "headdress", "skirt_front",
                             "skirt_side", "ribbon", "hand"])
    ap.add_argument("--out-dir", type=Path, default=REPO / "tmp")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    a = ap.parse_args(argv)
    model = load_model(a.model)
    units = list(build_unit_set(model).units)
    cats, _ = E.category_table()
    uvtex = E._unit_uv_and_tex(units, model)
    cams = C46.cameras(units, model, a.size)
    cams["mouth"] = mouth_camera(a.size)
    if any(u.category == "衣服-裙摆" for u in units):
        cams["skirt_front"] = _cat_camera(units, cats, "衣服-裙摆", a.size)
        cams["skirt_side"] = _cat_camera(units, cats, "衣服-裙摆", a.size,
                                         azimuth=90.0)
    if any(u.category == "配饰-丝带" for u in units):
        cams["ribbon"] = _cat_camera(units, cats, "配饰-丝带", a.size, margin=1.05)
    assets = {"base": read_sru(a.base), "displaced": read_sru(a.displaced)}
    maps = {k: E.dense_maps(v) for k, v in assets.items()}
    report = {}
    for part in a.parts:
        if part not in cams:
            print("skip (no camera):", part)
            continue
        cam = cams[part]
        t0 = time.time()
        try:
            rmask, _rc, _rd, rrgb = E.rasterize_ref(units, cam, cats, uvtex)
        except Exception:
            rmask, _rc, _rd, rrgb = E.rasterize_ref(units, cam, cats, uvtex)
        ref = np.full((int(cam.height), int(cam.width), 3), 235, np.uint8)
        ref[rmask] = rrgb[rmask]
        imgs = [ref, C46.render_ours(assets["base"], cam, *maps["base"]),
                C46.render_ours(assets["displaced"], cam, *maps["displaced"])]
        gap = 6
        h, w = ref.shape[:2]
        canvas = Image.new("RGB", (w * 3 + gap * 2, h + 20), (250, 250, 250))
        labels = ["original mesh + texture", "ours base color-sample",
                  "ours displaced color-sample"]
        d = ImageDraw.Draw(canvas)
        for i, im in enumerate(imgs):
            canvas.paste(Image.fromarray(im), (i * (w + gap), 20))
            d.text((i * (w + gap) + 4, 4), labels[i], fill=(20, 20, 20))
        out = a.out_dir / f"m250_cmp_{a.tag}_{part}.png"
        canvas.save(out)
        report[part] = {"file": str(out), "size": [w, h],
                        "seconds": round(time.time() - t0, 1)}
        print("wrote", out, flush=True)
    (a.out_dir / f"m250_cmp_{a.tag}.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
