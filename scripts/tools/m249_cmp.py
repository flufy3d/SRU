"""M2.49：三格对照（原模型 | 旧取色 | 新取色）。

部位：头饰褶边、裙摆正面、裙摆侧面、脸部近景、嘴部近景、丝带。
旧/新资产由参数给（例如 1.0 的 m247_shared vs m249_region；
减点配置的 m248_reduced vs m249_f1_region）。

    python tmp/m249_cmp.py --old tmp/m247_shared.sru --new tmp/m249_region.sru \
        --old-tag nearest --new-tag region --prefix m249_cmp
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import m2_5_eval as E  # noqa: E402
import m2_46_cmp as C46  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.parts import build_unit_set, load_model  # noqa: E402
from sru.raster import Camera, look_at  # noqa: E402

MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"


def cat_camera(units, cat, size, fov=20.0, margin=1.05, azimuth=0.0):
    pts = np.concatenate([np.asarray(u.positions, np.float64)
                          for u in units if u.category == cat])
    bmin, bmax = C46._bbox(pts)
    c = 0.5 * (bmin + bmax)
    r = float(np.linalg.norm(bmax - bmin)) * 0.5
    d = max(2.2 * r * float(margin), 0.05)
    a = np.radians(float(azimuth))
    eye = (float(c[0] + d * np.sin(a)), float(c[1]), float(c[2] + d * np.cos(a)))
    return Camera(width=int(size), height=int(size), fov_y_deg=fov,
                  view=look_at(eye, (float(c[0]), float(c[1]), float(c[2]))))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", type=Path, required=True)
    ap.add_argument("--new", type=Path, required=True)
    ap.add_argument("--old-tag", default="nearest")
    ap.add_argument("--new-tag", default="region")
    ap.add_argument("--prefix", default="m249_cmp")
    ap.add_argument("--size", type=int, default=420)
    ap.add_argument("--parts", nargs="+",
                    default=["headdress", "skirt_front", "skirt_side", "face",
                             "mouth", "ribbon"])
    a = ap.parse_args(argv)
    model = load_model(MODEL)
    units = list(build_unit_set(model).units)
    cats, _ = E.category_table()
    uvtex = E._unit_uv_and_tex(units, model)
    cams = C46.cameras(units, model, a.size)
    cams["skirt_front"] = cat_camera(units, "衣服-裙摆", a.size, fov=20.0,
                                     margin=1.05, azimuth=0.0)
    cams["skirt_side"] = cat_camera(units, "衣服-裙摆", a.size, fov=20.0,
                                    margin=1.05, azimuth=90.0)
    cams["ribbon"] = cat_camera(units, "配饰-丝带", a.size, fov=16.0, margin=1.05)
    cams["headdress_close"] = Camera(width=600, height=450, fov_y_deg=6.0,
                                    view=look_at((0.0, 1.63, 1.45), (0.0, 1.63, 0.0)))
    cams["mouth"] = Camera(width=480, height=480, fov_y_deg=4.0,
                           view=look_at((0.0, 1.45, 1.45), (0.0, 1.45, 0.0)))
    assets = {"old": read_sru(a.old), "new": read_sru(a.new)}
    maps = {k: E.dense_maps(v) for k, v in assets.items()}
    for part in a.parts:
        cam = cams[part]
        rmask, _rc, _rd, rrgb = E.rasterize_ref(units, cam, cats, uvtex)
        ref = np.full((int(cam.height), int(cam.width), 3), 235, np.uint8)
        ref[rmask] = rrgb[rmask]
        imgs = [ref]
        for k in ("old", "new"):
            dm, cm, am = maps[k]
            imgs.append(C46.render_ours(assets[k], cam, dm, cm, am))
        gap = 6
        h, w = ref.shape[:2]
        canvas = Image.new("RGB", (w * 3 + gap * 2, h + 20), (250, 250, 250))
        d = ImageDraw.Draw(canvas)
        labels = ["original mesh + texture", f"ours {a.old_tag}", f"ours {a.new_tag}"]
        for i, im in enumerate(imgs):
            canvas.paste(Image.fromarray(im), (i * (w + gap), 20))
            d.text((i * (w + gap) + 4, 4), labels[i], fill=(20, 20, 20))
        out = REPO / "tmp" / f"{a.prefix}_{part}.png"
        canvas.save(out)
        print("wrote", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
