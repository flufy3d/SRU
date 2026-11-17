#!/usr/bin/env python
"""M2.48：带贴图三格对照（原模型 | 旧模式基线 | 待看资产）。

部位：胸像、脸部近景、领口、手、背面全身、侧面胸像。
前四个的相机与 `scripts/m2_46_cmp.py` 完全相同（同一套自动取景规则）；
另两个是把验收镜头的方向绕 Y 轴转 180° / 90°。

    python scripts/m2_48_cmp.py --old tmp/m247_zero.sru --new tmp/m248_final.sru \
        --old-tag zero --new-tag final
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

import m2_5_eval as E  # noqa: E402
import m2_46_cmp as C46  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.parts import build_unit_set, load_model  # noqa: E402
from sru.raster import Camera, look_at  # noqa: E402

DEFAULT_MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"
PARTS = ("bust", "face", "collar", "hand", "back_full", "side_bust")


def extra_cameras(size):
    """背面全身 / 侧面胸像：验收镜头方向绕 Y 轴转 180° / 90°。"""
    out = {}
    for name, preset, az in (("back_full", "full", 180.0), ("side_bust", "upper", 90.0)):
        eye, target, fov = E.PRESETS[preset]
        eye = np.asarray(eye, np.float64)
        target = np.asarray(target, np.float64)
        d = eye - target
        a = np.radians(az)
        rd = np.array([d[0] * np.cos(a) + d[2] * np.sin(a), d[1],
                       -d[0] * np.sin(a) + d[2] * np.cos(a)])
        out[name] = Camera(width=int(size), height=int(size), fov_y_deg=float(fov),
                           view=look_at(tuple(target + rd), tuple(target)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", type=Path, required=True)
    ap.add_argument("--new", type=Path, required=True)
    ap.add_argument("--old-tag", default="zero")
    ap.add_argument("--new-tag", default="final")
    ap.add_argument("--size", type=int, default=420)
    ap.add_argument("--parts", nargs="+", default=list(PARTS))
    ap.add_argument("--out-dir", type=Path, default=REPO / "tmp")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    a = ap.parse_args(argv)
    model = load_model(a.model)
    units = list(build_unit_set(model).units)
    cats, _ = E.category_table()
    uvtex = E._unit_uv_and_tex(units, model)
    cams = C46.cameras(units, model, a.size)
    cams.update(extra_cameras(a.size))
    assets = {"old": read_sru(a.old), "new": read_sru(a.new)}
    maps = {k: E.dense_maps(v) for k, v in assets.items()}
    report = {}
    for part in a.parts:
        if part not in cams:
            print("skip (no camera):", part)
            continue
        cam = cams[part]
        t0 = time.time()
        rmask, _rcat, _rd, rrgb = E.rasterize_ref(units, cam, cats, uvtex)
        ref = np.full((int(cam.height), int(cam.width), 3), 235, np.uint8)
        ref[rmask] = rrgb[rmask]
        imgs = [ref]
        for k in ("old", "new"):
            dm, cm, am = maps[k]
            imgs.append(C46.render_ours(assets[k], cam, dm, cm, am))
        gap = 6
        h, w = ref.shape[:2]
        canvas = Image.new("RGB", (w * 3 + gap * 2, h + 20), (250, 250, 250))
        labels = ["original mesh + texture", f"ours {a.old_tag}", f"ours {a.new_tag}"]
        d = ImageDraw.Draw(canvas)
        for i, im in enumerate(imgs):
            canvas.paste(Image.fromarray(im), (i * (w + gap), 20))
            d.text((i * (w + gap) + 4, 4), labels[i], fill=(20, 20, 20))
        out = a.out_dir / f"m248_cmp_{part}.png"
        canvas.save(out)
        report[part] = {"file": str(out), "size": [w, h],
                        "seconds": round(time.time() - t0, 1)}
        print("wrote", out, flush=True)
    (a.out_dir / "m248_cmp.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
