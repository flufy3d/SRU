#!/usr/bin/env python
"""M2.47-A：手部近景四格对比（原模型 | 旧模式 | M2.46 新模式 | 修后）。

    .venv/Scripts/python.exe -X utf8 scripts/m2_47_hand_cmp.py \
        --zero tmp/m247_zero.sru --before tmp/m246_shared.sru --after tmp/m247_shared.sru

输出 tmp/m247_hand.png（整幅）与 tmp/m247_hand_zoom.png（下缘 3×）。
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

from sru.asset.format import read_sru  # noqa: E402
from sru.asset.parts import build_unit_set, load_model  # noqa: E402
import m2_5_eval as E  # noqa: E402
import m2_46_cmp as CMP  # noqa: E402

DEFAULT_MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--zero", type=Path, required=True)
    ap.add_argument("--before", type=Path, required=True)
    ap.add_argument("--after", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--size", type=int, default=420)
    ap.add_argument("--box", type=int, nargs=4, default=[140, 230, 420, 340])
    ap.add_argument("--out", type=Path, default=REPO / "tmp" / "m247_hand.png")
    a = ap.parse_args(argv)
    model = load_model(a.model)
    units = list(build_unit_set(model).units)
    cats, _ = E.category_table()
    uvtex = E._unit_uv_and_tex(units, model)
    cam = CMP.cameras(units, model, a.size)["hand"]
    rmask, _rc, _rd, rrgb = E.rasterize_ref(units, cam, cats, uvtex)
    ref = np.full((int(cam.height), int(cam.width), 3), 235, np.uint8)
    ref[rmask] = rrgb[rmask]
    imgs = [("original mesh + texture", ref)]
    for label, path in (("zero (old mode)", a.zero), ("shared before fix (M2.46)", a.before),
                        ("shared after fix (M2.47)", a.after)):
        asset = read_sru(path)
        dm, cm, am = E.dense_maps(asset)
        imgs.append((label, CMP.render_ours(asset, cam, dm, cm, am)))
    gap = 6
    h, w = ref.shape[:2]
    canvas = Image.new("RGB", (w * len(imgs) + gap * (len(imgs) - 1), h + 20), (250, 250, 250))
    d = ImageDraw.Draw(canvas)
    for i, (label, im) in enumerate(imgs):
        canvas.paste(Image.fromarray(im), (i * (w + gap), 20))
        d.text((i * (w + gap) + 4, 4), label, fill=(20, 20, 20))
    canvas.save(a.out)
    print("wrote", a.out)
    x0, y0, x1, y1 = a.box
    sc = 3
    crops = [Image.fromarray(im).crop((x0, y0, x1, y1)).resize(
        ((x1 - x0) * sc, (y1 - y0) * sc), Image.NEAREST) for _l, im in imgs]
    cw, ch = crops[0].size
    z = Image.new("RGB", (cw, ch * len(crops) + 18 * len(crops)), (250, 250, 250))
    dz = ImageDraw.Draw(z)
    for i, ((label, _im), c) in enumerate(zip(imgs, crops)):
        z.paste(c, (0, i * (ch + 18) + 18))
        dz.text((4, i * (ch + 18) + 4), label + "  (bottom edge 3x)", fill=(20, 20, 20))
    zpath = a.out.with_name(a.out.stem + "_zoom.png")
    z.save(zpath)
    print("wrote", zpath)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
