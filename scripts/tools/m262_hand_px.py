#!/usr/bin/env python
"""M2.62-B：手部像素级指标（原模型之外扩 / 缺失），按手部面片归类。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from sru import golden, quantize  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.render import render_kwargs  # noqa: E402
from sru.asset.parts import build_unit_set, load_model  # noqa: E402
import m2_5_eval as E  # noqa: E402
import m262_hand as H  # noqa: E402


def render(asset, cam, dm, am):
    return golden.render_stencil(
        np.asarray(asset.control_points, dtype=np.int64),
        asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
        asset.stencil_weights, quantize.quantize_camera(cam, rate=1.0),
        stencil_frac_bits=int(asset.stencil_frac_bits),
        double_sided=np.asarray(asset.patch_double_sided),
        flip=np.asarray(asset.patch_flip), visibility="microquad",
        **render_kwargs(asset, disp_map=dm, alpha_map=am))


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", nargs="+", default=["tmp/m247_zero.sru", "tmp/m262_shoe.sru"])
    ap.add_argument("--labels", nargs="+", default=["zero", "cand"])
    ap.add_argument("--views", nargs="+", default=["back", "bottom"])
    a = ap.parse_args(argv)
    units = H.load_fitted_units(5000, cage_dir=REPO / "tmp/cage_mix/m262_shoe",
                                fit_dir=REPO / "tmp/fit_mix/m262_shoe")
    pu, pc = H.unit_tables(units)
    hands = H.hand_components(units)
    handp = np.zeros(pu.size, bool)
    for h in hands:
        handp |= (pu == h["unit"]) & (pc == h["comp"])
    h = [x for x in hands if 0.5 * (x["bbox"][0][0] + x["bbox"][1][0]) > 0][0]
    bmin, bmax = h["bbox"]
    model = load_model(H.DEFAULT_MODEL)
    punits = list(build_unit_set(model).units)
    cats, _c = E.category_table()
    uvtex = E._unit_uv_and_tex(punits, model)
    dirs = {"back": (0.0, 0.0, -1.0), "bottom": (0.0, -0.985, 0.17),
            "front": (0.0, 0.0, 1.0), "top": (0.0, 0.985, 0.17)}
    out = {}
    for view in a.views:
        cam = H.cam_from_bbox(bmin, bmax, 440, 20.0, dirs[view], margin=1.05)
        rmask, _rc, _rd, _rrgb = E.rasterize_ref(punits, cam, cats, uvtex)
        out[view] = {}
        for lab, f in zip(a.labels, a.assets):
            asset = read_sru(REPO / f)
            dm, cm, am = E.dense_maps(asset)
            fr = render(asset, cam, dm, am)
            cover = np.asarray(fr.depth) != -1
            pid = np.asarray(fr.patch_id, np.int64)
            ishand = cover & handp[np.maximum(pid, 0)]
            ext = cover & ~rmask
            miss = rmask & ~cover
            out[view][lab] = {
                "cover": int(cover.sum()), "ref": int(rmask.sum()),
                "outside": int(ext.sum()), "outside_hand": int((ext & ishand).sum()),
                "missing": int(miss.sum()),
                "hand_px": int(ishand.sum()),
                "outside_1px": int((ext & ishand & ~np.roll(ext, 1, 0)
                                    & ~np.roll(ext, -1, 0)).sum()),
            }
            np.savez(REPO / "tmp" / f"m262_px_{view}_{lab}.npz", depth=np.asarray(fr.depth),
                     patch=pid)
        print(view, {k: v for k, v in out[view].items()})
    (REPO / "tmp" / "m262_px.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
