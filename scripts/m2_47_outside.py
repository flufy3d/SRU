#!/usr/bin/env python
"""M2.47-A：轮廓外扩像素按零件类别的分布（三镜头 + 手部近景），修前修后对比。

外扩 = 我们覆盖、原模型（同一相机的三角形光栅参考）没覆盖的像素。
参考用 `m2_5_eval.rasterize_ref`（原网格，800×600 / 420×420），只决定轮廓。

    .venv/Scripts/python.exe -X utf8 scripts/m2_47_outside.py \
        --assets tmp/m246_shared.sru tmp/m247_shared.sru --tags before after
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

from sru import golden, quantize  # noqa: E402
from sru.asset.compile import load_fitted_units  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.parts import build_unit_set, load_model  # noqa: E402
from sru.asset.render import render_kwargs  # noqa: E402
import m2_5_eval as E  # noqa: E402
import m2_46_cmp as CMP  # noqa: E402
sys.path.insert(0, str(REPO / "tmp"))
import m247_hand as H  # noqa: E402

DEFAULT_MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"


def render(asset, cam, dm, am):
    return golden.render_stencil(
        np.asarray(asset.control_points, dtype=np.int64),
        asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
        asset.stencil_weights, quantize.quantize_camera(cam, rate=1.0),
        stencil_frac_bits=int(asset.stencil_frac_bits),
        double_sided=np.asarray(asset.patch_double_sided),
        flip=np.asarray(asset.patch_flip), visibility="microquad",
        alpha_map=am, alpha_threshold=128, **render_kwargs(asset, disp_map=dm))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", nargs="+", required=True, type=Path)
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--out", type=Path, default=REPO / "tmp" / "m247_outside.json")
    a = ap.parse_args(argv)
    model = load_model(a.model)
    units = list(build_unit_set(model).units)
    cats, _ = E.category_table()
    cams = {p: E.make_camera(p, 800, 600) for p in ("upper", "face", "full")}
    cams["hand"] = CMP.cameras(units, model, 420)["hand"]
    out = {"assets": [str(x) for x in a.assets], "tags": a.tags, "shots": {}}
    for preset, cam in cams.items():
        ref_mask, _cat, _d, _rgb = E.rasterize_ref(units, cam, cats)
        out["shots"][preset] = {"size": [int(cam.width), int(cam.height)],
                                "ref_pixels": int(ref_mask.sum()), "by_tag": {}}
        for tag, path in zip(a.tags, a.assets):
            asset = read_sru(path)
            dm, _cm, am = E.dense_maps(asset)
            fr = render(asset, cam, dm, am)
            cover = np.asarray(fr.depth) != -1
            pid = np.asarray(fr.patch_id)
            mat = np.asarray(asset.patch_material, np.int64)
            mat_cats = [m["category"] for m in asset.materials]
            pat_cat = np.array([mat_cats[i] for i in mat], dtype=object)
            ext = cover & ~ref_mask
            miss = ref_mask & ~cover
            by = {}
            for c in sorted(set(pat_cat.tolist())):
                m = pat_cat[pid] == c
                by[c] = {"outside": int((ext & m).sum()), "missing": int((miss & m).sum()),
                         "covered": int((cover & m).sum())}
            out["shots"][preset]["by_tag"][tag] = {
                "covered": int(cover.sum()), "outside": int(ext.sum()),
                "missing": int(miss.sum()), "by_cat": by}
            print(f"[{tag}] {preset:5s} cover {int(cover.sum()):7d} 外扩 "
                  f"{int(ext.sum()):5d} 缺失 {int(miss.sum()):5d}", flush=True)
    a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
