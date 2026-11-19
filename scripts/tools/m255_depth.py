#!/usr/bin/env python
"""M2.55：嘴部近景深度误差（相对旧规则 1.0）的逐像素归因。

回答「depth_median/p95 比旧规则高 2.4% / 2.8% 是哪些类别/哪些等级的片造成的」。
口径与 `m2_5_eval.metrics` 相同：两边都覆盖、类别与参考一致、落在同一片；
`|depth_ours - depth_ref| * 1000`（mm）。

    .venv/Scripts/python.exe -X utf8 tmp/m255_depth.py --new tmp/m255_a.sru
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

import m2_5_eval as E  # noqa: E402
import m2_48_eval as E48  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.parts import build_unit_set, load_model  # noqa: E402

sys.path.insert(0, str(REPO / "tmp"))
from m255_attrib import render_asset  # noqa: E402

DEFAULT_MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", type=Path, default=REPO / "tmp" / "m255_a.sru")
    ap.add_argument("--old", type=Path, default=REPO / "tmp" / "m247_shared.sru")
    ap.add_argument("--shot", default="mouth_closeup")
    ap.add_argument("--out", type=Path, default=REPO / "tmp" / "m255_depth.json")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    a = ap.parse_args(argv)
    model = load_model(a.model)
    units = list(build_unit_set(model).units)
    cats, _ = E.category_table()
    uvtex = E._unit_uv_and_tex(units, model)
    new = read_sru(a.new)
    old = read_sru(a.old)
    cam = E48.closeup_camera(a.shot, units, model)
    rmask, rcat, rdepth, _rrgb = E.rasterize_ref(units, cam, cats, uvtex)
    per = {}
    for tag, ast in (("old", old), ("new", new)):
        fr, _rgb, keep = render_asset(ast, cam)
        gdepth = np.asarray(fr.depth, np.float64) / 65536.0
        per[tag] = dict(keep=keep, gcat=E.golden_cat(fr, ast, cats),
                        pid=np.asarray(fr.patch_id, np.int64), depth=gdepth)
    o, n = per["old"], per["new"]
    same = (o["keep"] & n["keep"] & rmask & (o["gcat"] == rcat) & (n["gcat"] == rcat)
            & (o["pid"] == n["pid"]) & (rdepth > 0))
    e0 = np.abs(o["depth"][same] - rdepth[same]) * 1000.0
    e1 = np.abs(n["depth"][same] - rdepth[same]) * 1000.0
    d = e1 - e0
    pid = o["pid"][same]
    lv0 = (1 << np.asarray(old.bake_level_log2, np.int64))[pid]
    lv1 = (1 << np.asarray(new.bake_level_log2, np.int64))[pid]
    mat_cat = [str(mm.get("category", "其它")) for mm in new.materials]
    pmat = np.asarray(new.patch_material, np.int64)
    pcat = np.array([mat_cat[int(i)] if int(i) < len(mat_cat) else "其它" for i in pmat],
                    dtype=object)[pid]
    print(f"pixels {same.sum()}  median old {np.median(e0):.4f} new {np.median(e1):.4f} "
          f"p95 old {np.percentile(e0, 95):.3f} new {np.percentile(e1, 95):.3f}")
    out = {"pixels": int(same.sum()),
           "median_old": float(np.median(e0)), "median_new": float(np.median(e1)),
           "p95_old": float(np.percentile(e0, 95)),
           "p95_new": float(np.percentile(e1, 95)),
           "by_category": {}, "by_level_pair": {}, "worst_patches": []}
    for label, keys in (("by_category", pcat),
                        ("by_level_pair", np.array([f"{int(x)}->{int(y)}"
                                                    for x, y in zip(lv0, lv1)],
                                                   dtype=object))):
        rows = {}
        for k in np.unique(keys):
            m = keys == k
            rows[str(k)] = {"pixels": int(m.sum()),
                            "median_old": float(np.median(e0[m])),
                            "median_new": float(np.median(e1[m])),
                            "p95_old": float(np.percentile(e0[m], 95)),
                            "p95_new": float(np.percentile(e1[m], 95)),
                            "sum_delta": float(d[m].sum())}
        out[label] = dict(sorted(rows.items(), key=lambda kv: -kv[1]["sum_delta"]))
        print("\n" + label)
        for k, v in out[label].items():
            print(f"  {k:10s} px {v['pixels']:6d} med {v['median_old']:.4f} -> "
                  f"{v['median_new']:.4f} p95 {v['p95_old']:.3f} -> {v['p95_new']:.3f}")
    rows = []
    for p in np.unique(pid):
        m = pid == p
        rows.append((float(np.percentile(e1[m], 95) - np.percentile(e0[m], 95)),
                     int(p), str(pcat[m][0]), int(lv0[m][0]), int(lv1[m][0]),
                     int(m.sum()), float(np.median(e0[m])), float(np.median(e1[m]))))
    rows.sort(reverse=True)
    out["worst_patches"] = [{"patch": p, "category": c, "level_old": lo,
                             "level_new": ln, "pixels": npx, "median_old": a0,
                             "median_new": a1, "dp95": s}
                            for s, p, c, lo, ln, npx, a0, a1 in rows[:20]]
    a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\nworst patches (dp95)")
    for r in out["worst_patches"][:12]:
        print(f"  p{r['patch']:5d} {r['category']:8s} {r['level_old']}->"
              f"{r['level_new']} px {r['pixels']:5d} med {r['median_old']:.4f}->"
              f"{r['median_new']:.4f} dp95 {r['dp95']:+.4f}")
    print("saved", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
