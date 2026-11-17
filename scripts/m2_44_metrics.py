"""M2.44：用修好的渲染路径重算 tmp/rd44 各档的 7 视角指标（不重烘焙）。

只读 `<out>/<零件>/<比例>/asset.sru` + `edge_disp.npz` + 参考缓存，写出
`metrics_fixed.json`。这样 (a) 的水密性修复（子片分界点也纳入属主绑定）能反映到
(b) 的数字里，而不必重跑 40 分钟的建笼 + 烘焙。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import scripts.m2_42_rd as RD  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", required=True)
    ap.add_argument("--ratios", nargs="+", required=True)
    ap.add_argument("--root", type=Path, default=REPO / "tmp" / "rd44")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--backend", choices=["cpu", "cuda"], default="cuda")
    a = ap.parse_args(argv)
    RD.xp.set_backend(a.backend)
    model = RD.load_model(RD.DEFAULT_MODEL)
    RD.MODEL_G = model
    all_units = list(RD.build_unit_set(model).units)
    RD.CATS, _cols = RD.E.category_table()
    out = {}
    for part in a.parts:
        part_dir = a.root / part
        views = json.loads((part_dir / "views.json").read_text(encoding="utf-8"))
        units, _kind = RD.select_units(all_units, part)
        RD.SEL_UNITS_G = units
        RD.UVTEX_G[part] = RD.E._unit_uv_and_tex(units, model)
        for ratio in a.ratios:
            tag_dir = part_dir / ratio
            p = tag_dir / "asset.sru"
            if not p.exists():
                print(part, ratio, "missing", flush=True)
                continue
            mp = tag_dir / "metrics_fixed.json"
            if mp.exists() and not a.force:
                out[f"{part}/{ratio}"] = json.loads(mp.read_text(encoding="utf-8"))
                continue
            asset = RD.read_back(part_dir, ratio)
            dm, cm, am = RD.E.dense_maps(asset)
            rows, imgs = [], {}
            t0 = time.time()
            for view in views:
                cam = RD.view_camera(view)
                ref_mask, ref_depth, ref_rgb = RD.ref_for_view(
                    part_dir, view, units, model, RD.CATS, RD.UVTEX_G[part],
                    cam, force=False)
                m, im = RD.measure_view(asset, (dm, cm, am), cam,
                                        ref_mask, ref_depth, ref_rgb,
                                        want_images=True)
                m["view"] = view["name"]
                m["azimuth"] = view["azimuth"]
                m["elevation"] = view["elevation"]
                rows.append(m)
                imgs[view["name"]] = im
            old = RD.load_meta_json(tag_dir / "metrics.json") if False else None
            oldm = json.loads((tag_dir / "metrics.json").read_text(encoding="utf-8"))                 if (tag_dir / "metrics.json").exists() else {}
            de = getattr(asset, "_disp_edge", None)
            row = {"ratio": float(ratio), "label": ratio,
                   "patches": int(asset.num_patches),
                   "agg": RD.aggregate_views(rows), "views": rows,
                   "render_s": time.time() - t0,
                   "bake_bytes": int(oldm.get("bake_bytes", 0)),
                   "edge_bytes": int(np.asarray(de["edge_len"]).sum()
                                     + 4 * len(de["edge_len"])
                                     + np.asarray(de["vert_disp"]).size * 5) if de else 0}
            mp.write_text(json.dumps(RD.jsonable(row), indent=1, ensure_ascii=False),
                          encoding="utf-8")
            out[f"{part}/{ratio}"] = row
            ag = row["agg"]
            print(f"{part}/{ratio}: IoU {ag['iou_mean']:.4f}/{ag['iou_worst']:.4f} "
                  f"depth {ag['depth_p50_mean']:.2f}/{ag['depth_p95_mean']:.2f} "
                  f"color {ag['color_mae_1px_mean']:.2f} ({row['render_s']:.0f}s)",
                  flush=True)
    (a.root / "metrics_fixed.json").write_text(
        json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "views"}
                    for k, v in out.items()}, indent=1, ensure_ascii=False),
        encoding="utf-8")


if __name__ == "__main__":
    main()
