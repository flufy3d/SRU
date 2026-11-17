#!/usr/bin/env python
"""M2.46：一帧 800×600 胸像的渲染耗时与存储（CPU / CUDA），新旧并排。

    .venv/Scripts/python.exe -X utf8 scripts/m2_46_speed.py \
        --assets tmp/m246_zero.sru tmp/m246_shared.sru --tag zero shared

只量 `golden.render_stencil`（含 `fill.prepare` + 填充 + 缝合），不含读资产与
`dense_maps`（那部分在下面的 `load_s` 里单列）。两份资产用同一相机、同一后端。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from sru import golden, quantize, xp  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.render import render_kwargs  # noqa: E402
from sru.raster import Camera, look_at  # noqa: E402
import m2_5_eval as E  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", nargs="+", type=Path, required=True)
    ap.add_argument("--tags", nargs="+", default=None)
    ap.add_argument("--backend", nargs="+", default=["cpu", "cuda"])
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--out", type=Path, default=REPO / "tmp" / "m246_speed.json")
    a = ap.parse_args(argv)
    tags = a.tags or [p.stem for p in a.assets]
    eye, target, fov = E.PRESETS["upper"]
    cam = Camera(width=800, height=600, fov_y_deg=fov, view=look_at(eye, target))
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    res = {}
    for backend in a.backend:
        try:
            used = xp.set_backend(backend)
        except Exception as exc:
            res[backend] = {"error": str(exc)}
            continue
        for path, tag in zip(a.assets, tags):
            t0 = time.time()
            asset = read_sru(path)
            t_load = time.time() - t0
            t0 = time.time()
            dm, cm, _am = E.dense_maps(asset)
            t_maps = time.time() - t0
            kw = render_kwargs(asset, disp_map=dm)
            times = []
            for _ in range(int(a.repeat)):
                t0 = time.time()
                fr = golden.render_stencil(
                    np.asarray(asset.control_points, dtype=np.int64),
                    asset.patch_neighbors, asset.patch_row_template,
                    asset.patch_row_local, asset.stencil_weights, cam_q,
                    stencil_frac_bits=int(asset.stencil_frac_bits),
                    double_sided=np.asarray(asset.patch_double_sided),
                    flip=np.asarray(asset.patch_flip), visibility="microquad", **kw)
                times.append(time.time() - t0)
            rgb, keep = golden.deferred_color(fr, color_map=cm, ambient=255, diffuse=0)
            res.setdefault("assets", {}).setdefault(tag, {})
            de = asset.disp_edge
            res["assets"][tag].update({
                "asset": str(path),
                "size_bytes": int(Path(path).stat().st_size),
                "has_disp_edge": bool(de is not None),
                "disp_edge_bytes_est": (int(np.asarray(de["edge_len"]).sum())
                                        + 4 * int(np.asarray(de["edge_len"]).size)
                                        + int(np.asarray(de["vert_disp"]).size)
                                        + 4 * int(np.asarray(de["vert_step_q16"]).size)
                                        + 5 * int(asset.num_patches)
                                        + 16 * int(asset.num_patches)) if de is not None else 0,
                "patches": int(asset.num_patches),
                "covered_pixels": int(np.asarray(fr.depth != -1).sum()),
                "samples": int(fr.stats.get("samples", 0)),
                "subpatches": int(fr.stats.get("subpatches", 0)),
                "load_s": round(t_load, 3),
                "dense_maps_s": round(t_maps, 3),
                "render_s": [round(x, 3) for x in times],
                "render_s_median": round(float(np.median(times)), 3),
                "backend": str(used),
            })
            print(f"[{used}] {tag}: render {np.median(times):.2f} s "
                  f"(load {t_load:.2f} s + maps {t_maps:.2f} s), "
                  f"size {Path(path).stat().st_size / 1e6:.2f} MB, "
                  f"disp_edge={de is not None}", flush=True)
    xp.set_backend("cpu")
    a.out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
