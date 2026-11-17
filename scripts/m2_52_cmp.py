#!/usr/bin/env python
"""M2.52 D：三格带贴图对照（原模型 | 旧模式基线 | 本轮资产），八个部位。

部位：胸像、脸部近景、嘴部近景、领口和胸前、袖口、背面全身、侧面胸像、裙摆。
脸部近景与领口沿用 `scripts/m2_46_cmp.py` 的自动取景；嘴部近景用
`scripts/m2_48_eval.py` 的 closeup 机位；袖口 = 上衣里走 rim(ruffle) 的那几个
分量的包围盒；裙摆 = 裙摆单元的包围盒；背面全身 / 侧面胸像 = 验收镜头方向绕 Y
轴转 180° / 90°。

    python scripts/m2_52_cmp.py --old tmp/m247_zero.sru --new tmp/m252_final.sru \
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
import m2_48_eval as E48  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.parts import build_unit_set, load_model  # noqa: E402
from sru.raster import Camera, look_at  # noqa: E402

DEFAULT_MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"
PARTS = ("bust", "face", "mouth", "collar", "cuff", "back_full", "side_bust", "skirt")


def _bbox(pts):
    p = np.asarray(pts, np.float64).reshape(-1, 3)
    return p.min(0), p.max(0)


def _cam_from_bbox(bmin, bmax, size, fov=25.0, margin=1.15):
    return C46._cam_from_bbox(bmin, bmax, size, fov=fov, margin=margin)


def cameras(units, model, size):
    out = {}
    out.update({k: v for k, v in C46.cameras(units, model, size).items()
                if k in ("bust", "face", "collar")})
    # 嘴部近景（与验收近景同一机位）
    out["mouth"] = E48.closeup_camera("mouth_closeup", units, model)
    # 袖口：上衣里走 rim(ruffle) 路线的分量（几何/拓扑选出来的，不按分量号写死）
    up = [u for u in units if u.category == "衣服-上身"]
    rim_pts = []
    routes = {}
    sm = REPO / "tmp" / "cage_grid" / "5000" / "_summary.json"
    if sm.exists():
        for r in json.loads(sm.read_text(encoding="utf-8"))["components"]:
            if r["unit"].startswith("upper_body_") and str(r.get("route", "")).startswith("rim"):
                routes.setdefault(int(r["comp"]), 0)
    for u in up:
        for c in u.components:
            if int(c.index) in routes:
                rim_pts.append(np.asarray(c.positions, np.float64))
    if rim_pts:
        pts = np.concatenate(rim_pts)
        # 只框左侧那一只（几何判据：x < −0.25 m），免得相机被两臂撑到全身
        left = pts[pts[:, 0] < -0.25]
        out["cuff"] = _cam_from_bbox(*_bbox(left if left.shape[0] > 50 else pts),
                                     size, fov=26.0, margin=1.15)
    # 裙摆
    sk = [u for u in units if u.category == "衣服-裙摆"]
    if sk:
        pts = np.concatenate([np.asarray(u.positions, np.float64) for u in sk])
        out["skirt"] = _cam_from_bbox(*_bbox(pts), size, fov=22.0, margin=1.05)
    # 背面全身 / 侧面胸像
    for name, preset, az in (("back_full", "full", 180.0), ("side_bust", "upper", 90.0)):
        eye, target, fov = E.PRESETS[preset]
        eye = np.asarray(eye, np.float64)
        target = np.asarray(target, np.float64)
        d = eye - target
        a = np.radians(az)
        rd = np.array([d[0] * np.cos(a) + d[2] * np.sin(a), d[1],
                       -d[0] * np.sin(a) + d[2] * np.cos(a)])
        out[name] = Camera(width=int(size * (1.4 if name == "back_full" else 1.0)),
                           height=int(size), fov_y_deg=float(fov),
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
    cams = cameras(units, model, a.size)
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
        panels = [(ref, "original mesh", "reference")]
        for tag, label in (("old", a.old_tag), ("new", a.new_tag)):
            dm, cm, am = maps[tag]
            img = C46.render_ours(assets[tag], cam, dm, cm, am)
            panels.append((img, label, f"{int(assets[tag].num_patches)} patches"))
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
        out = a.out_dir / f"m252_cmp_{part}.png"
        canvas.save(out)
        report[part] = {"out": str(out), "outline": [str(out)]}
        print(f"[{part}] {out}  {time.time() - t0:.1f}s", flush=True)
    (a.out_dir / "m252_cmp.json").write_text(
        json.dumps({"old": str(a.old), "new": str(a.new), "parts": report},
                   indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
