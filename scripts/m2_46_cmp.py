#!/usr/bin/env python
"""M2.46：新旧资产的带贴图对照图（原模型 | 旧 | 新）。

    .venv/Scripts/python.exe -X utf8 scripts/m2_46_cmp.py \
        --old tmp/m246_zero.sru --new tmp/m246_shared.sru \
        --old-tag zero --new-tag shared --parts bust face collar headdress hand

相机：胸像用 M2.5 的 upper 预设；近景按零件（或原网格分量）的包围盒自动取景，
不按零件名写颜色/渲染例外（近景只决定相机）。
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

from sru import golden, quantize  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.render import render_kwargs  # noqa: E402
from sru.asset.parts import build_unit_set, load_model  # noqa: E402
from sru.raster import Camera, look_at  # noqa: E402
import m2_5_eval as E  # noqa: E402

DEFAULT_MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"


def _bbox(pts):
    pts = np.asarray(pts, np.float64).reshape(-1, 3)
    return pts.min(0), pts.max(0)


def _cam_from_bbox(bmin, bmax, size, fov=30.0, margin=1.35):
    c = 0.5 * (bmin + bmax)
    r = float(np.linalg.norm(bmax - bmin)) * 0.5
    d = max(2.2 * r * float(margin), 0.05)
    eye = (float(c[0]), float(c[1]), float(c[2] + d))
    return Camera(width=int(size), height=int(size), fov_y_deg=fov,
                  view=look_at(eye, (float(c[0]), float(c[1]), float(c[2]))))


def cameras(units, model, size):
    """四种近景 + 胸像。返回 {name: Camera}。"""
    out = {}
    eye, target, fov = E.PRESETS["upper"]
    out["bust"] = Camera(width=int(size * 1.4), height=int(size), fov_y_deg=fov,
                         view=look_at(eye, target))
    cats = {}
    for u in units:
        cats.setdefault(u.category, []).append(u)
    # 头部近景 = 脸皮 + 眉毛 / 睫毛 / 眼睛（同一次取景）
    head = [u for u in units if u.category in ("脸皮", "眉毛", "睫毛", "眼睛-眼白",
                                               "眼睛-虹膜", "眼睛-高光", "口内-唇")]
    if head:
        bmin, bmax = _bbox(np.concatenate([np.asarray(u.positions, np.float64) for u in head]))
        out["face"] = _cam_from_bbox(bmin, bmax, size, fov=25.0, margin=1.15)
    # 领口：衣服-上身里位置最高的那一块（原网格顶点 y 分位 0.80–1.00）
    up = cats.get("衣服-上身")
    if up:
        pts = np.concatenate([np.asarray(u.positions, np.float64) for u in up])
        y0, y1 = np.percentile(pts[:, 1], [82, 99])
        sel = pts[(pts[:, 1] >= y0) & (pts[:, 1] <= y1)]
        if sel.shape[0] > 10:
            out["collar"] = _cam_from_bbox(*_bbox(sel), size, fov=20.0, margin=1.1)
    # 头饰褶边：类别「头部-后脑皮肤」（含头带花边）
    hb = cats.get("头部-后脑皮肤")
    if hb:
        pts = np.concatenate([np.asarray(u.positions, np.float64) for u in hb])
        out["headdress"] = _cam_from_bbox(*_bbox(pts), size, fov=20.0, margin=1.05)
    # 手：身体皮肤分量里横向靠边、尺寸小的那两个（左右各自一张 -> 取左手）
    body = cats.get("身体皮肤", [])
    hand_pts = []
    for u in body:
        for c in getattr(u, "components", []):
            p = np.asarray(c.positions, np.float64)
            bmin, bmax = _bbox(p)
            ext = bmax - bmin
            cen = 0.5 * (bmin + bmax)
            if (cen[0] > 0.30 and ext[0] < 0.30 and ext[1] < 0.25 and ext[2] < 0.20
                    and 0.9 < cen[1] < 1.6):
                hand_pts.append(p)
    if hand_pts:
        out["hand"] = _cam_from_bbox(*_bbox(np.concatenate(hand_pts)), size, fov=20.0,
                                     margin=1.05)
    return out


def render_ours(asset, cam, dm, cm, am):
    fr = golden.render_stencil(
        np.asarray(asset.control_points, dtype=np.int64),
        asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
        asset.stencil_weights, quantize.quantize_camera(cam, rate=1.0),
        stencil_frac_bits=int(asset.stencil_frac_bits),
        double_sided=np.asarray(asset.patch_double_sided),
        flip=np.asarray(asset.patch_flip), visibility="microquad",
        **render_kwargs(asset, disp_map=dm, alpha_map=am))
    rgb, keep = golden.deferred_color(fr, color_map=cm, ambient=255, diffuse=0)
    img = np.full(rgb.shape, 235, np.uint8)
    img[np.asarray(keep)] = np.asarray(rgb, np.uint8)[np.asarray(keep)]
    return img


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", type=Path, required=True)
    ap.add_argument("--new", type=Path, required=True)
    ap.add_argument("--old-tag", default="old")
    ap.add_argument("--new-tag", default="new")
    ap.add_argument("--size", type=int, default=420)
    ap.add_argument("--parts", nargs="+", default=["bust", "face", "collar", "headdress", "hand"])
    ap.add_argument("--out-dir", type=Path, default=REPO / "tmp")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    a = ap.parse_args(argv)
    model = load_model(a.model)
    units = list(build_unit_set(model).units)
    cats_list, _cols = E.category_table()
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
        rmask, _rcat, _rd, rrgb = E.rasterize_ref(units, cam, cats_list, uvtex)
        ref = np.full((int(cam.height), int(cam.width), 3), 235, np.uint8)
        ref[rmask] = rrgb[rmask]
        imgs = [ref]
        for k in ("old", "new"):
            dm, cm, am = maps[k]
            imgs.append(render_ours(assets[k], cam, dm, cm, am))
        gap = 6
        h, w = ref.shape[:2]
        canvas = Image.new("RGB", (w * 3 + gap * 2, h + 20), (250, 250, 250))
        labels = ["original mesh + texture", f"ours {a.old_tag}", f"ours {a.new_tag}"]
        d = ImageDraw.Draw(canvas)
        for i, im in enumerate(imgs):
            canvas.paste(Image.fromarray(im), (i * (w + gap), 20))
            d.text((i * (w + gap) + 4, 4), labels[i], fill=(20, 20, 20))
        out = a.out_dir / f"m246_cmp_{part}.png"
        canvas.save(out)
        report[part] = {"file": str(out), "size": [w, h],
                        "camera": {"eye": cam.view.tolist()[:3]},
                        "seconds": round(time.time() - t0, 1)}
        print("wrote", out, flush=True)
    (a.out_dir / "m246_cmp.json").write_text(json.dumps(report, indent=1, ensure_ascii=False),
                                             encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
