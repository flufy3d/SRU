#!/usr/bin/env python
"""M2.4 出图、IoU 与统计。

  python scripts/m2_4_render.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sru import golden, quantize  # noqa: E402
from sru.asset.cage import load_units  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.raster import Camera, look_at  # noqa: E402


PRESETS = {
    "full": ((0.0, 0.90, 3.40), (0.0, 0.90, 0.0), 30.0),
    "upper": ((0.0, 1.25, 1.35), (0.0, 1.25, 0.0), 30.0),
    "face": ((0.0, 1.50, 0.55), (0.0, 1.50, 0.0), 25.0),
}


def make_camera(preset, w=800, h=600):
    eye, target, fov = PRESETS[preset]
    return Camera(width=w, height=h, fov_y_deg=fov, view=look_at(eye, target))


def recolor(frame, asset):
    if not asset.materials or frame.patch_id.size == 0:
        return np.asarray(frame.color, dtype=np.uint8)
    base = np.zeros((len(asset.materials), 3), dtype=np.int64)
    for i, m in enumerate(asset.materials):
        base[i] = m.get("color", [180, 180, 180])
    pid = np.asarray(frame.patch_id, dtype=np.int64)
    covered = pid >= 0
    lum = np.asarray(frame.color, dtype=np.int64)
    out = np.zeros_like(lum)
    if covered.any():
        pmat = np.asarray(asset.patch_material, dtype=np.int64)
        cols = base[pmat[pid[covered]]]
        out[covered] = (lum[covered] * cols) // 255
    return out.astype(np.uint8)


def render_asset(asset, cam, rate=1.0):
    cam_q = quantize.quantize_camera(cam, rate=rate)
    return golden.render_stencil(
        np.asarray(asset.control_points, dtype=np.int64),
        asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
        asset.stencil_weights, cam_q, stencil_frac_bits=int(asset.stencil_frac_bits),
        double_sided=np.asarray(asset.patch_double_sided),
        flip=np.asarray(asset.patch_flip),
    )


def original_mesh(budget=5000):
    units = load_units(budget)
    vs, ts, off = [], [], 0
    for u in units:
        if u.orig_tris.shape[0] == 0:
            continue
        vs.append(u.orig_vertices)
        ts.append(u.orig_tris + off)
        off += u.orig_vertices.shape[0]
    return np.concatenate(vs, axis=0), np.concatenate(ts, axis=0)


def silhouette(vertices, tris, cam):
    h, w = int(cam.height), int(cam.width)
    vh = np.concatenate([vertices, np.ones((vertices.shape[0], 1))], axis=1)
    vv = (vh @ np.asarray(cam.view, dtype=np.float64).T)[:, :3]
    depth = -vv[:, 2]
    focal = float(cam.focal)
    safe = np.where(depth > cam.near, depth, 1.0)
    x = w / 2.0 + focal * vv[:, 0] / safe
    y = h / 2.0 - focal * vv[:, 1] / safe
    img = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(img)
    ok = depth[tris].min(axis=1) > cam.near
    for tri in tris[ok]:
        pts = [(float(x[i]), float(y[i])) for i in tri]
        draw.polygon(pts, fill=1)
    return np.asarray(img, dtype=bool)


def coverage_iou(a, b):
    inter = int((a & b).sum())
    union = int((a | b).sum())
    return inter / max(union, 1)


def hole_rate(high_cov, low_cov):
    ref = int(high_cov.sum())
    hole = int((high_cov & ~low_cov).sum())
    return hole / max(ref, 1)


def main():
    out_img = REPO / "docs" / "images"
    out_img.mkdir(parents=True, exist_ok=True)
    stats_all = {}
    for budget in (5000, 1500):
        asset_path = REPO / "tmp" / f"mingyue_{budget}.sru"
        if not asset_path.exists():
            print("missing", asset_path)
            continue
        asset = read_sru(asset_path)
        ov, ot = original_mesh(5000)
        for preset in (["full", "upper", "face"] if budget == 5000 else ["full", "face"]):
            cam = make_camera(preset)
            frame = render_asset(asset, cam, rate=1.0)
            color = recolor(frame, asset)
            suffix = "" if budget == 5000 else f"_{budget}"
            p = out_img / f"m2_4_mingyue_{preset}{suffix}.png"
            Image.fromarray(color).save(p)
            ref_mask = silhouette(ov, ot, cam)
            gold_mask = frame.depth != -1
            iou = coverage_iou(gold_mask, ref_mask)
            # 高密度参考：同一组面片，rate=2
            hf = render_asset(asset, cam, rate=2.0)
            hr = hole_rate(hf.depth != -1, gold_mask)
            st = dict(frame.stats)
            st.pop("k_histogram", None)
            st.pop("ku_histogram", None)
            st.pop("kv_histogram", None)
            stats_all[f"{budget}_{preset}"] = {
                "image": str(p.relative_to(REPO)),
                "iou": iou,
                "reference_pixels": int(ref_mask.sum()),
                "golden_pixels": int(gold_mask.sum()),
                "hole_rate_vs_rate2": hr,
                "high_density_samples": int(hf.stats.get("samples", 0)),
                **st,
            }
            print(json.dumps(stats_all[f"{budget}_{preset}"], ensure_ascii=False))
    (REPO / "tmp" / "m2_4_render_stats.json").write_text(
        json.dumps(stats_all, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
