#!/usr/bin/env python
"""M2.6 绑定转移验收：三档表情/蒙皮误差 + 表情特写图。

  python -m tools.check_rig                 # 三档统计 + 5000 的 6 张表情图
  python -m tools.check_rig --no-images
  python -m tools.check_rig --budgets 5000 --all-direct

输出：
  tmp/m2_6_rig_{budget}.json   每档的逐表情/逐姿态误差
  tmp/check_rig/images/m2_6_expr_*.png  5000 档 6 个表情：左原网格、右金模型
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

from sru.core import golden, quantize  # noqa: E402

from sru.asset.compile import CATEGORY_COLOR, load_fitted_units  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.rig import (  # noqa: E402
    FACE_GROUPS, RigTransfer, build_rig, evaluate_expression_unit,
    evaluate_expressions, evaluate_skin, expression_control_points,
)
from sru.asset.vrm import load_vrm  # noqa: E402
from sru.scene.raster import Camera, look_at  # noqa: E402


DEFAULT_MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"
FACE_CAM = ((0.0, 1.47, 0.90), (0.0, 1.47, 0.0), 32.0)
IMAGE_EXPRESSIONS = ["aa", "oh", "blink", "happy", "angry", "surprised"]
KEY_EXPRESSIONS = ["aa", "blink", "happy", "angry", "surprised", "oh",
                   "detail_blink_L", "detail_brow_surprised", "lookLeft"]
POSES = [
    ("rest", []),
    ("head_yaw30", [("head", "y", 30.0)]),
    ("head_pitch20", [("head", "x", 20.0)]),
    ("head_roll20", [("head", "z", 20.0)]),
    ("left_arm_raise60", [("leftUpperArm", "z", -60.0)]),
    ("right_arm_raise60", [("rightUpperArm", "z", 60.0)]),
    ("left_elbow70", [("leftLowerArm", "y", 70.0)]),
    ("torso_twist25", [("spine", "y", 25.0)]),
]


# --------------------------------------------------------------------------- #
# 参考网格（原三角网格）的简单 z-buffer 着色；只用于对照图，不是产品通路
# --------------------------------------------------------------------------- #


def _project(cam: Camera, verts: np.ndarray):
    h, w = int(cam.height), int(cam.width)
    vh = np.concatenate([verts, np.ones((verts.shape[0], 1))], axis=1)
    vv = (vh @ np.asarray(cam.view, dtype=np.float64).T)[:, :3]
    depth = -vv[:, 2]
    focal = float(cam.focal)
    safe = np.where(depth > cam.near, depth, 1.0)
    x = w / 2.0 + focal * vv[:, 0] / safe
    y = h / 2.0 - focal * vv[:, 1] / safe
    return x, y, depth


def render_reference(units, e: int, cam: Camera, cat_colors) -> np.ndarray:
    """对原网格（可带表情位移）做面填充 + Lambert 明暗。"""
    h, w = int(cam.height), int(cam.width)
    color = np.full((h, w, 3), 235, dtype=np.uint8)
    invd = np.zeros((h, w), dtype=np.float64)
    light = np.array([0.35, 0.45, 0.82], dtype=np.float64)
    light /= np.linalg.norm(light)
    for ur in units:
        verts = np.asarray(ur.orig_vertices, dtype=np.float64)
        if ur.expr_target is not None:
            verts = verts + ur.expr_target[e]
        tris = np.asarray(ur.orig_tris, dtype=np.int64)
        x, y, depth = _project(cam, verts)
        a = verts[tris[:, 0]]
        b = verts[tris[:, 1]]
        c = verts[tris[:, 2]]
        n = np.cross(b - a, c - a)
        ln = np.linalg.norm(n, axis=1)
        ln[ln < 1e-30] = 1.0
        n = n / ln[:, None]
        lum = 0.38 + 0.62 * np.abs(n @ light)
        base = np.asarray(cat_colors.get(ur.category, (160, 160, 160)), dtype=np.float64)
        ok = (depth[tris].min(axis=1) > cam.near)
        for ti in np.nonzero(ok)[0]:
            p0 = (x[tris[ti, 0]], y[tris[ti, 0]])
            p1 = (x[tris[ti, 1]], y[tris[ti, 1]])
            p2 = (x[tris[ti, 2]], y[tris[ti, 2]])
            xmin = max(0, int(np.floor(min(p0[0], p1[0], p2[0]))))
            xmax = min(w - 1, int(np.ceil(max(p0[0], p1[0], p2[0]))))
            ymin = max(0, int(np.floor(min(p0[1], p1[1], p2[1]))))
            ymax = min(h - 1, int(np.ceil(max(p0[1], p1[1], p2[1]))))
            if xmax < xmin or ymax < ymin:
                continue
            px = np.arange(xmin, xmax + 1, dtype=np.float64)
            py = np.arange(ymin, ymax + 1, dtype=np.float64)
            X, Y = np.meshgrid(px + 0.5, py + 0.5)
            d = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
            if abs(d) < 1e-12:
                continue
            u = ((p1[1] - p2[1]) * (X - p2[0]) + (p2[0] - p1[0]) * (Y - p2[1])) / d
            v = ((p2[1] - p0[1]) * (X - p2[0]) + (p0[0] - p2[0]) * (Y - p2[1])) / d
            wgt = 1.0 - u - v
            inside = (u >= -1e-9) & (v >= -1e-9) & (wgt >= -1e-9)
            if not inside.any():
                continue
            inv = (u * (1.0 / depth[tris[ti, 0]]) +
                   v * (1.0 / depth[tris[ti, 1]]) +
                   wgt * (1.0 / depth[tris[ti, 2]]))
            sub_invd = invd[ymin:ymax + 1, xmin:xmax + 1]
            take = inside & (inv > sub_invd)
            if not take.any():
                continue
            sub_invd[take] = inv[take]
            col = np.clip(base * lum[ti], 0, 255).astype(np.uint8)
            color[ymin:ymax + 1, xmin:xmax + 1][take] = col
    return color


def recolor_asset(frame, asset) -> np.ndarray:
    if not asset.materials or frame.patch_id.size == 0:
        return np.asarray(frame.color, dtype=np.uint8)
    base = np.zeros((len(asset.materials), 3), dtype=np.int64)
    for i, m in enumerate(asset.materials):
        base[i] = m.get("color", [180, 180, 180])
    pid = np.asarray(frame.patch_id, dtype=np.int64)
    covered = pid >= 0
    out = np.zeros_like(np.asarray(frame.color, dtype=np.int64))
    if covered.any():
        pmat = np.asarray(asset.patch_material, dtype=np.int64)
        cols = base[pmat[pid[covered]]]
        out[covered] = (np.asarray(frame.color, dtype=np.int64)[covered] * cols) // 255
    return out.astype(np.uint8)


def render_asset_cp(asset, cp, cam: Camera) -> np.ndarray:
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    frame = golden.render_stencil(
        np.asarray(cp, dtype=np.int64),
        asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
        asset.stencil_weights, cam_q, stencil_frac_bits=int(asset.stencil_frac_bits),
        double_sided=np.asarray(asset.patch_double_sided),
        flip=np.asarray(asset.patch_flip),
    )
    color = recolor_asset(frame, asset)
    if frame.depth is not None:
        color = np.asarray(color).copy()
        color[np.asarray(frame.depth) == -1] = 235
    return color


def make_expression_image(rig: RigTransfer, asset, budget: int, name: str,
                          out_path: Path, size=(480, 540)):
    w, h = size
    eye, target, fov = FACE_CAM
    cam = Camera(width=w, height=h, fov_y_deg=fov, view=look_at(eye, target))
    e = rig.expression_index(name)
    ref = render_reference(rig.units, e, cam, CATEGORY_COLOR)
    cp = expression_control_points(asset, name)
    ours = render_asset_cp(asset, cp, cam)
    pad = 26
    canvas = Image.new("RGB", (w * 2, h + pad), (250, 250, 250))
    canvas.paste(Image.fromarray(ref), (0, pad))
    canvas.paste(Image.fromarray(ours), (w, pad))
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 6), f"original mesh + {name} (VRM morph targets)", fill=(20, 20, 20))
    draw.text((w + 6, 6), f"SRU patches, P + dP_{name} (Q16 increments)", fill=(20, 20, 20))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #


def evaluate_budget(model, budget: int, all_direct: bool, skin_direct: bool,
                    verbose: bool = True, cage_dir: Path | None = None,
                    fit_dir: Path | None = None) -> dict:
    t0 = time.time()
    units = load_fitted_units(budget, cage_dir=cage_dir, fit_dir=fit_dir)
    rig = build_rig(model, units, verbose=False)
    face_cp = sum(u.vertices.shape[0] for u in rig.units if u.group in FACE_GROUPS)
    if verbose:
        print(f"[{budget}] rig {time.time()-t0:.1f}s, cp={rig.metadata['control_points']} "
              f"face_cp={face_cp}", flush=True)

    t0 = time.time()
    fit = evaluate_expressions(rig, "fit", verbose=verbose)
    if verbose:
        print(f"[{budget}] fit expressions {time.time()-t0:.1f}s", flush=True)
    names_direct = list(rig.expression_names) if all_direct else KEY_EXPRESSIONS
    t0 = time.time()
    direct = evaluate_expressions(rig, "direct", names=names_direct, verbose=False)
    if verbose:
        print(f"[{budget}] direct expressions {time.time()-t0:.1f}s", flush=True)

    neutral = fit["neutral"]["surface"]["median_mm"]
    neutral_units = {k: v["surface"]["median_mm"]
                     for k, v in fit["neutral"]["units"].items()}
    rows = {}
    for name in rig.expression_names:
        f = fit[name]
        ratio = f["surface"]["median_mm"] / neutral if neutral > 1e-12 else 0.0
        worst_ratio = 0.0
        worst_unit = ""
        strict_failed = []
        moved_units = 0
        for safe, ustat in f["units"].items():
            amp_mm = ustat["displacement"]["amplitude_mm"]
            if amp_mm < 0.05:          # 该单元基本没动，不参与严格判据
                continue
            moved_units += 1
            nmed = neutral_units.get(safe, 0.0)
            r = ustat["surface"]["median_mm"] / nmed if nmed > 1e-12 else 0.0
            if r > worst_ratio:
                worst_ratio = r
                worst_unit = safe
            if r > 1.5:
                strict_failed.append({"unit": safe, "ratio": float(r),
                                      "median_mm": ustat["surface"]["median_mm"],
                                      "neutral_mm": nmed, "amplitude_mm": amp_mm})
        row = {
            "fit": f,
            "ratio_vs_neutral": float(ratio),
            "pass": bool(name == "neutral" or ratio <= 1.5),
            "worst_unit_ratio": float(worst_ratio),
            "worst_unit": worst_unit,
            "moved_units": int(moved_units),
            "strict_failed_units": strict_failed,
            "strict_pass": bool(name == "neutral" or not strict_failed),
        }
        if name in direct:
            row["direct"] = direct[name]
            if neutral > 1e-12:
                row["direct_ratio_vs_neutral"] = float(
                    direct[name]["surface"]["median_mm"] / neutral)
        rows[name] = row

    t0 = time.time()
    skin = {}
    for pname, poses in POSES:
        skin[pname] = {"fit": evaluate_skin(rig, poses, "fit")}
        if pname == "rest" or skin_direct:
            skin[pname]["direct"] = evaluate_skin(rig, poses, "direct")
    if verbose:
        print(f"[{budget}] skin {time.time()-t0:.1f}s", flush=True)

    unit_rows = {}
    for name in ("aa", "blink"):
        unit_rows[name] = fit[name]["units"]

    passed = [n for n, r in rows.items() if r["pass"] and n != "neutral"]
    failed = [n for n, r in rows.items() if not r["pass"]]
    strict_failed = [n for n, r in rows.items() if not r["strict_pass"] and n != "neutral"]
    return {
        "budget": int(budget),
        "control_points": int(rig.metadata["control_points"]),
        "face_control_points": int(face_cp),
        "num_expressions": len(rig.expression_names),
        "neutral_surface_median_mm": float(neutral),
        "expressions": rows,
        "passed": passed,
        "failed": failed,
        "strict_failed": strict_failed,
        "skin": skin,
        "unit_details": unit_rows,
        "rig_meta": {k: v for k, v in rig.metadata.items() if k != "sparse_stats"},
        "sparse_stats": rig.metadata.get("sparse_stats", []),
        "seconds": None,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="M2.6 绑定转移验收")
    ap.add_argument("--budgets", type=int, nargs="+", default=[1500, 3000, 5000])
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--no-images", action="store_true")
    ap.add_argument("--images-only", action="store_true")
    ap.add_argument("--all-direct", action="store_true",
                    help="每档都跑 41 个表情的直接转移对照（较慢）")
    ap.add_argument("--cage-dir", type=Path, default=None,
                    help="笼目录（默认 tmp/cage_grid/<budget>；M2.48 的混合档位用）")
    ap.add_argument("--fit-dir", type=Path, default=None,
                    help="拟合结果目录（默认 tmp/fit/<budget>）")
    ap.add_argument("--out-dir", type=Path, default=REPO / "tmp" / "check_rig")
    ap.add_argument("--image-dir", type=Path, default=REPO / "tmp" / "check_rig" / "images")
    a = ap.parse_args(argv)
    a.out_dir.mkdir(parents=True, exist_ok=True)

    model = load_vrm(a.model)
    all_stats = {}
    if not a.images_only:
        for budget in a.budgets:
            t0 = time.time()
            st = evaluate_budget(model, budget, all_direct=(a.all_direct or budget == 5000),
                                 skin_direct=(budget == 5000), verbose=True,
                                 cage_dir=a.cage_dir, fit_dir=a.fit_dir)
            st["seconds"] = round(time.time() - t0, 1)
            all_stats[str(budget)] = st
            out = a.out_dir / f"m2_6_rig_{budget}.json"
            out.write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"[{budget}] {len(st['passed'])}/{len(st['passed'])+len(st['failed'])} "
                  f"expressions pass; strict failed={st['strict_failed']}  ({st['seconds']}s)",
                  flush=True)

        (a.out_dir / "m2_6_rig_all.json").write_text(
            json.dumps(all_stats, indent=2, ensure_ascii=False), encoding="utf-8")

    if not a.no_images and 5000 in a.budgets:
        asset_path = REPO / "tmp" / "mingyue_5000.sru"
        if not asset_path.exists():
            print("missing", asset_path, "-> skip images")
            return
        asset = read_sru(asset_path)
        units = load_fitted_units(5000)
        rig = build_rig(model, units)
        out_dir = a.image_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        for name in IMAGE_EXPRESSIONS:
            p = make_expression_image(rig, asset, 5000, name,
                                      out_dir / f"m2_6_expr_{name}.png")
            print("wrote", p, flush=True)


if __name__ == "__main__":
    main()
