#!/usr/bin/env python
"""M2.62-B：手部特写（原模型 | 现正式资产 | 候选）× 双手 × 手心/手背/侧面，带贴图 + 面片线框。

    .venv/Scripts/python.exe -X utf8 tmp/m262_hand.py --cage-dir tmp/cage_mix/m262_shoe \
        --fit-dir tmp/fit_mix/m262_shoe --cand tmp/m262_shoe.sru

输出 tmp/m262_hand_<hand>_<view>.png（上排贴图、下排贴图 + 面片线框）与
tmp/m262_hand_zoom_<hand>_<view>.png（下缘 4×）。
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
from sru.asset.compile import load_fitted_units  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.render import render_kwargs  # noqa: E402
from sru.asset.parts import build_unit_set, load_model  # noqa: E402
from sru.raster import Camera, look_at  # noqa: E402
import m2_5_eval as E  # noqa: E402

DEFAULT_MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"


def unit_tables(units):
    patch_unit, patch_comp = [], []
    for i, u in enumerate(units):
        n = len(u.quads)
        patch_unit.append(np.full(n, i))
        if u.cage_comp is not None:
            patch_comp.append(np.asarray(u.cage_comp, np.int64)[
                np.asarray(u.quads, np.int64)[:, 0]])
        else:
            patch_comp.append(np.full(n, -1))
    return np.concatenate(patch_unit), np.concatenate(patch_comp)


def hand_components(units):
    """只用几何量找手：身体皮肤里 |中心 x| > 0.3、包围盒小的那些笼分量。"""
    out = []
    for i, u in enumerate(units):
        if u.cage_comp is None:
            continue
        comp = np.asarray(u.cage_comp, np.int64)      # 每顶点
        q = np.asarray(u.quads, np.int64)             # 每片 4 个顶点
        pv = np.asarray(u.vertices, np.float64)
        for c in np.unique(comp):
            used = comp == c
            if used.sum() < 20:
                continue
            p = pv[used]
            bmin, bmax = p.min(0), p.max(0)
            ext = bmax - bmin
            cen = 0.5 * (bmin + bmax)
            if (abs(cen[0]) > 0.30 and ext[0] < 0.30 and ext[1] < 0.25
                    and ext[2] < 0.20 and 0.9 < cen[1] < 1.6):
                npat = int(used[q].any(axis=1).sum())
                out.append({"unit": int(i), "comp": int(c), "bbox": (bmin, bmax),
                            "patches": npat, "verts": np.nonzero(used)[0]})
    # 只留左右各一个「最外侧」的候选（手离身体最远），纯几何
    picks = []
    for sgn in (1.0, -1.0):
        side = [o for o in out
                if np.sign(0.5 * (o["bbox"][0][0] + o["bbox"][1][0])) == sgn]
        if side:
            picks.append(max(side, key=lambda o: abs(
                0.5 * (o["bbox"][0][0] + o["bbox"][1][0]))))
    return picks


def cam_from_bbox(bmin, bmax, size, fov, direction, margin=1.05):
    c = 0.5 * (bmin + bmax)
    r = float(np.linalg.norm(bmax - bmin)) * 0.5
    d = max(2.2 * r * float(margin), 0.05)
    dv = np.asarray(direction, np.float64)
    dv = dv / np.linalg.norm(dv)
    eye = tuple(float(v) for v in (c + dv * d))
    return Camera(width=int(size), height=int(size), fov_y_deg=fov,
                  view=look_at(eye, (float(c[0]), float(c[1]), float(c[2]))))


def render(asset, cam, dm, cm, am):
    return golden.render_stencil(
        np.asarray(asset.control_points, dtype=np.int64),
        asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
        asset.stencil_weights, quantize.quantize_camera(cam, rate=1.0),
        stencil_frac_bits=int(asset.stencil_frac_bits),
        double_sided=np.asarray(asset.patch_double_sided),
        flip=np.asarray(asset.patch_flip), visibility="microquad",
        color_map=cm, **render_kwargs(asset, disp_map=dm, alpha_map=am))


def color_of(fr, cm, bg=235):
    rgb, keep = golden.deferred_color(fr, color_map=cm, ambient=255, diffuse=0)
    img = np.full(rgb.shape, bg, np.uint8)
    img[np.asarray(keep)] = np.asarray(rgb, np.uint8)[np.asarray(keep)]
    return img


def wire(img, pid, cover):
    out = img.copy()
    p = np.where(cover, pid, -1)
    edge = np.zeros(p.shape, bool)
    edge[:, 1:] |= p[:, 1:] != p[:, :-1]
    edge[1:, :] |= p[1:, :] != p[:-1, :]
    edge &= cover
    out[edge] = (20, 20, 40)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cage-dir", type=Path, default=REPO / "tmp" / "cage_mix" / "m262_shoe")
    ap.add_argument("--fit-dir", type=Path, default=REPO / "tmp" / "fit_mix" / "m262_shoe")
    ap.add_argument("--cand", type=Path, default=REPO / "tmp" / "m262_shoe.sru")
    ap.add_argument("--zero", type=Path, default=REPO / "tmp" / "m247_zero.sru")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--size", type=int, default=440)
    ap.add_argument("--fov", type=float, default=20.0)
    ap.add_argument("--tag", default="m262")
    ap.add_argument("--views", nargs="+",
                    default=["front", "back", "top", "bottom", "out"])
    ap.add_argument("--hand", default="both", choices=["both", "L", "R"])
    a = ap.parse_args(argv)
    t0 = time.time()
    units = load_fitted_units(5000, cage_dir=a.cage_dir, fit_dir=a.fit_dir)
    patch_unit, patch_comp = unit_tables(units)
    hands = hand_components(units)
    print("hands:", [(h["unit"], h["comp"], h["patches"]) for h in hands], flush=True)
    model = load_model(a.model)
    punits = list(build_unit_set(model).units)
    cats, _cols = E.category_table()
    assets = {"zero": read_sru(a.zero), "cand": read_sru(a.cand)}
    maps = {k: E.dense_maps(v) for k, v in assets.items()}
    out = {"asset": str(a.cand), "hands": []}
    for h in hands:
        bmin, bmax = h["bbox"]
        side = 1.0 if 0.5 * (bmin[0] + bmax[0]) > 0 else -1.0
        name = "L" if side > 0 else "R"     # +x 侧（角色左手，M2.47 用的同一只）
        if a.hand != "both" and a.hand != name:
            continue
        dirs = {"front": (0.0, 0.0, 1.0), "back": (0.0, 0.0, -1.0),
                "top": (0.0, 0.985, 0.17), "bottom": (0.0, -0.985, 0.17),
                "out": (side, 0.0, 0.0), "in": (-side, 0.0, 0.0),
                "iso": (side * 0.7, 0.35, 0.62)}
        views = {k: dirs[k] for k in a.views}
        out["hands"].append({"name": name, "unit": h["unit"], "comp": h["comp"],
                             "patches": h["patches"],
                             "bbox": [bmin.tolist(), bmax.tolist()]})
        sheet = []
        for view, dv in views.items():
            cam = cam_from_bbox(bmin, bmax, a.size, a.fov, dv)
            uvtex = E._unit_uv_and_tex(punits, model)
            rmask, _rc, _rd, rrgb = E.rasterize_ref(punits, cam, cats, uvtex)
            ref = np.full((int(cam.height), int(cam.width), 3), 235, np.uint8)
            ref[rmask] = rrgb[rmask]
            panels, wires, metas = [("original mesh", ref)], [("original mesh", ref)], []
            for tag in ("zero", "cand"):
                aset = assets[tag]
                dm, cm, am = maps[tag]
                fr = render(aset, cam, dm, cm, am)
                img = color_of(fr, cm)
                cover = np.asarray(fr.depth) != -1
                pid = np.asarray(fr.patch_id, np.int64)
                panels.append((tag, img))
                wires.append((tag, wire(img, pid, cover)))
                metas.append({"tag": tag, "cover": int(cover.sum()),
                              "patch_ids": np.unique(pid[cover]).astype(int).tolist()})
            gap = 6
            h_, w_ = ref.shape[:2]
            n = len(panels)
            canvas = Image.new("RGB", (w_ * n + gap * (n - 1), h_ * 2 + 2 * 20 + 4),
                               (250, 250, 250))
            d = ImageDraw.Draw(canvas)
            for i, (label, im) in enumerate(panels):
                canvas.paste(Image.fromarray(im), (i * (w_ + gap), 20))
                d.text((i * (w_ + gap) + 4, 4), label, fill=(20, 20, 20))
            for i, (label, im) in enumerate(wires):
                canvas.paste(Image.fromarray(im), (i * (w_ + gap), h_ + 44))
                d.text((i * (w_ + gap) + 4, h_ + 28), label + " + patch wire", fill=(20, 20, 20))
            p = REPO / "tmp" / f"{a.tag}_hand_{name}_{view}.png"
            canvas.save(p)
            # 下缘 4×：取手覆盖行的下 45%
            ys = np.nonzero(rmask.any(axis=1))[0]
            if ys.size:
                y0 = int(ys.min() + 0.55 * (ys.max() - ys.min()))
                y1 = int(ys.max()) + 3
                xs = np.nonzero(rmask.any(axis=0))[0]
                x0 = int(xs.min() - 2)
                x1 = int(xs.max()) + 3
            else:
                x0, y0, x1, y1 = 0, 0, w_, h_
            sc = 4
            crops = [Image.fromarray(im).crop((x0, y0, x1, y1)).resize(
                ((x1 - x0) * sc, (y1 - y0) * sc), Image.NEAREST) for _l, im in wires]
            cw, ch = crops[0].size
            z = Image.new("RGB", (cw, ch * len(crops) + 18 * len(crops)), (250, 250, 250))
            dz = ImageDraw.Draw(z)
            for i, ((label, _im), c) in enumerate(zip(wires, crops)):
                z.paste(c, (0, i * (ch + 18) + 18))
                dz.text((4, i * (ch + 18) + 4), label + f"  (bottom 4x, {x0},{y0}-{x1},{y1})",
                        fill=(20, 20, 20))
            zp = REPO / "tmp" / f"{a.tag}_hand_zoom_{name}_{view}.png"
            z.save(zp)
            sheet.append((view, canvas, z))
            print("wrote", p.name, zp.name, flush=True)
        # 一只手的全部视角拼成一张（行 = 视角：上排贴图、下排线框）
        if sheet:
            sw = max(c.width for _v, c, _z in sheet)
            sh = sum(c.height + 22 for _v, c, _z in sheet)
            S = Image.new("RGB", (sw, sh), (250, 250, 250))
            ds = ImageDraw.Draw(S)
            y = 0
            for view, c, _z in sheet:
                ds.text((4, y + 2), f"view = {view}", fill=(0, 0, 90))
                S.paste(c, (0, y + 22))
                y += c.height + 22
            sp = REPO / "tmp" / f"{a.tag}_hand_sheet_{name}.png"
            S.save(sp)
            print("wrote", sp.name, flush=True)
    (REPO / "tmp" / f"{a.tag}_hand.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("seconds", round(time.time() - t0, 1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
