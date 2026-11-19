#!/usr/bin/env python
"""M2.47-A：手部近景的诊断（原模型 | 不带位移 | 旧模式 | 新模式）+ 外扩像素按面片归类。

输出：
  tmp/m247_hand_base.png   四格并排
  tmp/m247_hand_diag.json  外扩像素最多的面片的烘焙属性
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from sru import golden, quantize, fill  # noqa: E402
from sru.asset.compile import load_fitted_units  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.render import render_kwargs  # noqa: E402
from sru.asset.parts import build_unit_set, load_model  # noqa: E402
from sru.raster import Camera, look_at  # noqa: E402
import m2_5_eval as E  # noqa: E402
import m2_46_cmp as C  # noqa: E402

DEFAULT_MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"
HAND_UNIT = 3          # body_skin_Body_p3（单元序与 compile 一致）
HAND_COMP = 1          # 笼分量：+x 那只手


def unit_tables(units):
    off = 0
    patch_unit = []
    patch_comp = []
    voff = 0
    for i, u in enumerate(units):
        n = len(u.quads)
        patch_unit.append(np.full(n, i))
        if u.cage_comp is not None:
            patch_comp.append(np.asarray(u.cage_comp, np.int64)[np.asarray(u.quads, np.int64)[:, 0]])
        else:
            patch_comp.append(np.full(n, -1))
        off += n
        voff += len(u.vertices)
    return np.concatenate(patch_unit), np.concatenate(patch_comp)


def hand_camera(units, size=420):
    u = units[HAND_UNIT]
    oc = np.asarray(u.orig_comp, np.int64) == HAND_COMP
    p = np.asarray(u.orig_vertices, np.float64)[oc]
    return C._cam_from_bbox(*C._bbox(p), size, fov=20.0, margin=1.05), (p.min(0), p.max(0))


def render(asset, cam, dm=None, cm=None, am=None, de=True):
    kw = render_kwargs(asset, disp_map=dm) if dm is not None else {}
    if dm is not None and not de:
        kw.pop("disp_edge", None)
    return golden.render_stencil(
        np.asarray(asset.control_points, dtype=np.int64),
        asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
        asset.stencil_weights, quantize.quantize_camera(cam, rate=1.0),
        stencil_frac_bits=int(asset.stencil_frac_bits),
        double_sided=np.asarray(asset.patch_double_sided),
        flip=np.asarray(asset.patch_flip), visibility="microquad",
        alpha_map=am, alpha_threshold=128, **kw)


def color_of(asset, fr, cm):
    rgb, keep = golden.deferred_color(fr, color_map=cm, ambient=255, diffuse=0)
    img = np.full(rgb.shape, 235, np.uint8)
    img[np.asarray(keep)] = np.asarray(rgb, np.uint8)[np.asarray(keep)]
    return img


def main():
    t0 = time.time()
    units = load_fitted_units(5000)
    patch_unit, patch_comp = unit_tables(units)
    cam, hb = hand_camera(units)
    size = int(cam.width)
    print("camera", size, "hand bbox", np.round(hb[0], 3), np.round(hb[1], 3), flush=True)
    model = load_model(DEFAULT_MODEL)
    punits = list(build_unit_set(model).units)
    cats, _cols = E.category_table()
    ref_mask, ref_cat, _rd, ref_rgb = E.rasterize_ref(punits, cam, cats)
    ref = np.full((size, size, 3), 235, np.uint8)
    ref[ref_mask] = ref_rgb[ref_mask]
    assets = {k: read_sru(REPO / "tmp" / f) for k, f in
              (("zero", "m246_zero.sru"), ("shared", "m246_shared.sru"))}
    maps = {k: E.dense_maps(v) for k, v in assets.items()}
    imgs = {"orig": ref}
    for tag, (dm, cm, am) in ((k, maps[k]) for k in ("zero", "shared")):
        fr = render(assets[tag], cam, dm, cm, am)
        imgs[tag] = color_of(assets[tag], fr, cm)
        np.savez(REPO / "tmp" / f"m247_hand_{tag}.npz",
                 depth=np.asarray(fr.depth), patch_id=np.asarray(fr.patch_id),
                 u=np.asarray(fr.u), v=np.asarray(fr.v))
    # 不带位移
    a = assets["shared"]
    dm, cm, am = maps["shared"]
    fr0 = render(a, cam, None, cm, am)
    np.savez(REPO / "tmp" / "m247_hand_nodisp.npz", depth=np.asarray(fr0.depth),
             patch_id=np.asarray(fr0.patch_id))
    imgs["nodisp"] = color_of(a, fr0, cm)
    order = ["orig", "nodisp", "zero", "shared"]
    gap = 6
    canvas = Image.new("RGB", (size * 4 + gap * 3, size + 20), (250, 250, 250))
    d = ImageDraw.Draw(canvas)
    for i, k in enumerate(order):
        canvas.paste(Image.fromarray(imgs[k]), (i * (size + gap), 20))
        d.text((i * (size + gap) + 4, 4), k, fill=(20, 20, 20))
    canvas.save(REPO / "tmp" / "m247_hand_base.png")
    print("wrote tmp/m247_hand_base.png", flush=True)

    # ---- 外扩像素按面片归类 ----
    cats_of_asset = [m["category"] for m in a.materials]
    mat = np.asarray(a.patch_material, np.int64)
    pat_cat = np.array([cats_of_asset[i] for i in mat], dtype=object)
    out = {"camera": {"size": size, "eye": np.asarray(cam.view)[:3].tolist()},
           "hand_bbox": [hb[0].tolist(), hb[1].tolist()], "modes": {}}
    for tag in ("nodisp", "zero", "shared"):
        z = np.load(REPO / "tmp" / f"m247_hand_{tag}.npz")
        cover = z["depth"] != -1
        pid = z["patch_id"]
        ext = cover & ~ref_mask
        inside = cover & ref_mask
        miss = ref_mask & ~cover
        rows = []
        uids, cnt = np.unique(pid[ext], return_counts=True)
        for i in np.argsort(-cnt)[:40]:
            p = int(uids[i])
            if p < 0:
                continue
            if patch_unit[p] != HAND_UNIT:
                continue
            rows.append({"patch": p, "pixels": int(cnt[i]), "comp": int(patch_comp[p])})
        out["modes"][tag] = {"cover": int(cover.sum()), "ref": int(ref_mask.sum()),
                             "outside_ref": int(ext.sum()), "missing_ref": int(miss.sum()),
                             "outside_hand_px": int(sum(r["pixels"] for r in rows
                                                        if r["comp"] == HAND_COMP)),
                             "top_hand_patches": rows,
                             "by_cat": {c: int(((pat_cat[pid] == c) & ext).sum())
                                        for c in sorted(set(pat_cat))}}
        print(tag, "cover", int(cover.sum()), "ref", int(ref_mask.sum()),
              "outside", int(ext.sum()), "missing", int(miss.sum()), flush=True)
    (REPO / "tmp" / "m247_hand_diag.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("seconds", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
