#!/usr/bin/env python
"""M4.2 收尾 C：带颜色的最终画面（阴影接进 M4.1 着色成品）。

机位：face / upper / full / hair（刘海特写）/ hand（袖口、手臂投在身体和裙子上）。
每张三联：查看器（`?shadow=1`，查看器自己的默认偏移）| 金模型带阴影（默认）|
金模型不带阴影。

另外：
  - upper 的主光偏航 0/90/180/270 四张：查看器 | 金模型（`m4_2_final_light.png`）
  - 只看主光（查看器 `?keyonly=1`，默认关闭）：face / upper
    （`m4_2_final_keyonly_<机位>.png`）
  - 刘海影子的修前 / 修后 / 真值 四联（`m4_2_bangs.png`）

查看器 capture 由 `scripts/m3_3_shot_server.py` 接收（见结果文档的命令）。

  .venv/Scripts/python.exe scripts/m4_2_final.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import m4_2_shadow as M  # noqa: E402
from sru import shade  # noqa: E402
from sru import shadow as SH  # noqa: E402

OUT = REPO / "tmp" / "m42"
CAP = OUT / "final"
IMAGES = REPO / "docs" / "images"
BG = 235


def key_only(lights: shade.Lights) -> shade.Lights:
    """只留 key 光（权重 1 以外的方向光和半球光清零）。"""
    w = np.array(lights.weights_q12, dtype=np.int64, copy=True)
    w[1:] = 0
    return shade.Lights(dirs_q14=lights.dirs_q14, weights_q12=w,
                        hemi_dir_q14=lights.hemi_dir_q14,
                        hemi_sky_q12=np.zeros(3, np.int64),
                        hemi_ground_q12=np.zeros(3, np.int64))


def panel(images, labels, path, meta, width=2400):
    ims = [Image.fromarray(np.asarray(im, np.uint8)) for im in images]
    total = sum(im.width for im in ims)
    sc = min(1.0, width / float(total))
    ims = [im.resize((int(im.width * sc), int(im.height * sc)), Image.LANCZOS)
           for im in ims]
    h = ims[0].height
    canvas = Image.new("RGB", (sum(im.width for im in ims), h + 22),
                       (250, 250, 250))
    draw = ImageDraw.Draw(canvas)
    x = 0
    for im, lab in zip(ims, labels):
        canvas.paste(im, (x, 22))
        draw.text((x + 4, 6), lab, fill=(20, 20, 20))
        x += im.width
    draw.text((4, h + 25 - 12), meta, fill=(20, 20, 20))
    canvas.save(path, optimize=True, compress_level=9)
    return path


def viewer(name):
    p = CAP / f"{name}_0000.png"
    return np.asarray(Image.open(p).convert("RGB")) if p.exists() else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="M4.2 最终带色画面")
    ap.add_argument("--skip-bangs", action="store_true")
    args = ap.parse_args(argv)
    sc = M.Scene()
    size = (800, 600)
    params = SH.ShadowParams()
    info = {"bias_lsb": int(params.const_bias_lsb), "pcf": int(params.pcf),
            "bilinear": bool(params.bilinear), "res": 1024,
            "viewer": {"normalBias_mm": 10.0, "bias_norm": -0.0004,
                       "effective_bias_mm": 7.8,
                       "note": "查看器自己的默认值（near 0.5/far 20 -> 7.8 mm）"}}
    cams = [("face", "m42f_face"), ("upper", "m42f_upper"),
            ("full", "m42f_full"), ("hair", "m42f_hair"),
            ("hand", "m42f_hand")]
    sizes = {}
    for tag, name in cams:
        cam = M.make_camera(M.CAMS[tag], size)
        frame, camq = sc.camera_pass(cam)
        frustum, light = sc.shadow(camq, 0.0, 0.0, 1024, params)
        im = sc.images(frame, camq, light, 0.0, 0.0, params)
        v = viewer(name)
        panels = [im["shadow"], im["no_shadow"]]
        labels = [f"SRU shadow (1024², bias {params.const_bias_lsb} LSB, "
                  f"2×2 bilinear)",
                  "SRU no shadow (M4.1)"]
        if v is not None:
            panels.insert(0, v)
            labels.insert(0, "viewer (?shadow=1, nb 10 mm + bias 7.8 mm)")
        path = IMAGES / f"m4_2_final_{tag}.png"
        panel(panels, labels, path,
              f"camera {tag}  {M.CAMS[tag]}  light yaw 0°")
        sizes[tag] = path.stat().st_size
        print(tag, "samples", light.stats.get("samples"),
              "shadowed", round(float((np.asarray(im["vis"]) < 128).mean()) * 100, 1),
              flush=True)

    # 光向四张（upper）
    tiles, labels = [], []
    for yaw in (0, 90, 180, 270):
        cam = M.make_camera(M.CAMS["upper"], size)
        frame, camq = sc.camera_pass(cam)
        frustum, light = sc.shadow(camq, yaw, 0.0, 1024, params)
        im = sc.images(frame, camq, light, yaw, 0.0, params)
        v = viewer(f"m42f_up_y{yaw:03d}")
        if v is not None:
            tiles += [v, im["shadow"]]
            labels += [f"viewer yaw {yaw}°", f"SRU yaw {yaw}°"]
        else:
            tiles.append(im["shadow"])
            labels.append(f"SRU yaw {yaw}°")
    path = IMAGES / "m4_2_final_light.png"
    panel(tiles, labels, path, "upper camera  key yaw 0/90/180/270°")
    sizes["light"] = path.stat().st_size
    print("light", sizes["light"], flush=True)

    # 只看主光
    for tag, name in (("face", "m42f_key_face"), ("upper", "m42f_key_upper")):
        cam = M.make_camera(M.CAMS[tag], size)
        frame, camq = sc.camera_pass(cam)
        frustum, light = sc.shadow(camq, 0.0, 0.0, 1024, params)
        vis = np.asarray(SH.query(frame, camq, light, params)[0])
        lights = key_only(shade.viewer_lights(camq.view))
        key_img = shade.shade(frame, sc.cm, sc.table, sc.asset.patch_material,
                              lights, camq, unlit_eyes=False, outline=False,
                              shadow=vis)
        v = viewer(name)
        panels = [key_img]
        labels = ["SRU key only (key light + shadow)"]
        if v is not None:
            panels.insert(0, v)
            labels.insert(0, "viewer ?keyonly=1&shadow=1")
        path = IMAGES / f"m4_2_final_keyonly_{tag}.png"
        panel(panels, labels, path, f"camera {tag}  key light only")
        sizes[f"keyonly_{tag}"] = path.stat().st_size

    # 刘海影子的修前 / 修后 / 真值
    if not args.skip_bangs:
        cam = M.make_camera(M.CAMS["face"], size)
        frame, camq = sc.camera_pass(cam)
        frustum, light = sc.shadow(camq, 0.0, 0.0, 1024, params)
        new = np.asarray(SH.query(frame, camq, light, params)[0])
        old = np.asarray(SH.query(frame, camq, light, SH.ShadowParams(
            const_bias_lsb=2, pcf=3, bilinear=False))[0])
        truth = np.load(OUT / "leak_truth_face.npy")
        ndl = M.ndl_q8(frame, 0.0, 0.0)
        from sru import golden
        d = golden.unpack_gbuffer(np.asarray(frame.gbuffer))
        pid = np.asarray(d["patch_id"], np.int64)
        pm = np.asarray(sc.asset.patch_material, np.int64)
        mat = pm[np.clip(pid, 0, len(pm) - 1)]
        skin = np.zeros(pid.shape, bool)
        for i, m in enumerate(sc.asset.materials):
            if str(m.get("shade_class", "")) == "skin":
                skin |= mat == i
        lit = (np.asarray(frame.depth) != -1) & (ndl > 26)
        box = (170, 20, 630, 330)

        def cut(m):
            return np.repeat((m & skin & lit)[box[1]:box[3], box[0]:box[2]]
                             [..., None] * 255, 3, 2).astype(np.uint8)
        imgs = [cut(truth), cut(old < 128), cut(new < 128)]
        panel(imgs, ["truth (4096², g=2, bias 8, 1 tap)",
                     "old default (1024², bias 2, 3×3 nearest)",
                     "new default (1024², bias 4, 2×2 bilinear)"],
              IMAGES / "m4_2_bangs.png",
              "face camera, skin pixels only (white = shadowed); "
              "crop x 170-630, y 20-330")
        sizes["bangs"] = (IMAGES / "m4_2_bangs.png").stat().st_size

    (OUT / "final.json").write_text(json.dumps({"info": info, "bytes": sizes},
                                               indent=2, ensure_ascii=False),
                                    encoding="utf-8")
    print(json.dumps(sizes, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
