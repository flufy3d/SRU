#!/usr/bin/env python
"""M4.2 补做 C：漏光 / 错误自阴影，真值几何与渲染几何同源。

真值不是原三角网格，而是**同一套面片求值（含位移）在 4096² / g=2 下的光源
深度图**：512²、1024²、2048² 的漏光与错误自阴影都以它为参照。这样真值与渲染
几何同源，剩下的差只可能来自分辨率、偏移和查询，不会再把「面片 vs 原网格」
算进漏光率。

  python scripts/m4_2_leak.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import m4_2_shadow as M  # noqa: E402
from sru import shadow as SH  # noqa: E402

OUT = REPO / "tmp" / "m42"
IMAGES = REPO / "docs" / "images"


def disp_magnitude(sc: M.Scene, frame):
    """每像素位移幅度（mm），从资产位移贴图按 G-buffer 的 u/v/面片号取。"""
    a = sc.asset
    pid = np.asarray(frame.patch_id, dtype=np.int64)
    uu = np.clip(np.asarray(frame.u, dtype=np.int64), 0, 255)
    vv = np.clip(np.asarray(frame.v, dtype=np.int64), 0, 255)
    stride = sc.dm.shape[1]
    iu = uu * stride // 256
    iv = vv * stride // 256
    d = np.asarray(sc.dm)[pid, iv, iu].astype(np.int64)
    step = np.asarray(a.bake_disp_step_q16, dtype=np.float64)[pid]
    return np.abs(d - 128) * step / 65536.0 * 1000.0


def region_masks(sc: M.Scene, frame):
    pid = np.asarray(frame.patch_id, dtype=np.int64)
    seam = np.zeros(pid.shape, dtype=bool)
    seam[:, 1:] |= pid[:, 1:] != pid[:, :-1]
    seam[1:, :] |= pid[1:, :] != pid[:-1, :]
    from scipy.ndimage import binary_dilation
    seam = binary_dilation(seam, np.ones((3, 3), dtype=bool))
    disp = disp_magnitude(sc, frame)
    big_disp = disp > 5.0
    mat = np.asarray(sc.asset.patch_material, dtype=np.int64)[pid]
    names = sc.asset.materials
    thin = np.zeros(pid.shape, dtype=bool)
    for i, m in enumerate(names):
        name = str(m.get("name", "")).lower()
        if "hair" in name or "lower_body" in name:
            thin |= mat == i
    return {"all": np.ones(pid.shape, dtype=bool), "seam": seam,
            "big_disp": big_disp, "thin": thin, "disp_mm": disp}


def panel(images, labels, path, meta, zoom=2):
    ims = [Image.fromarray(np.asarray(im, np.uint8)) for im in images]
    pad = 20
    w = sum(im.width for im in ims)
    h = ims[0].height
    canvas = Image.new("RGB", (w, h + pad), (250, 250, 250))
    draw = ImageDraw.Draw(canvas)
    x = 0
    for im, lab in zip(ims, labels):
        canvas.paste(im, (x, pad))
        draw.text((x + 4, 4), lab, fill=(20, 20, 20))
        x += im.width
    draw.text((4, h + 4), meta, fill=(20, 20, 20))
    canvas.save(path, optimize=True, compress_level=9)


def diff_image(truth, ours):
    rgb = np.full(truth.shape + (3,), 255, np.uint8)
    both = truth & ours
    rgb[both] = [70, 70, 70]
    rgb[truth & ~ours] = [220, 40, 40]      # 漏光：真值挡、我们亮
    rgb[ours & ~truth] = [40, 90, 220]      # 错误自阴影：真值亮、我们暗
    return rgb


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="M4.2 同源真值漏光/假暗")
    ap.add_argument("--biases", default="2,4,8,16")
    ap.add_argument("--crop-bias", type=int, default=SH.DEFAULT_CONST_BIAS_LSB)
    ap.add_argument("--reuse-truth", action="store_true",
                    help="复用 tmp/m42/leak_truth_*.npy（同一 4096²/g=2/bias8 真值）")
    args = ap.parse_args(argv)
    biases = [int(x) for x in args.biases.split(",") if x.strip()]
    sc = M.Scene()
    size = (800, 600)
    res_list = (512, 1024, 2048)
    rows = []
    truth_info = {}
    for tag, cam_spec in (("upper", M.CAMS["upper"]), ("face", M.CAMS["face"]),
                          ("skirt", M.CAMS["skirt"])):
        cam = M.make_camera(cam_spec, size)
        frame, camq = sc.camera_pass(cam)
        ndl = M.ndl_q8(frame, 0.0, 0.0)
        cov = np.asarray(frame.depth) != -1
        regions = region_masks(sc, frame)
        region_lit = cov & (ndl > 26)

        tp = OUT / f"leak_truth_{tag}.npy"
        if args.reuse_truth and tp.exists():
            truth = np.load(tp)
            truth_info[tag] = {"res": 4096, "g_px": 2, "bias_lsb": 8,
                               "reused": True,
                               "covered_px": int(region_lit.sum()),
                               "truth_shadow_px": int(truth.sum()),
                               "truth_shadow_frac": float(truth.sum()
                                                           / max(region_lit.sum(), 1))}
        else:
            tfr = SH.fit_light_camera(sc.ctrl, M.key_dir(0, 0), 4096)
            tlight = SH.render_light_depth(sc.asset, sc.ctrl, tfr, disp_map=sc.dm,
                                           g_px=2)
            tparams = SH.ShadowParams(const_bias_lsb=8, pcf=1, bilinear=False)
            tvis, thit = SH.query(frame, camq, tlight, tparams)
            tvis = np.asarray(tvis)
            truth = (tvis < 128) & region_lit
            truth_info[tag] = {"res": 4096, "g_px": 2, "bias_lsb": 8,
                               "covered_px": int(region_lit.sum()),
                               "truth_shadow_px": int(truth.sum()),
                               "truth_shadow_frac": float(truth.sum()
                                                           / max(region_lit.sum(), 1))}
            np.save(tp, truth)
        print(tag, truth_info[tag], flush=True)

        for res in res_list:
            fr = SH.fit_light_camera(sc.ctrl, M.key_dir(0, 0), res)
            light = SH.render_light_depth(sc.asset, sc.ctrl, fr, disp_map=sc.dm,
                                          g_px=16)
            for bias in biases:
                vis, hit = SH.query(frame, camq, light,
                                    SH.ShadowParams(const_bias_lsb=bias))
                ours = (np.asarray(vis) < 128) & region_lit
                row = {"camera": tag, "res": res, "bias_lsb": bias,
                       "pcf": SH.DEFAULT_PCF, "bilinear": SH.DEFAULT_BILINEAR,
                       "lexel_mm": fr.texel_q12 * 1000.0 / 4096.0,
                       "samples": int(light.stats.get("samples", 0))}
                for name, mask in regions.items():
                    if name == "disp_mm":
                        continue
                    reg = region_lit & mask
                    leak = truth & ~ours & reg
                    false = ours & ~truth & reg
                    row[name] = {
                        "px": int(reg.sum()),
                        "leak_px": int(leak.sum()),
                        "leak_frac": float(leak.sum()
                                           / max(int((truth & reg).sum()), 1)),
                        "false_px": int(false.sum()),
                        "false_frac": float(false.sum()
                                            / max(int((~truth & reg).sum()), 1)),
                    }
                rows.append(row)
                print(json.dumps({k: row[k] for k in
                                  ("camera", "res", "bias_lsb", "samples")}
                                 | {"leak_frac": row["all"]["leak_frac"],
                                    "false_frac": row["all"]["false_frac"]}),
                      flush=True)
                if tag == "upper" and res == 1024:
                    np.save(OUT / f"leak_ours_b{bias}.npy", ours)
                if tag in ("face", "skirt") and res == 1024 \
                        and bias == args.crop_bias:
                    np.save(OUT / f"leak_ours_{tag}.npy", ours)
                    np.save(OUT / f"leak_seam_{tag}.npy", regions["seam"])
            if tag == "upper":
                np.save(OUT / "leak_disp_upper.npy", regions["disp_mm"])
    (OUT / "leak.json").write_text(
        json.dumps({"truth": truth_info, "rows": rows}, indent=2),
        encoding="utf-8")

    # 两张特写三联：真值 | 我们 | 差异
    crops = {"bangs": ("face", (170, 20, 630, 330)),
             "sleeve": ("skirt", (60, 30, 760, 560))}
    for name, (tag, box) in crops.items():
        truth = np.load(OUT / f"leak_truth_{tag}.npy")
        ours = np.load(OUT / f"leak_ours_{tag}.npy")
        t = (truth[box[1]:box[3], box[0]:box[2]] * 255).astype(np.uint8)
        o = (ours[box[1]:box[3], box[0]:box[2]] * 255).astype(np.uint8)
        d = diff_image(truth, ours)[box[1]:box[3], box[0]:box[2]]
        panel([np.repeat(t[..., None], 3, 2), np.repeat(o[..., None], 3, 2), d],
              ["truth (4096, g=2)",
               f"SRU 1024 (bias {args.crop_bias}, {SH.DEFAULT_PCF}×{SH.DEFAULT_PCF} bilinear)",
               "red=leak blue=false"],
              IMAGES / f"m4_2_{name}.png",
              f"camera {tag}  crop {box}")
    print("wrote", OUT / "leak.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
