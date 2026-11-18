#!/usr/bin/env python
"""M2.57-E 变形检查：只动控制点，面片之间不裂。

Spot 没有骨骼，这里给控制笼加一个解析变形：沿身体长轴（z）把前半身弯 30°
（每点绕平行于 x 的轴旋转，角度随 z 线性变化）。然后：

  - 用同一相机渲染静止/变形两帧（带位移和贴图），存 tmp/spot/deform_*.png；
  - 用 `scripts/m2_47_deform.py::seam_dev` 的口径数跨面片公共边上的缝合配对点
    不一致数（Q4 屏幕坐标与 Q16 深度）。

    python scripts/m2_57_deform.py --asset tmp/spot/spot_600.sru --degrees 30
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sru import golden, quantize  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402

import m2_47_deform as D47  # noqa: E402
import m2_57_eval as V  # noqa: E402


def bend_control_points(ctrl_float, degrees=30.0, axis="z"):
    """沿 z 把 -z 端（头部）弯起 degrees 度；每点绕平行 x 的轴旋转。"""
    c = np.asarray(ctrl_float, np.float64).copy()
    z = c[:, 2]
    lo, hi = float(z.min()), float(z.max())
    t = (hi - z) / max(hi - lo, 1e-12)          # 头（-z）为 1，尾为 0
    ang = np.radians(float(degrees)) * t
    y0 = 0.5 * (float(c[:, 1].min()) + float(c[:, 1].max()))
    z0 = lo
    dy = c[:, 1] - y0
    dz = c[:, 2] - z0
    c[:, 1] = y0 + dy * np.cos(ang) - dz * np.sin(ang)
    c[:, 2] = z0 + dy * np.sin(ang) + dz * np.cos(ang)
    return c


def main(argv=None):
    ap = argparse.ArgumentParser(description="M2.57 变形不裂检查")
    ap.add_argument("--asset", default="tmp/spot/spot_600.sru")
    ap.add_argument("--degrees", type=float, default=30.0)
    ap.add_argument("--out-dir", type=Path, default=REPO / "tmp" / "spot")
    ap.add_argument("--size", type=int, default=512)
    a = ap.parse_args(argv)

    asset = read_sru(a.asset)
    obj, units, uvtex = V.scene()
    maps = V.maps_of(asset)
    ctrl0 = np.asarray(asset.control_points, np.float64) / float(1 << asset.ctrl_frac_bits)
    ctrl1 = bend_control_points(ctrl0, a.degrees)
    moved = np.linalg.norm(ctrl1 - ctrl0, axis=1)
    ctrl1_q = np.rint(ctrl1 * float(1 << asset.ctrl_frac_bits)).astype(np.int64)

    cam = V.named_view(obj, "side", size=a.size)["cam"]
    cq = quantize.quantize_camera(cam, rate=1.0)
    dm, cm, am = maps
    out = {"asset": str(a.asset), "degrees": float(a.degrees),
           "control_points": int(ctrl0.shape[0]),
           "moved_max_mm": float(moved.max() * 1000.0),
           "moved_median_mm": float(np.median(moved) * 1000.0)}

    # 静止 / 变形两帧
    imgs = {}
    for tag, q in (("rest", ctrl0), ("bent", ctrl1)):
        asset.control_points = np.rint(q * float(1 << asset.ctrl_frac_bits)).astype(np.int64)
        fr = V.render(asset, cam, maps=maps, disp=True)
        rgb, keep = golden.deferred_color(fr, color_map=cm, ambient=255, diffuse=0)
        img = np.full((cam.height, cam.width, 3), 235, np.uint8)
        img[np.asarray(keep, bool)] = np.asarray(rgb, np.uint8)[np.asarray(keep, bool)]
        imgs[tag] = img
        out[f"{tag}_covered_px"] = int((np.asarray(fr.depth) != -1).sum())
        # 缝合口径：跨面片公共边的配对点
        asset.control_points = np.rint(q * float(1 << asset.ctrl_frac_bits)).astype(np.int64)
        out[f"{tag}_seam"] = D47.seam_dev(asset, cq, dm)

    asset.control_points = ctrl1_q
    a.out_dir.mkdir(parents=True, exist_ok=True)
    # 两帧并排
    gap = 8
    canvas = np.full((cam.height, cam.width * 2 + gap, 3), 255, np.uint8)
    canvas[:, :cam.width] = imgs["rest"]
    canvas[:, cam.width + gap:] = imgs["bent"]
    from PIL import Image, ImageDraw
    pil = Image.fromarray(canvas)
    d = ImageDraw.Draw(pil)
    d.text((6, 6), f"rest  (seam cross-patch mismatches: "
                    f"{out['rest_seam'].get('cross_patch_xy_dev_nonzero', -1)} / "
                    f"{out['rest_seam'].get('cross_patch_pairs', -1)})", fill=(20, 20, 20))
    d.text((cam.width + gap + 6, 6),
           f"bent {a.degrees:g} deg  (mismatches: "
           f"{out['bent_seam'].get('cross_patch_xy_dev_nonzero', -1)} / "
           f"{out['bent_seam'].get('cross_patch_pairs', -1)})", fill=(20, 20, 20))
    p = a.out_dir / "deform_bend.png"
    pil.save(p)
    out["image"] = str(p)
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
