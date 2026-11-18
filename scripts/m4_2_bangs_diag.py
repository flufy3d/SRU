#!/usr/bin/env python
"""M4.2 收尾 A：查清「刘海影子边缘一排锯齿状缺口」的来源（因素表）。

在脸部机位的一块裁剪上，每次只改一个量，其余保持默认，和**同源真值**
（4096² / g=2 / bias 8 / 1 点，由 `scripts/m4_2_leak.py` 生成并缓存）比：

  1. 阴影图分辨率 512²/1024²/2048²/4096²
  2. 光源通道切分 g = 16/8/4/2
  3. 常数偏移 2/4/8/16/32 LSB，斜率偏移开/关
  4. 滤波 1 点 / 2×2 / 3×3 / 5×5（整数纹素）与 2×2 双线性（新默认）
  5. 光源通道带 / 不带位移
  6. 光源通道缝合开 / 关
  7. 遮挡物覆盖：1024²/g=16 与 1024²/g=2 的光源深度覆盖掩码逐纹素比

齿宽 / 齿深：取「我们」与真值掩码的异或区域，按连通域求内切厚度
（2× 最大距离变换 = 齿深）和 面积/齿深（平均齿宽），只统计皮肤像素。

  .venv/Scripts/python.exe scripts/m4_2_bangs_diag.py
  # 输出 tmp/m42/bangs_diag.json，tmp/m42/bangs/<tag>.png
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

import m4_2_shadow as M  # noqa: E402
from sru import golden  # noqa: E402
from sru import shadow as SH  # noqa: E402

OUT = REPO / "tmp" / "m42"
SUB = OUT / "bangs"
BOX = (170, 20, 630, 330)          # face 机位上的刘海/额头裁剪


class Diag:
    def __init__(self, camera="face", box=BOX, truth=None):
        self.sc = M.Scene()
        self.cam = M.make_camera(M.CAMS[camera], (800, 600))
        self.frame, self.camq = self.sc.camera_pass(self.cam)
        self.box = box
        self.truth_path = Path(truth or (OUT / f"leak_truth_{camera}.npy"))
        self.truth = np.load(self.truth_path)
        ndl = M.ndl_q8(self.frame, 0.0, 0.0)
        self.lit = (np.asarray(self.frame.depth) != -1) & (ndl > 26)
        d = golden.unpack_gbuffer(np.asarray(self.frame.gbuffer))
        pid = np.asarray(d["patch_id"], dtype=np.int64)
        pm = np.asarray(self.sc.asset.patch_material, dtype=np.int64)
        mat = pm[np.clip(pid, 0, len(pm) - 1)]
        self.skin = np.zeros(pid.shape, dtype=bool)
        for i, m in enumerate(self.sc.asset.materials):
            if str(m.get("shade_class", "")) == "skin":
                self.skin |= mat == i
        self._lights = {}

    def light(self, res=1024, g=16, chord=None, disp=True, stitch=True):
        key = (res, g, chord, disp, stitch)
        if key not in self._lights:
            fr = SH.fit_light_camera(self.sc.ctrl, M.key_dir(0, 0), res)
            t0 = time.time()
            light = SH.render_light_depth(
                self.sc.asset, self.sc.ctrl, fr,
                disp_map=(self.sc.dm if disp else None), g_px=g,
                chord_px=chord, stitch=stitch)
            light.stats["wall_s"] = round(time.time() - t0, 2)
            self._lights[key] = light
        return self._lights[key]

    def mask(self, light, bias=SH.DEFAULT_CONST_BIAS_LSB, pcf=SH.DEFAULT_PCF,
             bilinear=SH.DEFAULT_BILINEAR, slope=True):
        params = SH.ShadowParams(const_bias_lsb=bias, slope=slope, pcf=pcf,
                                 bilinear=bilinear)
        vis = np.asarray(SH.query(self.frame, self.camq, light, params)[0])
        return (vis < 128) & self.lit

    def row(self, tag, light, *, disp=True, stitch=True, **kw):
        from scipy.ndimage import distance_transform_edt, label

        ours = self.mask(light, **kw)
        x0, y0, x1, y1 = self.box
        t = self.truth[y0:y1, x0:x1]
        o = ours[y0:y1, x0:x1]
        sk = self.skin[y0:y1, x0:x1]
        row = {
            "tag": tag,
            "res": int(light.frustum.res),
            "texel_mm": round(light.frustum.texel_q12 * 1000.0 / 4096.0, 3),
            "g": light.stats.get("shadow_g_px"),
            "chord_px": (light.stats.get("shadow_chord_px_x100") or 0) / 100.0,
            "samples": int(light.stats.get("samples", 0)),
            "disp": bool(disp),
            "stitch": bool(stitch),
            "bias": int(kw.get("bias", SH.DEFAULT_CONST_BIAS_LSB)),
            "pcf": int(kw.get("pcf", SH.DEFAULT_PCF)),
            "bilinear": bool(kw.get("bilinear", SH.DEFAULT_BILINEAR)),
            "slope": bool(kw.get("slope", True)),
            "diff_px": int((t != o).sum()),
            "diff_skin_px": int(((t != o) & sk).sum()),
            "leak_skin_px": int((t & ~o & sk).sum()),
            "false_skin_px": int((o & ~t & sk).sum()),
        }
        for name, m in (("leak", t & ~o & sk), ("false", o & ~t & sk)):
            lab, n = label(m, structure=np.ones((3, 3)))
            widths, depths = [], []
            for i in range(1, n + 1):
                c = lab == i
                area = int(c.sum())
                if area < 4:
                    continue
                dep = 2.0 * float(distance_transform_edt(c).max())
                widths.append(area / dep)
                depths.append(dep)
            row[name] = {"n": len(widths),
                         "w_px": round(float(np.median(widths)), 1) if widths else 0.0,
                         "d_px": round(float(np.median(depths)), 1) if depths else 0.0,
                         "d90_px": round(float(np.percentile(depths, 90)), 1)
                         if depths else 0.0}
        SUB.mkdir(parents=True, exist_ok=True)
        safe = tag.replace(" ", "_").replace("/", "_")
        Image.fromarray(((ours & self.skin)[y0:y1, x0:x1] * 255)
                        .astype(np.uint8)).save(SUB / f"{safe}.png")
        print(json.dumps(row, ensure_ascii=False), flush=True)
        return row

    # ---- 覆盖掩码（第 7 项） --------------------------------------------------
    def coverage(self):
        a = self.light(1024, 16)
        b = self.light(1024, 2)
        t = self.light(4096, 2)
        da = np.asarray(a.depth) != 0xFFFF
        db = np.asarray(b.depth) != 0xFFFF
        dt = np.asarray(t.depth) != 0xFFFF
        # 4096 -> 1024：每个 4×4 块里有没有几何
        dt4 = dt.reshape(1024, 4, 1024, 4).any(axis=(1, 3))
        out = {
            "covered_1024_g16": int(da.sum()),
            "covered_1024_g2": int(db.sum()),
            "covered_4096_g2_block_any": int(dt4.sum()),
            "g16_vs_g2_diff": int((da != db).sum()),
            "g16_missing_vs_truth_blocks": int((dt4 & ~da).sum()),
            "g16_extra_vs_truth_blocks": int((da & ~dt4).sum()),
            "g2_missing_vs_truth_blocks": int((dt4 & ~db).sum()),
            "delta_depth_lsb_p95": float(np.percentile(
                np.abs(np.asarray(a.depth, np.int64) - np.asarray(b.depth, np.int64))[
                    da & db], 95)),
        }
        print(json.dumps(out), flush=True)
        # 无线框覆盖图：光源深度 + 面片边界
        fr = SH.fit_light_camera(self.sc.ctrl, M.key_dir(0, 0), 1024)
        from sru.asset.render import render_kwargs
        from sru import quantize
        frame = golden.render_stencil(
            self.sc.ctrl, self.sc.asset.patch_neighbors,
            self.sc.asset.patch_row_template, self.sc.asset.patch_row_local,
            self.sc.asset.stencil_weights, fr.cam,
            stencil_frac_bits=int(self.sc.asset.stencil_frac_bits),
            double_sided=np.asarray(self.sc.asset.patch_double_sided),
            flip=np.asarray(self.sc.asset.patch_flip), visibility="microquad",
            g_px=16, **render_kwargs(self.sc.asset, disp_map=self.sc.dm))
        d = np.asarray(frame.depth, np.int64)
        z = np.where(d < 0, 1.0, (d - d[d >= 0].min()) /
                    max(float(d.max() - d[d >= 0].min()), 1.0))
        img = np.stack([(255 * (1.0 - z))] * 3, -1).astype(np.uint8)
        pid = np.asarray(frame.patch_id, np.int64)
        pe = np.zeros(pid.shape, bool)
        pe[:, 1:] |= pid[:, 1:] != pid[:, :-1]
        pe[1:, :] |= pid[1:, :] != pid[:-1, :]
        img[pe] = [255, 40, 40]
        Image.fromarray(img).save(SUB / "light_wire.png")
        return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="M4.2 刘海锯齿因素表")
    ap.add_argument("--camera", default="face")
    ap.add_argument("--truth", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=OUT / "bangs_diag.json")
    args = ap.parse_args(argv)
    dg = Diag(args.camera, truth=args.truth)
    rows = []
    # 1) 分辨率
    for res in (512, 1024, 2048, 4096):
        rows.append(dg.row(f"res{res}", dg.light(res=res, g=16)))
    # 2) 光源切分
    for g in (16, 8, 4, 2):
        rows.append(dg.row(f"g{g}", dg.light(res=1024, g=g)))
    # 3) 偏移 × 斜率
    for bias in (2, 4, 8, 16, 32):
        rows.append(dg.row(f"bias{bias}", dg.light(res=1024, g=16), bias=bias))
        rows.append(dg.row(f"bias{bias}_noslope", dg.light(res=1024, g=16),
                           bias=bias, slope=False))
    # 4) 滤波
    light = dg.light(res=1024, g=16)
    rows.append(dg.row("pcf1", light, pcf=1, bilinear=False))
    rows.append(dg.row("pcf2_nearest", light, pcf=2, bilinear=False))
    rows.append(dg.row("pcf3_nearest", light, pcf=3, bilinear=False))
    rows.append(dg.row("pcf5_nearest", light, pcf=5, bilinear=False))
    rows.append(dg.row("bilinear2", light, pcf=2, bilinear=True))
    # 5) 位移
    rows.append(dg.row("disp_off", dg.light(res=1024, g=16, disp=False),
                       disp=False))
    # 6) 缝合
    rows.append(dg.row("stitch_off", dg.light(res=1024, g=16, stitch=False),
                       stitch=False))
    # 7) 覆盖掩码
    cov = dg.coverage()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"rows": rows, "coverage": cov},
                                   indent=2, ensure_ascii=False),
                        encoding="utf-8")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
