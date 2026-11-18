#!/usr/bin/env python
"""M4.2 补做 A：逐项定位「金模型阴影 vs 查看器阴影」重合度低的原因。

不是新的渲染路径，只做对照：

- 查看器端用 `?shadow=1&shadowvis=1`：纯白 Lambert、只留 key 光，分别渲
  `castShadow` 开/关两张（`..._0000.png` / `..._0000_lit.png`）。两张的比值
  （线性输出）就是**阴影可见性**，不再依赖「带阴影与不带阴影的画面差阈值 8」。
- 金模型端直接用 `shadow.query` 的 0..256 可见性。

逐项开关：光方向（查看器 `shadowtargety=0.9` 是上一轮的实际设置）、
N·L 接收面限制、常数/斜率偏移、normalBias、位移、80 m → 800 m 长焦距离。

  python scripts/m4_2_diag.py --viewer-dir tmp/m42/cap2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import m4_2_shadow as M  # noqa: E402
from sru import shadow as SH  # noqa: E402

OUT = REPO / "tmp" / "m42"


def load_rgb(directory: Path, name: str):
    p = Path(directory) / f"{name}_0000.png"
    return np.asarray(Image.open(p).convert("RGB")) if p.exists() else None


def viewer_visibility(directory: Path, name: str):
    """查看器阴影可见性（0..1）。None 表示缺图。

    key-only 白 Lambert 的 `castShadow` 开/关两张图之比 = 阴影项本身。
    `lit <= 8` 的像素没有足够信号，返回 NaN，统计时排除。
    """
    pa = Path(directory) / f"{name}_0000.png"
    pb = Path(directory) / f"{name}_0000_lit.png"
    if not pa.exists() or not pb.exists():
        return None
    aa = np.asarray(Image.open(pa).convert("RGB"), dtype=np.float64).mean(axis=2)
    bb = np.asarray(Image.open(pb).convert("RGB"), dtype=np.float64).mean(axis=2)
    out = np.full(aa.shape, np.nan)
    ok = bb > 8.0
    out[ok] = np.clip(aa[ok] / bb[ok], 0.0, 1.0)
    return out


def dir_for_target(y: float) -> np.ndarray:
    """查看器 DirectionalLight 的方向：normalize(position - target)。"""
    p = M.KEY_POS.copy()
    p[1] -= float(y)
    return p / np.linalg.norm(p)


def evaluate(sc: M.Scene, frame, camq, args, res, *, target_y=0.0, dir_y=0.0,
             disp=True, dist_m=80.0, bias=2, pcf=3, disp_normals="keep"):
    ctrl = sc.ctrl
    fr = SH.fit_light_camera(ctrl, dir_for_target(dir_y), res, dist_m=dist_m)
    light = SH.render_light_depth(
        sc.asset, ctrl, fr, disp_map=(sc.dm if disp else None), g_px=16,
        normal_after_disp=disp_normals)
    params = SH.ShadowParams(const_bias_lsb=bias, pcf=pcf)
    vis, _ = SH.query(frame, camq, light, params)
    vis = np.asarray(vis)
    return fr, light, vis


def metrics(a, b, region):
    """a/b 都是 bool 阴影掩码；只看 region 内。"""
    from scipy.ndimage import binary_erosion, distance_transform_edt
    a = a & region
    b = b & region
    inter = int((a & b).sum())
    union = int((a | b).sum())
    out = {"iou": (inter / union) if union else 1.0,
           "golden_px": int(a.sum()), "viewer_px": int(b.sum()),
           "area_ratio": float(a.sum() / max(int(b.sum()), 1))}
    ea = a & ~binary_erosion(a)
    eb = b & ~binary_erosion(b)
    if ea.any() and eb.any():
        d = distance_transform_edt(~eb)[ea]
        out["boundary_mean_px"] = float(d.mean())
        out["boundary_p95_px"] = float(np.percentile(d, 95))
    else:
        out["boundary_mean_px"] = 0.0
        out["boundary_p95_px"] = 0.0
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="M4.2 阴影重合度诊断")
    ap.add_argument("--viewer-dir", type=Path, default=OUT / "cap2")
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--size", type=int, nargs=2, default=(800, 600))
    args = ap.parse_args(argv)

    sc = M.Scene()
    cam = M.make_camera(M.CAMS["upper"], tuple(args.size))
    frame, camq = sc.camera_pass(cam)
    ndl = M.ndl_q8(frame, 0.0, 0.0)
    cov = np.asarray(frame.depth) != -1
    lit_region = cov & (ndl > 26)          # N·L > 0.1，真正受 key 光
    all_region = cov

    rows = []

    def add(tag, vis, vmask, note, region, extra=None):
        gmask = vis < 128
        row = {"tag": tag, "note": note, "region": region,
               "pmax": float(np.nanmax(vis)) if vis.size else 0.0}
        if vmask is None:
            row["iou"] = None
        else:
            row.update(metrics(gmask, vmask < 0.5, all_region if region == "all"
                               else lit_region))
            vv = np.asarray(vmask)
            row["viewer_lit_frac"] = float(np.nanmean(np.isfinite(vv)))
        if extra:
            row.update(extra)
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    # --- 1) 复现上一轮的「画面差阈值 8」度量（旧 capture，target y=0.9） -----
    old_c = load_rgb(args.viewer_dir.parent / "cap", "m42_shadow")
    old_off = load_rgb(args.viewer_dir.parent / "cap", "m42_shadow_off")
    if old_c is not None and old_off is not None:
        vm = M.diff_mask(old_c, old_off)
        fr = SH.fit_light_camera(sc.ctrl, dir_for_target(0.0), args.res)
        light = SH.render_light_depth(sc.asset, sc.ctrl, fr, disp_map=sc.dm,
                                      g_px=16)
        im = sc.images(frame, camq, light, 0.0, 0.0,
                       SH.ShadowParams(const_bias_lsb=2, pcf=3))
        gm = M.diff_mask(im["shadow"], im["no_shadow"])
        row = {"tag": "old_color_diff", "note": "上一轮度量：画面差>8，光向未对齐",
               "region": "all"}
        row.update(metrics(gm, vm, all_region))
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    # --- 2) 可见性度量 + 光向 / 偏移 / 位移 / 距离 --------------------------
    nb = {0.010: "m42v2_nb010", 0.003: "m42v2_nb003", 0.001: "m42v2_nb001"}
    cases = [
        ("vis_old_t09", "m42v2_t09", 0.9, 0.0, True, 80.0,
         "光向未对齐（查看器 target y=0.9）"),
        ("vis_t09_matched", "m42v2_t09", 0.9, 0.9, True, 80.0,
         "光向对齐到查看器旧 target"),
    ]
    for normal_bias, name in nb.items():
        cases.append((f"vis_nb{int(normal_bias * 1000):03d}", name, 0.0, 0.0,
                      True, 80.0, "光向对齐 target y=0；查看器 normalBias 对齐"))
    base = None
    for tag, name, ty, dy, disp, dist_m, note in cases:
        vmask = viewer_visibility(args.viewer_dir, name)
        fr, light, vis = evaluate(sc, frame, camq, args, args.res, target_y=ty,
                                  dir_y=dy, disp=disp, dist_m=dist_m)
        if tag == "vis_nb010":
            base = (vis, vmask)
        add(tag, vis, vmask, note, "all")
        add(tag + "_lit", vis, vmask, note + "；只统计 N·L>0.1", "lit")

    # 位移 / 法线 / 距离（都用 corrected 的 nb010 查看器图）
    vmask = viewer_visibility(args.viewer_dir, "m42v2_nb010")
    for tag, note, kw in [
        ("vis_nodisp", "光源通道不读位移", dict(disp=False)),
        ("vis_dispnorm", "光源通道用法线 = 位移后法线", dict(disp_normals="diff")),
        ("vis_dist800", "长焦距离 80 m → 800 m", dict(dist_m=800.0)),
        ("vis_bias4", "常数偏移 2 → 4 LSB", dict(bias=4)),
        ("vis_bias0", "常数偏移 2 → 0 LSB", dict(bias=0)),
        ("vis_bias2_noslope", "关斜率偏移", dict(bias=2, slope=False)),
    ]:
        if tag == "vis_bias2_noslope":
            params = SH.ShadowParams(const_bias_lsb=kw.pop("bias", 2), pcf=3,
                                     slope=False)
            fr = SH.fit_light_camera(sc.ctrl, dir_for_target(0.0), args.res)
            light = SH.render_light_depth(sc.asset, sc.ctrl, fr, disp_map=sc.dm,
                                          g_px=16)
            vis = np.asarray(SH.query(frame, camq, light, params)[0])
        else:
            fr, light, vis = evaluate(sc, frame, camq, args, args.res,
                                      target_y=0.0, dir_y=0.0, **kw)
        add(tag, vis, vmask, note, "all")
        add(tag + "_lit", vis, vmask, note + "；只统计 N·L>0.1", "lit")

    # 密度：512 / 2048（都用 corrected 查看器图）
    for res in (512, 2048):
        fr, light, vis = evaluate(sc, frame, camq, args, res, target_y=0.0,
                                  dir_y=0.0)
        add(f"vis_res{res}", vis, vmask, f"阴影图 res {res}", "lit")

    (OUT / "diag.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False),
                                   encoding="utf-8")
    print("wrote", OUT / "diag.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
