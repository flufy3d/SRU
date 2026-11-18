#!/usr/bin/env python
"""M4.1：body_twist 相邻帧的着色稳定性（有没有闪烁块）。

  python scripts/m4_1_motion_stats.py --frames 8 20 32 44

对相邻两帧，在同一材质号、两帧都覆盖的像素上比较「着色倍率」
`Y(shade) / Y(flat)`（flat 是烘焙底色，等价于不光照；倍率只反映光照）。
再按 4×4 块比较块均值，给出块级跳变——闪烁块会在块级跳变上表现出来。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]


def luma(img: np.ndarray) -> np.ndarray:
    x = img.astype(np.float64)
    return 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]


def ratio(tag: str, tmp: Path):
    sh = np.asarray(Image.open(tmp / f"{tag}_shade.png").convert("RGB"))
    fl = np.asarray(Image.open(tmp / f"{tag}_flat.png").convert("RGB"))
    mat = np.load(tmp / f"{tag}_mat.npy")
    return luma(sh) / np.maximum(luma(fl), 1.0), mat


def block_mean(x: np.ndarray, mask: np.ndarray, b: int = 4):
    h, w = x.shape
    hb, wb = h // b, w // b
    x = x[:hb * b, :wb * b].reshape(hb, b, wb, b)
    m = mask[:hb * b, :wb * b].reshape(hb, b, wb, b)
    s = (x * m).sum(axis=(1, 3))
    n = m.sum(axis=(1, 3))
    return np.where(n > 0, s / np.maximum(n, 1), np.nan)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="M4.1 运动帧着色稳定性")
    ap.add_argument("--tmp", type=Path, default=REPO / "tmp" / "m41")
    ap.add_argument("--frames", type=int, nargs="+", default=[8, 20, 32, 44])
    ap.add_argument("--out", type=Path, default=REPO / "tmp" / "m41" / "motion_stats.json")
    args = ap.parse_args(argv)
    data = {f: ratio(f"body_twist_{f:04d}", args.tmp) for f in args.frames}
    rows = []
    for a, b in zip(args.frames, args.frames[1:]):
        ra, ma = data[a]
        rb, mb = data[b]
        common = (ma >= 0) & (mb >= 0) & (ma == mb)
        # 两帧同一材质号且都覆盖；ratio 差
        d = np.abs(rb - ra)[common]
        blocks_a = block_mean(ra, common)
        blocks_b = block_mean(rb, common)
        bl = np.abs(blocks_b - blocks_a)
        bl = bl[np.isfinite(bl)]
        rows.append({
            "pair": [a, b],
            "pixels": int(common.sum()),
            "ratio_mean": round(float(d.mean()), 5),
            "ratio_p99": round(float(np.percentile(d, 99)), 5),
            "ratio_max": round(float(d.max()), 5),
            "ratio_px_gt_0_10": int((d > 0.10).sum()),
            "block4_mean": round(float(bl.mean()), 5),
            "block4_p99": round(float(np.percentile(bl, 99)), 5),
            "block4_max": round(float(bl.max()), 5),
        })
        per = {}
        for m in sorted(set(np.unique(ma[common]).tolist())):
            sel = common & (ma == m)
            if int(sel.sum()) < 200:
                continue
            dd = np.abs(rb - ra)[sel]
            per[str(m)] = {"pixels": int(sel.sum()),
                           "ratio_mean": round(float(dd.mean()), 4),
                           "ratio_p99": round(float(np.percentile(dd, 99)), 4)}
        rows[-1]["per_material"] = per
    # 单帧的局部高频残差：ratio - median3x3(ratio)。平滑的着色（法线连续变化）
    # 残差小；闪烁块会在这里留下孤立的大残差。
    from scipy.ndimage import binary_erosion, median_filter
    hf = []
    high_maps = []
    for f in args.frames:
        r, m = data[f]
        med = median_filter(np.where(m >= 0, r, 0.0), size=3, mode="nearest")
        res_all = np.abs(r - med)
        # 只看同类材质的内部像素：3×3 邻域里材质号相同且覆盖，排除材质边界
        # 和轮廓（那些地方 median 跨了不同的表面，不是闪烁块）。
        interior = np.zeros_like(m, dtype=bool)
        for mi in np.unique(m[m >= 0]):
            interior |= binary_erosion(m == mi, structure=np.ones((3, 3)))
        interior &= (m >= 0)
        res = res_all[interior]
        high_maps.append((res_all > 0.10) & interior)
        hf.append({"frame": f, "pixels": int(res.size),
                   "hf_mean": round(float(res.mean()), 5),
                   "hf_p99": round(float(np.percentile(res, 99)), 5),
                   "hf_max": round(float(res.max()), 5),
                   "hf_px_gt_0_10": int((res > 0.10).sum()),
                   "all_pixels": int((m >= 0).sum())})
    hm = np.stack(high_maps, axis=0)
    persistent = int((hm.sum(axis=0) >= 3).sum())
    single = int((hm.sum(axis=0) == 1).sum())
    out = {"frames": args.frames, "pairs": rows, "local_residual": hf,
           "hf_temporal": {"pixels_high_ge3_frames": persistent,
                           "pixels_high_exactly1_frame": single,
                           "note": "高频残差 >0.10 的像素里，连续 ≥3 帧都高的算几何"
                                   "（发丝/材质内部边缘），只有 1 帧高的才可能是闪烁"}}
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    for r in rows:
        print(f"{r['pair']} px {r['pixels']:7d} ratio mean {r['ratio_mean']:.4f} "
              f"p99 {r['ratio_p99']:.4f} max {r['ratio_max']:.4f} "
              f">0.10 {r['ratio_px_gt_0_10']:5d} block4 p99 {r['block4_p99']:.4f} "
              f"max {r['block4_max']:.4f}")
    for h in hf:
        print(f"frame {h['frame']:4d} local hf mean {h['hf_mean']:.4f} "
              f"p99 {h['hf_p99']:.4f} max {h['hf_max']:.4f} >0.10 {h['hf_px_gt_0_10']}")
    print("hf temporal: >=3 frames", persistent, " exactly 1 frame", single)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
