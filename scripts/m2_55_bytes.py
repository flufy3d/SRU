#!/usr/bin/env python
"""M2.55：(2)「位移 / 颜色各用各的等级表」能省多少字节（只算数字，不改格式）。

资产现在三张图共用一张 `bake_level_log2`，所以 L = max(L_color, L_disp)。本脚本读
`SRU_INTRINSIC_DUMP` 导出的逐片数组（cap / lref / lcol / ldisp / final）+ 资产里的
常数片标记，按 format.write_sru 的存法算：

    共表（现状）：disp = 1 或 L²；color = 2 或 L²/2（BC1）；alpha = 0 或 L²
    各用各的：    disp 用 L_disp；color / alpha 用 L_color
                 另加一张等级表 = P 字节（第二张 U8 数组）

常数片标记沿用最终等级下的结果（不同等级下重算可能略有出入，这里只在注释里说明；
`L_color` 用的是平滑前的值，平滑（只升不降）会让它略高，所以这份估计偏乐观一点点）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sru.asset.format import read_sru  # noqa: E402


def bytes_now(asset):
    P = int(asset.num_patches)
    lv = (1 << np.asarray(asset.bake_level_log2, np.int64)).reshape(P)
    flags = np.asarray(asset.bake_flags, np.int64).reshape(P)
    mode = int(getattr(asset, "bake_color_mode", 0))
    L2 = lv * lv
    disp = int(np.where(flags & 1, 1, L2).sum())
    color = int(np.where(flags & 2, 2, (L2 // 2 if mode else 2 * L2)).sum())
    alpha = int(np.where(flags & 4, 0, L2).sum())
    return disp, color, alpha


def bytes_split(asset, lcol, ldisp):
    P = int(asset.num_patches)
    flags = np.asarray(asset.bake_flags, np.int64).reshape(P)
    mode = int(getattr(asset, "bake_color_mode", 0))
    c2 = np.asarray(lcol, np.int64) ** 2
    d2 = np.asarray(ldisp, np.int64) ** 2
    disp = int(np.where(flags & 1, 1, d2).sum())
    color = int(np.where(flags & 2, 2, (c2 // 2 if mode else 2 * c2)).sum())
    alpha = int(np.where(flags & 4, 0, c2).sum())
    return disp, color, alpha, P          # 最后一项是第二张等级表


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset", type=Path, required=True)
    ap.add_argument("--dump", type=Path, required=True)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    tag = a.tag or a.asset.stem
    asset = read_sru(a.asset)
    d = np.load(a.dump)
    lcol, ldisp, final = d["lcol"], d["ldisp"], d["final"]
    dn, cn, an = bytes_now(asset)
    ds, cs, as_, ltab = bytes_split(asset, lcol, ldisp)
    now = dn + cn + an
    split = ds + cs + as_ + ltab
    out = {
        "tag": tag, "asset": str(a.asset), "patches": int(asset.num_patches),
        "shared_table": {"disp": dn, "color": cn, "alpha": an, "total": now},
        "separate_tables": {"disp": ds, "color": cs, "alpha": as_,
                            "level_table_extra": ltab, "total": split},
        "saving_bytes": now - split,
        "saving_pct": 100.0 * (now - split) / max(now, 1),
        "file_bytes_now": int(a.asset.stat().st_size),
        "file_bytes_if_separate_est": int(a.asset.stat().st_size) - (now - split),
        "note": ("L_color 用平滑前的 lcol；常数片标记沿用最终等级下的结果，"
                 "因此是偏乐观的估计（真实值会略大几万字节）。"),
        "level_hist_final": {int(k): int(v) for k, v in zip(*np.unique(final,
                                                                    return_counts=True))},
        "level_hist_color": {int(k): int(v) for k, v in zip(*np.unique(lcol,
                                                                     return_counts=True))},
        "level_hist_disp": {int(k): int(v) for k, v in zip(*np.unique(ldisp,
                                                                    return_counts=True))},
    }
    print(json.dumps(out, indent=1, ensure_ascii=False))
    p = a.out or (REPO / "tmp" / f"m255_bytes_{tag}.json")
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("saved", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
