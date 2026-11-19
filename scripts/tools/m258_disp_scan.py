#!/usr/bin/env python
"""M2.58 B：用一份 intrinsic 编译导出的 16×16 试点场离线扫位移阈值。

    SRU_INTRINSIC_DUMP=tmp/m258_g1.npz python -m sru.asset.compile ... --level-rule intrinsic
    python tmp/m258_disp_scan.py --dump tmp/m258_g1.npz --asset tmp/m258_g1.sru

对给定的若干 (max_mm, rms_mm) 组，用与 `bake._intrinsic_levels` 完全相同的
`levels.disp_content_level` 重算 Ldisp，给出等级直方图与位移字节估算（用资产里的
常数片标记；Ld 变了以后常数标记可能略有出入，只用于选阈值）。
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
from sru.asset.levels import disp_content_level  # noqa: E402

GROUPS = {
    "g1_0.02": (0.02, 0.006),
    "g2_0.05": (0.05, 0.015),
    "g3_0.10": (0.10, 0.030),
    "g4_0.02_rms0.02": (0.02, 0.020),
    "g5_0.05_rms0.05": (0.05, 0.050),
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", type=Path, required=True)
    ap.add_argument("--asset", type=Path, default=None)
    ap.add_argument("--quantile", type=float, default=95.0)
    ap.add_argument("--max-factor", type=float, default=4.0)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    d = np.load(a.dump)
    dm = np.asarray(d["d16_mm"], np.float64)          # (P,16,16) mm，已填充
    P = dm.shape[0]
    flags = None
    if a.asset is not None:
        asset = read_sru(a.asset)
        flags = np.asarray(asset.bake_flags, np.int64).reshape(-1)
        assert flags.size == P
    out = {"dump": str(a.dump), "patches": int(P),
           "quantile": a.quantile, "max_factor": a.max_factor, "groups": {}}
    for name, (mx, rms) in GROUPS.items():
        lv = np.array([disp_content_level(dm[p], mx, rms, max_level=16,
                                          quantile=a.quantile,
                                          max_factor=a.max_factor)
                       for p in range(P)], np.int64)
        hist = {int(k): int(v) for k, v in zip(*np.unique(lv, return_counts=True))}
        disp_bytes = None
        if flags is not None:
            L2 = lv * lv
            disp_bytes = int(np.where(flags & 1, 1, L2).sum())
        out["groups"][name] = {"max_mm": mx, "rms_mm": rms, "hist": hist,
                               "disp_bytes": disp_bytes,
                               "mean_level": float(lv.mean())}
    print(json.dumps(out, indent=1, ensure_ascii=False))
    p = a.out or (a.dump.with_name(a.dump.stem + "_scan.json"))
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("saved", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
