#!/usr/bin/env python
"""M2.45：用修好的共享边位移（cap_mode=patch）跑 M2.42 的比例—误差曲线。

不修改 `scripts/m2_42_rd.py`：只在进程内把 `bake.DISP_CAP_MODE` 设为 "patch"
（M2.43 的每片上限规则），再调它的 main()。输出到 tmp/rd45/，不覆盖 tmp/rd、tmp/rd44。

  python scripts/m2_45_sweep.py --parts 身体皮肤 头发-主发块 脸皮 衣服-上身 衣服-裙摆 \
      --ratios 1.0 0.9 0.8 0.7 0.5 0.35
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from sru.asset import bake as bakemod  # noqa: E402

bakemod.DISP_CAP_MODE = "patch"

import argparse  # noqa: E402

import m2_42_rd as RD  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description="M2.45 修后共享边位移的比例扫描")
    ap.add_argument("--parts", nargs="+", required=True)
    ap.add_argument("--ratios", nargs="+", default=["1.0", "0.9", "0.8", "0.7", "0.5", "0.35"])
    ap.add_argument("--out-root", default=str(REPO / "tmp" / "rd45"))
    ap.add_argument("--backend", default="cuda")
    a = ap.parse_args(argv)
    return RD.main(["--parts", *a.parts, "--ratios", *a.ratios,
                    "--disp-mode", "shared", "--out-root", a.out_root,
                    "--backend", a.backend, "--no-quadsimp-1"])


if __name__ == "__main__":
    raise SystemExit(main())
