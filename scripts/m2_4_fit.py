#!/usr/bin/env python
"""M2.4 一键拟合：控制笼 -> 面片模板 -> 最小二乘 -> 双向误差。

  python scripts/m2_4_fit.py --budget 5000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sru.asset.fit import run_fit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=5000)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--iterations", type=int, default=4)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    run_fit(a.budget, n_samples=a.samples, iterations=a.iterations, verbose=not a.quiet)


if __name__ == "__main__":
    main()
