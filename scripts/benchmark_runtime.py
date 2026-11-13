"""Thin wrapper for the phase-B plan's ``scripts/benchmark_runtime.py`` path.

Delegates to :mod:`nru.deploy.bench_mesh` (rasterizer at 256/512, batch 1).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nru.deploy.bench_mesh import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
