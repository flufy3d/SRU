"""Thin wrapper so the phase-B plan's ``scripts/export_onnx.py`` path works."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nru.deploy.export_onnx import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
