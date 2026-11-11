"""Bulk-render variant of blender/render_clip.py with fast PNG output.

The canonical renderer re-encodes every PNG at zlib level 9 to strip
non-deterministic metadata.  That costs ~0.13 s/frame, which dominates a
77k-frame corpus.  For bulk data generation we skip it; the audit still checks
every pixel and content hash, and a separate reproducibility test can compare
decoded pixels.

Usage is identical to blender/render_clip.py.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLENDER_DIR = ROOT / "blender"
sys.path.insert(0, str(BLENDER_DIR))

import nru_blender as nb  # noqa: E402

nb.canonicalize_png = lambda path: None  # type: ignore[assignment]

if __name__ == "__main__":
    runpy.run_path(str(BLENDER_DIR / "render_clip.py"), run_name="__main__")
