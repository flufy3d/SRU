"""Wrapper: extract Motion State v0 labels with MediaPipe (W1 baseline).

Run with the isolated labels environment so the training venv is untouched:

    tmp/labels_env/Scripts/python.exe scripts/label_extract.py \
        --input data/teacher/b2/runs/b2_expression/b2_expression_0.mp4 \
        --out-dir runs/labels_baseline/clips
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nru.labels.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
