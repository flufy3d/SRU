"""CLI wrapper for W5 character-asset training.

See :mod:`nru.assets.train_asset` and ``configs/asset_mingyue.yaml``::

    .venv/Scripts/python.exe scripts/train_asset.py \
        --config configs/asset_mingyue.yaml

    # full-student control (all parameters trainable)
    .venv/Scripts/python.exe scripts/train_asset.py \
        --config configs/asset_mingyue.yaml --mode full \
        --run-dir runs/b5_asset_mingyue_full
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nru.assets.train_asset import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
