"""CLI wrapper: train or validate the conditional neural shader.

    python scripts/train_shader.py --config configs/neural_shader_smoke.yaml
    python scripts/train_shader.py --config configs/neural_shader_mingyue.yaml --check-data
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nru.train_shader import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
