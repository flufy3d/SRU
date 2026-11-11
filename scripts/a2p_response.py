"""A2+ per-dimension response tool (thin wrapper around ``nru.response``).

    python scripts/a2p_response.py --checkpoint runs/a2p_512_base/best.pth \
        --sweep data/sweep512 --out runs/a2p_512_base/response
    python scripts/a2p_response.py --checkpoint runs/train_256_final/best.pth \
        --face-box 0.33,0.22,0.67,0.62 --out tmp/response_256
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nru.response import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
