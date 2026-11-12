"""W2: single-frame face crop -> 18D Motion State regressor.

The package is a standalone companion to the W1 MediaPipe baseline.  Heavy
dependencies (torch/torchvision) are only imported by :mod:`model` and
:mod:`train`; :mod:`h3` stays numpy/PIL-only so its face-box detection helper
can run in the isolated ``tmp/labels_env`` interpreter that has MediaPipe.
"""

from __future__ import annotations

__all__ = ["dataset", "model", "train", "eval", "h3"]
