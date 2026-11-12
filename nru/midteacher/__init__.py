"""B4.5 middle teacher: grey model -> whale-girl image-to-image translation.

This package is intentionally self-contained and does not touch the student
model/runtime.  Public entry points::

    from nru.midteacher import MidTeacherUNet, PairedFrameDataset, MidTeacherLoss

    python -m nru.midteacher.train --config configs/midteacher_overfit.yaml
"""

from __future__ import annotations

from .data import PairedFrameDataset, load_pair_caches, read_video_frames
from .losses import MidTeacherLoss, PerceptualLoss, face_weight_map
from .model import MidTeacherUNet, count_parameters

__all__ = [
    "MidTeacherUNet",
    "PairedFrameDataset",
    "MidTeacherLoss",
    "PerceptualLoss",
    "face_weight_map",
    "count_parameters",
    "load_pair_caches",
    "read_video_frames",
]
