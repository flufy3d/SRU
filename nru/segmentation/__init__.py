"""Automatic part segmentation for the NRU Base Family (parts-v1).

This package deliberately contains **no manual masks and no manual-mask
loading**.  The only inputs are RGB frames, automatically generated foreground
masks (anime-seg / MediaPipe selfie consensus), and automatically detected face
boxes (YuNet).  Human inspection is limited to contact sheets.
"""

from .config import SegmentConfig
from .pipeline import discover_clips, segment_all, segment_clip

__all__ = ["SegmentConfig", "discover_clips", "segment_all", "segment_clip"]
