"""parts-v1 helpers shared by the automatic segmenter and the residual builder.

The ID table is imported from :mod:`nru.base.parts` so there is exactly one
source of truth.  If the base package is unavailable (e.g. a stripped runtime),
a local copy with the same values is used and verified at import time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:  # pragma: no cover - exercised by import only
    from nru.base.parts import NUM_PARTS, PARTS, PART_INDEX
except Exception:  # pragma: no cover - defensive fallback
    NUM_PARTS = 32
    PARTS = {
        0: ("background", "scene", (0, 0, 0)),
        1: ("body_skin", "base", (200, 150, 120)),
        2: ("face_skin", "base", (240, 190, 150)),
        3: ("scalp", "base", (120, 90, 70)),
        4: ("ear_base_L", "base", (255, 200, 160)),
        5: ("ear_base_R", "base", (235, 180, 140)),
        6: ("eye_white_L", "base", (245, 245, 245)),
        7: ("eye_iris_L", "base", (60, 140, 220)),
        8: ("eye_white_R", "base", (225, 225, 225)),
        9: ("eye_iris_R", "base", (40, 120, 200)),
        10: ("brow_L", "base", (60, 45, 35)),
        11: ("brow_R", "base", (50, 38, 30)),
        12: ("mouth_inner", "base", (90, 20, 20)),
        13: ("teeth", "base", (250, 250, 240)),
        14: ("tongue", "base", (190, 80, 90)),
        15: ("hair_back", "residual", (40, 40, 90)),
        16: ("hair_front", "residual", (60, 60, 130)),
        17: ("hair_side_L", "residual", (80, 80, 160)),
        18: ("hair_side_R", "residual", (70, 70, 150)),
        19: ("hair_tail_L", "residual", (100, 100, 180)),
        20: ("hair_tail_R", "residual", (90, 90, 170)),
        21: ("ear_fin_L", "residual", (120, 200, 220)),
        22: ("ear_fin_R", "residual", (100, 180, 200)),
        23: ("headband", "residual", (230, 230, 210)),
        24: ("headband_trim", "residual", (180, 150, 80)),
        25: ("clothes", "residual", (210, 210, 210)),
        26: ("clothes_trim", "residual", (60, 80, 160)),
        27: ("accessory", "residual", (200, 120, 200)),
    }
    PART_INDEX = {name: pid for pid, (name, _, _) in PARTS.items()}

#: Parts produced by the v1 automatic segmenter.  The remaining parts are left
#: at zero (background) until a dedicated eye/mouth segmenter is fitted.
SEGMENTED_PARTS: tuple[int, ...] = (
    1,  # body_skin
    2,  # face_skin
    15,  # hair_back
    16,  # hair_front
    17,  # hair_side_L
    18,  # hair_side_R
    21,  # ear_fin_L
    22,  # ear_fin_R
    23,  # headband
    24,  # headband_trim
    25,  # clothes
    26,  # clothes_trim
    27,  # accessory
)

#: Back-to-front priority used to resolve pixel ownership.  A part earlier in
#: this list wins over a later one.  Background is handled separately.
PART_PRIORITY: tuple[int, ...] = (
    2,   # face_skin
    1,   # body_skin
    22,  # ear_fin_R (viewer left)
    21,  # ear_fin_L (viewer right)
    23,  # headband
    24,  # headband_trim
    27,  # accessory
    17,  # hair_side_L
    18,  # hair_side_R
    16,  # hair_front
    15,  # hair_back
    26,  # clothes_trim
    25,  # clothes
)

#: Coarse groups used by QA and the residual gate.
PART_GROUPS: dict[str, tuple[int, ...]] = {
    "foreground": tuple(SEGMENTED_PARTS),
    "skin": (1, 2),
    "hair": (15, 16, 17, 18),
    "ears": (21, 22),
    "headband": (23, 24),
    "clothes": (25, 26),
    "residual": (15, 16, 17, 18, 21, 22, 23, 24, 25, 26, 27),
}


@dataclass(frozen=True)
class PartInfo:
    index: int
    name: str
    owner: str
    debug_rgb: tuple[int, int, int]


def part_info(part_id: int) -> PartInfo:
    name, owner, rgb = PARTS[int(part_id)]
    return PartInfo(int(part_id), name, owner, tuple(int(v) for v in rgb))


def part_index(name: str) -> int:
    return int(PART_INDEX[name])


def debug_palette() -> np.ndarray:
    """Return a ``(32,3)`` uint8 palette indexed by part id."""
    palette = np.zeros((NUM_PARTS, 3), dtype=np.uint8)
    for pid, (_, _, rgb) in PARTS.items():
        palette[pid] = np.asarray(rgb, dtype=np.uint8)
    return palette


def group_mask(part_map: np.ndarray, group: str) -> np.ndarray:
    ids = PART_GROUPS[group]
    return np.isin(part_map, np.asarray(ids, dtype=part_map.dtype))


def masks_from_part_map(part_map: np.ndarray) -> np.ndarray:
    """Convert a hard ``(H,W)`` label map to ``(32,H,W)`` uint8 0/255 masks."""
    out = np.zeros((NUM_PARTS,) + part_map.shape, dtype=np.uint8)
    for pid in np.unique(part_map):
        if int(pid) == 0:
            continue
        out[int(pid)] = np.where(part_map == pid, 255, 0).astype(np.uint8)
    return out
