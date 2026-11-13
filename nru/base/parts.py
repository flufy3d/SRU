"""parts-v1 table for the NRU Base Family.

Single source of truth for part IDs, names and debug colours.  Mirrors
``docs/spec/base_family_v1.md`` section 5.  IDs 0..31; 28..31 reserved.
"""

from __future__ import annotations

PARTS_VERSION = "parts-v1"

# id -> (name, owner, debug_rgb)
PARTS: dict[int, tuple[str, str, tuple[int, int, int]]] = {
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
    28: ("reserved_28", "reserved", (0, 0, 0)),
    29: ("reserved_29", "reserved", (0, 0, 0)),
    30: ("reserved_30", "reserved", (0, 0, 0)),
    31: ("reserved_31", "reserved", (0, 0, 0)),
}

PART_INDEX: dict[str, int] = {name: pid for pid, (name, _, _) in PARTS.items()}
NUM_PARTS = 32

# Names used by the anime branch.
ANIME_PART_IDS = (
    2,   # face_skin
    3,   # scalp
    4, 5,  # ears
    6, 7, 8, 9,  # eyes
    10, 11,  # brows
    12, 13, 14,  # mouth interior / teeth / tongue
    1,   # neck / body skin
)


def part_name(part_id: int) -> str:
    try:
        return PARTS[int(part_id)][0]
    except KeyError as exc:
        raise ValueError(f"unknown part id {part_id}") from exc


def parts_json() -> dict:
    return {
        "version": PARTS_VERSION,
        "parts": [
            {"id": pid, "name": name, "owner": owner, "debug_rgb": list(rgb)}
            for pid, (name, owner, rgb) in sorted(PARTS.items())
        ],
    }
