"""Build the H3 human / semi-automatic audit set (E3).

The two H3 pilots are only 124 frames each and their MediaPipe labels are known
to be unreliable for the mouth (pilot_02 mouth is almost identically zero while
the character clearly smiles / opens her mouth).  This script therefore does
**not** treat MediaPipe as ground truth.  It builds a stratified, human-reviewable
set of 180 frames from the two pilots, renders six contact sheets with face and
eye/mouth zooms, and reports candidate-only agreement statistics between
MediaPipe and the W2 regressor.

Outputs (all under ``runs/h3_audit`` unless noted):

* ``frames.csv``          one row per selected frame, human_* columns empty.
* ``sheet_00.png`` ...    six 5x6 contact sheets, 30 tiles each.
* ``candidate_stats.json`` MP-vs-W2 agreement / disagreement, landmark support.
* ``README.md``           annotation schema, rules, re-label protocol.
* ``docs/results/b3_h3_audit.md`` is written separately by the experiment owner.

Usage::

    .venv/Scripts/python.exe scripts/h3_audit.py
    .venv/Scripts/python.exe scripts/h3_audit.py --skip-sheets
    .venv/Scripts/python.exe scripts/h3_audit.py --stats-only

No API calls, no training, no model/data mutation.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, OrderedDict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "h3_audit"

# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

SPLITS = OrderedDict(
    [
        (
            "pilot_02_turn",
            {
                "video": ROOT
                / "data/teacher/b2free/pilot/pilot_02_turn/pilot_02_turn_0.mp4",
                "pred": ROOT / "runs/label_regressor/eval/h3/pilot_02_turn_pred.npz",
                "labels": ROOT / "tmp/verify/labels18/pilot_02_turn_0_labels.npz",
                "geom": ROOT / "runs/weak_dims_audit/geom_pilot_02_turn.npz",
            },
        ),
        (
            "pilot_03_face_chain",
            {
                "video": ROOT
                / "data/teacher/b2free/pilot/pilot_03_face_chain/pilot_03_face_chain_0.mp4",
                "pred": ROOT
                / "runs/label_regressor/eval/h3/pilot_03_face_chain_pred.npz",
                "labels": ROOT / "tmp/verify/labels18/pilot_03_face_chain_0_labels.npz",
                "geom": ROOT / "runs/weak_dims_audit/geom_pilot_03_face_chain.npz",
            },
        ),
    ]
)

DIMS = (
    "head_yaw",
    "head_pitch",
    "head_roll",
    "eye_blink_l",
    "eye_blink_r",
    "eye_gaze_x",
    "eye_gaze_y",
    "brow_raise",
    "brow_furrow",
    "mouth_open",
    "mouth_smile",
    "mouth_frown",
    "mouth_o",
    "mouth_u",
    "mouth_close",
    "cam_orbit_x",
    "cam_orbit_y",
    "cam_distance",
)
DIM = {name: i for i, name in enumerate(DIMS)}

# MediaPipe face-mesh indices.  ``L`` / ``R`` are *character-relative*: the
# character's left eye is on the image-right side.
EYE_L_EAR = (362, 263, 386, 374, 387, 373)
EYE_R_EAR = (33, 133, 159, 145, 158, 153)
EYE_L_FULL = (
    263,
    362,
    359,
    467,
    249,
    390,
    373,
    374,
    380,
    381,
    382,
    398,
    384,
    385,
    386,
    387,
    388,
    466,
)
EYE_R_FULL = (
    33,
    133,
    130,
    247,
    7,
    163,
    144,
    145,
    153,
    154,
    155,
    173,
    157,
    158,
    159,
    160,
    161,
    246,
)
IRIS_R = tuple(range(468, 473))
IRIS_L = tuple(range(473, 478))
MOUTH_FULL = (
    61,
    291,
    0,
    17,
    13,
    14,
    78,
    308,
    82,
    312,
    87,
    317,
    84,
    314,
    185,
    409,
    40,
    270,
    39,
    269,
    37,
    267,
    38,
    268,
)

# Sampling plan.  Quotas are unique frames; overlaps are replaced from the same
# stratum so that the intended per-dimension coverage is preserved.
STRATUM_TARGETS = OrderedDict(
    [
        ("gaze", {"pilot_02_turn": 30, "pilot_03_face_chain": 10}),
        ("profile", {"pilot_02_turn": 30, "pilot_03_face_chain": 0}),
        ("blink", {"pilot_02_turn": 12, "pilot_03_face_chain": 28}),
        ("mouth", {"pilot_02_turn": 15, "pilot_03_face_chain": 35}),
        ("neutral", {"pilot_02_turn": 3, "pilot_03_face_chain": 17}),
    ]
)
MOUTH_TARGETS = {
    "pilot_02_turn": OrderedDict(
        [("open", 3), ("smile", 3), ("O", 3), ("U", 4), ("disagree", 2)]
    ),
    "pilot_03_face_chain": OrderedDict(
        [("open", 8), ("smile", 8), ("O", 7), ("U", 2), ("disagree", 10)]
    ),
}
MOUTH_SUB_ORDER = ("open", "smile", "O", "U", "disagree")
N_BINS = 10

STRATUM_COLORS = {
    "gaze": (255, 80, 190),
    "profile": (255, 210, 60),
    "blink": (80, 220, 255),
    "mouth_open": (255, 150, 60),
    "mouth_smile": (255, 150, 60),
    "mouth_O": (255, 150, 60),
    "mouth_U": (255, 150, 60),
    "mouth_disagree": (255, 150, 60),
    "mouth": (255, 150, 60),
    "neutral": (100, 220, 120),
    "extra": (180, 180, 180),
}


# ---------------------------------------------------------------------------
# Loading / geometry
# ---------------------------------------------------------------------------


def _read_video(path: Path) -> list[np.ndarray]:
    import imageio.v2 as iio

    reader = iio.get_reader(str(path))
    try:
        frames = [np.asarray(frame)[..., :3] for frame in reader]
    finally:
        reader.close()
    if not frames:
        raise RuntimeError(f"no frames read from {path}")
    return frames


def _interp_boxes(boxes: np.ndarray, detected: np.ndarray) -> np.ndarray:
    """Fill non-detected boxes with the nearest detected box (temporal fallback)."""
    boxes = np.asarray(boxes, dtype=np.float32).copy()
    detected = np.asarray(detected, dtype=bool)
    if not detected.any():
        boxes[:] = np.array([0.25, 0.25, 0.75, 0.75], dtype=np.float32)
        return boxes
    good = np.flatnonzero(detected)
    for i in range(len(boxes)):
        if detected[i]:
            continue
        j = int(good[np.argmin(np.abs(good - i))])
        boxes[i] = boxes[j]
    return np.clip(boxes, 0.0, 1.0)


def _ear(p: np.ndarray, ids: tuple[int, ...]) -> float:
    o, inner, u1, l1, u2, l2 = ids
    w = np.linalg.norm(p[o, :2] - p[inner, :2])
    return float(
        (np.linalg.norm(p[u1, :2] - p[l1, :2]) + np.linalg.norm(p[u2, :2] - p[l2, :2]))
        / (2.0 * max(w, 1e-9))
    )


def _landmark_features(landmarks: np.ndarray, ok: np.ndarray) -> dict[str, np.ndarray]:
    """Frame-wise geometry features.  Missing landmarks stay NaN."""
    n = len(landmarks)
    feats = {
        name: np.full(n, np.nan, dtype=np.float32)
        for name in (
            "ear_l",
            "ear_r",
            "mouth_gap",
            "mouth_width",
            "mouth_gap_ratio",
            "smile_geom",
            "nose_offset",
            "iris_gx",
            "iris_gy",
        )
    }
    for i in range(n):
        if not ok[i]:
            continue
        p = landmarks[i].astype(np.float64)
        feats["ear_l"][i] = _ear(p, EYE_L_EAR)
        feats["ear_r"][i] = _ear(p, EYE_R_EAR)
        gap = float(np.linalg.norm(p[13, :2] - p[14, :2]))
        width = float(np.linalg.norm(p[61, :2] - p[291, :2]))
        feats["mouth_gap"][i] = gap
        feats["mouth_width"][i] = width
        feats["mouth_gap_ratio"][i] = gap / max(width, 1e-9)
        # Smile lifts the corners (smaller image y); positive = smile-like.
        lift = ((p[61, 1] + p[291, 1]) / 2.0 - p[13, 1]) / max(width, 1e-9)
        feats["smile_geom"][i] = -lift
        iod = abs(p[263, 0] - p[33, 0])
        feats["nose_offset"][i] = (p[1, 0] - (p[33, 0] + p[263, 0]) / 2.0) / max(iod, 1e-9)
        # Iris offset relative to the eye corners.  The x sign is flipped to
        # match MediaPipe gaze_x on the grey probe (r ~ -0.6 on pilot_02).
        rc = p[list(IRIS_R), :2].mean(axis=0)
        lc = p[list(IRIS_L), :2].mean(axis=0)
        rcen = p[[33, 133, 159, 145], :2].mean(axis=0)
        lcen = p[[362, 263, 386, 374], :2].mean(axis=0)
        rw = abs(p[133, 0] - p[33, 0])
        lw = abs(p[263, 0] - p[362, 0])
        feats["iris_gx"][i] = -np.mean(
            [(rc[0] - rcen[0]) / max(rw, 1e-9), (lc[0] - lcen[0]) / max(lw, 1e-9)]
        )
        feats["iris_gy"][i] = np.mean(
            [(rc[1] - rcen[1]) / max(rw, 1e-9), (lc[1] - lcen[1]) / max(lw, 1e-9)]
        )
    return feats


def load_split(name: str) -> dict:
    spec = SPLITS[name]
    pred = np.load(spec["pred"], allow_pickle=True)
    labels = np.load(spec["labels"], allow_pickle=True)
    geom = np.load(spec["geom"], allow_pickle=True)
    frames = _read_video(spec["video"])

    w2 = np.asarray(pred["motion"], dtype=np.float32)
    mp = np.asarray(labels["motion"], dtype=np.float32)
    detected_w2 = np.asarray(pred["detected"], dtype=bool)
    detected_mp = np.asarray(labels["detected"], dtype=bool)
    boxes = _interp_boxes(np.asarray(pred["boxes"], dtype=np.float32), detected_w2)
    lm = np.asarray(geom["landmarks"], dtype=np.float32)
    lm_ok = np.asarray(geom["ok"], dtype=bool)

    n = len(frames)
    if len(w2) != n or len(mp) != n or len(lm) != n:
        raise RuntimeError(
            f"{name}: length mismatch frames={n} w2={len(w2)} mp={len(mp)} lm={len(lm)}"
        )
    feats = _landmark_features(lm, lm_ok)
    return {
        "name": name,
        "frames": frames,
        "w2": w2,
        "mp": mp,
        "detected_w2": detected_w2,
        "detected_mp": detected_mp,
        "boxes": boxes,
        "landmarks": lm,
        "lm_ok": lm_ok,
        "geom": feats,
        "n": n,
    }


# ---------------------------------------------------------------------------
# Candidate scores
# ---------------------------------------------------------------------------


def _clip01(x: np.ndarray) -> np.ndarray:
    return np.clip(np.nan_to_num(x, nan=0.0), 0.0, 1.0)


def build_scores(data: dict) -> dict[str, np.ndarray]:
    mp, w2, g = data["mp"], data["w2"], data["geom"]
    er, el = g["ear_r"], g["ear_l"]
    blink_ear = np.maximum(
        _clip01((0.30 - er) / 0.14),
        _clip01((0.30 - el) / 0.14),
    )
    blink = np.maximum.reduce([mp[:, 3], mp[:, 4], w2[:, 3], w2[:, 4], blink_ear])
    blink_elig = (
        (mp[:, 3] > 0.4)
        | (mp[:, 4] > 0.4)
        | (w2[:, 3] > 0.4)
        | (w2[:, 4] > 0.4)
        | (er < 0.26)
        | (el < 0.26)
    )

    gaze = np.maximum.reduce(
        [
            np.abs(mp[:, 5]) / 0.4,
            np.abs(mp[:, 6]) / 0.3,
            np.abs(w2[:, 5]) / 0.4,
            np.abs(w2[:, 6]) / 0.3,
            np.abs(g["iris_gx"]) / 0.25,
            np.abs(g["iris_gy"]) / 0.15,
        ]
    )
    gaze_elig = (
        (np.abs(mp[:, 5]) > 0.4)
        | (np.abs(mp[:, 6]) > 0.3)
        | (np.abs(w2[:, 5]) > 0.4)
        | (np.abs(w2[:, 6]) > 0.3)
        | (np.abs(g["iris_gx"]) > 0.25)
    )

    open_score = np.maximum.reduce(
        [w2[:, 9], mp[:, 9], _clip01((g["mouth_gap_ratio"] - 0.06) / 0.30)]
    )
    smile_score = np.maximum.reduce(
        [w2[:, 10], mp[:, 10], _clip01((g["smile_geom"] - 0.02) / 0.03)]
    )
    o_score = np.maximum(w2[:, 12], mp[:, 12])
    u_score = np.maximum(w2[:, 13], mp[:, 13])
    disagree = np.maximum.reduce(
        [
            np.abs(w2[:, 9] - mp[:, 9]),
            np.abs(w2[:, 10] - mp[:, 10]),
            np.abs(w2[:, 13] - mp[:, 13]),
            np.abs(w2[:, 14] - mp[:, 14]),
        ]
    )

    pose = np.abs(mp[:, 0]) + np.abs(mp[:, 1]) + 0.5 * (np.abs(w2[:, 0]) + np.abs(w2[:, 1]))
    expr = np.maximum.reduce(
        [
            w2[:, 9],
            w2[:, 10],
            w2[:, 13],
            w2[:, 14],
            blink,
            0.5 * np.maximum(np.abs(w2[:, 5]), np.abs(w2[:, 6])),
        ]
    )
    neutral = -(pose + 2.0 * expr)

    profile = np.maximum.reduce(
        [
            np.abs(mp[:, 0]) / 0.5,
            np.abs(w2[:, 0]) / 0.5,
            np.abs(g["nose_offset"]) / 0.12,
        ]
    )
    profile_elig = (
        (np.abs(mp[:, 0]) > 0.5)
        | (np.abs(w2[:, 0]) > 0.5)
        | (np.abs(g["nose_offset"]) > 0.12)
    )

    return {
        "blink": blink,
        "blink_elig": blink_elig,
        "gaze": gaze,
        "gaze_elig": gaze_elig,
        "open": open_score,
        "smile": smile_score,
        "O": o_score,
        "U": u_score,
        "disagree": disagree,
        "neutral": neutral,
        "profile": profile,
        "profile_elig": profile_elig,
    }


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


def _frame_bin(frame: int, n: int, bins: int = N_BINS) -> int:
    return min(bins - 1, int(frame * bins / max(n, 1)))


def _pick_spread(
    scores: np.ndarray,
    k: int,
    used: set[int],
    n: int,
    allowed: np.ndarray | None = None,
    bins: int = N_BINS,
    bin_penalty: np.ndarray | None = None,
) -> list[int]:
    """Pick up to ``k`` frames, round-robin across temporal bins.

    Each round visits every non-empty bin once, ordered by the best remaining
    score minus an optional bin penalty.  A bin that already received many
    picks is therefore skipped in favour of an under-covered time window.
    """
    groups: dict[int, list[int]] = {b: [] for b in range(bins)}
    for f in range(n):
        if f in used:
            continue
        if allowed is not None and not bool(allowed[f]):
            continue
        groups[_frame_bin(f, n, bins)].append(f)
    for b in groups:
        groups[b].sort(key=lambda f: -float(scores[f]))

    picked: list[int] = []
    while len(picked) < k:
        active = [b for b in groups if groups[b]]
        if not active:
            break
        active.sort(
            key=lambda b: -(
                float(scores[groups[b][0]])
                - (float(bin_penalty[b]) if bin_penalty is not None else 0.0)
            )
        )
        progressed = False
        for b in active:
            if len(picked) >= k:
                break
            picked.append(groups[b].pop(0))
            progressed = True
        if not progressed:
            break
    return picked


def _pick_stratum(
    scores: np.ndarray,
    eligible: np.ndarray | None,
    k: int,
    used: set[int],
    n: int,
    bin_penalty: np.ndarray | None = None,
) -> tuple[list[int], set[int]]:
    scores = np.nan_to_num(scores, nan=-1e9, posinf=1e9, neginf=-1e9)
    picked: list[int] = []
    if k <= 0:
        return picked, used
    if eligible is not None:
        picked = _pick_spread(
            scores, k, used, n, allowed=eligible, bin_penalty=bin_penalty
        )
        used.update(picked)
    if len(picked) < k:
        more = _pick_spread(
            scores, k - len(picked), used, n, bin_penalty=bin_penalty
        )
        used.update(more)
        picked.extend(more)
    return picked, used


def select_frames(data_by_split: dict[str, dict]) -> tuple[dict, dict]:
    used: dict[str, set[int]] = {name: set() for name in SPLITS}
    primary: dict[tuple[str, int], str] = {}
    counts: Counter = Counter()
    total_bins = {name: np.zeros(N_BINS, dtype=np.float64) for name in SPLITS}
    mouth_bins = {name: np.zeros(N_BINS, dtype=np.float64) for name in SPLITS}

    def add(name: str, frames: list[int], label: str) -> None:
        for f in frames:
            key = (name, int(f))
            if key in primary:
                continue
            primary[key] = label
            used[name].add(int(f))
            counts[(label, name)] += 1
            b = _frame_bin(int(f), data_by_split[name]["n"])
            total_bins[name][b] += 1
            if label.startswith("mouth"):
                mouth_bins[name][b] += 1

    # Order matters: gaze first so profile can replace gaze/profile overlaps,
    # then profile, blink, mouth sub-buckets, neutral.
    for stratum in ("gaze", "profile", "blink"):
        for name in SPLITS:
            k = STRATUM_TARGETS[stratum][name]
            if k <= 0:
                continue
            d = data_by_split[name]
            s = d["scores"]
            # Mild global diversity pressure: don't spend the whole quota in
            # the two or three time bins where the score is highest.
            penalty = 0.08 * total_bins[name]
            picked, _ = _pick_stratum(
                s[stratum],
                s[f"{stratum}_elig"],
                k,
                used[name],
                d["n"],
                bin_penalty=penalty,
            )
            add(name, picked, stratum)

    for name in SPLITS:
        d = data_by_split[name]
        s = d["scores"]
        for sub in MOUTH_SUB_ORDER:
            k = MOUTH_TARGETS[name][sub]
            if k <= 0:
                continue
            # Mouth sub-buckets are small; strongly rotate them across bins so
            # the union covers the whole clip instead of only the top bins.
            penalty = 0.60 * mouth_bins[name] + 0.06 * total_bins[name]
            picked, _ = _pick_stratum(
                s[sub], None, k, used[name], d["n"], bin_penalty=penalty
            )
            add(name, picked, f"mouth_{sub}")

    for name in SPLITS:
        d = data_by_split[name]
        k = STRATUM_TARGETS["neutral"][name]
        if k <= 0:
            continue
        # Neutral is selected last: use it to fill the emptiest time bins.
        penalty = 0.50 * total_bins[name]
        picked, _ = _pick_stratum(
            d["scores"]["neutral"],
            None,
            k,
            used[name],
            d["n"],
            bin_penalty=penalty,
        )
        add(name, picked, "neutral")

    # Safety fill: every split must end at 90 unique frames.  If a stratum ran
    # out of candidates, top up with the strongest remaining mixed evidence.
    for name in SPLITS:
        d = data_by_split[name]
        n = d["n"]
        s = d["scores"]
        mixed = np.maximum.reduce(
            [
                np.nan_to_num(s["blink"], nan=0.0),
                np.nan_to_num(s["gaze"], nan=0.0),
                np.nan_to_num(s["open"], nan=0.0),
                np.nan_to_num(s["smile"], nan=0.0),
                np.nan_to_num(s["O"], nan=0.0),
                np.nan_to_num(s["U"], nan=0.0),
                np.nan_to_num(s["disagree"], nan=0.0),
                np.nan_to_num(s["profile"], nan=0.0),
            ]
        )
        need = 90 - len(used[name])
        if need > 0:
            picked = _pick_spread(mixed, need, used[name], n)
            add(name, picked, "extra")

    return primary, counts


# ---------------------------------------------------------------------------
# Cropping / rendering
# ---------------------------------------------------------------------------


def _crop_rect(image, cx: float, cy: float, w: float, h: float):
    width, height = image.size
    w = max(float(w), 8.0)
    h = max(float(h), 8.0)
    x0 = max(0.0, cx - w / 2.0)
    y0 = max(0.0, cy - h / 2.0)
    x1 = min(float(width), cx + w / 2.0)
    y1 = min(float(height), cy + h / 2.0)
    if x1 <= x0 or y1 <= y0:
        return image.crop((0, 0, min(8, width), min(8, height)))
    return image.crop((int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))))


def _face_box_px(box: np.ndarray, width: int, height: int) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = (float(v) for v in box)
    return x0 * width, y0 * height, x1 * width, y1 * height


def _crop_face(image, box: np.ndarray, size: int = 220, fallback: bool = False):
    from PIL import Image

    width, height = image.size
    box_side = max((box[2] - box[0]) * width, (box[3] - box[1]) * height)
    if fallback:
        # The detector lost the face (profile / closed eyes).  Use a generous
        # fixed crop instead of trusting an interpolated frontal box.
        side = 0.78 * min(width, height)
        cx, cy = width / 2.0, height * 0.42
    else:
        x0, y0, x1, y1 = _face_box_px(box, width, height)
        side = max(box_side * 2.0, 0.55 * min(width, height))
        cx = (x0 + x1) / 2.0
        cy = (y0 + y1) / 2.0 - 0.08 * side
    return _crop_rect(image, cx, cy, side, side).resize(
        (size, size), Image.Resampling.LANCZOS
    )


def _panel(image, data: dict, frame: int, kind: str):
    """Return a 170x90 zoom panel for ``kind`` in {eye_l, eye_r, mouth}."""
    from PIL import Image

    width, height = image.size
    box = data["boxes"][frame]
    x0, y0, x1, y1 = _face_box_px(box, width, height)
    side = max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    ok = bool(data["lm_ok"][frame])
    lm = data["landmarks"][frame]

    if ok:
        if kind == "eye_r":
            ids, ww, hh = EYE_R_FULL, 0.55, 0.42
            pts = lm[list(ids), :2] * np.array([width, height], dtype=np.float32)
        elif kind == "eye_l":
            ids, ww, hh = EYE_L_FULL, 0.55, 0.42
            pts = lm[list(ids), :2] * np.array([width, height], dtype=np.float32)
        else:
            ids, ww, hh = MOUTH_FULL, 0.72, 0.46
            pts = lm[list(ids), :2] * np.array([width, height], dtype=np.float32)
        px0, py0 = float(pts[:, 0].min()), float(pts[:, 1].min())
        px1, py1 = float(pts[:, 0].max()), float(pts[:, 1].max())
        ccx, ccy = (px0 + px1) / 2.0, (py0 + py1) / 2.0
        crop_w, crop_h = side * ww, side * hh
    else:
        if kind == "eye_r":
            ccx, ccy = x0 + 0.32 * (x1 - x0), y0 + 0.42 * (y1 - y0)
        elif kind == "eye_l":
            ccx, ccy = x0 + 0.68 * (x1 - x0), y0 + 0.42 * (y1 - y0)
        else:
            ccx, ccy = x0 + 0.50 * (x1 - x0), y0 + 0.74 * (y1 - y0)
        crop_w, crop_h = side * (0.55 if kind != "mouth" else 0.72), side * (
            0.42 if kind != "mouth" else 0.46
        )
    return _crop_rect(image, ccx, ccy, crop_w, crop_h).resize(
        (170, 90), Image.Resampling.LANCZOS
    )


def _fmt(v: float) -> str:
    if not np.isfinite(v):
        return " n/a "
    if abs(v) < 0.005:
        return " 0.00"
    return f"{v:+.2f}"


def _caption(data: dict, frame: int) -> list[str]:
    mp, w2 = data["mp"][frame], data["w2"][frame]
    detected = bool(data["detected_mp"][frame])
    prefix = "mp*" if not detected else "mp"
    line1 = (
        f"f{frame:03d} {prefix}: yaw{_fmt(mp[0])} pitch{_fmt(mp[1])} roll{_fmt(mp[2])} "
        f"blink {mp[3]:.2f}/{mp[4]:.2f} gz {_fmt(mp[5])}/{_fmt(mp[6])}"
    )
    line2 = (
        f"      mp:  open {mp[9]:.2f} smile {mp[10]:.2f} O {mp[12]:.2f} "
        f"U {mp[13]:.2f} close {mp[14]:.2f}"
    )
    line3 = (
        f"      w2:  yaw{_fmt(w2[0])} pitch{_fmt(w2[1])} roll{_fmt(w2[2])} "
        f"blink {w2[3]:.2f}/{w2[4]:.2f} gz {_fmt(w2[5])}/{_fmt(w2[6])}"
    )
    line4 = (
        f"      w2:  open {w2[9]:.2f} smile {w2[10]:.2f} O {w2[12]:.2f} "
        f"U {w2[13]:.2f} close {w2[14]:.2f}"
    )
    return [line1, line2, line3, line4]


def _load_font(size: int, bold: bool = False):
    from PIL import ImageFont

    candidates = [
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ]
    if bold:
        candidates.insert(0, "C:/Windows/Fonts/arialbd.ttf")
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_sheets(
    ordered: list[tuple[str, int]],
    primary: dict[tuple[str, int], str],
    data_by_split: dict[str, dict],
) -> list[Path]:
    from PIL import Image, ImageDraw

    OUT.mkdir(parents=True, exist_ok=True)
    face_px = 220
    panel_w, panel_h = 170, 90
    gap = 4
    stack_h = 3 * panel_h + 2 * gap
    cell_w = max(face_px + 6 + panel_w, 440)
    caption_h = 60
    cell_h = stack_h + caption_h + 4
    cols, rows = 5, 6
    margin, gutter, header_h, footer_h = 14, 8, 38, 20
    sheet_w = margin * 2 + cols * cell_w + (cols - 1) * gutter
    sheet_h = (
        margin * 2
        + header_h
        + rows * cell_h
        + (rows - 1) * gutter
        + footer_h
    )

    f_title = _load_font(16, bold=True)
    f_head = _load_font(12)
    f_cap = _load_font(11)
    f_tag = _load_font(11, bold=True)
    f_small = _load_font(10)

    paths: list[Path] = []
    for sheet_idx in range(6):
        chunk = ordered[sheet_idx * 30 : (sheet_idx + 1) * 30]
        sheet = Image.new("RGB", (sheet_w, sheet_h), (12, 15, 20))
        draw = ImageDraw.Draw(sheet)
        split_name = chunk[0][0] if chunk else ""
        frames = [f for _, f in chunk]
        draw.text(
            (margin, margin - 2),
            f"H3 AUDIT · {split_name} · sheet {sheet_idx:02d}/05 · "
            f"{len(chunk)} frames · face {face_px}px + eye/mouth zooms",
            font=f_title,
            fill=(245, 248, 252),
        )
        legend_y = margin + 19
        draw.text(
            (margin, legend_y),
            "border: gaze=magenta  profile=yellow  blink=cyan  mouth=orange  neutral=green"
            "   ·   mp*=MediaPipe face not detected   ·   gz = gaze"
            "   ·   captions are candidates, not truth",
            font=f_head,
            fill=(165, 175, 190),
        )

        for tile, (name, frame) in enumerate(chunk):
            row, col = divmod(tile, cols)
            x = margin + col * (cell_w + gutter)
            y = margin + header_h + row * (cell_h + gutter)
            data = data_by_split[name]
            image = Image.fromarray(data["frames"][frame])
            draw.rectangle(
                [x - 2, y - 2, x + cell_w - 4, y + cell_h - 4],
                fill=(18, 22, 28),
            )
            face = _crop_face(
                image,
                data["boxes"][frame],
                face_px,
                fallback=not bool(data["detected_w2"][frame]),
            )
            eye_r = _panel(image, data, frame, "eye_r")
            eye_l = _panel(image, data, frame, "eye_l")
            mouth = _panel(image, data, frame, "mouth")

            face_y = y + (stack_h - face_px) // 2
            sheet.paste(face, (x, face_y))
            sheet.paste(eye_r, (x + face_px + 6, y))
            sheet.paste(eye_l, (x + face_px + 6, y + panel_h + gap))
            sheet.paste(mouth, (x + face_px + 6, y + 2 * (panel_h + gap)))

            # Stratum border on the face crop.
            label = primary.get((name, frame), "extra")
            color = STRATUM_COLORS.get(label, (180, 180, 180))
            draw.rectangle(
                [x, face_y, x + face_px - 1, face_y + face_px - 1],
                outline=color,
                width=3,
            )
            # Frame badge.
            badge = f"f{frame:03d}"
            tw = draw.textlength(badge, font=f_tag)
            draw.rectangle(
                [x + 4, face_y + 4, x + 12 + tw, face_y + 22],
                fill=(0, 0, 0),
            )
            draw.text((x + 8, face_y + 5), badge, font=f_tag, fill=(255, 255, 255))
            # Stratum tag at the bottom of the face.
            tag = label.replace("mouth_", "M:")
            tw = draw.textlength(tag, font=f_small)
            draw.rectangle(
                [x + 4, face_y + face_px - 20, x + 12 + tw, face_y + face_px - 4],
                fill=(0, 0, 0),
            )
            draw.text((x + 8, face_y + face_px - 19), tag, font=f_small, fill=color)

            # Panel labels.
            for py, text in (
                (y, "R eye (img-L)"),
                (y + panel_h + gap, "L eye (img-R)"),
                (y + 2 * (panel_h + gap), "mouth"),
            ):
                draw.rectangle(
                    [x + face_px + 8, py + 2, x + face_px + 10 + draw.textlength(text, font=f_small), py + 16],
                    fill=(0, 0, 0),
                )
                draw.text(
                    (x + face_px + 10, py + 3), text, font=f_small, fill=(230, 235, 240)
                )

            # Caption: four compact lines, dimension names explicit.
            cap_y = y + stack_h + 4
            for li, line in enumerate(_caption(data, frame)):
                colr = (255, 255, 255) if li == 0 else (
                    (150, 200, 255) if li == 1 else (255, 205, 150)
                )
                draw.text((x + 1, cap_y + li * 12), line, font=f_cap, fill=colr)

            # Thin separators keep adjacent captions visually distinct.
            draw.line(
                [x + cell_w - 4, y - 2, x + cell_w - 4, y + cell_h - 4],
                fill=(48, 54, 64),
                width=1,
            )
            draw.line(
                [x - 2, y + cell_h - 4, x + cell_w - 4, y + cell_h - 4],
                fill=(48, 54, 64),
                width=1,
            )

        draw.text(
            (margin, sheet_h - margin - 12),
            "Candidate view only — MediaPipe (mp) and W2 (w2) are references, not ground truth. "
            "Fill human_* columns from frames.csv; use notes for ambiguity.",
            font=f_small,
            fill=(130, 140, 155),
        )
        path = OUT / f"sheet_{sheet_idx:02d}.png"
        sheet.save(path)
        paths.append(path)
        print(f"[sheet] {path} {sheet.size[0]}x{sheet.size[1]} frames={len(chunk)}")
    return paths


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------

CSV_FIELDS = [
    "split",
    "frame",
    "sheet",
    "tile",
    "mp_yaw",
    "mp_pitch",
    "mp_roll",
    "mp_blink_l",
    "mp_blink_r",
    "mp_gaze_x",
    "mp_gaze_y",
    "mp_mouth_open",
    "mp_mouth_smile",
    "mp_mouth_o",
    "mp_mouth_u",
    "mp_mouth_close",
    "w2_yaw",
    "w2_pitch",
    "w2_roll",
    "w2_blink_l",
    "w2_blink_r",
    "w2_gaze_x",
    "w2_gaze_y",
    "w2_mouth_open",
    "w2_mouth_smile",
    "w2_mouth_o",
    "w2_mouth_u",
    "w2_mouth_close",
    "human_yaw",
    "human_pitch",
    "human_roll",
    "human_blink_l",
    "human_blink_r",
    "human_gaze_dir",
    "human_mouth_viseme",
    "human_strength",
    "human_confidence",
    "notes",
]


def _candidate_source(data: dict, frame: int, label: str) -> str:
    mp, w2, g = data["mp"][frame], data["w2"][frame], data["geom"]
    if label == "blink":
        if max(mp[3], mp[4]) > 0.4:
            return "mp_blink"
        if max(w2[3], w2[4]) > 0.4:
            return "w2_blink"
        if min(g["ear_l"][frame], g["ear_r"][frame]) < 0.26:
            return "ear_geom"
    elif label == "gaze":
        if max(abs(mp[5]), abs(mp[6])) > 0.4:
            return "mp_gaze"
        if max(abs(w2[5]), abs(w2[6])) > 0.3:
            return "w2_gaze"
        if abs(g["iris_gx"][frame]) > 0.25:
            return "iris_geom"
    elif label.startswith("mouth"):
        sub = label.split("_", 1)[1] if "_" in label else "mouth"
        idx = {"open": 9, "smile": 10, "O": 12, "U": 13, "disagree": None}.get(sub)
        if sub == "disagree":
            return "w2_mp_disagree"
        if idx is not None and w2[idx] >= mp[idx]:
            return f"w2_{sub}"
        if idx is not None:
            return f"mp_{sub}"
    elif label == "profile":
        if abs(mp[0]) > 0.5:
            return "mp_yaw"
        if abs(w2[0]) > 0.5:
            return "w2_yaw"
        return "nose_geom"
    elif label == "neutral":
        return "low_pose_low_expr"
    return "ranked"


def _load_existing_human(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    """Preserve human labels / notes if frames.csv is rewritten.

    The audit CSV is expected to be filled in place by the annotator.  A later
    run of this script must not wipe those labels, so any existing human_* and
    notes values are carried over for matching (split, frame) rows.
    """
    if not path.exists():
        return {}
    keep = [f for f in CSV_FIELDS if f.startswith("human_")] + ["notes"]
    out: dict[tuple[str, str], dict[str, str]] = {}
    try:
        with path.open("r", newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                split, frame = row.get("split", ""), row.get("frame", "")
                if not split or not frame:
                    continue
                out[(split, str(frame))] = {key: row.get(key, "") for key in keep}
    except (OSError, csv.Error):
        return {}
    return out


def write_csv(
    ordered: list[tuple[str, int]],
    primary: dict[tuple[str, int], str],
    data_by_split: dict[str, dict],
) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "frames.csv"
    existing = _load_existing_human(path)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        for idx, (name, frame) in enumerate(ordered):
            data = data_by_split[name]
            mp, w2 = data["mp"][frame], data["w2"][frame]
            sheet, tile = divmod(idx, 30)
            label = primary[(name, frame)]
            row = {
                "split": name,
                "frame": frame,
                "sheet": f"sheet_{sheet:02d}",
                "tile": tile,
                "notes": (
                    f"primary={label}; w2_detected={int(bool(data['detected_w2'][frame]))}; "
                    f"mp_detected={int(bool(data['detected_mp'][frame]))}; "
                    f"lm_ok={int(bool(data['lm_ok'][frame]))}; "
                    f"cand={_candidate_source(data, frame, label)}"
                ),
            }
            mp_map = {
                "mp_yaw": mp[0],
                "mp_pitch": mp[1],
                "mp_roll": mp[2],
                "mp_blink_l": mp[3],
                "mp_blink_r": mp[4],
                "mp_gaze_x": mp[5],
                "mp_gaze_y": mp[6],
                "mp_mouth_open": mp[9],
                "mp_mouth_smile": mp[10],
                "mp_mouth_o": mp[12],
                "mp_mouth_u": mp[13],
                "mp_mouth_close": mp[14],
            }
            w2_map = {
                "w2_yaw": w2[0],
                "w2_pitch": w2[1],
                "w2_roll": w2[2],
                "w2_blink_l": w2[3],
                "w2_blink_r": w2[4],
                "w2_gaze_x": w2[5],
                "w2_gaze_y": w2[6],
                "w2_mouth_open": w2[9],
                "w2_mouth_smile": w2[10],
                "w2_mouth_o": w2[12],
                "w2_mouth_u": w2[13],
                "w2_mouth_close": w2[14],
            }
            for key, val in {**mp_map, **w2_map}.items():
                row[key] = f"{float(val):.3f}"
            for key in (
                "human_yaw",
                "human_pitch",
                "human_roll",
                "human_blink_l",
                "human_blink_r",
                "human_gaze_dir",
                "human_mouth_viseme",
                "human_strength",
                "human_confidence",
            ):
                row[key] = ""
            # Do not erase labels an annotator already filled in place.
            old = existing.get((name, str(frame)))
            if old:
                for key, val in old.items():
                    if val != "":
                        row[key] = val
            writer.writerow(row)
    print(f"[csv] {path} rows={len(ordered)}")
    return path


# ---------------------------------------------------------------------------
# Candidate-only statistics
# ---------------------------------------------------------------------------


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 3:
        return float("nan")
    a, b = a[mask], b[mask]
    if np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _kappa(a: np.ndarray, b: np.ndarray) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = float(np.mean(a == b))
    pe = float(sum((np.mean(a == c) * np.mean(b == c)) for c in set(a) | set(b)))
    return float((po - pe) / (1.0 - pe)) if abs(1.0 - pe) > 1e-12 else float("nan")


def _gaze_bin(gx: float, gy: float) -> str:
    h = "L" if gx < -0.2 else ("R" if gx > 0.2 else "C")
    v = "U" if gy > 0.15 else ("D" if gy < -0.15 else "C")
    return h + v


def _viseme(vec: np.ndarray, threshold: float = 0.15) -> str:
    keys = ["open", "smile", "frown", "O", "U", "close"]
    idx = [9, 10, 11, 12, 13, 14]
    vals = np.asarray([vec[i] for i in idx], dtype=np.float64)
    j = int(np.argmax(vals))
    return "neutral" if vals[j] < threshold else keys[j]


def _confusion(a: list[str], b: list[str], labels: list[str]) -> dict:
    mat = {r: {c: 0 for c in labels} for r in labels}
    for x, y in zip(a, b):
        if x in mat and y in mat[x]:
            mat[x][y] += 1
    n = sum(sum(row.values()) for row in mat.values())
    correct = sum(mat[c][c] for c in labels)
    return {
        "labels": labels,
        "rows": "mp",
        "cols": "w2",
        "matrix": mat,
        "n": n,
        "accuracy": float(correct / n) if n else float("nan"),
        "kappa": _kappa(np.asarray(a), np.asarray(b)) if n else float("nan"),
    }


def _stats_for_scope(
    data_by_split: dict[str, dict],
    primary: dict | None = None,
) -> dict:
    """MP-vs-W2 candidate agreement.  ``primary=None`` uses all frames."""
    blink_conf = {t: Counter() for t in (0.3, 0.4, 0.5)}
    gaze_mp: list[str] = []
    gaze_w2: list[str] = []
    gaze_frames: list[tuple[str, int]] = []
    mouth_mp: list[str] = []
    mouth_w2: list[str] = []
    mouth_frames: list[tuple[str, int]] = []
    head = {d: {"mp": [], "w2": []} for d in ("yaw", "pitch", "roll")}
    mouth_dim = {d: {"mp": [], "w2": []} for d in ("open", "smile", "o", "u", "close")}
    n_mp_det = 0

    for name, data in data_by_split.items():
        frames = (
            sorted(f for (n, f) in primary if n == name)
            if primary is not None
            else list(range(data["n"]))
        )
        mp, w2 = data["mp"], data["w2"]
        mp_det = data["detected_mp"]
        n_mp_det += int(sum(bool(mp_det[f]) for f in frames))
        for f in frames:
            # Blink: either eye.
            for t in (0.3, 0.4, 0.5):
                a = bool(max(mp[f, 3], mp[f, 4]) > t)
                b = bool(max(w2[f, 3], w2[f, 4]) > t)
                blink_conf[t][(a, b)] += 1
            # Gaze direction: only where MediaPipe detected the face.
            if mp_det[f]:
                gm = _gaze_bin(float(mp[f, 5]), float(mp[f, 6]))
                gw = _gaze_bin(float(w2[f, 5]), float(w2[f, 6]))
                gaze_mp.append(gm)
                gaze_w2.append(gw)
                gaze_frames.append((name, f))
            # Mouth viseme: only where MediaPipe detected the face.
            if mp_det[f]:
                mouth_mp.append(_viseme(mp[f]))
                mouth_w2.append(_viseme(w2[f]))
                mouth_frames.append((name, f))
            # Pose and mouth dims: MP-detected only.
            if mp_det[f]:
                for key, idx in (("yaw", 0), ("pitch", 1), ("roll", 2)):
                    head[key]["mp"].append(float(mp[f, idx]))
                    head[key]["w2"].append(float(w2[f, idx]))
                for key, idx in (
                    ("open", 9),
                    ("smile", 10),
                    ("o", 12),
                    ("u", 13),
                    ("close", 14),
                ):
                    mouth_dim[key]["mp"].append(float(mp[f, idx]))
                    mouth_dim[key]["w2"].append(float(w2[f, idx]))

    blink_out = {}
    for t, conf in blink_conf.items():
        total = sum(conf.values())
        both_pos = conf[(True, True)]
        both_neg = conf[(False, False)]
        mp_pos = both_pos + conf[(True, False)]
        w2_pos = both_pos + conf[(False, True)]
        blink_out[str(t)] = {
            "threshold": t,
            "n": total,
            "mp_pos": mp_pos,
            "w2_pos": w2_pos,
            "both_pos": both_pos,
            "both_neg": both_neg,
            "mp_only": conf[(True, False)],
            "w2_only": conf[(False, True)],
            "agreement": float((both_pos + both_neg) / total) if total else float("nan"),
            "kappa": _kappa(
                np.asarray([k[0] for k, v in conf.items() for _ in range(v)]),
                np.asarray([k[1] for k, v in conf.items() for _ in range(v)]),
            ),
        }

    gaze_labels = ["LU", "CU", "RU", "LC", "CC", "RC", "LD", "CD", "RD"]
    gaze_conf = _confusion(gaze_mp, gaze_w2, gaze_labels)
    mouth_labels = ["neutral", "open", "smile", "frown", "O", "U", "close"]
    mouth_conf = _confusion(mouth_mp, mouth_w2, mouth_labels)

    # Detailed disagreement lists (small, human-readable).
    blink_dis = []
    for name, data in data_by_split.items():
        frames = (
            sorted(f for (n, f) in primary if n == name)
            if primary is not None
            else list(range(data["n"]))
        )
        for f in frames:
            a = bool(max(data["mp"][f, 3], data["mp"][f, 4]) > 0.5)
            b = bool(max(data["w2"][f, 3], data["w2"][f, 4]) > 0.5)
            if a != b:
                blink_dis.append(
                    {
                        "split": name,
                        "frame": int(f),
                        "mp_l": round(float(data["mp"][f, 3]), 3),
                        "mp_r": round(float(data["mp"][f, 4]), 3),
                        "w2_l": round(float(data["w2"][f, 3]), 3),
                        "w2_r": round(float(data["w2"][f, 4]), 3),
                        "mp_detected": int(bool(data["detected_mp"][f])),
                        "ear_l": None
                        if not np.isfinite(data["geom"]["ear_l"][f])
                        else round(float(data["geom"]["ear_l"][f]), 3),
                        "ear_r": None
                        if not np.isfinite(data["geom"]["ear_r"][f])
                        else round(float(data["geom"]["ear_r"][f]), 3),
                    }
                )

    gaze_dis = []
    mouth_dis = []
    for name, data in data_by_split.items():
        frames = (
            sorted(f for (n, f) in primary if n == name)
            if primary is not None
            else list(range(data["n"]))
        )
        for f in frames:
            if not bool(data["detected_mp"][f]):
                continue
            gm = _gaze_bin(float(data["mp"][f, 5]), float(data["mp"][f, 6]))
            gw = _gaze_bin(float(data["w2"][f, 5]), float(data["w2"][f, 6]))
            if gm != gw:
                gaze_dis.append(
                    {
                        "split": name,
                        "frame": int(f),
                        "mp": gm,
                        "w2": gw,
                        "mp_gx": round(float(data["mp"][f, 5]), 3),
                        "mp_gy": round(float(data["mp"][f, 6]), 3),
                        "w2_gx": round(float(data["w2"][f, 5]), 3),
                        "w2_gy": round(float(data["w2"][f, 6]), 3),
                        "mp_yaw": round(float(data["mp"][f, 0]), 3),
                        "w2_yaw": round(float(data["w2"][f, 0]), 3),
                    }
                )
            vm = _viseme(data["mp"][f])
            vw = _viseme(data["w2"][f])
            if vm != vw:
                mouth_dis.append(
                    {
                        "split": name,
                        "frame": int(f),
                        "mp": vm,
                        "w2": vw,
                        "mp_open": round(float(data["mp"][f, 9]), 3),
                        "mp_smile": round(float(data["mp"][f, 10]), 3),
                        "mp_o": round(float(data["mp"][f, 12]), 3),
                        "mp_u": round(float(data["mp"][f, 13]), 3),
                        "mp_close": round(float(data["mp"][f, 14]), 3),
                        "w2_open": round(float(data["w2"][f, 9]), 3),
                        "w2_smile": round(float(data["w2"][f, 10]), 3),
                        "w2_o": round(float(data["w2"][f, 12]), 3),
                        "w2_u": round(float(data["w2"][f, 13]), 3),
                        "w2_close": round(float(data["w2"][f, 14]), 3),
                    }
                )

    head_out = {}
    for key, vals in head.items():
        a = np.asarray(vals["mp"], dtype=np.float64)
        b = np.asarray(vals["w2"], dtype=np.float64)
        if len(a) >= 3 and np.std(a) > 1e-9:
            slope = float(np.polyfit(a, b, 1)[0])
        else:
            slope = float("nan")
        head_out[key] = {
            "n": len(a),
            "pearson_r": _pearson(a, b),
            "mae": float(np.mean(np.abs(a - b))) if len(a) else float("nan"),
            "median_abs": float(np.median(np.abs(a - b))) if len(a) else float("nan"),
            "w2_on_mp_slope": slope,
            "mp_range": [float(a.min()), float(a.max())] if len(a) else [None, None],
            "w2_range": [float(b.min()), float(b.max())] if len(b) else [None, None],
        }

    mouth_dim_out = {}
    for key, vals in mouth_dim.items():
        a = np.asarray(vals["mp"], dtype=np.float64)
        b = np.asarray(vals["w2"], dtype=np.float64)
        mouth_dim_out[key] = {
            "n": len(a),
            "pearson_r": _pearson(a, b),
            "mae": float(np.mean(np.abs(a - b))) if len(a) else float("nan"),
            "mp_mean": float(a.mean()) if len(a) else float("nan"),
            "w2_mean": float(b.mean()) if len(b) else float("nan"),
        }

    return {
        "n_frames": int(sum(blink_conf[0.5].values())),
        "n_mp_detected": n_mp_det,
        "blink": blink_out,
        "blink_disagreements": blink_dis,
        "gaze": {**gaze_conf, "disagreements": gaze_dis},
        "mouth": {
            **mouth_conf,
            "disagreements": mouth_dis,
            "dimensions": mouth_dim_out,
        },
        "head_pose": head_out,
    }


def candidate_stats(
    data_by_split: dict[str, dict],
    primary: dict[tuple[str, int], str],
) -> dict:
    all_frames = _stats_for_scope(data_by_split, primary=None)
    selected = _stats_for_scope(data_by_split, primary=primary)

    # Landmark support: does geometry agree more with MP or W2?
    support = {}
    specs = {
        "ear_l_vs_blink_l": ("ear_l", "blink_l", 3),
        "ear_r_vs_blink_r": ("ear_r", "blink_r", 4),
        "gap_ratio_vs_open": ("mouth_gap_ratio", "open", 9),
        "smile_geom_vs_smile": ("smile_geom", "smile", 10),
        "iris_gx_vs_gaze_x": ("iris_gx", "gaze_x", 5),
        "iris_gy_vs_gaze_y": ("iris_gy", "gaze_y", 6),
        "nose_offset_vs_yaw": ("nose_offset", "yaw", 0),
    }
    for key, (feat, dim, idx) in specs.items():
        mp_vals, w2_vals, geom_vals = [], [], []
        for data in data_by_split.values():
            for f in range(data["n"]):
                gv = float(data["geom"][feat][f])
                if not np.isfinite(gv) or not bool(data["detected_mp"][f]):
                    continue
                mp_vals.append(float(data["mp"][f, idx]))
                w2_vals.append(float(data["w2"][f, idx]))
                geom_vals.append(gv)
        support[key] = {
            "n": len(geom_vals),
            "r_geom_mp": _pearson(np.asarray(geom_vals), np.asarray(mp_vals)),
            "r_geom_w2": _pearson(np.asarray(geom_vals), np.asarray(w2_vals)),
        }

    # MediaPipe mouth-zero examples: MP says closed, W2 says expression.
    # W2 mouth_o is systematically high on both pilots, so the primary rule
    # excludes O and uses open/smile/U; the O-inclusive count is reported too.
    zero_examples = []
    zero_any = 0
    zero_examples_all = 0
    zero_any_all = 0
    for name, data in data_by_split.items():
        for f in range(data["n"]):
            mp_mouth = float(np.max(data["mp"][f, [9, 10, 12, 13, 14]]))
            w2_mouth = float(np.max(data["w2"][f, [9, 10, 12, 13, 14]]))
            w2_expr = float(np.max(data["w2"][f, [9, 10, 13]]))
            if mp_mouth < 0.02 and w2_mouth > 0.3:
                zero_any_all += 1
            if mp_mouth < 0.02 and w2_expr > 0.3:
                zero_examples_all += 1
            if not bool(data["detected_mp"][f]):
                continue
            if mp_mouth < 0.02 and w2_mouth > 0.3:
                zero_any += 1
            if mp_mouth < 0.02 and w2_expr > 0.3:
                zero_examples.append(
                    {
                        "split": name,
                        "frame": int(f),
                        "mp_mouth_max": round(mp_mouth, 4),
                        "w2_expression_max": round(w2_expr, 3),
                        "w2_mouth_max": round(w2_mouth, 3),
                        "w2_open": round(float(data["w2"][f, 9]), 3),
                        "w2_smile": round(float(data["w2"][f, 10]), 3),
                        "w2_o": round(float(data["w2"][f, 12]), 3),
                        "w2_u": round(float(data["w2"][f, 13]), 3),
                        "w2_close": round(float(data["w2"][f, 14]), 3),
                        "mp_detected": int(bool(data["detected_mp"][f])),
                        "lm_ok": int(bool(data["lm_ok"][f])),
                        "mouth_gap_ratio": None
                        if not np.isfinite(data["geom"]["mouth_gap_ratio"][f])
                        else round(float(data["geom"]["mouth_gap_ratio"][f]), 4),
                    }
                )
    zero_examples.sort(key=lambda r: -r["w2_expression_max"])

    counts = Counter(primary.values())
    per_split = Counter(name for name, _ in primary)
    bins = {}
    for name, data in data_by_split.items():
        hist = [0] * N_BINS
        for (n, f) in primary:
            if n == name:
                hist[_frame_bin(f, data["n"])] += 1
        bins[name] = hist

    return {
        "status": "candidate_only_not_ground_truth",
        "generated_by": "scripts/h3_audit.py",
        "note": (
            "MediaPipe and W2 are both references. Agreement is not accuracy; "
            "disagreement frames are audit candidates, not W2 errors."
        ),
        "sampling": {
            "total": len(primary),
            "per_split": dict(per_split),
            "primary_stratum_counts": dict(counts),
            "targets": {
                "global": {
                    "gaze": 40,
                    "profile": 30,
                    "blink": 40,
                    "mouth": 50,
                    "neutral": 20,
                },
                "mouth_sub": MOUTH_TARGETS,
            },
            "temporal_bins": bins,
            "bin_definition": f"{N_BINS} equal frame bins per clip (124 frames)",
        },
        "all_frames": all_frames,
        "selected_180": selected,
        "landmark_support": support,
        "mp_mouth_zero_examples": {
            "count_open_smile_u_mp_detected": len(zero_examples),
            "count_including_o_mp_detected": zero_any,
            "count_open_smile_u_all_frames": zero_examples_all,
            "count_including_o_all_frames": zero_any_all,
            "primary_rule": (
                "MP detected; max(MP mouth open/smile/O/U/close) < 0.02 and "
                "max(W2 open/smile/U) > 0.3"
            ),
            "note": (
                "W2 mouth_o is high on nearly every frame, so the O-inclusive "
                "count is inflated; use the open/smile/U rule for examples. "
                "Frames without an MP face are excluded from the primary count."
            ),
            "examples_top40": zero_examples[:40],
        },
    }


# ---------------------------------------------------------------------------
# README
# ---------------------------------------------------------------------------


def write_readme(stats: dict) -> Path:
    counts = stats["sampling"]["primary_stratum_counts"]
    per_split = stats["sampling"]["per_split"]
    total = stats["sampling"]["total"]
    text = f"""# H3 人工审计集（E3）

状态：**候选审计集，未人工验证**。这里的所有 `mp_*` / `w2_*` 数值都是参考信号，
不是真值。`human_*` 列必须由人看视频/contact sheet 填写。

- 视频：`data/teacher/b2free/pilot/pilot_02_turn/pilot_02_turn_0.mp4`（124 帧，W2 检测 90/124，
  MediaPipe 92/124）与 `pilot_03_face_chain/pilot_03_face_chain_0.mp4`（124 帧，W2 120/124，
  MediaPipe 124/124）。
- 抽样：{total} 帧，pilot_02 {per_split.get('pilot_02_turn', 0)} 帧 +
  pilot_03 {per_split.get('pilot_03_face_chain', 0)} 帧。
- Primary stratum 计数：{dict(counts)}。
- 目标：gaze 40、profile 30、blink 40、mouth 50、neutral 20（允许重叠候选；
  实际每个帧只记一个 primary stratum，见 `frames.csv` 的 `notes`）。

## 文件

| 路径 | 内容 |
|---|---|
| `runs/h3_audit/frames.csv` | 180 行，schema 见下；`human_*` 为空 |
| `runs/h3_audit/first_pass.csv` | 可选：sheet_03 的 30 帧 first-pass 候选标注，**未验证** |
| `runs/h3_audit/sheet_00.png` … `sheet_05.png` | 6 张 5×6 contact sheet，每张 30 帧 |
| `runs/h3_audit/candidate_stats.json` | MP vs W2 候选一致率、分歧帧、landmark 支持度 |
| `runs/h3_audit/README.md` | 本文件 |

Sheet 00–02 是 pilot_02（按帧号排序），sheet 03–05 是 pilot_03。每张图：
face 220 px + 右侧三块 170×90 zoom（上：R eye / 画面左眼；中：L eye / 画面右眼；
下：mouth）。每帧 caption 四行：`mp` 的 pose/blink/gaze、`mp` 的嘴部五维、
`w2` 的 pose/blink/gaze、`w2` 的嘴部五维。`mp*` 表示 MediaPipe 该帧没有检测到脸，
数值可能不可靠。边框颜色 = primary stratum：
gaze 品红、profile 黄、blink 青、mouth 橙、neutral 绿。

分层是**候选桶**，不是真值：`profile` 可能包含个别正面帧（鼻尖/landmark 偏移），
`mouth_U` 可能包含 MP 的假 U，`neutral` 可能包含 W2 判低但画面在微笑的帧。
以 face/zoom 为准，不要用桶名反推标签。

`first_pass.csv` 是 sheet_03（pilot_03 前 30 帧）的视觉 first-pass，只用于
对照和启动人工标注，**不是验证过的标签**。每行 `notes` 以
`candidate, not verified;` 开头，`status=candidate_not_verified`。正式结论必须用
`frames.csv` 的 `human_*` 列，并完成下面的复标一致性检查。

## CSV schema

| 列 | 含义 / 取值 |
|---|---|
| `split` | `pilot_02_turn` / `pilot_03_face_chain` |
| `frame` | 视频帧号 0–123 |
| `sheet`, `tile` | 对应 `sheet_XX.png` 的第 `tile` 个 tile（0–29，row-major） |
| `mp_yaw/pitch/roll` | MediaPipe 18D 头姿，约 −1..1 |
| `mp_blink_l/r` | MediaPipe 闭眼分数 0..1（l/r 是**角色**左/右眼） |
| `mp_gaze_x/y` | MediaPipe 凝视，约 −1..1 |
| `mp_mouth_open/smile/o/u/close` | MediaPipe 嘴部 0..1 |
| `w2_*` | W2 回归器 raw 预测，同名同量纲；未做校准 |
| `human_yaw/pitch/roll` | 五档整数：−2,−1,0,+1,+2 |
| `human_blink_l/r` | 0 = 睁开，0.5 = 半闭/不确定，1 = 闭合 |
| `human_gaze_dir` | 9 方向：`LU,CU,RU,LC,CC,RC,LD,CD,RD` |
| `human_mouth_viseme` | `neutral, smile, open, O, U, frown, close` 单选 |
| `human_strength` | 0 / 0.5 / 1 |
| `human_confidence` | 0–1（建议 0/0.5/1；标注者对该帧的把握） |
| `notes` | 抽样信息，可追加 `ambiguous: ...`、`occluded: ...` 等 |

## 标注规则

### 头姿（五档）

- `human_yaw`：+ = 鼻尖指向**画面左**（角色向自己的右转）；− = 鼻尖指向**画面右**
  （角色向自己的左转）。0 = 正面；±1 = 轻微；±2 = 明显 3/4 或接近侧脸。
  与 `mp_yaw` / `w2_yaw` 的符号一致。
- `human_pitch`：+ = 仰头/下巴抬起；− = 低头/下巴收。0 = 平视。
- `human_roll`：+ = 头顶向画面右倾；− = 头顶向画面左倾。0 = 正。
- 只标整数五档，不要写连续值。看不清时用 0 + `human_confidence=0.5`。

### Blink

- 分别标 `human_blink_l`（角色左眼，画面右眼）和 `human_blink_r`（角色右眼，
  画面左眼）。contact sheet 的 `L eye (img-R)` 对应 `human_blink_l`。
- 0 = 完全睁开；0.5 = 半闭/眼睑位置不确定/被刘海遮挡；1 = 闭合。
- 动漫 wink：闭的那只眼标 1，另一只标 0。不要因为“角色在笑”就把闭眼标 0。

### Gaze

- `human_gaze_dir` 是**画面坐标**：L/R = 虹膜偏向画面左/右，U/D = 偏上/偏下，
  C = 居中。例如 `LU` = 画面左上，`CC` = 正中。
- 以虹膜相对眼白的位置为准，不要用头姿代替 gaze。侧脸时一眼被遮住，
  用可见眼 + `human_confidence=0.5`，并在 `notes` 写 `gaze_occluded`。
- 两眼方向不一致时，标主导眼方向，`notes` 写 `divergent_gaze`。

### Mouth viseme

- 单选：`neutral`（放松/闭嘴）、`smile`（嘴角上扬，可闭唇）、`open`（下颌张开，
  非 O/U）、`O`（圆唇）、`U`（噘嘴/收圆）、`frown`（嘴角下压）、`close`（抿嘴/压唇）。
- `human_strength`：0 = 几乎不可见，0.5 = 中等，1 = 夸张/最大。
- 组合（例如 open+smile）选视觉主导的一个，另一个写进 `notes`，例如
  `also_smile=0.5`。不要为了“覆盖维度”硬选。
- `close` 与 `neutral` 的边界很细：只有明确看到嘴唇压紧/变薄才标 `close`。

## 30 帧复标一致性

1. 第一遍：按 `frames.csv` 顺序标完 180 帧；不要看 `first_pass.csv`（如果存在）。
2. 至少隔 24 h，从 180 帧中固定抽 30 帧（建议 `sheet_00` 的全部 30 帧，
   或按 `tile` 每 6 帧抽 1 帧），**打乱顺序**后再标一遍，且不看第一遍答案。
3. 逐维计算 agreement：
   - blink：每眼三态 exact match；报告 left/right 分别的 agreement。
   - gaze：9 方向 exact match；可合并为 3×3（L/C/R × U/C/D）再算。
   - mouth：7 类 exact match；另报“只算非 neutral 帧”的 agreement。
   - head：五档 exact match；另报 ±1 内 agreement（off-by-one）。
4. 目标：每维 agreement ≥ 0.8。低于 0.8 的维度：
   - 检查规则是否歧义（尤其 `close` vs `neutral`、侧脸 gaze）；
   - 该维度不进入最终结论，或只报粗粒度（如 blink open/closed 二分类）。
5. 把复标结果另存 `runs/h3_audit/relabel_30.csv`，不要覆盖 `frames.csv`。

## 已知参考偏差（必须记住）

- **MediaPipe 嘴部在 H3 上几乎全 0**：pilot_02 的 `mouth_open/smile/O/U/close`
  最大值约 0.003/0.003/0.058/0.513/0.000；pilot_03 约 0.124/0.555/0.533/0.007/0.001。
  画面里明显张嘴/微笑/O/U，MP 仍可能给 0。**MP 的 0 不是“嘴闭着”的证据。**
- **W2 嘴部 O 维系统性偏高**：两段 pilot 的 `w2_mouth_o` 中位数都很高，
  不能把“W2 O 高”直接当成画面是 O 型嘴；必须看 zoom。
- **W2 头姿幅度压缩**：pilot_02 的 MP yaw 可到 +0.77/−0.91，W2 只到
  +0.23/−0.08；不要用 W2 的数值反推头姿档位。
- **MediaPipe 在侧脸/闭眼时会丢脸**：`mp*` / `mp_detected=0` 的帧，
  MP 的 blink/gaze 数值不可信；以画面 + landmark zoom 为准。
- **landmark zoom 也可能偏**：动漫眼型与 MediaPipe 478 网格不完全匹配，
  eye zoom 以上下眼睑是否可见为准；刘海遮挡时降低 confidence。

## 复现

```bash
.venv/Scripts/python.exe scripts/h3_audit.py
# 只重算统计/CSV，不重绘 sheet：
.venv/Scripts/python.exe scripts/h3_audit.py --skip-sheets
# 只重算候选统计：
.venv/Scripts/python.exe scripts/h3_audit.py --stats-only
```

零 API、零训练；只读视频/npz，只写 `runs/h3_audit/`。
"""
    path = OUT / "README.md"
    path.write_text(text, encoding="utf-8")
    print(f"[readme] {path}")
    return path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-sheets", action="store_true", help="skip PNG rendering")
    parser.add_argument(
        "--stats-only",
        action="store_true",
        help="only rewrite candidate_stats.json (skip CSV/README/sheets)",
    )
    args = parser.parse_args(argv)

    OUT.mkdir(parents=True, exist_ok=True)
    data_by_split = {name: load_split(name) for name in SPLITS}
    for name, data in data_by_split.items():
        print(
            f"[load] {name}: {data['n']} frames, mp_detected={int(data['detected_mp'].sum())}, "
            f"lm_ok={int(data['lm_ok'].sum())}"
        )
        data["scores"] = build_scores(data)

    primary, _ = select_frames(data_by_split)
    ordered = sorted(
        primary,
        key=lambda key: (list(SPLITS).index(key[0]), key[1]),
    )
    if len(ordered) != 180:
        raise RuntimeError(f"expected 180 selected frames, got {len(ordered)}")
    for name in SPLITS:
        n = sum(1 for (s, _) in ordered if s == name)
        if n != 90:
            raise RuntimeError(f"{name}: expected 90 selected frames, got {n}")

    stats = candidate_stats(data_by_split, primary)
    stats["sampling"]["selected_frames"] = [
        {"split": name, "frame": int(f), "primary": primary[(name, f)]}
        for name, f in ordered
    ]
    (OUT / "candidate_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[stats] {OUT / 'candidate_stats.json'}")

    if not args.stats_only:
        write_csv(ordered, primary, data_by_split)
        write_readme(stats)
    if not args.stats_only and not args.skip_sheets:
        render_sheets(ordered, primary, data_by_split)

    counts = Counter(primary.values())
    print("[counts] primary stratum:", dict(counts))
    print("[counts] per split:", dict(Counter(name for name, _ in ordered)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
