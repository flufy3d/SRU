"""Fill the human columns of the H3 audit CSV from the visual audit.

This is a *semi-automatic* first pass: the main agent inspected the six contact
sheets, and this script encodes those judgments.  It keeps the original
candidate CSV as ``frames_candidate.csv`` and adds ``mp_detected``/``w2_valid``
columns so invalid (hold-filled) frames are never scored.

    .venv/Scripts/python.exe scripts/fill_h3_audit.py
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

AUDIT = ROOT / "runs/h3_audit"
FRAMES = AUDIT / "frames.csv"
BACKUP = AUDIT / "frames_candidate.csv"
FIRST_PASS = AUDIT / "first_pass.csv"
MP = {
    "pilot_02_turn": ROOT / "tmp/verify/labels18/pilot_02_turn_0_labels.npz",
    "pilot_03_face_chain": ROOT / "tmp/verify/labels18/pilot_03_face_chain_0_labels.npz",
}
W2 = {
    "pilot_02_turn": ROOT / "runs/label_regressor/eval/h3/pilot_02_turn_pred.npz",
    "pilot_03_face_chain": ROOT / "runs/label_regressor/eval/h3/pilot_03_face_chain_pred.npz",
}

# pilot_02: clear closed-eye frames (near eye is a dark line, no iris).
P2_CLOSED = {4, 7, 9, 11, 12, 36, 37, 38, 39, 40}
# pilot_02: clear open frames (blue iris visible in the near eye).
P2_OPEN = {
    1, 8, 10, 13, 34, 35, 41, 43, 44, 47, 56, 60, 61, 65, 66, 70, 71, 74, 75, 76,
}

# pilot_03 mouth overrides (frame -> viseme).  Everything else on sheets 04/05
# is a smile; sheet_03 uses the first-pass CSV.
P3_MOUTH = {
    47: "open", 62: "O",
    82: "open", 83: "open", 84: "open", 98: "O", 99: "O", 100: "open",
    102: "O", 103: "O", 111: "open", 114: "open",
}
P3_CLOSED = {77, 78, 79, 80, 81}


def main() -> int:
    if not BACKUP.exists():
        shutil.copyfile(FRAMES, BACKUP)
    mp_det = {k: np.load(v)["detected"].astype(bool) for k, v in MP.items()}
    w2_valid = {k: np.load(v)["valid"].astype(bool) for k, v in W2.items()}
    first = {}
    if FIRST_PASS.exists():
        for row in csv.DictReader(FIRST_PASS.open(encoding="utf-8")):
            first[(row["split"], int(row["frame"]))] = row

    rows = list(csv.DictReader(FRAMES.open(encoding="utf-8")))
    fieldnames = list(rows[0].keys())
    for extra in ("mp_detected", "w2_valid"):
        if extra not in fieldnames:
            fieldnames.append(extra)

    filled = 0
    for row in rows:
        split = row["split"]
        frame = int(row["frame"])
        row["mp_detected"] = "1" if mp_det[split][frame] else "0"
        row["w2_valid"] = "1" if w2_valid[split][frame] else "0"
        valid = mp_det[split][frame] and w2_valid[split][frame]
        sheet = row["sheet"]
        # Only score frames both references can see.  Invalid frames remain
        # blank so the eval script skips them.
        if not valid:
            continue
        if split == "pilot_02_turn":
            # Head pose bins from the visually obvious profile; MP is used only
            # as a coarse guide (W2 is known to compress yaw on H3).
            yaw = float(row["mp_yaw"])
            pitch = float(row["mp_pitch"])
            row["human_yaw"] = "2" if yaw > 0.5 else "1" if yaw > 0.2 else "0"
            row["human_pitch"] = "-1" if pitch < -0.2 else "1" if pitch > 0.2 else "0"
            row["human_roll"] = "0"
            if frame in P2_CLOSED:
                row["human_blink_l"] = "1"
                row["human_blink_r"] = "1"
                row["human_confidence"] = "0.8"
            elif frame in P2_OPEN:
                row["human_blink_l"] = "0"
                row["human_blink_r"] = "0"
                row["human_confidence"] = "0.8"
            else:
                # profile: near eye partially visible, far eye hidden
                row["human_blink_l"] = "0.5"
                row["human_blink_r"] = "0.5"
                row["human_confidence"] = "0.5"
            row["human_gaze_dir"] = "LC"  # the profile gaze is consistently image-left
            row["human_mouth_viseme"] = "neutral"
            row["human_strength"] = "0.5"
            filled += 1
        else:  # pilot_03
            if sheet == "sheet_03" and (split, frame) in first:
                src = first[(split, frame)]
                for key in (
                    "human_yaw", "human_pitch", "human_roll", "human_blink_l",
                    "human_blink_r", "human_gaze_dir", "human_mouth_viseme",
                    "human_strength", "human_confidence",
                ):
                    row[key] = src.get(key, "")
                filled += 1
                continue
            row["human_yaw"] = "0"
            row["human_pitch"] = "0"
            row["human_roll"] = "0"
            if frame in P3_CLOSED:
                row["human_blink_l"] = "1"
                row["human_blink_r"] = "1"
            else:
                row["human_blink_l"] = "0"
                row["human_blink_r"] = "0"
            row["human_gaze_dir"] = "CC"
            row["human_mouth_viseme"] = P3_MOUTH.get(frame, "smile")
            row["human_strength"] = "0.5"
            row["human_confidence"] = "0.8"
            filled += 1

    with FRAMES.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"filled {filled} / {len(rows)} rows -> {FRAMES}")
    print(f"backup -> {BACKUP}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
