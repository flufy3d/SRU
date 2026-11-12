"""Event-level metrics for the H3 human audit set.

Reads ``runs/h3_audit/frames.csv`` (filled by the main agent) plus the W1/W2
curves and reports blink F1, gaze direction accuracy and mouth-viseme accuracy.

    .venv/Scripts/python.exe scripts/eval_h3_audit.py
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nru.motion import DIM_INDEX  # noqa: E402

W2 = {
    "pilot_02_turn": ROOT / "runs/label_regressor/eval/h3/pilot_02_turn_pred.npz",
    "pilot_03_face_chain": ROOT / "runs/label_regressor/eval/h3/pilot_03_face_chain_pred.npz",
}
MP = {
    "pilot_02_turn": ROOT / "tmp/verify/labels18/pilot_02_turn_0_labels.npz",
    "pilot_03_face_chain": ROOT / "tmp/verify/labels18/pilot_03_face_chain_0_labels.npz",
}
HYBRID = {
    "pilot_02_turn": ROOT / "data/teacher_whale/asset_mingyue_hybrid/clip_000001/params.npz",
    "pilot_03_face_chain": ROOT / "data/teacher_whale/asset_mingyue_hybrid/clip_000000/params.npz",
}
HARD = {
    "pilot_02_turn": ROOT / "runs/label_regressor_hard/eval/h3/pilot_02_turn_pred.npz",
    "pilot_03_face_chain": ROOT / "runs/label_regressor_hard/eval/h3/pilot_03_face_chain_pred.npz",
}
GAZE_DIRS = ("CC", "LC", "RC", "CU", "CD", "LU", "LD", "RU", "RD")


def _gaze_dir(x: float, y: float, threshold: float = 0.2) -> str:
    h = "L" if x < -threshold else "R" if x > threshold else "C"
    v = "U" if y > threshold else "D" if y < -threshold else "C"
    return v + h


def _mouth_viseme(row: np.ndarray) -> str:
    names = ("neutral", "open", "smile", "frown", "O", "U", "close")
    dims = ("mouth_open", "mouth_smile", "mouth_frown", "mouth_o", "mouth_u", "mouth_close")
    values = np.array([row[DIM_INDEX[n]] for n in dims], dtype=np.float64)
    if float(values.max()) < 0.2:
        return "neutral"
    return names[1 + int(np.argmax(values))]


def _f1(tp: int, fp: int, fn: int) -> float:
    return 2 * tp / max(1, 2 * tp + fp + fn)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=ROOT / "runs/h3_audit/frames.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/h3_audit/metrics.json")
    args = parser.parse_args(argv)
    if not args.csv.exists():
        raise FileNotFoundError(f"{args.csv}; run scripts/h3_audit.py and fill the human columns")
    rows = list(csv.DictReader(args.csv.open(encoding="utf-8")))
    rows = [r for r in rows if r.get("human_confidence", "").strip() not in ("", "0")]
    if not rows:
        raise ValueError("no rows with human_confidence; fill the audit CSV first")

    cache = {}
    for key, path in W2.items():
        cache[key] = {
            "w2": np.load(path)["motion"],
            "mp": np.load(MP[key])["motion"],
            "hybrid": np.load(HYBRID[key])["motion"],
            "hard": np.load(HARD[key])["motion"] if HARD[key].exists() else np.load(path)["motion"],
        }

    blink = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "n": 0})
    blink_pairs = defaultdict(list)
    gaze = defaultdict(lambda: {"ok": 0, "n": 0, "confusion": Counter()})
    mouth = defaultdict(lambda: {"ok": 0, "n": 0, "confusion": Counter()})
    for r in rows:
        split = r["split"]
        frame = int(r["frame"])
        c = cache[split]
        for source in ("w2", "mp", "hybrid", "hard"):
            motion = c[source][frame]
            # blink: treat human >= 0.5 as closed, per eye
            for eye, col in (("l", "human_blink_l"), ("r", "human_blink_r")):
                human = float(r[col])
                if 0.25 < human < 0.75:
                    continue  # half/uncertain: not used for the binary F1
                pred = float(motion[3 + (eye == "r")])
                blink_pairs[(source, eye)].append((human, pred))
                if human >= 0.75 and pred >= 0.5:
                    blink[(source, eye)]["tp"] += 1
                elif human <= 0.25 and pred >= 0.5:
                    blink[(source, eye)]["fp"] += 1
                elif human >= 0.75 and pred < 0.5:
                    blink[(source, eye)]["fn"] += 1
                blink[(source, eye)]["n"] += 1
            # gaze direction
            human_g = r.get("human_gaze_dir", "").strip().upper()
            if human_g in GAZE_DIRS:
                pred_g = _gaze_dir(float(motion[DIM_INDEX["eye_gaze_x"]]), float(motion[DIM_INDEX["eye_gaze_y"]]))
                gaze[source]["n"] += 1
                gaze[source]["ok"] += int(pred_g == human_g)
                gaze[source]["confusion"][f"{human_g}->{pred_g}"] += 1
            # mouth viseme
            human_m = r.get("human_mouth_viseme", "").strip()
            if human_m:
                pred_m = _mouth_viseme(motion)
                mouth[source]["n"] += 1
                mouth[source]["ok"] += int(pred_m == human_m)
                mouth[source]["confusion"][f"{human_m}->{pred_m}"] += 1

    report = {"rows": len(rows), "blink": {}, "gaze": {}, "mouth": {}}
    for key, v in blink.items():
        report["blink"][f"{key[0]}_{key[1]}"] = {
            "n": v["n"], "f1": _f1(v["tp"], v["fp"], v["fn"]),
            "precision": v["tp"] / max(1, v["tp"] + v["fp"]),
            "recall": v["tp"] / max(1, v["tp"] + v["fn"]),
            "tp": v["tp"], "fp": v["fp"], "fn": v["fn"],
        }
    for key, pairs in blink_pairs.items():
        arr = np.array(pairs, dtype=np.float64)
        sweep = {}
        for th in (0.2, 0.25, 0.3, 0.35, 0.4, 0.5):
            tp = int(((arr[:, 0] >= 0.75) & (arr[:, 1] >= th)).sum())
            fp = int(((arr[:, 0] <= 0.25) & (arr[:, 1] >= th)).sum())
            fn = int(((arr[:, 0] >= 0.75) & (arr[:, 1] < th)).sum())
            sweep[str(th)] = {"f1": _f1(tp, fp, fn), "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn)}
        report["blink"][f"{key[0]}_{key[1]}"]["threshold_sweep"] = sweep
    for source, v in gaze.items():
        # coarse L/C/R accuracy (ignore vertical)
        rows_g = [(r["human_gaze_dir"], source) for r in rows if r.get("human_gaze_dir", "").strip().upper() in GAZE_DIRS]
        ok3 = n3 = 0
        for r in rows:
            human = r.get("human_gaze_dir", "").strip().upper()
            if human not in GAZE_DIRS:
                continue
            split = r["split"]; frame = int(r["frame"])
            pred = cache[split][source][frame]
            pred3 = _gaze_dir(float(pred[DIM_INDEX["eye_gaze_x"]]), 0.0)[0]
            human3 = human[1]  # second char is L/C/R
            ok3 += int(pred3 == human3)
            n3 += 1
        report["gaze"][source] = {
            "n": v["n"], "accuracy": v["ok"] / max(1, v["n"]),
            "accuracy_3class": ok3 / max(1, n3),
            "confusion": dict(v["confusion"].most_common(20)),
        }
    for source, v in mouth.items():
        nonneutral = sum(1 for r in rows if r.get("human_mouth_viseme", "").strip() not in ("", "neutral"))
        ok_non = sum(1 for r in rows if r.get("human_mouth_viseme", "").strip() not in ("", "neutral")
                     and _mouth_viseme(cache[r["split"]][source][int(r["frame"])]) == r["human_mouth_viseme"].strip())
        report["mouth"][source] = {
            "n": v["n"], "accuracy": v["ok"] / max(1, v["n"]),
            "accuracy_non_neutral": ok_non / max(1, nonneutral),
            "confusion": dict(v["confusion"].most_common(20)),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
