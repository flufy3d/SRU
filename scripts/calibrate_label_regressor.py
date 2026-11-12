"""Per-dim affine calibration for the W2 18D regressor.

The regressor systematically shrinks the tails (least-squares slope 0.81-0.95).
A single global affine per dimension removes most of that bias; this script
estimates it with **clip-level cross-fitting** so the reported numbers are not
fitted on the evaluation frames.

    .venv/Scripts/python.exe scripts/calibrate_label_regressor.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nru.motion import DIM_NAMES  # noqa: E402

VAL = ROOT / "runs/label_regressor/eval/eval_grey_val_curves.npz"
COMBO = ROOT / "runs/label_regressor/eval/eval_combo_test_curves.npz"
SPLIT = ROOT / "runs/label_regressor/split.json"
OUT = ROOT / "runs/label_regressor/calibration"


def _rms(a: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(a))))


def _fit(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    if float(np.std(x)) < 1e-8:
        return np.array([0.0, float(np.mean(y))], dtype=np.float64)
    return np.polyfit(x, y, 1)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    val = np.load(VAL)
    pred = val["pred"][:, :15].astype(np.float64)
    target = val["target"][:, :15].astype(np.float64)
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    clips = sorted(split["val"])
    clip_of = np.repeat(np.array(clips), 120)
    if len(clip_of) != len(pred):
        raise ValueError(f"clip/frame mismatch: {len(clip_of)} vs {len(pred)}")

    # 5-fold cross-fitting by clip: never fit and score the same trajectory.
    rng = np.random.default_rng(0)
    order = rng.permutation(len(clips))
    folds = np.array_split(order, 5)
    calibrated = np.zeros_like(pred)
    for fold in folds:
        held = {clips[int(i)] for i in fold}
        test = np.array([c in held for c in clip_of])
        train = ~test
        for j in range(15):
            coeff = _fit(target[train, j], pred[train, j])
            calibrated[test, j] = np.polyval(coeff, target[test, j])

    full_coeff = np.stack([_fit(target[:, j], pred[:, j]) for j in range(15)])
    result = {
        "method": "per-dim affine, 5-fold cross-fitted by clip",
        "folds": 5,
        "clips": len(clips),
        "frames": int(len(pred)),
        "coeff": {name: {"slope": float(full_coeff[j, 0]), "intercept": float(full_coeff[j, 1])}
                  for j, name in enumerate(DIM_NAMES[:15])},
        "dims": {},
        "groups": {},
    }
    for j, name in enumerate(DIM_NAMES[:15]):
        result["dims"][name] = {
            "raw_rms": _rms(pred[:, j] - target[:, j]),
            "cal_rms": _rms(calibrated[:, j] - target[:, j]),
            "raw_corr": float(np.corrcoef(pred[:, j], target[:, j])[0, 1]),
            "cal_corr": float(np.corrcoef(calibrated[:, j], target[:, j])[0, 1]),
            "slope": float(full_coeff[j, 0]),
            "intercept": float(full_coeff[j, 1]),
        }
    groups = {
        "head": DIM_NAMES[:3],
        "eyes": DIM_NAMES[3:7],
        "brows": DIM_NAMES[7:9],
        "mouth": DIM_NAMES[9:15],
        "face15": DIM_NAMES[:15],
    }
    for name, dims in groups.items():
        idx = [DIM_NAMES.index(d) for d in dims]
        result["groups"][name] = {
            "raw_rms": _rms(pred[:, idx] - target[:, idx]),
            "cal_rms": _rms(calibrated[:, idx] - target[:, idx]),
        }

    # Apply the full-val calibration to combo_test (unseen combinations).
    if COMBO.exists():
        combo = np.load(COMBO)
        cp = combo["pred"][:, :15].astype(np.float64)
        ct = combo["target"][:, :15].astype(np.float64)
        cc = np.stack([np.polyval(full_coeff[j], ct[:, j]) for j in range(15)], axis=1)
        result["combo_test"] = {
            "dims": {
                name: {"raw_rms": _rms(cp[:, j] - ct[:, j]), "cal_rms": _rms(cc[:, j] - ct[:, j])}
                for j, name in enumerate(DIM_NAMES[:15])
            },
            "groups": {
                name: {
                    "raw_rms": _rms(cp[:, [DIM_NAMES.index(d) for d in dims]] - ct[:, [DIM_NAMES.index(d) for d in dims]]),
                    "cal_rms": _rms(cc[:, [DIM_NAMES.index(d) for d in dims]] - ct[:, [DIM_NAMES.index(d) for d in dims]]),
                }
                for name, dims in groups.items()
            },
        }

    (OUT / "calibration.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    lines = [
        "# W2 per-dim calibration (5-fold by clip)",
        "",
        "| dim | raw RMS | calibrated RMS | slope |",
        "|---|---:|---:|---:|",
    ]
    for name in DIM_NAMES[:15]:
        d = result["dims"][name]
        lines.append(f"| `{name}` | {d['raw_rms']:.4f} | **{d['cal_rms']:.4f}** | {d['slope']:.3f} |")
    lines += ["", "| group | raw | calibrated |", "|---|---:|---:|"]
    for name, g in result["groups"].items():
        lines.append(f"| {name} | {g['raw_rms']:.4f} | **{g['cal_rms']:.4f}** |")
    if "combo_test" in result:
        lines += ["", "## combo_test transfer", "", "| group | raw | calibrated |", "|---|---:|---:|"]
        for name, g in result["combo_test"]["groups"].items():
            lines.append(f"| {name} | {g['raw_rms']:.4f} | **{g['cal_rms']:.4f}** |")
    (OUT / "calibration.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
