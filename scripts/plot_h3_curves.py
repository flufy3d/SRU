"""Plot H3 label curves: MediaPipe vs W2 vs E2 on the two pilots.

    .venv/Scripts/python.exe scripts/plot_h3_curves.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SPECS = [
    ("pilot_02_turn", "pilot_02_turn_0"),
    ("pilot_03_face_chain", "pilot_03_face_chain_0"),
]
DIMS = [
    ("eye_blink_l", 3), ("eye_blink_r", 4),
    ("eye_gaze_x", 5), ("eye_gaze_y", 6),
    ("mouth_open", 9), ("mouth_smile", 10),
]


def main() -> int:
    out_dir = ROOT / "runs/label_regressor_hard/eval/h3"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, stem in SPECS:
        mp = np.load(ROOT / f"tmp/verify/labels18/{stem}_labels.npz")
        w2 = np.load(ROOT / f"runs/label_regressor/eval/h3/{name}_pred.npz")
        e2 = np.load(ROOT / f"runs/label_regressor_hard/eval/h3/{name}_pred.npz")
        mp_m, mp_d = mp["motion"], mp["detected"].astype(bool)
        w2_m, w2_v = w2["motion"], w2["valid"].astype(bool)
        e2_m, e2_v = e2["motion"], e2["valid"].astype(bool)
        n = min(len(mp_m), len(w2_m), len(e2_m))
        x = np.arange(n)
        figure, axes = plt.subplots(3, 2, figsize=(13, 8), dpi=130, sharex=True)
        for axis, (dim, index) in zip(axes.reshape(-1), DIMS):
            axis.plot(x, mp_m[:n, index], color="#777777", linewidth=1.2, label="MediaPipe")
            axis.plot(x, w2_m[:n, index], color="#2b6cb0", linewidth=1.4, label="W2")
            axis.plot(x, e2_m[:n, index], color="#dd6b20", linewidth=1.4, label="E2 hard")
            axis.fill_between(x, -1.2, 1.2, where=~mp_d[:n], color="#eeeeee", alpha=0.6, step="mid")
            axis.set_ylim(-1.05, 1.05)
            axis.set_ylabel(dim, fontsize=9)
            axis.grid(alpha=0.25)
            axis.axhline(0, color="#cccccc", linewidth=0.6)
        axes[0, 0].legend(fontsize=8, loc="upper right")
        figure.suptitle(f"H3 {name}: MediaPipe vs W2 vs E2 (grey = MP no face)", fontsize=12)
        figure.tight_layout()
        path = out_dir / f"{name}_curves.png"
        figure.savefig(path)
        plt.close(figure)
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
