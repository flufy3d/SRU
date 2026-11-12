"""Evaluate the W2 regressor on the designed `combo_test` split (unseen combos).

The 30 held-out `train` clips are a random sample, so their error is dominated
by a few trajectories.  `combo_test` is the A0 split whose active-dim sets and
amplitude signatures are explicitly absent from training: a much better probe
of compositional generalisation.

    .venv/Scripts/python.exe scripts/eval_combo_test.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nru.labels.regressor.dataset import FaceCropDataset, build_cache  # noqa: E402
from nru.labels.regressor.eval import evaluate_split, load_checkpoint  # noqa: E402
from nru.labels.regressor.train import load_config  # noqa: E402


def main() -> int:
    config = load_config(ROOT / "configs" / "label_regressor.yaml")
    data = config["data"]
    cache = ROOT / data["cache_dir"]
    meta_path = cache / "combo_test" / "cache_meta.json"
    if not meta_path.exists():
        print("[cache] building combo_test")
        build_cache(ROOT / data["root"], "combo_test", cache, pad=float(data["crop_pad"]),
                    size=int(data["cache_size"]), quality=95, workers=1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _, payload = load_checkpoint(ROOT / "runs/label_regressor/best.pth", device)
    clips = sorted(json.loads((ROOT / data["split_file"]).read_text())["val"])
    # combo_test clip ids are independent of the train split
    from nru.labels.regressor.dataset import scan_clip_records

    records = scan_clip_records(ROOT / data["root"], split="combo_test")
    ids = [r.clip_id for r in records]
    dataset = FaceCropDataset(
        ROOT / data["root"], "combo_test", cache, clip_ids=ids,
        size=int(data["cache_size"]), pad=float(data["crop_pad"]), train=False,
        augment=False, head_cam_threshold=float(data["head_cam_threshold"]),
        apparent_head=True, seed=int(config.get("seed", 0)),
    )
    result = evaluate_split(model, dataset, device, batch_size=128, num_workers=0,
                            amp=str(config["train"]["amp"]))
    summary = {
        "num_frames": result["num_frames"],
        "clips": ids,
        "groups": result["groups"],
        "groups_apparent": result["groups_apparent"],
        "dims": result["dims"],
        "dims_apparent": result["dims_apparent"],
    }
    # per-clip RMS
    idx = result["indices"]
    clip_of = np.array(ids)[idx // 120]
    pred, target = result["pred"], result["target"]
    per_clip = {}
    for clip in ids:
        sel = clip_of == clip
        per_clip[clip] = {
            "face15": float(np.sqrt(np.mean((pred[sel, :15] - target[sel, :15]) ** 2))),
            **{d: float(np.sqrt(np.mean((pred[sel, i] - target[sel, i]) ** 2)))
               for i, d in enumerate(("head_yaw", "eye_blink_l", "eye_gaze_x", "eye_gaze_y",
                                       "mouth_open", "mouth_smile", "mouth_o", "mouth_u", "mouth_close"))},
        }
    summary["per_clip"] = per_clip
    np.savez_compressed(
        ROOT / "runs/label_regressor/eval/eval_combo_test_curves.npz",
        pred=result["pred"].astype(np.float32),
        target=result["target"].astype(np.float32),
        indices=result["indices"].astype(np.int64),
    )
    out = ROOT / "runs/label_regressor/eval/eval_combo_test.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("dims", "dims_apparent", "per_clip")}, indent=2))
    print("\n| dim | RMS | r |")
    for d in ("head_yaw", "head_pitch", "head_roll", "eye_blink_l", "eye_blink_r",
              "eye_gaze_x", "eye_gaze_y", "mouth_open", "mouth_smile", "mouth_frown",
              "mouth_o", "mouth_u", "mouth_close"):
        v = summary["dims"][d]
        print(f"| `{d}` | {v['rms']:.4f} | {v['corr']:+.3f} |")
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
