"""Rebuild W5 asset clips with W2-calibrated 18D labels (same frames/masks).

This isolates the label change for the downstream W5 comparison:

* source: ``data/teacher_whale/asset_mingyue`` (W1 MediaPipe labels)
* output: ``data/teacher_whale/asset_mingyue_w2`` (same frames/masks/regions)
* ``params.npz['motion']`` is replaced; the original is kept as ``motion_mp``.

Modes
-----
``w2_expression_mp_pose`` (default)
    dims 3..14 = W2 calibrated; dims 0..2 = MediaPipe head_deg / (30,20,20).
``w2_all``
    dims 0..14 = W2 calibrated (fixed camera).
``hybrid``
    MP head pose; W2 mouth_open/smile; MP frown/O/U/close; gaze/blink
    selectable.  W2's frown is a known H3 false positive, so it is excluded.
``mp``
    copy the source params (control).

    .venv/Scripts/python.exe scripts/relabel_asset_clips.py \
        --src data/teacher_whale/asset_mingyue \
        --dst data/teacher_whale/asset_mingyue_w2 \
        --mode w2_expression_mp_pose
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nru.motion import DIM_INDEX, NUM_DIMS, clamp_motion, velocity_from_motion  # noqa: E402

CLIPS = {
    "clip_000000": {
        "pred": "runs/label_regressor/eval/h3/pilot_03_face_chain_pred.npz",
        "labels": "tmp/verify/labels18/pilot_03_face_chain_0_labels.npz",
    },
    "clip_000001": {
        "pred": "runs/label_regressor/eval/h3/pilot_02_turn_pred.npz",
        "labels": "tmp/verify/labels18/pilot_02_turn_0_labels.npz",
    },
}
CALIB = "runs/label_regressor/calibration/calibration.json"
HEAD_SCALE = np.array([30.0, 20.0, 20.0], dtype=np.float32)


def _interp(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    idx = np.nonzero(valid)[0]
    if len(idx) == 0:
        raise ValueError("no valid frames")
    out = values.copy()
    flat = values.reshape(len(values), -1)
    target = out.reshape(len(out), -1)
    for col in range(flat.shape[1]):
        target[:, col] = np.interp(np.arange(len(values)), idx, flat[idx, col])
    return out


def relabel(src: Path, dst: Path, mode: str, blink_source: str, gaze_source: str = "w2") -> dict:
    calib = json.loads((ROOT / CALIB).read_text(encoding="utf-8"))
    coeff = np.array(
        [[calib["coeff"][name]["slope"], calib["coeff"][name]["intercept"]]
         for name in calib["coeff"]],
        dtype=np.float32,
    )  # (15,2) in DIM_NAMES order
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    metas = []
    for clip_id, spec in CLIPS.items():
        clip_dir = dst / clip_id
        src_params = np.load(src / clip_id / "params.npz", allow_pickle=False)
        motion_mp = np.asarray(src_params["motion"], dtype=np.float32)
        detected = np.asarray(src_params["detected"], dtype=bool) if "detected" in src_params else np.ones(len(motion_mp), bool)
        w2 = np.load(ROOT / spec["pred"])
        w2_motion = np.asarray(w2["motion"], dtype=np.float32)
        w2_valid = np.asarray(w2["valid"], dtype=bool)
        labels = np.load(ROOT / spec["labels"])
        head_deg = np.asarray(labels["head_deg"], dtype=np.float32)
        mp_valid = np.asarray(labels["detected"], dtype=bool)
        if len(w2_motion) != len(motion_mp) or len(head_deg) != len(motion_mp):
            raise ValueError(f"{clip_id}: length mismatch")

        calibrated = w2_motion.copy()
        calibrated[:, :15] = calibrated[:, :15] * coeff[:, 0] + coeff[:, 1]
        # Per-character neutral: the H3 anime neutral sits far from the grey
        # mannequin zero (e.g. mouth_o ~0.5).  Match nru.labels.regressor.h3's
        # _align_neutral (median of the first 3 valid frames), then apply the
        # grey-fitted slope; the intercept is dropped because neutral is now 0.
        first = np.nonzero(w2_valid)[0][:3]
        if len(first):
            neutral = np.median(w2_motion[first, 3:15], axis=0)
            calibrated[:, 3:15] = (w2_motion[:, 3:15] - neutral) * coeff[3:15, 0]
        # expression dims are non-negative; pose is signed
        calibrated[:, 3:15] = np.clip(calibrated[:, 3:15], 0.0, 1.0)
        calibrated[:, 0:3] = np.clip(calibrated[:, 0:3], -1.0, 1.0)
        calibrated[:, 15:18] = 0.0

        motion = calibrated.copy()
        if mode in ("w2_expression_mp_pose", "hybrid"):
            motion[:, 0:3] = np.clip(head_deg / HEAD_SCALE, -1.0, 1.0)
            motion[:, 0:3] = _interp(motion[:, 0:3], mp_valid)
        if mode == "mp":
            motion = motion_mp.copy()
        elif mode == "hybrid":
            # W2 open/smile track the mouth pixels better; W2 frown is a known
            # false positive on anime faces; rely on MP for the minor dims.
            motion[:, 11:15] = motion_mp[:, 11:15]
            motion[:, 7:9] = motion_mp[:, 7:9]  # keep MP brows; isolate mouth/head
            if gaze_source == "mp":
                motion[:, 5:7] = motion_mp[:, 5:7]
            else:
                motion[:, 5:7] = calibrated[:, 5:7]
        elif mode not in ("w2_expression_mp_pose", "w2_all"):
            raise ValueError(f"unknown mode {mode}")

        if blink_source == "mp":
            motion[:, 3:5] = motion_mp[:, 3:5]
        elif blink_source == "max":
            motion[:, 3:5] = np.maximum(motion[:, 3:5], motion_mp[:, 3:5])
        elif blink_source != "w2":
            raise ValueError(f"unknown blink source {blink_source}")

        # interpolate head and expression independently: MP can see a profile
        # frame where W2's expression is invalid, and vice versa.
        motion[:, 0:3] = _interp(motion[:, 0:3], mp_valid)
        motion[:, 3:15] = _interp(motion[:, 3:15], w2_valid)
        motion[:, 15:18] = 0.0
        motion = clamp_motion(motion)

        fps = float(json.loads((src / clip_id / "meta.json").read_text())["fps"])
        np.savez(
            clip_dir / "params.npz",
            motion=motion.astype(np.float32),
            velocity=velocity_from_motion(motion, fps=fps).astype(np.float32),
            frame=np.arange(len(motion), dtype=np.int32),
            detected=detected,
            motion_mp=motion_mp.astype(np.float32),
            motion_w2_raw=w2_motion.astype(np.float32),
            motion_w2_cal=calibrated.astype(np.float32),
            label_source=np.array(f"w2:{mode}:blink={blink_source}:gaze={gaze_source}"),
        )
        meta = json.loads((clip_dir / "meta.json").read_text(encoding="utf-8"))
        meta["label_source"] = f"w2:{mode}:blink={blink_source}:gaze={gaze_source}"
        meta["label_extractor"] = "W2 18D regressor + per-dim affine calibration"
        meta["label_source_sha256"] = None
        meta["params_extra"] = ["detected", "motion_mp", "motion_w2_raw", "motion_w2_cal"]
        meta["notes"] = (meta.get("notes", "") + " | labels replaced by W2 calibrated").strip(" |")
        (clip_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        metas.append({"clip_id": clip_id, "frames": int(len(motion)), "mode": mode, "blink": blink_source})
        print(f"[relabel] {clip_id}: {len(motion)} frames -> {clip_dir}")
    summary = {"src": str(src), "dst": str(dst), "mode": mode, "blink_source": blink_source, "gaze_source": gaze_source, "clips": metas}
    (dst / "relabel.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=ROOT / "data/teacher_whale/asset_mingyue")
    parser.add_argument("--dst", type=Path, default=ROOT / "data/teacher_whale/asset_mingyue_w2")
    parser.add_argument("--mode", choices=("w2_expression_mp_pose", "w2_all", "hybrid", "mp"), default="w2_expression_mp_pose")
    parser.add_argument("--blink-source", choices=("w2", "mp", "max"), default="w2")
    parser.add_argument("--gaze-source", choices=("w2", "mp"), default="w2")
    args = parser.parse_args(argv)
    print(json.dumps(relabel(args.src, args.dst, args.mode, args.blink_source, args.gaze_source), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
