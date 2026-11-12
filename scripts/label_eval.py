"""Evaluate the W1 MediaPipe label baseline against B2 drivers and sanity cases.

Pure numpy; runs in the normal training venv (no MediaPipe required).

    .venv/Scripts/python.exe scripts/label_eval.py

Outputs:
    runs/labels_baseline/eval_summary.json
    runs/labels_baseline/eval_summary.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from nru.motion import DIM_INDEX, DIM_NAMES  # noqa: E402

LABELS = ROOT / "runs" / "labels_baseline" / "clips"
DRIVER_LABELS = ROOT / "runs" / "labels_baseline" / "drivers"
DRIVERS = ROOT / "data" / "teacher" / "b2" / "drivers"
QA = ROOT / "data" / "teacher" / "b2" / "qa" / "qa_summary.json"
OUT = ROOT / "runs" / "labels_baseline"

# H3 clip -> (driver motion npz, driver label npz)
H3_SPECS = {
    "b2_expression_0": ("b2_expression/motion.npz", "b2_expression_1s_labels.npz"),
    "b2_head_turn_0": ("b2_head_turn/motion.npz", "b2_head_turn_1s_labels.npz"),
    "b2_camera_0": ("b2_camera/motion.npz", "b2_camera_1s_labels.npz"),
}
DRIVER_SPECS = {
    "b2_expression_1s": "b2_expression/motion.npz",
    "b2_head_turn_1s": "b2_head_turn/motion.npz",
    "b2_camera_1s": "b2_camera/motion.npz",
}
KEY_DIMS = (
    "head_yaw",
    "head_pitch",
    "head_roll",
    "eye_blink_l",
    "eye_blink_r",
    "eye_gaze_x",
    "eye_gaze_y",
    "mouth_open",
    "mouth_smile",
    "mouth_frown",
    "mouth_o",
    "mouth_u",
    "mouth_close",
)


def load(path: Path) -> np.ndarray:
    return np.load(path)["motion"].astype(np.float64)


def stats(motion: np.ndarray) -> dict[str, dict[str, float]]:
    out = {}
    for i, name in enumerate(DIM_NAMES):
        v = motion[:, i]
        out[name] = {
            "min": float(v.min()),
            "max": float(v.max()),
            "mean": float(v.mean()),
            "std": float(v.std()),
            "range": float(v.max() - v.min()),
        }
    return out


def pearson(a: np.ndarray, b: np.ndarray, lag: int = 0) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if lag > 0:
        a, b = a[:-lag], b[lag:]
    elif lag < 0:
        a, b = a[-lag:], b[:lag]
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 4:
        return float("nan")
    a, b = a[ok], b[ok]
    if a.std() < 1e-9 or b.std() < 1e-9:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def best_lag(a: np.ndarray, b: np.ndarray, max_lag: int = 8) -> dict[str, float]:
    best = {"r": float("nan"), "lag": 0}
    for lag in range(-max_lag, max_lag + 1):
        r = pearson(a, b, lag)
        if np.isfinite(r) and (not np.isfinite(best["r"]) or abs(r) > abs(best["r"])):
            best = {"r": float(r), "lag": int(lag)}
    return best


def compare_dims(
    driver: np.ndarray,
    observed: np.ndarray,
    dims: tuple[str, ...] = KEY_DIMS,
    max_lag: int = 8,
) -> dict[str, dict[str, float]]:
    out = {}
    for name in dims:
        i = DIM_INDEX[name]
        d, o = driver[:, i], observed[:, i]
        n = min(len(d), len(o))
        bl = best_lag(d[:n], o[:n], max_lag)
        dmax = float(np.max(np.abs(d[:n])))
        omax = float(np.max(np.abs(o[:n])))
        out[name] = {
            "r_lag0": pearson(d[:n], o[:n]),
            "best_r": bl["r"],
            "best_lag": bl["lag"],
            "driver_max": dmax,
            "observed_max": omax,
            "max_ratio": omax / dmax if dmax > 1e-6 else float("nan"),
            "driver_mean": float(np.mean(d[:n])),
            "observed_mean": float(np.mean(o[:n])),
            "driver_std": float(np.std(d[:n])),
            "observed_std": float(np.std(o[:n])),
        }
    return out


def jitter(motion: np.ndarray, dims: tuple[str, ...] = KEY_DIMS) -> dict[str, dict[str, float]]:
    out = {}
    for name in dims:
        i = DIM_INDEX[name]
        d = np.abs(np.diff(motion[:, i]))
        out[name] = {"mean_abs_delta": float(d.mean()), "max_abs_delta": float(d.max())}
    return out


def _read_rgb_video(path: Path) -> np.ndarray:
    import imageio.v2 as iio

    reader = iio.get_reader(str(path))
    try:
        frames = [np.asarray(f)[..., :3] for f in reader]
    finally:
        reader.close()
    if not frames:
        raise ValueError(path)
    return np.stack(frames)


def _mouth_dark_curve(path: Path) -> np.ndarray:
    """Same proxy as b2_qa: fraction of dark pixels in MOUTH_BOX."""
    frames = _read_rgb_video(path)
    crop = frames[:, 296:328, 215:300].astype(np.float32) / 255.0
    v = crop.max(axis=-1)
    return (v < 0.22).mean(axis=(1, 2))


def pixel_event_corr() -> dict[str, dict[str, float]]:
    """Correlate expression labels with the b2_qa pixel curves (full clip, best lag)."""
    if not QA.exists():
        return {}
    qa = json.loads(QA.read_text(encoding="utf-8"))
    out: dict[str, dict[str, float]] = {}
    specs = {
        "b2_expression_0": ("runs", "b2_expression"),
        "b2_head_turn_0": ("runs", "b2_head_turn"),
        "b2_camera_0": ("runs", "b2_camera"),
    }
    for clip, (section, key) in specs.items():
        if clip not in H3_SPECS:
            continue
        q = qa.get(section, {}).get(key)
        if q is None:
            continue
        m = load(LABELS / f"{clip}_labels.npz")
        c = q["curves"]
        out[clip] = {
            "jaw_vs_mouth_dark": best_lag(m[:, DIM_INDEX["mouth_open"]], np.asarray(c["mouth_dark"]), 6),
            "blink_vs_minus_eye_blue": {
                **best_lag(m[:, DIM_INDEX["eye_blink_l"]], -np.asarray(c["eye_blue"]), 6)
            },
            "smile_vs_mad": best_lag(m[:, DIM_INDEX["mouth_smile"]], np.asarray(c["mad"]), 6),
            "yaw_vs_minus_nose_x": best_lag(m[:, DIM_INDEX["head_yaw"]], -np.asarray(c["nose_x"]), 12),
        }
    # static_pose / proxy are not in b2_qa; compute the mouth proxy directly.
    for clip, mp4 in {
        "static_pose_0": ROOT / "data/teacher/b2/tests/static_pose/static_pose_0.mp4",
        "proxy_head_turn_0": ROOT / "data/teacher/b2/tests/proxy_head_turn_1s/proxy_head_turn_0.mp4",
    }.items():
        if not mp4.exists() or not (LABELS / f"{clip}_labels.npz").exists():
            continue
        m = load(LABELS / f"{clip}_labels.npz")
        out[clip] = {
            "jaw_vs_mouth_dark": best_lag(
                m[:, DIM_INDEX["mouth_open"]], _mouth_dark_curve(mp4), 6
            ),
        }
    return out


def fmt(v: float, nd: int = 3) -> str:
    if v is None or not np.isfinite(v):
        return "n/a"
    return f"{v:+.{nd}f}"


def paper_table(stats_by_clip: dict[str, dict], dims: tuple[str, ...] = KEY_DIMS) -> str:
    lines = [
        "| dim | " + " | ".join(stats_by_clip) + " |",
        "|---|" + "|".join("---:" for _ in stats_by_clip) + "|",
    ]
    for name in dims:
        cells = []
        for clip in stats_by_clip:
            s = stats_by_clip[clip][name]
            cells.append(f"{s['min']:+.3f} / {s['max']:+.3f}")
        lines.append(f"| `{name}` | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", type=Path, default=OUT / "eval_summary.json")
    ap.add_argument("--out-md", type=Path, default=OUT / "eval_summary.md")
    args = ap.parse_args()

    summary: dict = {"key_dims": list(KEY_DIMS)}

    # --- 1. per-clip label stats -------------------------------------------
    all_clips = list(H3_SPECS) + ["proxy_head_turn_0", "static_pose_0"]
    clip_stats = {}
    for clip in all_clips:
        p = LABELS / f"{clip}_labels.npz"
        if p.exists():
            clip_stats[clip] = stats(load(p))
    summary["clips"] = {
        clip: {"stats": s, "jitter": jitter(load(LABELS / f"{clip}_labels.npz"))}
        for clip, s in clip_stats.items()
    }

    # --- 2. estimator upper bound on the grey-mannequin drivers ------------
    driver_eval = {}
    for label_name, driver_rel in DRIVER_SPECS.items():
        p = DRIVER_LABELS / f"{label_name}_labels.npz"
        if not p.exists():
            continue
        drv = load(DRIVERS / driver_rel)
        obs = load(p)
        n = min(len(drv), len(obs))
        driver_eval[label_name] = compare_dims(drv[:n], obs[:n], max_lag=4)
    summary["driver_upper_bound"] = driver_eval

    # --- 3. H3 first second vs driver first second -------------------------
    h3_eval = {}
    for clip, (driver_rel, label_rel) in H3_SPECS.items():
        p = LABELS / f"{clip}_labels.npz"
        drv_p = DRIVERS / driver_rel
        if not (p.exists() and drv_p.exists()):
            continue
        drv = load(drv_p)
        obs = load(p)
        n = min(24, len(drv), len(obs))
        h3_eval[clip] = {
            "frames": n,
            "first_second": compare_dims(drv[:n], obs[:n], max_lag=6),
            "full_clip_stats": clip_stats.get(clip),
        }
    summary["h3_vs_driver_first_second"] = h3_eval

    # --- 4. static pose sanity check ---------------------------------------
    static = {}
    p = LABELS / "static_pose_0_labels.npz"
    if p.exists():
        m = load(p)
        static = {
            "truth_head_yaw": 0.9,
            "truth_mouth_open": 0.9,
            "extracted_head_yaw_absmax": float(np.max(np.abs(m[:, DIM_INDEX["head_yaw"]]))),
            "extracted_head_yaw_mean": float(np.mean(m[:, DIM_INDEX["head_yaw"]])),
            "extracted_mouth_open_absmax": float(np.max(m[:, DIM_INDEX["mouth_open"]])),
            "extracted_mouth_open_mean": float(np.mean(m[:, DIM_INDEX["mouth_open"]])),
            "frames": int(len(m)),
        }
    summary["static_pose"] = static

    # --- 5. Gemini stills ---------------------------------------------------
    images = {}
    for name, rel in {
        "gemini_pose_90": "gemini_pose_v1_0_labels.npz",
        "gemini_yaw45_from_profile": "gemini_yaw45_from_profile_v1_0_labels.npz",
        "gemini_pose30": "gemini_pose30_v1_0_labels.npz",
        "gemini_yaw30": "gemini_yaw30_v1_0_labels.npz",
    }.items():
        p = LABELS / rel
        if not p.exists():
            continue
        d = np.load(p)
        m = d["motion"]
        images[name] = {
            "detected": bool(d["detected"][0]),
            "head_yaw": float(m[0, DIM_INDEX["head_yaw"]]),
            "head_yaw_deg": float(d["head_deg"][0, 0]),
            "head_pitch_deg": float(d["head_deg"][0, 1]),
            "head_roll_deg": float(d["head_deg"][0, 2]),
            "mouth_open": float(m[0, DIM_INDEX["mouth_open"]]),
        }
    summary["gemini_images"] = images

    # --- 6. pixel event correlation (indicative, not frame truth) ----------
    summary["pixel_event_corr"] = pixel_event_corr()

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # --- markdown -----------------------------------------------------------
    md = ["# W1 label baseline evaluation (generated)", ""]
    md.append("## Per-clip key dimension ranges (min / max), main H3 runs")
    md.append("")
    md.append(paper_table({k: clip_stats[k] for k in H3_SPECS if k in clip_stats}))
    md.append("")
    md.append("## Per-clip key dimension ranges, B2 tests")
    md.append("")
    md.append(paper_table({k: clip_stats[k] for k in ("proxy_head_turn_0", "static_pose_0") if k in clip_stats}))
    md.append("")
    md.append("## Driver upper bound (same grey-mannequin domain, 24 frames)")
    md.append("")
    for label_name, ev in driver_eval.items():
        md.append(f"### {label_name}")
        md.append("")
        md.append("| dimension | r@0 | best r (lag) | driver max | extracted max | max ratio |")
        md.append("|---|---:|---:|---:|---:|---:|")
        for name in KEY_DIMS:
            e = ev[name]
            md.append(
                f"| `{name}` | {fmt(e['r_lag0'])} | {fmt(e['best_r'])} ({e['best_lag']:+d}) | "
                f"{e['driver_max']:.3f} | {e['observed_max']:.3f} | {e['max_ratio']:.2f} |"
            )
        md.append("")
    md.append("## H3 first 1 s vs driver first 1 s (distribution / indicative correlation only)")
    md.append("")
    for clip, ev in h3_eval.items():
        md.append(f"### {clip}")
        md.append("")
        md.append("| dimension | r@0 | best r (lag) | driver max | H3 max | max ratio |")
        md.append("|---|---:|---:|---:|---:|---:|")
        for name in KEY_DIMS:
            e = ev["first_second"][name]
            md.append(
                f"| `{name}` | {fmt(e['r_lag0'])} | {fmt(e['best_r'])} ({e['best_lag']:+d}) | "
                f"{e['driver_max']:.3f} | {e['observed_max']:.3f} | {e['max_ratio']:.2f} |"
            )
        md.append("")
    md.append("## Static pose sanity")
    md.append("")
    md.append("```json")
    md.append(json.dumps(static, indent=2))
    md.append("```")
    md.append("")
    md.append("## Gemini stills")
    md.append("")
    md.append("```json")
    md.append(json.dumps(images, indent=2))
    md.append("```")
    md.append("")
    md.append("## Pixel event correlation (indicative)")
    md.append("")
    md.append("```json")
    md.append(json.dumps(summary["pixel_event_corr"], indent=2))
    md.append("```")
    args.out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {args.out_json}")
    print(f"wrote {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
