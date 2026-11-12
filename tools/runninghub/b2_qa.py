"""B2 teacher QA: contact sheets, grey leakage, background/identity, motion, flicker.

Everything is computed from the produced mp4s; no model or network access.

Outputs
-------
data/teacher/b2/runs/<name>/contact_sheet.png   12 frames, 4x3
data/teacher/b2/tests/<name>/contact_sheet.png
data/teacher/b2/qa/qa_summary.json              all scalar metrics + curves
data/teacher/b2/qa/background_ssim.csv          4x4 matrices (frame 0 and 60)
data/teacher/b2/qa/identity_hist_corr.csv

Usage:
    .venv/Scripts/python.exe tools/runninghub/b2_qa.py
"""

from __future__ import annotations

import csv
import json
import math
import sys
import warnings
from pathlib import Path

import imageio.v2 as iio
import numpy as np
from PIL import Image, ImageDraw
from skimage.color import rgb2gray, rgb2hsv, rgb2lab
from skimage.filters import gaussian, laplace
from skimage.feature import match_template
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from skimage.registration import phase_cross_correlation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from nru.motion import DIM_INDEX  # noqa: E402

B2 = ROOT / "data" / "teacher" / "b2"
RUNS = ["b2_head_turn", "b2_expression", "b2_camera", "b2_orbit"]
TESTS = ["length24", "ref2s", "ref5s_proxy", "camera_proxy"]
B1 = ROOT / "data" / "teacher" / "b1" / "final" / "mingyue_b1_final.png"
QA = B2 / "qa"

FACE_BOX = (170, 342, 150, 325)      # x0, x1, y0, y1
HAIR_BOX = (140, 372, 55, 180)
EYE_BOX = (185, 335, 238, 300)
MOUTH_BOX = (215, 300, 296, 328)
HEAD_CROP = (slice(48, 400), slice(96, 416))  # row, col
NOSE_PATCH = (238, 278, 272, 308)             # x0, x1, y0, y1 at frame 0
BG_STRIPS = [
    (slice(0, 64), slice(64, 448)),
    (slice(64, 448), slice(0, 64)),
    (slice(64, 448), slice(448, 512)),
]
NEAR_GRAY_S = 0.05
NEAR_GRAY_V = 0.25
NEAR_GRAY_FRAC = 0.25


# ---------------------------------------------------------------------------
# IO / basic image ops
# ---------------------------------------------------------------------------
def read_video(path: Path) -> np.ndarray:
    reader = iio.get_reader(str(path))
    frames = np.stack([reader.get_data(i) for i in range(reader.count_frames())])
    reader.close()
    return frames


def crop(img: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x0, x1, y0, y1 = box
    return img[y0:y1, x0:x1]


def hsv_crop(img: np.ndarray, box):
    return rgb2hsv(crop(img, box).astype(np.float32) / 255.0)


def gray(img: np.ndarray) -> np.ndarray:
    return rgb2gray(img.astype(np.float32) / 255.0)


def norm_hist(img: np.ndarray, box, bins=(12, 8, 8)) -> np.ndarray:
    hsv = hsv_crop(img, box)
    hist, _ = np.histogramdd(
        [hsv[..., 0].ravel(), hsv[..., 1].ravel(), hsv[..., 2].ravel()],
        bins=bins, range=[(0, 1), (0, 1), (0, 1)])
    hist = hist.ravel().astype(np.float64)
    return hist / max(hist.sum(), 1e-9)


def hist_corr(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 0 else float("nan")


def ssim_psnr(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """SSIM/PSNR over the union of the 3 background strips."""
    ssims, weights, se, n = [], [], 0.0, 0
    for rs, cs in BG_STRIPS:
        x = a[rs, cs].astype(np.float32)
        y = b[rs, cs].astype(np.float32)
        try:
            s = float(structural_similarity(x, y, channel_axis=2, data_range=255))
        except Exception:
            s = float("nan")
        ssims.append(s)
        weights.append(x.shape[0] * x.shape[1])
        diff = x - y
        se += float(np.sum(diff * diff))
        n += diff.size
    mse = se / max(n, 1)
    psnr = 10.0 * math.log10(255.0 * 255.0 / mse) if mse > 0 else 99.0
    return float(np.average(ssims, weights=weights)), float(psnr)


def phase_shift(ref: np.ndarray, mov: np.ndarray, crop_box) -> tuple[float, float]:
    rs, cs = crop_box
    a = gaussian(gray(ref[rs, cs]), 1.2)
    b = gaussian(gray(mov[rs, cs]), 1.2)
    try:
        shift, _, _ = phase_cross_correlation(a, b, upsample_factor=10,
                                             normalization=None)
        return float(shift[1]), float(shift[0])
    except Exception:
        return float("nan"), float("nan")


def _corr(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 4 or np.std(a[mask]) < 1e-9 or np.std(b[mask]) < 1e-9:
        return float("nan")
    return float(np.corrcoef(a[mask], b[mask])[0, 1])


def nose_track(frames: np.ndarray) -> np.ndarray:
    """Track the nose patch (x0, x1, y0, y1) with normalised correlation.

    Returns nose top-left x per frame, relative to frame 0.  Unlike a global
    phase correlation this is not confused by the static background, so it is
    the primary horizontal head-motion curve.
    """
    x0, x1, y0, y1 = NOSE_PATCH
    g0 = gray(frames[0])
    template = g0[y0:y1, x0:x1]
    xs = np.zeros(len(frames), dtype=np.float64)
    for t, frame in enumerate(frames):
        g = gray(frame)
        sx0, sx1 = max(0, x0 - 80), min(g.shape[1], x1 + 80)
        sy0, sy1 = max(0, y0 - 25), min(g.shape[0], y1 + 25)
        m = match_template(g[sy0:sy1, sx0:sx1], template)
        yy, xx = np.unravel_index(int(np.argmax(m)), m.shape)
        xs[t] = sx0 + xx
    return xs - xs[0]


def best_corr(driver: np.ndarray, observed: np.ndarray, max_lag: int = 12) -> dict:
    """Pearson r at the best lag (positive lag = observed is late)."""
    driver = np.asarray(driver, dtype=np.float64)
    observed = np.asarray(observed, dtype=np.float64)
    n = min(len(driver), len(observed))
    d = driver[:n]
    o = observed[:n]
    mask = np.isfinite(d) & np.isfinite(o)
    d, o = d[mask], o[mask]
    if len(d) < 4 or np.std(d) < 1e-8 or np.std(o) < 1e-8:
        return {"r": float("nan"), "lag": 0, "n": int(len(d))}
    best = {"r": 0.0, "lag": 0, "n": int(len(d))}
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            rr, oo = d[:len(d) - lag], o[lag:]
        else:
            rr, oo = d[-lag:], o[:len(o) + lag]
        if len(rr) < 4 or np.std(rr) < 1e-8 or np.std(oo) < 1e-8:
            continue
        r = float(np.corrcoef(rr, oo)[0, 1])
        if abs(r) > abs(best["r"]):
            best = {"r": r, "lag": int(lag), "n": int(len(rr))}
    return best


def window_means(values: np.ndarray, fps: int = 24) -> list[float]:
    out = []
    for s in range(0, len(values), fps):
        chunk = values[s:s + fps]
        chunk = chunk[np.isfinite(chunk)]
        out.append(float(chunk.mean()) if len(chunk) else float("nan"))
    return out


# ---------------------------------------------------------------------------
# Per-video metrics
# ---------------------------------------------------------------------------
def contact_sheet(frames: np.ndarray, path: Path, tile: int = 256) -> None:
    idx = np.linspace(0, len(frames) - 1, 12).round().astype(int)
    cols, rows = 4, 3
    sheet = Image.new("RGB", (cols * tile, rows * tile), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    for k, i in enumerate(idx):
        im = Image.fromarray(frames[i]).resize((tile, tile), Image.LANCZOS)
        x, y = (k % cols) * tile, (k // cols) * tile
        sheet.paste(im, (x, y))
        draw.rectangle([x, y, x + 54, y + 16], fill=(0, 0, 0))
        draw.text((x + 3, y + 2), f"f{i}", fill=(255, 255, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def analyze_video(frames: np.ndarray, driver: np.ndarray | None = None) -> dict:
    n = len(frames)
    face_gray = np.zeros(n)
    face_sat = np.zeros(n)
    eye_blue = np.zeros(n)
    eye_dark = np.zeros(n)
    mouth_dark = np.zeros(n)
    hair_blue = np.zeros(n)
    hair_skin = np.zeros(n)
    dx = np.zeros(n)
    dy = np.zeros(n)
    bg_dx = np.zeros(n)
    bg_dy = np.zeros(n)
    for t in range(n):
        hsv = hsv_crop(frames[t], FACE_BOX)
        s, v = hsv[..., 1], hsv[..., 2]
        face_gray[t] = float(np.mean((s < NEAR_GRAY_S) & (v > NEAR_GRAY_V)))
        face_sat[t] = float(s.mean())
        he = hsv_crop(frames[t], EYE_BOX)
        eye_blue[t] = float(np.mean((he[..., 0] > 0.45) & (he[..., 0] < 0.75) &
                                     (he[..., 1] > 0.35) & (he[..., 2] > 0.12)))
        eye_dark[t] = float(np.mean(he[..., 2] < 0.22))
        hm = hsv_crop(frames[t], MOUTH_BOX)
        mouth_dark[t] = float(np.mean(hm[..., 2] < 0.22))
        hh = hsv_crop(frames[t], HAIR_BOX)
        hair_blue[t] = float(np.mean((hh[..., 0] > 0.45) & (hh[..., 0] < 0.75) &
                                      (hh[..., 1] > 0.30) & (hh[..., 2] > 0.10)))
        hair_skin[t] = float(np.mean((hh[..., 0] > 0.01) & (hh[..., 0] < 0.13) &
                                     (hh[..., 1] > 0.12) & (hh[..., 1] < 0.65) &
                                     (hh[..., 2] > 0.30)))
        dx[t], dy[t] = phase_shift(frames[0], frames[t], HEAD_CROP)
        bg_dx[t], bg_dy[t] = phase_shift(frames[0], frames[t], (slice(0, 96), slice(0, 512)))

    nose_x = nose_track(frames)

    g = np.stack([gray(f) for f in frames])
    diff = np.abs(np.diff(g, axis=0))
    mad = diff.mean(axis=(1, 2))
    flicker = np.array([float(np.mean(np.abs(laplace(d)))) for d in diff])

    worst = int(np.argmax(face_gray))
    near = face_gray > NEAR_GRAY_FRAC
    ranges: list[list[int]] = []
    start = None
    for i, flag in enumerate(near):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            ranges.append([start, i - 1])
            start = None
    if start is not None:
        ranges.append([start, len(near) - 1])
    out = {
        "num_frames": int(n),
        "size": [int(frames.shape[2]), int(frames.shape[1])],
        "grey_leak": {
            "face_gray_frac_mean": float(face_gray.mean()),
            "face_gray_frac_max": float(face_gray.max()),
            "face_gray_frac_max_frame": worst,
            "near_gray_frames": int(np.sum(near)),
            "near_gray_ranges": ranges,
            "near_gray_threshold": NEAR_GRAY_FRAC,
            "face_sat_mean": float(face_sat.mean()),
            "face_sat_min": float(face_sat.min()),
            "face_sat_min_frame": int(np.argmin(face_sat)),
        },
        "flicker": {
            "mean": float(flicker.mean()),
            "max": float(flicker.max()),
            "max_frame": int(np.argmax(flicker) + 1),
        },
        "mad_windows_24f": window_means(mad),
        "dx_windows_24f": window_means(np.abs(dx)),
        "bg_dx_windows_24f": window_means(np.abs(bg_dx)),
        "nose_range_px": float(np.ptp(nose_x)),
        "nose_windows_24f": window_means(np.abs(nose_x)),
        "curves": {
            "face_gray_frac": face_gray.round(5).tolist(),
            "face_sat": face_sat.round(5).tolist(),
            "eye_blue": eye_blue.round(5).tolist(),
            "eye_dark": eye_dark.round(5).tolist(),
            "mouth_dark": mouth_dark.round(5).tolist(),
            "hair_blue": hair_blue.round(5).tolist(),
            "hair_skin": hair_skin.round(5).tolist(),
            "dx": np.nan_to_num(dx, nan=0.0).round(4).tolist(),
            "dy": np.nan_to_num(dy, nan=0.0).round(4).tolist(),
            "bg_dx": np.nan_to_num(bg_dx, nan=0.0).round(4).tolist(),
            "bg_dy": np.nan_to_num(bg_dy, nan=0.0).round(4).tolist(),
            "nose_x": nose_x.round(3).tolist(),
            "mad": mad.round(5).tolist(),
            "flicker": flicker.round(6).tolist(),
        },
    }

    # identity / background snapshots
    for tag, idx in (("frame0", 0), ("frame60", min(60, n - 1)),
                     ("frame96", min(96, n - 1))):
        out[f"hist_face_{tag}"] = norm_hist(frames[idx], FACE_BOX).round(6).tolist()
        out[f"hist_hair_{tag}"] = norm_hist(frames[idx], HAIR_BOX).round(6).tolist()

    if driver is not None:
        d = np.asarray(driver, dtype=np.float64)
        n24 = min(24, n, len(d))
        # head yaw -> horizontal image shift (sign is convention-dependent; report |r|)
        r_dx = best_corr(d[:n24, DIM_INDEX["head_yaw"]], dx[:n24])
        r_ndx = best_corr(d[:n24, DIM_INDEX["head_yaw"]], -dx[:n24])
        out["follow_head"] = {
            "driver": "head_yaw",
            "best_r": r_dx if abs(r_dx["r"]) >= abs(r_ndx["r"]) else r_ndx,
            "sign": "+dx" if abs(r_dx["r"]) >= abs(r_ndx["r"]) else "-dx",
            "r_lag0": float(np.corrcoef(d[:n24, DIM_INDEX["head_yaw"]], dx[:n24])[0, 1])
            if np.std(dx[:n24]) > 1e-8 else float("nan"),
            "nose_best": best_corr(d[:n24, DIM_INDEX["head_yaw"]], -nose_x[:n24]),
            "nose_r_lag0": _corr(d[:n24, DIM_INDEX["head_yaw"]], -nose_x[:n24]),
            "nose_amp_first24": float(np.ptp(nose_x[:n24])),
        }
        r_blink = best_corr(d[:n24, DIM_INDEX["eye_blink_l"]], -eye_blue[:n24])
        r_blink_direct = best_corr(d[:n24, DIM_INDEX["eye_blink_l"]], eye_blue[:n24])
        r_mouth = best_corr(d[:n24, DIM_INDEX["mouth_open"]], mouth_dark[:n24])
        out["follow_expression"] = {
            "blink_vs_minus_eye_blue": r_blink,
            "blink_vs_eye_blue": r_blink_direct,
            "mouth_open_vs_mouth_dark": r_mouth,
            "driver_blink_peak_frame": int(np.argmax(d[:n24, DIM_INDEX["eye_blink_l"]])),
            "observed_eye_open_min_frame": int(np.argmin(eye_blue[:n24])),
            "observed_mouth_dark_peak_frame": int(np.argmax(mouth_dark[:n24])),
        }
        r_camx = best_corr(d[:n24, DIM_INDEX["cam_orbit_x"]], bg_dx[:n24], max_lag=6)
        r_camy = best_corr(d[:n24, DIM_INDEX["cam_orbit_y"]], bg_dy[:n24], max_lag=6)
        out["follow_camera"] = {
            "orbit_x_vs_bg_dx": r_camx,
            "orbit_y_vs_bg_dy": r_camy,
            "r_orbit_x_lag0": float(np.corrcoef(d[:n24, DIM_INDEX["cam_orbit_x"]],
                                                bg_dx[:n24])[0, 1])
            if np.std(bg_dx[:n24]) > 1e-8 else float("nan"),
            "r_orbit_y_lag0": float(np.corrcoef(d[:n24, DIM_INDEX["cam_orbit_y"]],
                                                bg_dy[:n24])[0, 1])
            if np.std(bg_dy[:n24]) > 1e-8 else float("nan"),
            "nose_vs_orbit_x_best": best_corr(d[:n24, DIM_INDEX["cam_orbit_x"]],
                                              nose_x[:n24], max_lag=6),
            "nose_vs_orbit_x_lag0": _corr(d[:n24, DIM_INDEX["cam_orbit_x"]],
                                          nose_x[:n24]),
        }
        # A 1 s driver repeated over the whole output: if H3 kept following the
        # reference, this correlation would stay high past the first second.
        reps = int(math.ceil(n / max(n24, 1)))
        tiled = np.tile(d[:n24, DIM_INDEX["head_yaw"]], reps)[:n]
        out["follow_head_tiled"] = {
            "r_lag0_full": _corr(tiled, dx),
            "r_lag0_first24": _corr(tiled[:24], dx[:24]),
            "r_lag0_last24": _corr(tiled[-24:], dx[-24:]),
        }
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def driver_motion(path: Path) -> np.ndarray:
    return np.load(path)["motion"]


def main() -> int:
    warnings.filterwarnings("ignore")
    QA.mkdir(parents=True, exist_ok=True)
    summary: dict = {"runs": {}, "tests": {}, "b1": str(B1.relative_to(ROOT))}
    b1_img = np.asarray(Image.open(B1).convert("RGB").resize((512, 512), Image.LANCZOS))
    b1_face_hist = norm_hist(b1_img, FACE_BOX)
    b1_hair_hist = norm_hist(b1_img, HAIR_BOX)
    summary["b1_face_hist"] = b1_face_hist.round(6).tolist()
    summary["b1_hair_hist"] = b1_hair_hist.round(6).tolist()

    drivers = {
        "b2_head_turn": driver_motion(B2 / "drivers" / "b2_head_turn" / "motion.npz"),
        "b2_expression": driver_motion(B2 / "drivers" / "b2_expression" / "motion.npz"),
        "b2_camera": driver_motion(B2 / "drivers" / "b2_camera" / "motion.npz"),
    }
    run_metrics = {}
    for name in RUNS:
        mp4 = B2 / "runs" / name / f"{name}_0.mp4"
        print("reading", mp4.relative_to(ROOT))
        frames = read_video(mp4)
        contact_sheet(frames, mp4.parent / "contact_sheet.png")
        m = analyze_video(frames, drivers.get(name))
        # identity vs B1 and pairwise-ready histograms
        hist0 = np.asarray(m.pop("hist_face_frame0"))
        hist60 = np.asarray(m.pop("hist_face_frame60"))
        hist96 = np.asarray(m.pop("hist_face_frame96"))
        hair0 = np.asarray(m.pop("hist_hair_frame0"))
        hair60 = np.asarray(m.pop("hist_hair_frame60"))
        hair96 = np.asarray(m.pop("hist_hair_frame96"))
        m["identity"] = {
            "face_hist_corr_b1_frame0": hist_corr(hist0, b1_face_hist),
            "face_hist_corr_b1_frame60": hist_corr(hist60, b1_face_hist),
            "face_hist_corr_b1_frame96": hist_corr(hist96, b1_face_hist),
            "hair_hist_corr_b1_frame0": hist_corr(hair0, b1_hair_hist),
            "hair_hist_corr_b1_frame60": hist_corr(hair60, b1_hair_hist),
            "hair_hist_corr_b1_frame96": hist_corr(hair96, b1_hair_hist),
        }
        m["_hist_face0"] = hist0
        m["_hist_face60"] = hist60
        m["_hist_face96"] = hist96
        m["_hist_hair0"] = hair0
        m["_hist_hair60"] = hair60
        m["_hist_hair96"] = hair96
        m["_face0"] = crop(frames[0], FACE_BOX)
        m["_face60"] = crop(frames[min(60, len(frames) - 1)], FACE_BOX)
        m["_face96"] = crop(frames[min(96, len(frames) - 1)], FACE_BOX)
        m["_frame0"] = frames[0]
        m["_frame60"] = frames[min(60, len(frames) - 1)]
        m["_frame96"] = frames[min(96, len(frames) - 1)]
        run_metrics[name] = m
        print(f"  frames={m['num_frames']} gray_max={m['grey_leak']['face_gray_frac_max']:.3f} "
              f"flicker_mean={m['flicker']['mean']:.5f} mad_windows={m['mad_windows_24f']}")

    # pairwise background and identity matrices
    def matrix(key: str, frame_key: str, fn) -> list[list[float]]:
        out = []
        for a in RUNS:
            row = []
            for b in RUNS:
                row.append(round(float(fn(run_metrics[a][frame_key], run_metrics[b][frame_key])), 4))
            out.append(row)
        return out

    bg_ssim0 = matrix("bg", "_frame0", lambda a, b: ssim_psnr(a, b)[0])
    bg_psnr0 = matrix("bg", "_frame0", lambda a, b: ssim_psnr(a, b)[1])
    bg_ssim60 = matrix("bg", "_frame60", lambda a, b: ssim_psnr(a, b)[0])
    bg_psnr60 = matrix("bg", "_frame60", lambda a, b: ssim_psnr(a, b)[1])
    bg_ssim96 = matrix("bg", "_frame96", lambda a, b: ssim_psnr(a, b)[0])
    bg_psnr96 = matrix("bg", "_frame96", lambda a, b: ssim_psnr(a, b)[1])
    id_hist0 = matrix("id", "_hist_face0", hist_corr)
    id_hist60 = matrix("id", "_hist_face60", hist_corr)
    id_hist96 = matrix("id", "_hist_face96", hist_corr)
    id_ssim0 = matrix("id", "_face0", lambda a, b: float(
        structural_similarity(a, b, channel_axis=2, data_range=255)))
    id_ssim60 = matrix("id", "_face60", lambda a, b: float(
        structural_similarity(a, b, channel_axis=2, data_range=255)))
    id_ssim96 = matrix("id", "_face96", lambda a, b: float(
        structural_similarity(a, b, channel_axis=2, data_range=255)))

    summary["background"] = {
        "region": "3 border strips (top 64, left 64, right 64)",
        "ssim_frame0": bg_ssim0, "psnr_frame0": bg_psnr0,
        "ssim_frame60": bg_ssim60, "psnr_frame60": bg_psnr60,
        "ssim_frame96": bg_ssim96, "psnr_frame96": bg_psnr96,
    }
    summary["identity"] = {
        "region": f"face box {FACE_BOX}",
        "face_hist_corr_frame0": id_hist0,
        "face_hist_corr_frame60": id_hist60,
        "face_hist_corr_frame96": id_hist96,
        "face_ssim_frame0": id_ssim0,
        "face_ssim_frame60": id_ssim60,
        "face_ssim_frame96": id_ssim96,
    }
    _write_matrix_csv(QA / "background_ssim.csv", "ssim_frame0", bg_ssim0)
    _write_matrix_csv(QA / "background_psnr.csv", "psnr_frame0", bg_psnr0)
    _write_matrix_csv(QA / "background_ssim_f96.csv", "ssim_frame96", bg_ssim96)
    _write_matrix_csv(QA / "background_psnr_f96.csv", "psnr_frame96", bg_psnr96)
    _write_matrix_csv(QA / "identity_hist.csv", "face_hist_corr_frame0", id_hist0)
    _write_matrix_csv(QA / "identity_hist_f96.csv", "face_hist_corr_frame96", id_hist96)
    _write_matrix_csv(QA / "identity_ssim.csv", "face_ssim_frame60", id_ssim60)

    for name, m in run_metrics.items():
        for k in [k for k in m if k.startswith("_")]:
            m.pop(k)
        summary["runs"][name] = m

    # Full-clip follow: tile the 1 s driver over the 124-frame output.  The
    # correlation collapses after the first second, which is the pairing-length
    # question in plan 3.1.
    def _tiled_follow(name: str, driver_values: np.ndarray, observed: np.ndarray) -> dict:
        reps = int(math.ceil(len(observed) / len(driver_values)))
        tiled = np.tile(driver_values, reps)[:len(observed)]
        return {
            "r_lag0_full": _corr(tiled, observed),
            "r_lag0_first24": _corr(tiled[:24], observed[:24]),
            "r_lag0_last24": _corr(tiled[-24:], observed[-24:]),
        }

    ht = summary["runs"]["b2_head_turn"]
    ht["follow_full_tiled"] = _tiled_follow(
        "head_turn", drivers["b2_head_turn"][:, DIM_INDEX["head_yaw"]],
        -np.asarray(ht["curves"]["nose_x"]))
    ex = summary["runs"]["b2_expression"]
    ex_drv = drivers["b2_expression"][:, :15]
    ex_act = np.abs(np.diff(ex_drv, axis=0)).sum(axis=1)
    ex_act = np.r_[ex_act, ex_act[-1]]
    ex["follow_full_tiled"] = _tiled_follow(
        "expression", ex_act, np.asarray(ex["curves"]["mad"]))
    cam = summary["runs"]["b2_camera"]
    cam["follow_full_tiled"] = _tiled_follow(
        "camera", drivers["b2_camera"][:, DIM_INDEX["cam_orbit_x"]],
        np.asarray(cam["curves"]["nose_x"]))

    # --- controlled tests -------------------------------------------------
    test_specs = {
        "length24": ("b2_head_turn", "motion.npz", 24),
        "ref2s": ("b2_head_turn_2s", "motion.npz", 48),
        "ref5s_proxy": ("b2_head_turn_proxy_5s", "motion.npz", 120),
        "camera_proxy": ("b2_camera_proxy_1s", "motion.npz", 24),
    }
    for name in TESTS:
        mp4 = B2 / "tests" / name / f"{name}_0.mp4"
        print("reading", mp4.relative_to(ROOT))
        frames = read_video(mp4)
        contact_sheet(frames, mp4.parent / "contact_sheet.png")
        drv_dir, drv_file, n_drv = test_specs[name]
        drv = driver_motion(B2 / "drivers" / drv_dir / drv_file)
        m = analyze_video(frames, drv)
        m.pop("hist_face_frame0", None)
        m.pop("hist_face_frame60", None)
        m.pop("hist_face_frame96", None)
        m.pop("hist_hair_frame0", None)
        m.pop("hist_hair_frame60", None)
        m.pop("hist_hair_frame96", None)
        m["driver"] = {
            "dir": drv_dir,
            "frames": int(len(drv)),
            "ref_mp4": str((B2 / "drivers" / f"{drv_dir}.mp4").relative_to(ROOT)),
        }
        m["duration_s"] = round(m["num_frames"] / 24.0, 3)
        dx_full = np.asarray(m["curves"]["dx"])
        nose_full = np.asarray(m["curves"]["nose_x"])
        yaw = drv[:, DIM_INDEX["head_yaw"]]
        nfull = min(len(dx_full), len(yaw))
        m["follow_head_full"] = {
            "r_lag0": _corr(yaw[:nfull], dx_full[:nfull]),
            "best": best_corr(yaw[:nfull], dx_full[:nfull], max_lag=8),
            "nose_r_lag0": _corr(yaw[:nfull], -nose_full[:nfull]),
            "nose_best": best_corr(yaw[:nfull], -nose_full[:nfull], max_lag=8),
            "n": int(nfull),
        }
        cycles = []
        for w in range(0, len(yaw), 24):
            a, b = w, min(w + 24, len(dx_full), len(yaw))
            if b - a < 6:
                break
            cycles.append({
                "cycle": w // 24,
                "frames": [int(a), int(b - 1)],
                "r_lag0": _corr(yaw[a:b], dx_full[a:b]),
                "best": best_corr(yaw[a:b], dx_full[a:b], max_lag=6),
                "nose_r_lag0": _corr(yaw[a:b], -nose_full[a:b]),
                "nose_best": best_corr(yaw[a:b], -nose_full[a:b], max_lag=6),
                "nose_amp_px": float(np.ptp(nose_full[a:b])),
                "mean_abs_dx": float(np.mean(np.abs(dx_full[a:b]))),
            })
        m["follow_cycles"] = cycles
        summary["tests"][name] = m
        print(f"  frames={m['num_frames']} gray_max={m['grey_leak']['face_gray_frac_max']:.3f} "
              f"follow_full={m['follow_head_full']} cycles={[(c['r_lag0'], c['best']['r']) for c in cycles]}")

    # proxy driver appearance (why a colourised reference should not be copied)
    proxy_mp4 = B2 / "drivers" / "b2_head_turn_proxy_5s.mp4"
    rdr = iio.get_reader(str(proxy_mp4))
    pstats = []
    for i in (0, 40, 80):
        img = rdr.get_data(i)
        hf = hsv_crop(img, FACE_BOX)
        hh = hsv_crop(img, HAIR_BOX)
        pstats.append({
            "frame": i,
            "face_gray_frac": float(np.mean((hf[..., 1] < NEAR_GRAY_S) &
                                            (hf[..., 2] > NEAR_GRAY_V))),
            "hair_blue": float(np.mean((hh[..., 0] > 0.45) & (hh[..., 0] < 0.75) &
                                       (hh[..., 1] > 0.30) & (hh[..., 2] > 0.10))),
            "hair_skin": float(np.mean((hh[..., 0] > 0.01) & (hh[..., 0] < 0.13) &
                                       (hh[..., 1] > 0.12) & (hh[..., 1] < 0.65) &
                                       (hh[..., 2] > 0.30))),
        })
    rdr.close()
    summary["tests"]["ref5s_proxy"]["driver_appearance"] = pstats

    (QA / "qa_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", (QA / "qa_summary.json").relative_to(ROOT))
    print("cost ledger:", (B2 / "h3_batch_ledger.json").relative_to(ROOT))
    return 0


def _write_matrix_csv(path: Path, title: str, mat: list[list[float]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([title] + RUNS)
        for name, row in zip(RUNS, mat):
            writer.writerow([name] + row)


if __name__ == "__main__":
    raise SystemExit(main())
