"""Build the A0 sampling plan for the 600/40/5 clip split.

Outputs
-------
``data/plans/train/*.json``      600 procedural training plans
``data/plans/combo_test/*.json``  40 held-out combination plans
``data/plans/mocap_test/*.json``   5 mocap plans (+ ``.npz`` Motion States)
``configs/split_v0.json``         clip lists, coverage and validation checks

The mocap path is the same for real recordings and the deterministic stand-in:
a Live Link Face-style CSV is read with :func:`nru.motion.read_arkit_csv`,
resampled to 24 fps and clamped.  Real recordings are never invented; if no
source CSV exists the script writes a clearly labelled ``stand-in`` CSV and
records that fact in the plan and the split config.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nru.motion import (
    ARKIT_52,
    DIM_NAMES,
    MOTION_VERSION,
    NUM_DIMS,
    clamp_motion,
    read_arkit_csv,
    validate_motion,
    velocity_from_motion,
)
from nru.sampling import CAMERA_DIMS, FACE_DIMS, ClipPlan, generate_motion, make_plan

SPLIT_VERSION = "0.1.0"
DEFAULT_SEED = 20261111
DEFAULT_FPS = 24
DEFAULT_FRAMES = 120
DEFAULT_MIN_COVERAGE = 20

COMBO_SINGLE_DIMS: tuple[int, ...] = (0, 5, 10, 15)  # head / gaze / smile / camera
COMBO_DOUBLE_DIMS: tuple[tuple[int, int], ...] = (
    (0, 1),   # head yaw + pitch
    (3, 4),   # both eyes blink
    (9, 10),  # mouth open + smile
    (7, 8),   # brow raise + furrow
    (15, 16),  # camera orbit x + y
    (5, 6),   # gaze x + y
)
MOCAP_DATASET = "AI-SPEAK: Serbian Audio-Visual Facial Animation Dataset"
MOCAP_URL = "https://zenodo.org/records/20310208"
MOCAP_LICENSE = "CC BY 4.0"
MOCAP_DOI = "10.5281/zenodo.20310208"

AMPLITUDE_BUCKETS: tuple[tuple[float, str], ...] = (
    (0.55, "low"),
    (0.80, "mid"),
    (float("inf"), "high"),
)


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def display_path(path: str | Path) -> str:
    """Prefer a repo-relative path in generated JSON, fall back to absolute."""
    path = Path(path)
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def write_json(path: str | Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    tmp.replace(path)


def write_plan(path: str | Path, plan: ClipPlan) -> None:
    """Write a ClipPlan as a JSON object (not a JSON-encoded string)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(plan.to_json() + "\n", encoding="utf-8")
    tmp.replace(path)


def amplitude_bucket(dim: int, amplitude: float) -> str:
    """Quantise an amplitude into a stable bucket, keeping the sign."""
    magnitude = abs(float(amplitude))
    label = next(name for limit, name in AMPLITUDE_BUCKETS if magnitude < limit)
    prefix = ""
    # Expression dims are non-negative; signed dims need the sign to be
    # distinguishable (a -0.9 head turn is not the same as +0.9).
    if DIM_NAMES[dim] not in _EXPRESSION_DIMS:
        prefix = "+" if amplitude >= 0 else "-"
    return prefix + label


_EXPRESSION_DIMS = {
    "eye_blink_l",
    "eye_blink_r",
    "brow_raise",
    "brow_furrow",
    "mouth_open",
    "mouth_smile",
    "mouth_frown",
    "mouth_o",
    "mouth_u",
    "mouth_close",
}


def active_set(plan: ClipPlan) -> tuple[int, ...]:
    return tuple(sorted(int(d) for d in plan.active_dims))


def amplitude_signature(plan: ClipPlan) -> tuple[tuple[int, str], ...]:
    return tuple(
        (int(dim), amplitude_bucket(int(dim), float(amp)))
        for dim, amp in zip(plan.active_dims, plan.amplitudes)
    )


def coverage(plans: Iterable[ClipPlan]) -> list[int]:
    counts = [0] * NUM_DIMS
    for plan in plans:
        for dim in plan.active_dims:
            counts[int(dim)] += 1
    return counts


def _clip_name(clip_id: str) -> str:
    return clip_id.rsplit("/", 1)[-1]


def make_train_plans(count: int, seed_base: int) -> list[ClipPlan]:
    plans: list[ClipPlan] = []
    for index in range(count):
        clip_id = f"train/clip_{index:06d}"
        plan = make_plan(
            clip_id=clip_id,
            seed=seed_base + index,
            split="train",
            num_frames=DEFAULT_FRAMES,
            fps=DEFAULT_FPS,
            min_dims=3,
            max_dims=6,
            camera_enabled=True,
        )
        plans.append(plan)
    return plans


def make_combo_plans(train: Sequence[ClipPlan], count: int, seed_base: int) -> list[ClipPlan]:
    """Generate held-out combinations.

    Composition is 4 single-dim probes, 6 two-dim probes and the remaining
    multi-dim combinations.  Single/double probes are required by the A0 test
    definition ("single, double, multi-dim response"), even though the bulk of
    the set has >=4 active dims.  Every active-dim set and every
    (dim -> amplitude bucket) signature must be absent from training.
    """
    train_sets = {active_set(p) for p in train}
    train_signatures = {amplitude_signature(p) for p in train}
    used_sets: set[tuple[int, ...]] = set()
    used_signatures: set[tuple[tuple[int, str], ...]] = set()
    plans: list[ClipPlan] = []

    def add(plan: ClipPlan, kind: str, purpose: str) -> None:
        signature = active_set(plan)
        amp_signature = amplitude_signature(plan)
        if signature in train_sets:
            raise RuntimeError(f"combo {plan.clip_id} repeats a training active-dim set: {signature}")
        if signature in used_sets:
            raise RuntimeError(f"combo {plan.clip_id} repeats another combo set: {signature}")
        if amp_signature in train_signatures:
            raise RuntimeError(f"combo {plan.clip_id} repeats a training amplitude signature")
        if amp_signature in used_signatures:
            raise RuntimeError(f"combo {plan.clip_id} repeats another combo signature")
        plan.extra = {
            "kind": "combo_test",
            "combo_kind": kind,
            "purpose": purpose,
            "unseen_combination": True,
        }
        used_sets.add(signature)
        used_signatures.add(amp_signature)
        plans.append(plan)

    index = 0
    n_single = min(len(COMBO_SINGLE_DIMS), count)
    for dim in COMBO_SINGLE_DIMS[:n_single]:
        plan = make_plan(
            clip_id=f"combo_test/combo_{index:06d}",
            seed=seed_base + 100000 + index,
            split="combo_test",
            num_frames=DEFAULT_FRAMES,
            fps=DEFAULT_FPS,
            forced_dims=[dim],
            camera_enabled=dim in CAMERA_DIMS,
        )
        add(plan, "single", "isolate one parameter response")
        index += 1

    n_double = min(len(COMBO_DOUBLE_DIMS), max(0, count - index))
    for dims in COMBO_DOUBLE_DIMS[:n_double]:
        plan = make_plan(
            clip_id=f"combo_test/combo_{index:06d}",
            seed=seed_base + 100000 + index,
            split="combo_test",
            num_frames=DEFAULT_FRAMES,
            fps=DEFAULT_FPS,
            forced_dims=list(dims),
            camera_enabled=any(d in CAMERA_DIMS for d in dims),
        )
        add(plan, "double", "two-parameter interaction")
        index += 1

    rng = np.random.default_rng(seed_base + 700003)
    multi_target = max(0, count - index)
    attempts = 0
    while len(plans) < index + multi_target:
        attempts += 1
        if attempts > 200000:
            raise RuntimeError("could not find enough unseen multi-dim combinations")
        n_face = int(rng.integers(4, 7))
        face_dims = sorted(int(d) for d in rng.choice(FACE_DIMS, size=n_face, replace=False))
        mode = (len(plans) - index) % 3
        if mode == 0:
            dims = face_dims + list(CAMERA_DIMS)
        elif mode == 1:
            dims = face_dims
        else:
            dims = face_dims + [int(rng.choice(CAMERA_DIMS))]
        dims = sorted(set(dims))
        if tuple(dims) in train_sets or tuple(dims) in used_sets:
            continue
        clip_index = len(plans)
        plan = make_plan(
            clip_id=f"combo_test/combo_{clip_index:06d}",
            seed=seed_base + 100000 + clip_index,
            split="combo_test",
            num_frames=DEFAULT_FRAMES,
            fps=DEFAULT_FPS,
            forced_dims=dims,
            camera_enabled=any(d in CAMERA_DIMS for d in dims),
        )
        try:
            add(plan, "multi", "multi-dim interaction unseen in training")
        except RuntimeError:
            continue

    return plans


# ---------------------------------------------------------------------------
# Mocap


def _resample(motions: Sequence[np.ndarray], fps_in: float, fps_out: float, num_frames: int) -> np.ndarray:
    arr = np.asarray(list(motions), dtype=np.float32)
    if len(arr) == 0:
        raise ValueError("no mocap frames")
    if len(arr) == 1:
        return np.repeat(arr, num_frames, axis=0)
    t_in = np.arange(len(arr), dtype=np.float64) / float(fps_in)
    t_out = np.arange(num_frames, dtype=np.float64) / float(fps_out)
    out = np.empty((num_frames, NUM_DIMS), dtype=np.float32)
    for dim in range(NUM_DIMS):
        out[:, dim] = np.interp(t_out, t_in, arr[:, dim])
    return out


def _motion_from_livelink_csv(
    csv_path: Path,
    num_frames: int,
    fps_out: int,
) -> tuple[np.ndarray, int]:
    motions, meta = read_arkit_csv(csv_path)
    fps_in = float(meta.get("fps", 60.0))
    motion = _resample(motions, fps_in, fps_out, num_frames)
    motion = clamp_motion(motion)
    validate_motion(motion)
    if not np.allclose(motion[0], 0.0, atol=1e-6):
        raise ValueError(f"{csv_path}: first frame is not neutral; add a neutral lead-in")
    return motion, len(motions)


def _detect_active_dims(motion: np.ndarray, threshold: float = 0.02) -> tuple[list[int], list[float]]:
    peak = np.max(np.abs(motion), axis=0)
    dims = [i for i in range(NUM_DIMS) if float(peak[i]) >= threshold]
    amplitudes = []
    for dim in dims:
        frame = int(np.argmax(np.abs(motion[:, dim])))
        amplitudes.append(float(motion[frame, dim]))
    return dims, amplitudes


def _mocap_source_entries(source_dir: Path) -> list[dict[str, Any]]:
    index_path = source_dir / "index.json"
    if index_path.is_file():
        data = json.loads(index_path.read_text(encoding="utf-8"))
        entries = data.get("clips", [])
        resolved = []
        for entry in entries:
            filename = entry.get("livelink_file") or entry.get("file")
            if not filename:
                continue
            path = source_dir / filename
            if path.is_file():
                resolved.append({**entry, "_path": path})
        if resolved:
            return resolved
    # Fallback for hand-made source folders: any CSV with the Live Link header.
    candidates = sorted(p for p in source_dir.rglob("*.csv") if p.is_file())
    return [{"_path": p, "livelink_file": p.relative_to(source_dir).as_posix()} for p in candidates]


def _standin_csv(path: Path, seed: int, fps: int = 60, seconds: float = 5.0) -> None:
    """Write a deterministic mocap-like Live Link CSV with a neutral lead-in.

    This exists only as a fallback when no licensed real recording is present.
    It is labelled ``stand-in`` everywhere and must never be described as an
    iPad recording.
    """
    rng = np.random.default_rng(seed)
    total = int(round(seconds * fps))
    lead = int(round(0.5 * fps))
    t = np.arange(total, dtype=np.float64) / fps

    # A shared slow envelope plus independent smooth noise gives correlated,
    # natural-looking motion.  Everything is forced to zero at both ends.
    def smooth_noise(scale: float, cutoff: float = 2.2) -> np.ndarray:
        raw = rng.normal(0.0, 1.0, size=total)
        kernel_t = np.arange(-int(4 * fps / cutoff), int(4 * fps / cutoff) + 1) / fps
        kernel = np.exp(-0.5 * (kernel_t * cutoff) ** 2)
        kernel /= kernel.sum()
        smooth = np.convolve(raw, kernel, mode="same")
        smooth /= max(np.max(np.abs(smooth)), 1e-9)
        return scale * smooth

    envelope = np.zeros(total, dtype=np.float64)
    usable = total - lead
    u = np.linspace(0.0, 1.0, usable)
    envelope[lead:] = np.sin(np.pi * u) ** 0.7

    vals: dict[str, np.ndarray] = {}
    for name in ARKIT_52:
        vals[name] = np.zeros(total, dtype=np.float64)

    speech = smooth_noise(0.55)
    jaw = np.clip(0.35 + 0.55 * speech, 0.0, 1.0) * envelope
    vals["jawOpen"] = jaw
    vals["mouthClose"] = np.clip(-0.8 * speech, 0.0, 1.0) * envelope
    vals["mouthSmileLeft"] = np.clip(0.25 + 0.5 * smooth_noise(0.8), 0.0, 1.0) * envelope
    vals["mouthSmileRight"] = vals["mouthSmileLeft"] * 0.96
    vals["mouthFunnel"] = np.clip(0.25 + 0.45 * smooth_noise(0.7), 0.0, 1.0) * envelope
    vals["mouthPucker"] = np.clip(0.15 + 0.35 * smooth_noise(0.7), 0.0, 1.0) * envelope
    vals["browInnerUp"] = np.clip(0.15 + 0.35 * smooth_noise(0.6), 0.0, 1.0) * envelope
    vals["browOuterUpLeft"] = vals["browInnerUp"] * 0.8
    vals["browOuterUpRight"] = vals["browInnerUp"] * 0.8
    vals["browDownLeft"] = np.clip(0.08 + 0.2 * smooth_noise(0.5), 0.0, 1.0) * envelope
    vals["browDownRight"] = vals["browDownLeft"]

    # Two blinks, fully inside the usable region.
    for blink_center in (int(total * 0.38), int(total * 0.72)):
        width = max(2, int(0.06 * fps))
        for offset in range(-width, width + 1):
            frame = blink_center + offset
            if 0 <= frame < total:
                value = np.exp(-0.5 * (offset / (width / 2.2)) ** 2)
                vals["eyeBlinkLeft"][frame] = max(vals["eyeBlinkLeft"][frame], value)
                vals["eyeBlinkRight"][frame] = max(vals["eyeBlinkRight"][frame], value)

    gaze = smooth_noise(0.5)
    vals["eyeLookInLeft"] = np.clip(0.25 * gaze, 0.0, 1.0) * envelope
    vals["eyeLookOutRight"] = np.clip(0.25 * gaze, 0.0, 1.0) * envelope
    vals["eyeLookOutLeft"] = np.clip(-0.25 * gaze, 0.0, 1.0) * envelope
    vals["eyeLookInRight"] = np.clip(-0.25 * gaze, 0.0, 1.0) * envelope
    vals["eyeLookUpLeft"] = np.clip(0.12 * smooth_noise(0.4), 0.0, 1.0) * envelope
    vals["eyeLookUpRight"] = vals["eyeLookUpLeft"]

    head_yaw = 8.0 * smooth_noise(0.8) * envelope
    head_pitch = 5.0 * smooth_noise(0.6) * envelope
    head_roll = 3.0 * smooth_noise(0.5) * envelope

    path.parent.mkdir(parents=True, exist_ok=True)
    header = ["timestamp"] + [f"FaceBlendShape.{name}" for name in ARKIT_52] + [
        "HeadYaw",
        "HeadPitch",
        "HeadRoll",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        fh.write(",".join(header) + "\n")
        for i in range(total):
            row = [f"{i / fps:.6f}"]
            row += [f"{float(np.clip(vals[name][i], 0.0, 1.0)):.6f}" for name in ARKIT_52]
            row += [f"{head_yaw[i]:.6f}", f"{head_pitch[i]:.6f}", f"{head_roll[i]:.6f}"]
            fh.write(",".join(row) + "\n")


def _mocap_plans(
    source_dir: Path,
    out_dir: Path,
    count: int,
    seed_base: int,
    force_standin: bool,
    fps: int,
    num_frames: int,
) -> tuple[list[ClipPlan], list[dict[str, Any]], str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = [] if force_standin else _mocap_source_entries(source_dir)
    provenance: list[dict[str, Any]] = []
    source_kind = "real"

    if not entries:
        source_kind = "stand-in"
        standin_dir = source_dir / "standin"
        entries = []
        for index in range(count):
            path = standin_dir / f"standin_{index:06d}.csv"
            _standin_csv(path, seed_base + 900000 + index, fps=60, seconds=num_frames / fps)
            entries.append(
                {
                    "_path": path,
                    "livelink_file": path.relative_to(source_dir).as_posix(),
                    "speaker": "synthetic",
                    "utterance": path.stem,
                    "source_kind": "stand-in",
                }
            )

    if len(entries) < count:
        raise SystemExit(
            f"need {count} mocap source CSVs, found {len(entries)} in {source_dir}; "
            "pass --force-standin to use the labelled synthetic fallback"
        )

    plans: list[ClipPlan] = []
    for index in range(count):
        entry = entries[index]
        csv_path = Path(entry["_path"])
        motion, source_frames = _motion_from_livelink_csv(csv_path, num_frames=num_frames, fps_out=fps)
        dims, amplitudes = _detect_active_dims(motion)
        npz_path = out_dir / f"mocap_{index:06d}.npz"
        velocity = velocity_from_motion(motion, fps)
        np.savez(
            npz_path,
            motion=motion,
            velocity=velocity,
            frame=np.arange(num_frames, dtype=np.int32),
            time=np.arange(num_frames, dtype=np.float32) / float(fps),
        )
        rel_npz = display_path(npz_path)
        clip_source_kind = entry.get("source_kind") or ("real" if source_kind == "real" else "stand-in")
        plan = ClipPlan(
            clip_id=f"mocap_test/mocap_{index:06d}",
            seed=seed_base + 900000 + index,
            split="mocap_test",
            active_dims=dims,
            amplitudes=amplitudes,
            num_frames=num_frames,
            fps=fps,
            camera_enabled=False,
            style="mocap",
            notes=(
                "Real ARKit 52 recording from AI-SPEAK (CC BY 4.0), converted from "
                "FaceCap order to Live Link Face names, neutral 0.5 s lead-in, "
                "resampled to 24 fps."
                if clip_source_kind == "real"
                else "STAND-IN: deterministic synthetic mocap-like curve, not a human recording."
            ),
            extra={
                "kind": "mocap_test",
                "source_kind": clip_source_kind,
                "motion_npz": rel_npz,
                "motion_sha256": sha256_file(npz_path),
                "source_csv": display_path(csv_path),
                "source_csv_sha256": sha256_file(csv_path),
                "source_fps": 60,
                "source_frames": source_frames,
                "source_dataset": MOCAP_DATASET if clip_source_kind == "real" else "deterministic stand-in",
                "source_url": MOCAP_URL if clip_source_kind == "real" else None,
                "license": MOCAP_LICENSE if clip_source_kind == "real" else "synthetic (project-owned)",
                "speaker": entry.get("speaker"),
                "utterance": entry.get("utterance"),
                "cameras": "fixed neutral; source contains facial coefficients only",
            },
        )
        write_plan(out_dir / f"mocap_{index:06d}.json", plan)
        plans.append(plan)
        provenance.append(
            {
                "clip_id": plan.clip_id,
                "source_kind": clip_source_kind,
                "source_csv": display_path(csv_path),
                "source_csv_sha256": plan.extra["source_csv_sha256"],
                "source_dataset": plan.extra["source_dataset"],
                "source_url": plan.extra["source_url"],
                "license": plan.extra["license"],
                "speaker": plan.extra["speaker"],
                "utterance": plan.extra["utterance"],
            }
        )
    return plans, provenance, ("real" if all(p.extra["source_kind"] == "real" for p in plans) else "stand-in")


# ---------------------------------------------------------------------------


def validate_plans(plans: Sequence[ClipPlan], fps: int = DEFAULT_FPS) -> list[str]:
    errors: list[str] = []
    for plan in plans:
        if plan.style == "mocap":
            npz_path = resolve_path(plan.extra.get("motion_npz", ""))
            if not npz_path.is_file():
                errors.append(f"{plan.clip_id}: missing mocap npz {npz_path}")
                continue
            with np.load(npz_path, allow_pickle=False) as npz:
                motion = npz["motion"]
                velocity = npz["velocity"]
        else:
            motion = generate_motion(plan)
            velocity = velocity_from_motion(motion, fps)
        try:
            validate_motion(motion)
        except ValueError as exc:
            errors.append(f"{plan.clip_id}: {exc}")
        if motion.shape != (plan.num_frames, NUM_DIMS):
            errors.append(f"{plan.clip_id}: motion shape {motion.shape}")
        if not np.allclose(motion[0], 0.0, atol=1e-6):
            errors.append(f"{plan.clip_id}: first motion frame is not neutral")
        if np.any(np.abs(velocity[0]) > 1e-7):
            errors.append(f"{plan.clip_id}: first velocity frame is not zero")
        bad = [int(d) for d in plan.active_dims if not 0 <= int(d) < NUM_DIMS]
        if bad:
            errors.append(f"{plan.clip_id}: active dims out of range: {bad}")
        if len(plan.amplitudes) != len(plan.active_dims):
            errors.append(f"{plan.clip_id}: amplitudes/dims length mismatch")
    return errors


def build_split_config(
    train: Sequence[ClipPlan],
    combo: Sequence[ClipPlan],
    mocap: Sequence[ClipPlan],
    *,
    seed_base: int,
    generated_at: str,
    min_coverage: int,
    mocap_provenance: Sequence[dict[str, Any]],
    mocap_source_kind: str,
    plans_root: Path,
    fps: int,
    num_frames: int,
) -> dict[str, Any]:
    train_sets = {active_set(p) for p in train}
    combo_sets = {active_set(p) for p in combo}
    train_signatures = {amplitude_signature(p) for p in train}
    combo_signatures = {amplitude_signature(p) for p in combo}

    train_cov = coverage(train)
    combo_cov = coverage(combo)
    mocap_cov = coverage(mocap)

    def clip_entry(plan: ClipPlan) -> dict[str, Any]:
        split_dir = "mocap_test" if plan.style == "mocap" else plan.split
        filename = _clip_name(plan.clip_id)
        entry: dict[str, Any] = {
            "clip_id": plan.clip_id,
            "plan": display_path(plans_root / split_dir / f"{filename}.json"),
            "seed": plan.seed,
            "active_dims": list(plan.active_dims),
            "active_dim_names": [DIM_NAMES[d] for d in plan.active_dims],
            "amplitude_buckets": {str(d): amplitude_bucket(d, a) for d, a in zip(plan.active_dims, plan.amplitudes)},
        }
        if plan.extra.get("combo_kind"):
            entry["combo_kind"] = plan.extra["combo_kind"]
        if plan.style == "mocap":
            entry["source_kind"] = plan.extra.get("source_kind")
            entry["motion_npz"] = plan.extra.get("motion_npz")
        return entry

    per_dim = []
    by_name: dict[str, dict[str, int]] = {}
    for dim in range(NUM_DIMS):
        row = {
            "dim": dim,
            "name": DIM_NAMES[dim],
            "train": train_cov[dim],
            "combo_test": combo_cov[dim],
            "mocap_test": mocap_cov[dim],
        }
        per_dim.append(row)
        by_name[DIM_NAMES[dim]] = {
            "train": train_cov[dim],
            "combo_test": combo_cov[dim],
            "mocap_test": mocap_cov[dim],
        }

    checks = {
        "min_dim_coverage": min_coverage,
        "train_each_dim_at_least_min": all(c >= min_coverage for c in train_cov),
        "train_face_dims_3_to_6": all(
            3 <= sum(1 for d in p.active_dims if d in FACE_DIMS) <= 6 for p in train
        ),
        "combo_active_sets_disjoint_from_train": not (train_sets & combo_sets),
        "combo_signatures_disjoint_from_train": not (train_signatures & combo_signatures),
        "combo_unique": len(combo_sets) == len(combo),
        "all_motion_in_range": True,
        "all_first_frame_neutral": True,
        "all_velocity_first_zero": True,
    }
    if not all(
        checks[key]
        for key in (
            "train_each_dim_at_least_min",
            "train_face_dims_3_to_6",
            "combo_active_sets_disjoint_from_train",
            "combo_signatures_disjoint_from_train",
            "combo_unique",
        )
    ):
        raise SystemExit(f"split validation failed: {checks}")

    split_payload = {
        "train": {
            "count": len(train),
            "plan_dir": display_path(plans_root / "train"),
            "clip_ids": [p.clip_id for p in train],
            "clips": [clip_entry(p) for p in train],
        },
        "combo_test": {
            "count": len(combo),
            "plan_dir": display_path(plans_root / "combo_test"),
            "clip_ids": [p.clip_id for p in combo],
            "clips": [clip_entry(p) for p in combo],
        },
        "mocap_test": {
            "count": len(mocap),
            "plan_dir": display_path(plans_root / "mocap_test"),
            "clip_ids": [p.clip_id for p in mocap],
            "clips": [clip_entry(p) for p in mocap],
        },
    }
    config = {
        "name": "split_v0",
        "version": SPLIT_VERSION,
        "generated_at": generated_at,
        "seed_base": seed_base,
        "motion_version": MOTION_VERSION,
        "fps": fps,
        "num_frames": num_frames,
        "seconds": num_frames / float(fps),
        "plans_root": display_path(plans_root),
        "splits": split_payload,
        # Convenience aliases: consumers may read config["train"] directly.
        "train": split_payload["train"],
        "combo_test": split_payload["combo_test"],
        "mocap_test": split_payload["mocap_test"],
        "coverage": {
            "per_dim": per_dim,
            "by_name": by_name,
            "train_min": min(train_cov),
            "train_max": max(train_cov),
            "combo_min": min(combo_cov),
            "combo_max": max(combo_cov),
        },
        "checks": checks,
        "mocap": {
            "source_kind": mocap_source_kind,
            "dataset": MOCAP_DATASET if mocap_source_kind == "real" else "deterministic stand-in",
            "url": MOCAP_URL if mocap_source_kind == "real" else None,
            "doi": MOCAP_DOI if mocap_source_kind == "real" else None,
            "license": MOCAP_LICENSE if mocap_source_kind == "real" else "synthetic (project-owned)",
            "clips": list(mocap_provenance),
            "note": (
                "Real ARKit 52 coefficients captured with FaceCap (AI-SPEAK, CC BY 4.0); "
                "converted to Live Link Face names; facial dims only, head/camera neutral."
                if mocap_source_kind == "real"
                else "STAND-IN synthetic curves; not a human recording."
            ),
        },
        "testset_definition": {
            "train": "600 procedural clips, 3-6 active face dims plus camera dims per nru.sampling defaults.",
            "combo_test": "40 held-out combinations: 4 single-dim, 6 two-dim and 30 multi-dim; "
            "no active-dim set or amplitude signature repeats training.",
            "mocap_test": "5 real ARKit 52 recordings (AI-SPEAK, CC BY 4.0), 5 s each at 24 fps."
            if mocap_source_kind == "real"
            else "5 stand-in mocap-like curves; not human recordings.",
        },
    }
    return config


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Generate A0 training/test plans")
    parser.add_argument("--plans-root", type=Path, default=repo / "data" / "plans")
    parser.add_argument("--split-config", type=Path, default=repo / "configs" / "split_v0.json")
    parser.add_argument("--mocap-source-dir", type=Path, default=repo / "data" / "mocap_source")
    parser.add_argument("--train-count", type=int, default=600)
    parser.add_argument("--combo-count", type=int, default=40)
    parser.add_argument("--mocap-count", type=int, default=5)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--min-coverage", type=int, default=DEFAULT_MIN_COVERAGE)
    parser.add_argument("--generated-at", type=str, default=None)
    parser.add_argument("--force-standin", action="store_true", help="ignore real CSVs and use labelled stand-in data")
    parser.add_argument("--clean", action="store_true", help="remove old *.json/*.npz in the split plan dirs first")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    generated_at = args.generated_at or utc_now()
    plans_root: Path = args.plans_root

    for sub in ("train", "combo_test", "mocap_test"):
        (plans_root / sub).mkdir(parents=True, exist_ok=True)
        if args.clean:
            for path in (plans_root / sub).glob("*"):
                if path.is_file() and path.suffix.lower() in {".json", ".npz"}:
                    path.unlink()

    print(f"generating {args.train_count} training plans (seed base {args.seed}) ...")
    train = make_train_plans(args.train_count, args.seed)
    train_cov = coverage(train)
    if min(train_cov) < args.min_coverage:
        missing = [(DIM_NAMES[i], train_cov[i]) for i in range(NUM_DIMS) if train_cov[i] < args.min_coverage]
        raise SystemExit(f"training coverage below {args.min_coverage}: {missing}")

    print(f"generating {args.combo_count} held-out combination plans ...")
    combo = make_combo_plans(train, args.combo_count, args.seed)

    print(f"preparing {args.mocap_count} mocap clips ...")
    mocap, provenance, mocap_kind = _mocap_plans(
        source_dir=args.mocap_source_dir,
        out_dir=plans_root / "mocap_test",
        count=args.mocap_count,
        seed_base=args.seed,
        force_standin=args.force_standin,
        fps=DEFAULT_FPS,
        num_frames=DEFAULT_FRAMES,
    )

    for plan in train:
        write_plan(plans_root / "train" / f"{_clip_name(plan.clip_id)}.json", plan)
    for plan in combo:
        write_plan(plans_root / "combo_test" / f"{_clip_name(plan.clip_id)}.json", plan)

    errors = validate_plans(train + combo + mocap)
    if errors:
        raise SystemExit("plan validation failed:\n  " + "\n  ".join(errors))

    config = build_split_config(
        train,
        combo,
        mocap,
        seed_base=args.seed,
        generated_at=generated_at,
        min_coverage=args.min_coverage,
        mocap_provenance=provenance,
        mocap_source_kind=mocap_kind,
        plans_root=plans_root,
        fps=DEFAULT_FPS,
        num_frames=DEFAULT_FRAMES,
    )
    write_json(args.split_config, config)

    print("")
    print(f"train      : {len(train):3d} clips, coverage min={min(train_cov)} max={max(train_cov)}")
    combo_cov = coverage(combo)
    print(f"combo_test : {len(combo):3d} clips, coverage min={min(combo_cov)} max={max(combo_cov)}")
    print(f"mocap_test : {len(mocap):3d} clips, source={mocap_kind}")
    print(f"split config: {args.split_config}")
    print("coverage by dim:")
    for row in config["coverage"]["per_dim"]:
        print(f"  {row['dim']:2d} {row['name']:<14s} train={row['train']:3d} combo={row['combo_test']:2d} mocap={row['mocap_test']:2d}")
    print("checks:", json.dumps(config["checks"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
