"""Normalise the AI-SPEAK (FaceCap) recordings to Live Link Face CSV.

AI-SPEAK distributes headerless 52-column CSV files in FaceCap's blendshape
order.  This script maps them to canonical ARKit names, clamps values to the
declared range, prepends a 0.5 s neutral lead-in and writes a 300-row
Live Link Face-style CSV (60 fps) plus ``index.json``.

The actual clip generation only reads the normalised CSV through
``nru.motion.read_arkit_csv``; this preparation step is intentionally kept
separate so the source provenance and the 60 -> 24 fps conversion are auditable.

Source: AI-SPEAK: Serbian Audio-Visual Facial Animation Dataset
        DOI 10.5281/zenodo.20310208, CC BY 4.0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nru.motion import ARKIT_52

DATASET = "AI-SPEAK: Serbian Audio-Visual Facial Animation Dataset"
URL = "https://zenodo.org/records/20310208"
DOI = "10.5281/zenodo.20310208"
LICENSE = "CC BY 4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
ATTRIBUTION = (
    "Stojicic, Bosnjak, Petrovic, Jovanovic, Suzic, Nosek (2026), "
    "AI-SPEAK: Serbian Audio-Visual Facial Animation Dataset, Zenodo, "
    "DOI 10.5281/zenodo.20310208, CC BY 4.0. Recorded with FaceCap on Apple "
    "ARKit; files redistributed here only as short 4.5 s excerpts for testing."
)

# FaceCap text/FBX export order (from FaceCap_ExampleExport.txt, 'bs' line).
FACE_CAP_52: tuple[str, ...] = (
    "browInnerUp", "browDown_L", "browDown_R", "browOuterUp_L", "browOuterUp_R",
    "eyeLookUp_L", "eyeLookUp_R", "eyeLookDown_L", "eyeLookDown_R",
    "eyeLookIn_L", "eyeLookIn_R", "eyeLookOut_L", "eyeLookOut_R",
    "eyeBlink_L", "eyeBlink_R", "eyeSquint_L", "eyeSquint_R", "eyeWide_L", "eyeWide_R",
    "cheekPuff", "cheekSquint_L", "cheekSquint_R", "noseSneer_L", "noseSneer_R",
    "jawOpen", "jawForward", "jawLeft", "jawRight", "mouthFunnel", "mouthPucker",
    "mouthLeft", "mouthRight", "mouthRollUpper", "mouthRollLower",
    "mouthShrugUpper", "mouthShrugLower", "mouthClose",
    "mouthSmile_L", "mouthSmile_R", "mouthFrown_L", "mouthFrown_R",
    "mouthDimple_L", "mouthDimple_R", "mouthUpperUp_L", "mouthUpperUp_R",
    "mouthLowerDown_L", "mouthLowerDown_R", "mouthPress_L", "mouthPress_R",
    "mouthStretch_L", "mouthStretch_R", "tongueOut",
)

# (raw filename, speaker, utterance, first real frame, 270 real frames)
SOURCES: tuple[tuple[str, str, str, int, int], ...] = (
    ("spk01_003.csv", "SPEAKER_01", "spk01_003", 60, 270),
    ("spk02_034.csv", "SPEAKER_02", "spk02_034", 90, 270),
    ("spk03_077.csv", "SPEAKER_03", "spk03_077", 120, 270),
    ("spk04_056.csv", "SPEAKER_04", "spk04_056", 45, 270),
    ("spk05_065.csv", "SPEAKER_05", "spk05_065", 75, 270),
)

SOURCE_FPS = 60
NEUTRAL_LEAD_FRAMES = 30
WINDOW_FRAMES = 270
TOTAL_FRAMES = NEUTRAL_LEAD_FRAMES + WINDOW_FRAMES


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_name(name: str) -> str:
    if name in ARKIT_52:
        return name
    if name.endswith("_L"):
        return name[:-2] + "Left"
    if name.endswith("_R"):
        return name[:-2] + "Right"
    raise ValueError(f"cannot map FaceCap blendshape name {name!r}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "data" / "mocap_source" / "raw")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "mocap_source")
    args = parser.parse_args(argv)

    mapping = {name: canonical_name(name) for name in FACE_CAP_52}
    if len(FACE_CAP_52) != 52 or set(mapping.values()) != set(ARKIT_52):
        raise SystemExit("FaceCap name mapping does not cover exactly ARKit 52")

    livelink_dir = args.out_dir / "livelink"
    livelink_dir.mkdir(parents=True, exist_ok=True)
    entries = []

    for index, (raw_name, speaker, utterance, start, window) in enumerate(SOURCES):
        raw_path = args.raw_dir / raw_name
        if not raw_path.is_file():
            raise SystemExit(f"missing raw source: {raw_path}")
        data = np.loadtxt(raw_path, delimiter=",", dtype=np.float64)
        if data.ndim != 2 or data.shape[1] != 52:
            raise SystemExit(f"{raw_path}: expected (N,52), got {data.shape}")
        if start < 0 or start + window > len(data):
            raise SystemExit(f"{raw_path}: window {start}+{window} exceeds {len(data)} frames")
        window_data = np.clip(data[start:start + window], 0.0, 1.0)

        # Reorder columns to canonical ARKit order (the order used by the header).
        source_column = {canonical: raw_name for raw_name, canonical in mapping.items()}
        ordered = np.stack(
            [window_data[:, FACE_CAP_52.index(source_column[name])] for name in ARKIT_52],
            axis=1,
        )
        out_values = np.zeros((TOTAL_FRAMES, 52), dtype=np.float64)
        out_values[NEUTRAL_LEAD_FRAMES:] = ordered

        header = (
            ["timestamp"]
            + [f"FaceBlendShape.{name}" for name in ARKIT_52]
            + ["HeadYaw", "HeadPitch", "HeadRoll"]
        )
        out_path = livelink_dir / f"mocap_{index:06d}.csv"
        with out_path.open("w", encoding="utf-8", newline="") as fh:
            fh.write(",".join(header) + "\n")
            for frame in range(TOTAL_FRAMES):
                row = [f"{frame / SOURCE_FPS:.6f}"]
                row += [f"{out_values[frame, index]:.6f}" for index in range(52)]
                row += ["0.000000", "0.000000", "0.000000"]
                fh.write(",".join(row) + "\n")

        entries.append(
            {
                "clip_index": index,
                "source_kind": "real",
                "speaker": speaker,
                "utterance": utterance,
                "raw_file": raw_path.relative_to(args.out_dir).as_posix(),
                "raw_file_sha256": sha256_file(raw_path),
                "raw_frames": int(len(data)),
                "window_start_frame": start,
                "window_frames": window,
                "neutral_lead_frames": NEUTRAL_LEAD_FRAMES,
                "livelink_file": out_path.relative_to(args.out_dir).as_posix(),
                "livelink_sha256": sha256_file(out_path),
                "livelink_frames": TOTAL_FRAMES,
                "source_fps": SOURCE_FPS,
                "head_and_camera": "fixed neutral (source has facial coefficients only)",
            }
        )
        print(f"wrote {out_path} ({TOTAL_FRAMES} rows) from {raw_path.name} [{start}:{start + window}]")

    index = {
        "dataset": DATASET,
        "url": URL,
        "doi": DOI,
        "license": LICENSE,
        "license_url": LICENSE_URL,
        "attribution": ATTRIBUTION,
        "retrieved_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "source_app": "FaceCap (ARKit 52), headerless CSV",
        "transform": (
            "FaceCap 52-column order mapped to canonical ARKit names; values clamped to [0,1]; "
            f"{NEUTRAL_LEAD_FRAMES} neutral frames prepended; {WINDOW_FRAMES} real frames "
            f"({WINDOW_FRAMES / SOURCE_FPS:.2f} s) selected per speaker; written as Live Link "
            "Face-style 60 fps CSV."
        ),
        "fps": SOURCE_FPS,
        "neutral_lead_frames": NEUTRAL_LEAD_FRAMES,
        "clips": entries,
    }
    index_path = args.out_dir / "index.json"
    index_path.write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {index_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
