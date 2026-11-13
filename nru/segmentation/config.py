"""Configuration for the automatic parts pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class SegmentConfig:
    """All paths and thresholds used by :mod:`nru.segmentation`.

    Everything is explicit so a run can be reproduced from ``meta.json``.
    """

    # Data / output roots -------------------------------------------------
    project_root: Path = ROOT
    asset_root: Path = ROOT / "data/teacher_whale/asset_mingyue_hybrid"
    pilot_root: Path = ROOT / "data/teacher/b2free/pilot"
    out_root: Path = ROOT / "data/residual/mingyue/segmentation"
    cache_root: Path = ROOT / "data/residual/h3_cache"
    runs_root: Path = ROOT / "runs/residual/segmentation"

    # Models --------------------------------------------------------------
    anime_seg_model: Path = ROOT / "data/residual/models/isnetis_anime_seg.onnx"
    face_model: Path = ROOT / "runs/labels_baseline/model/face_detection_yunet_2023mar.onnx"
    anime_seg_input: int = 1024
    face_input: int = 640
    face_conf: float = 0.30

    # Foreground ----------------------------------------------------------
    fg_threshold: float = 0.50
    #: If a per-pixel MediaPipe mask exists, fuse it with anime-seg.  Components
    #: outside this x-range are rejected (the desk lamp lives at x < 0.15 W).
    fg_roi_x: tuple[float, float] = (0.12, 0.90)
    fg_roi_y: tuple[float, float] = (0.0, 1.0)

    # Part rules ----------------------------------------------------------
    face_ellipse: tuple[float, float] = (0.60, 0.57)  # (u, v) radii
    headband_v: tuple[float, float] = (-1.55, -0.38)
    headband_u: float = 1.05
    ear_u: tuple[float, float] = (0.58, 1.34)
    ear_v: tuple[float, float] = (-0.22, 0.48)
    ear_hull_dilate: int = 3
    hair_min_pixels: int = 120
    body_u: float = 0.34
    body_height: float = 0.55

    # Temporal / QA -------------------------------------------------------
    temporal_window: int = 3
    temporal_enabled: bool = True
    contact_frames: int = 12
    qa_min_adjacent_iou: float = 0.90
    qa_min_symmetry_iou: float = 0.85
    qa_min_edge_lift: float = 1.25
    qa_min_reprojection_iou: float = 0.85
    qa_min_coverage_iou: float = 0.90

    # Clips ---------------------------------------------------------------
    clips: tuple[dict, ...] = field(
        default_factory=lambda: (
            {
                "clip_id": "clip_000000",
                "kind": "asset",
                "split": "train",
                "source": "asset",
                "dir": "clip_000000",
                "description": "H3 pilot_03 face chain (yaw ~0)",
            },
            {
                "clip_id": "clip_000001",
                "kind": "asset",
                "split": "train",
                "source": "asset",
                "dir": "clip_000001",
                "description": "H3 pilot_02 turn (yaw -27..+23)",
            },
            {
                "clip_id": "pilot_04_turn_pitch",
                "kind": "pilot",
                "split": "train",
                "source": "pilot",
                "file": "pilot_04_turn_pitch/pilot_04_turn_pitch_0.mp4",
                "description": "H3 turn/pitch/roll/wink/smile",
            },
            {
                "clip_id": "pilot_05_heldout",
                "kind": "pilot",
                "split": "val",
                "source": "pilot",
                "file": "pilot_05_heldout/pilot_05_heldout_0.mp4",
                "description": "H3 held-out clip (clip-level validation)",
            },
            {
                "clip_id": "pilot_06_expr",
                "kind": "pilot",
                "split": "train",
                "source": "pilot",
                "file": "pilot_06_expr/pilot_06_expr_0.mp4",
                "description": "H3 blink/wink/mouth expressions",
            },
            {
                "clip_id": "pilot_07_neutral",
                "kind": "pilot",
                "split": "train",
                "source": "pilot",
                "file": "pilot_07_neutral/pilot_07_neutral_0.mp4",
                "description": "H3 neutral breathing/blink",
            },
            {
                "clip_id": "pilot_08_heldout_turn",
                "kind": "pilot",
                "split": "val",
                "source": "pilot",
                "file": "pilot_08_heldout_turn/pilot_08_heldout_turn_0.mp4",
                "description": "H3 side-face held-out turn (val only)",
            },
        )
    )

    def clip_spec(self, clip_id: str) -> dict:
        for spec in self.clips:
            if spec["clip_id"] == clip_id:
                return dict(spec)
        raise KeyError(f"unknown clip {clip_id!r}")

    def ensure_dirs(self) -> None:
        for path in (self.out_root, self.cache_root, self.runs_root):
            path.mkdir(parents=True, exist_ok=True)
