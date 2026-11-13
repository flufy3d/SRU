"""Tests for the fully automatic part segmentation pipeline.

These tests never read a human part mask.  They use synthetic frames and, when
present, the automatically generated outputs under ``data/residual``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from nru.segmentation import color
from nru.segmentation.config import SegmentConfig
from nru.segmentation.face import FaceDetection, FaceGeometry
from nru.segmentation.parts import NUM_PARTS, SEGMENTED_PARTS, part_info
from nru.segmentation.qa import (
    adjacent_pose_iou,
    coverage_agreement,
    edge_alignment,
    evaluate_clip,
    symmetry_metrics,
)
from nru.segmentation.segmenter import segment_frame, temporal_smooth_labels

ROOT = Path(__file__).resolve().parents[1]


def _synthetic_frame(size: int = 128) -> tuple[np.ndarray, FaceGeometry]:
    rgb = np.zeros((size, size, 3), dtype=np.uint8)
    rgb[:] = (30, 45, 70)
    yy, xx = np.mgrid[0:size, 0:size]
    # face skin ellipse
    face = ((xx - size * 0.5) / (size * 0.22)) ** 2 + (
        (yy - size * 0.52) / (size * 0.24)
    ) ** 2 <= 1
    rgb[face] = (205, 170, 150)
    # navy hair cap
    hair = ((xx - size * 0.5) / (size * 0.32)) ** 2 + (
        (yy - size * 0.36) / (size * 0.28)
    ) ** 2 <= 1
    rgb[hair & ~face] = (22, 32, 68)
    # cream headband above the face
    band = (np.abs(yy - size * 0.22) < size * 0.035) & (
        np.abs(xx - size * 0.5) < size * 0.30
    )
    rgb[band] = (220, 228, 242)
    # light ear fins at the sides
    for cx in (size * 0.20, size * 0.80):
        fin = ((xx - cx) / (size * 0.10)) ** 2 + (
            (yy - size * 0.45) / (size * 0.06)
        ) ** 2 <= 1
        rgb[fin] = (190, 215, 225)
    # white blouse below the chin
    rgb[yy > size * 0.72] = (225, 232, 245)
    rgb[(yy > size * 0.82) & (np.abs(xx - size * 0.5) < size * 0.12)] = (45, 55, 95)

    box = np.asarray([size * 0.34, size * 0.32, size * 0.66, size * 0.70], dtype=np.float32)
    landmarks = np.asarray(
        [
            [size * 0.43, size * 0.48],
            [size * 0.57, size * 0.48],
            [size * 0.50, size * 0.55],
            [size * 0.45, size * 0.60],
            [size * 0.55, size * 0.60],
        ],
        dtype=np.float32,
    )
    geom = FaceGeometry(FaceDetection(box, landmarks, 0.9), size, size)
    return rgb, geom


def test_parts_table_is_parts_v1() -> None:
    assert NUM_PARTS == 32
    assert part_info(15).name == "hair_back"
    assert part_info(21).name == "ear_fin_L"
    assert part_info(23).name == "headband"
    assert part_info(27).name == "accessory"
    assert set(SEGMENTED_PARTS) == {
        1,
        2,
        15,
        16,
        17,
        18,
        21,
        22,
        23,
        24,
        25,
        26,
        27,
    }


def test_segment_frame_synthetic_shapes_and_parts() -> None:
    rgb, geom = _synthetic_frame()
    fg = np.ones(rgb.shape[:2], dtype=np.float32)
    config = SegmentConfig()
    result = segment_frame(rgb, fg, geom, config)
    assert result.part_map.shape == rgb.shape[:2]
    assert result.part_map.dtype == np.uint8
    assert int(result.part_map.max()) < NUM_PARTS
    assert result.confidence.shape == (NUM_PARTS,)
    assert np.all(result.confidence >= 0.0) and np.all(result.confidence <= 1.0)
    # synthetic image deliberately contains face, hair, headband and clothes
    present = set(int(v) for v in np.unique(result.part_map))
    assert 2 in present
    assert 23 in present
    assert 25 in present
    assert 15 in present or 16 in present


def test_segment_frame_is_deterministic() -> None:
    rgb, geom = _synthetic_frame()
    fg = np.ones(rgb.shape[:2], dtype=np.float32)
    config = SegmentConfig()
    first = segment_frame(rgb, fg, geom, config)
    second = segment_frame(rgb, fg, geom, config)
    assert np.array_equal(first.part_map, second.part_map)
    assert np.allclose(first.confidence, second.confidence)


def test_temporal_smooth_labels_deterministic() -> None:
    rgb, geom = _synthetic_frame()
    fg = np.ones(rgb.shape[:2], dtype=np.float32)
    config = SegmentConfig()
    labels = [segment_frame(rgb, fg, geom, config).part_map for _ in range(3)]
    geoms = [geom, geom, geom]
    first = temporal_smooth_labels(labels, geoms, enabled=True)
    second = temporal_smooth_labels(labels, geoms, enabled=True)
    assert all(np.array_equal(a, b) for a, b in zip(first, second))


def test_qa_metric_smoke() -> None:
    rgb, geom = _synthetic_frame()
    fg = np.ones(rgb.shape[:2], dtype=np.float32)
    config = SegmentConfig()
    labels = [segment_frame(rgb, fg, geom, config).part_map for _ in range(4)]
    geoms = [geom] * 4
    adjacent = adjacent_pose_iou(labels, geoms)
    assert adjacent["pairs"] == 3
    assert 0.0 <= adjacent["fg_iou_mean"] <= 1.0
    symmetry = symmetry_metrics(labels, geoms)
    assert "pairs" in symmetry
    edges = edge_alignment([rgb] * 4, labels)
    assert edges["lift_mean"] is not None
    coverage = coverage_agreement(labels, geoms, np.stack([fg] * 4))
    assert coverage["fg_iou_mean"] > 0.95
    metrics = evaluate_clip("synthetic", [rgb] * 4, labels, geoms, np.stack([fg] * 4))
    assert metrics["clip_id"] == "synthetic"
    assert "passes" in metrics


def test_no_manual_mask_inputs() -> None:
    config = SegmentConfig()
    for spec in config.clips:
        for key in ("masks", "manual_mask", "part_mask", "annotation"):
            assert key not in spec or spec[key] is None
    # The segmentation package must not reference a manual mask directory.
    forbidden = ("hand_mask", "human_mask", "annotation_mask")
    for path in (ROOT / "nru" / "segmentation").glob("*.py"):
        text = path.read_text(encoding="utf-8").lower()
        for token in forbidden:
            assert token not in text, f"{path.name} references {token}"


def test_segmentation_outputs_if_present() -> None:
    out = ROOT / "data/residual/mingyue/segmentation"
    clip_dirs = [p for p in out.glob("*/part_masks.npy")] if out.is_dir() else []
    if not clip_dirs:
        pytest.skip("automatic segmentation outputs not generated in this checkout")
    for path in clip_dirs[:2]:
        masks = np.load(path, mmap_mode="r")
        assert masks.ndim == 4
        assert masks.shape[1] == NUM_PARTS
        assert masks.dtype == np.uint8
        sample = np.asarray(masks[0])
        assert sample.min() >= 0 and sample.max() <= 255
        assert set(np.unique(sample)).issubset({0, 255})
        # one-hot including the background channel
        assert np.all(sample.sum(axis=0) == 255)
        meta = path.parent / "meta.json"
        assert meta.is_file()
