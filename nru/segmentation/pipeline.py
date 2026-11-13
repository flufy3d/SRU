"""End-to-end automatic part segmentation for the six H3 clips."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from . import color
from .config import SegmentConfig
from .face import FaceGeometry, YuNetFaceDetector, sha256_file, track_faces
from .foreground import AnimeSegmenter, model_meta as foreground_model_meta, run_foreground
from .io import ClipData, discover_clips, load_clip, load_existing_masks
from .parts import NUM_PARTS, SEGMENTED_PARTS, part_info
from .qa import evaluate_clip, write_metrics
from .segmenter import FrameSegmentation, segment_frame, temporal_smooth_labels


def _cache_foreground(
    config: SegmentConfig,
    clip: ClipData,
    mediapipe: list[np.ndarray] | None,
    detector: YuNetFaceDetector,
    *,
    force: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, list[FaceGeometry], dict]:
    """Run/cached anime-seg + face tracking.  Returns alpha, anime, mp, geoms, meta."""
    cache_dir = config.cache_root / clip.clip_id
    fg_cache = cache_dir / "foreground"
    anime_cache = cache_dir / "anime_seg"
    fg_cache.mkdir(parents=True, exist_ok=True)
    anime_cache.mkdir(parents=True, exist_ok=True)
    height, width = clip.resolution

    images = [Image.fromarray(np.ascontiguousarray(frame)) for frame in clip.frames]
    track = track_faces(images, detector)
    geometries = [FaceGeometry(track.detection(i), width, height) for i in range(len(images))]

    alpha_path = fg_cache / "alpha.npy"
    anime_path = fg_cache / "anime.npy"
    agreement_path = fg_cache / "agreement.npy"
    if (
        not force
        and alpha_path.is_file()
        and anime_path.is_file()
        and agreement_path.is_file()
    ):
        alpha = np.load(alpha_path)
        anime = np.load(anime_path)
        agreement = np.load(agreement_path)
        if alpha.shape == (len(clip.frames), height, width):
            meta = {
                "source": "cache",
                "cache_dir": str(cache_dir),
                "agreement_mean": float(agreement.mean()),
                "agreement_min": float(agreement.min()),
            }
            mp_stack = (
                np.asarray(mediapipe, dtype=np.float32) if mediapipe is not None else None
            )
            return alpha, anime, mp_stack, geometries, meta

    result = run_foreground(config, clip.frames, mediapipe, geometries)
    np.save(alpha_path, result.alpha.astype(np.float16))
    np.save(anime_path, result.anime.astype(np.float16))
    np.save(agreement_path, result.agreement.astype(np.float16))
    meta = {
        "source": "computed",
        "cache_dir": str(cache_dir),
        "agreement_mean": float(result.agreement.mean()),
        "agreement_min": float(result.agreement.min()),
    }
    return (
        result.alpha,
        result.anime,
        result.mediapipe,
        geometries,
        meta,
    )


def _masks_from_labels(labels: list[np.ndarray]) -> np.ndarray:
    count = len(labels)
    height, width = labels[0].shape
    out = np.zeros((count, NUM_PARTS, height, width), dtype=np.uint8)
    for index, label in enumerate(labels):
        out[index, 0] = np.where(label == 0, 255, 0).astype(np.uint8)
        for pid in SEGMENTED_PARTS:
            out[index, pid] = np.where(label == pid, 255, 0).astype(np.uint8)
    return out


def _part_stats(labels: list[np.ndarray]) -> dict:
    count = len(labels)
    stats = {}
    for pid in SEGMENTED_PARTS:
        fractions = [float((label == pid).mean()) for label in labels]
        stats[part_info(pid).name] = {
            "mean_fraction": float(np.mean(fractions)),
            "min_fraction": float(np.min(fractions)),
            "max_fraction": float(np.max(fractions)),
            "frames_present": int(sum(1 for f in fractions if f > 0)),
            "frames": count,
        }
    return stats


def _regions_from_geometries(
    geometries: list[FaceGeometry], resolution: tuple[int, int]
) -> dict[str, np.ndarray]:
    width, height = resolution
    count = len(geometries)
    head = np.zeros((count, 4), dtype=np.float32)
    face = np.zeros((count, 4), dtype=np.float32)
    eye_l = np.zeros((count, 4), dtype=np.float32)
    eye_r = np.zeros((count, 4), dtype=np.float32)
    mouth = np.zeros((count, 4), dtype=np.float32)
    for index, geom in enumerate(geometries):
        shape = (height, width)
        hb = geom.head_box(shape)
        fb = geom.face_box(shape)
        head[index] = np.asarray([hb[0] / width, hb[1] / height, hb[2] / width, hb[3] / height])
        face[index] = np.asarray([fb[0] / width, fb[1] / height, fb[2] / width, fb[3] / height])
        lm = geom.detection.landmarks
        radius = 0.20 * geom.eye_distance
        for name, centre in (("l", lm[0]), ("r", lm[1]), ("m", lm[3:5].mean(axis=0))):
            box = np.asarray(
                [
                    (centre[0] - radius) / width,
                    (centre[1] - radius) / height,
                    (centre[0] + radius) / width,
                    (centre[1] + radius) / height,
                ],
                dtype=np.float32,
            )
            if name == "l":
                eye_l[index] = box
            elif name == "r":
                eye_r[index] = box
            else:
                mouth[index] = box
    return {
        "head": head,
        "face": face,
        "eye_l": eye_l,
        "eye_r": eye_r,
        "mouth": mouth,
    }


def segment_clip(
    config: SegmentConfig,
    clip_id: str,
    *,
    force: bool = False,
    write_masks: bool = True,
    contact_sheets: bool = True,
) -> dict:
    config.ensure_dirs()
    started = time.time()
    clip = load_clip(config, clip_id, force_cache=force)
    if not clip.frames:
        raise RuntimeError(f"{clip_id}: no frames")
    print(f"[{clip_id}] {clip.num_frames} frames {clip.resolution} split={clip.split}")
    mediapipe = (
        load_existing_masks(clip, clip.resolution) if clip.mask_paths else None
    )
    detector = YuNetFaceDetector(config.face_model, config.face_input, config.face_conf)
    alpha, anime, mp, geometries, fg_meta = _cache_foreground(
        config, clip, mediapipe, detector, force=force
    )
    print(
        f"[{clip_id}] foreground: {fg_meta['source']} "
        f"agreement={fg_meta.get('agreement_mean', 0):.3f}"
    )

    raw: list[FrameSegmentation] = []
    for index, frame in enumerate(clip.frames):
        raw.append(segment_frame(frame, alpha[index], geometries[index], config))
        if index % 20 == 0:
            print(f"[{clip_id}] segment {index}/{clip.num_frames}")
    labels = [item.part_map for item in raw]
    if config.temporal_enabled:
        labels = temporal_smooth_labels(
            labels, geometries, enabled=config.temporal_enabled
        )
    # Keep silhouette strictly inside the automatic foreground.
    fg_binary = alpha >= config.fg_threshold
    for index, label in enumerate(labels):
        label[~fg_binary[index]] = 0

    out_dir = config.out_root / clip_id
    out_dir.mkdir(parents=True, exist_ok=True)
    if write_masks:
        regions = _regions_from_geometries(geometries, clip.resolution)
        np.savez_compressed(out_dir / "regions.npz", **regions)
        masks = _masks_from_labels(labels)
        np.save(out_dir / "part_masks.npy", masks)
        np.save(out_dir / "labels.npy", np.stack(labels).astype(np.uint8))
        confidence = np.stack([item.confidence for item in raw]).astype(np.float16)
        np.save(out_dir / "confidence.npy", confidence)
        np.save(out_dir / "foreground.npy", (alpha * 255).astype(np.uint8))
        np.save(out_dir / "anime_seg.npy", (anime * 255).astype(np.uint8))
        mask_sha = sha256_file(out_dir / "part_masks.npy")
    else:
        mask_sha = None

    metrics = evaluate_clip(
        clip_id,
        clip.frames,
        labels,
        geometries,
        alpha,
        contact_path=(out_dir / "contact_sheet.png") if contact_sheets else None,
        contact_frames=config.contact_frames,
    )
    metrics["timing_seconds"] = float(time.time() - started)
    write_metrics(metrics, out_dir / "metrics.json")
    write_metrics(metrics, config.runs_root / clip_id / "metrics.json")

    meta = {
        "version": "segmentation-v1",
        "parts_version": "parts-v1",
        "clip_id": clip_id,
        "split": clip.split,
        "description": clip.description,
        "num_frames": clip.num_frames,
        "resolution": list(clip.resolution),
        "source": clip.meta,
        "models": {
            "foreground": {
                "name": "anime-seg ISNet (skytnt/anime-seg ONNX export)",
                "license": "Apache-2.0",
                "provider": "DmlExecutionProvider"
                if "DmlExecutionProvider"
                in __import__("onnxruntime").get_available_providers()
                else "CPUExecutionProvider",
                **foreground_model_meta(config.anime_seg_model),
            },
            "face": {
                "name": "OpenCV Zoo YuNet 2023mar face detection",
                "license": "MIT (OpenCV Zoo)",
                "path": str(config.face_model),
                "sha256": sha256_file(config.face_model),
            },
        },
        "thresholds": {
            "fg": config.fg_threshold,
            "face_conf": config.face_conf,
            "face_ellipse": list(config.face_ellipse),
            "ear_u": list(config.ear_u),
            "ear_v": list(config.ear_v),
            "headband_v": list(config.headband_v),
            "body_u": config.body_u,
            "hair_min_pixels": config.hair_min_pixels,
            "temporal_window": config.temporal_window,
            "temporal_enabled": config.temporal_enabled,
        },
        "foreground": {
            **fg_meta,
            "primary": "anime-seg",
            "secondary": "mediapipe selfie_multiclass (only where shipped)",
            "mediapipe_foreground_mean": float(mp.mean()) if mp is not None else None,
        },
        "face": {
            "detector": "opencv_zoo_yunet_2023mar",
            "frames": len(geometries),
            "yaw_proxy_mean": float(np.mean([g.yaw_proxy for g in geometries])),
            "yaw_proxy_abs_max": float(np.max(np.abs([g.yaw_proxy for g in geometries]))),
            "score_mean": float(np.mean([g.detection.score for g in geometries])),
            "detected_frames": int(sum(1 for g in geometries if g.detection.score > 0)),
        },
        "parts": {
            "ids": {part_info(pid).name: pid for pid in SEGMENTED_PARTS},
            "stats": _part_stats(labels),
            "unsegmented_ids": [
                pid
                for pid in range(NUM_PARTS)
                if pid not in SEGMENTED_PARTS and pid != 0
            ],
        },
        "qa": {
            "passes": metrics["passes"],
            "adjacent_fg_iou_mean": metrics["adjacent"]["fg_iou_mean"],
            "symmetry_fg_iou": metrics["symmetry"]["fg_iou"],
            "edge_lift_mean": metrics["edge"]["lift_mean"],
            "coverage_fg_iou_mean": metrics["coverage"]["fg_iou_mean"],
            "reprojection_atlas_iou_mean": metrics["reprojection"]["atlas_iou_mean"],
        },
        "outputs": {
            "part_masks": "part_masks.npy",
            "part_masks_shape": [clip.num_frames, NUM_PARTS, *clip.resolution[::-1]],
            "part_masks_dtype": "uint8 (0/255)",
            "part_masks_sha256": mask_sha,
            "confidence": "confidence.npy (T,32) float16",
            "labels": "labels.npy (T,H,W) uint8",
            "foreground": "foreground.npy (T,H,W) uint8",
            "regions": "regions.npz (head/face/eye_l/eye_r/mouth, normalized xyxy)",
            "metrics": "metrics.json",
            "contact_sheet": "contact_sheet.png",
        },
        "no_manual_masks": True,
        "manual_mask_inputs": [],
    }
    (out_dir / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"[{clip_id}] done in {meta['qa'].get('adjacent_fg_iou_mean')} "
        f"fgIoU; passes={meta['qa']['passes']}"
    )
    return meta


def write_regions_only(config: SegmentConfig, clip_id: str) -> dict:
    """Regenerate automatic face/head/eye/mouth boxes without re-segmenting."""
    clip = load_clip(config, clip_id)
    detector = YuNetFaceDetector(config.face_model, config.face_input, config.face_conf)
    images = [Image.fromarray(np.ascontiguousarray(frame)) for frame in clip.frames]
    track = track_faces(images, detector)
    geometries = [
        FaceGeometry(track.detection(i), clip.resolution[0], clip.resolution[1])
        for i in range(len(images))
    ]
    out_dir = config.out_root / clip_id
    out_dir.mkdir(parents=True, exist_ok=True)
    regions = _regions_from_geometries(geometries, clip.resolution)
    np.savez_compressed(out_dir / "regions.npz", **regions)
    meta_path = out_dir / "meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta.setdefault("outputs", {})["regions"] = (
            "regions.npz (head/face/eye_l/eye_r/mouth, normalized xyxy)"
        )
        meta_path.write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return {
        "clip_id": clip_id,
        "frames": len(images),
        "regions": str(out_dir / "regions.npz"),
    }


def aggregate_summary(config: SegmentConfig) -> dict:
    """Rebuild summary.json from all per-clip meta.json files on disk."""
    metas = []
    for spec in discover_clips(config):
        path = config.out_root / spec["clip_id"] / "meta.json"
        if path.is_file():
            metas.append(json.loads(path.read_text(encoding="utf-8")))
    summary = {
        "version": "segmentation-v1",
        "character": "mingyue",
        "parts_version": "parts-v1",
        "clips": {meta["clip_id"]: meta for meta in metas},
        "totals": {
            "clips": len(metas),
            "frames": int(sum(meta["num_frames"] for meta in metas)),
            "train_frames": int(
                sum(meta["num_frames"] for meta in metas if meta["split"] == "train")
            ),
            "val_frames": int(
                sum(meta["num_frames"] for meta in metas if meta["split"] == "val")
            ),
        },
        "models": metas[0]["models"] if metas else {},
        "no_manual_masks": True,
    }
    (config.out_root / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (config.runs_root / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def segment_all(
    config: SegmentConfig,
    *,
    clips: list[str] | None = None,
    force: bool = False,
    write_masks: bool = True,
    contact_sheets: bool = True,
) -> dict:
    config.ensure_dirs()
    specs = discover_clips(config)
    ids = clips if clips else [spec["clip_id"] for spec in specs]
    metas = []
    for clip_id in ids:
        metas.append(
            segment_clip(
                config,
                clip_id,
                force=force,
                write_masks=write_masks,
                contact_sheets=contact_sheets,
            )
        )
    summary = {
        "version": "segmentation-v1",
        "character": "mingyue",
        "parts_version": "parts-v1",
        "clips": {meta["clip_id"]: meta for meta in metas},
        "totals": {
            "clips": len(metas),
            "frames": int(sum(meta["num_frames"] for meta in metas)),
            "train_frames": int(
                sum(meta["num_frames"] for meta in metas if meta["split"] == "train")
            ),
            "val_frames": int(
                sum(meta["num_frames"] for meta in metas if meta["split"] == "val")
            ),
        },
        "models": metas[0]["models"] if metas else {},
        "no_manual_masks": True,
    }
    (config.out_root / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (config.runs_root / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary
