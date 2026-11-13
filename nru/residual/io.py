"""Save/load residual-v1 assets (NPZ + alpha atlas PNGs)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from .schema import RESIDUAL_VERSION, ResidualAsset, ResidualLayer


def save_residual(asset: ResidualAsset, path: Path, *, alpha_dir: Path | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        "version": np.asarray(RESIDUAL_VERSION),
        "character": np.asarray(asset.character),
        "layer_order": np.asarray([layer.layer_id for layer in asset.layers]),
        "layers_json": np.asarray(
            json.dumps([layer.to_meta() for layer in asset.layers], ensure_ascii=False)
        ),
        "anchors_json": np.asarray(
            json.dumps(
                {name: np.asarray(value, dtype=np.float32).tolist() for name, value in asset.anchors.items()},
                ensure_ascii=False,
            )
        ),
        "metrics_json": np.asarray(json.dumps(asset.metrics, ensure_ascii=False)),
        "meta_json": np.asarray(json.dumps(asset.meta, ensure_ascii=False)),
    }
    for index, layer in enumerate(asset.layers):
        prefix = f"layer_{index:02d}"
        arrays[f"{prefix}_verts"] = layer.verts.astype(np.float32)
        arrays[f"{prefix}_faces"] = layer.faces.astype(np.int32)
        arrays[f"{prefix}_uv"] = layer.uv.astype(np.float32)
        arrays[f"{prefix}_alpha"] = layer.alpha_map.astype(np.uint8)
        arrays[f"{prefix}_color"] = layer.feature_map.astype(np.uint8)
        arrays[f"{prefix}_face_part"] = layer.face_part.astype(np.uint8)
        arrays[f"{prefix}_weights"] = layer.weights.astype(np.float32)
    if asset.ldi_rgba is not None:
        arrays["ldi_rgba"] = asset.ldi_rgba.astype(np.uint8)
    if asset.ldi_depth is not None:
        arrays["ldi_depth"] = asset.ldi_depth.astype(np.float16)
    np.savez_compressed(path, **arrays)

    if alpha_dir is not None:
        alpha_dir = Path(alpha_dir)
        alpha_dir.mkdir(parents=True, exist_ok=True)
        for layer in asset.layers:
            name = layer.atlas_name or f"{layer.layer_id}.png"
            Image.fromarray(layer.alpha_map, mode="L").save(alpha_dir / name)
            color_name = name.replace(".png", "_color.png")
            Image.fromarray(
                np.moveaxis(layer.feature_map, 0, -1).astype(np.uint8), mode="RGB"
            ).save(alpha_dir / color_name)
    return path


def load_residual(path: Path) -> ResidualAsset:
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        version = str(data["version"])
        if version != RESIDUAL_VERSION:
            raise ValueError(f"{path}: residual version {version!r} != {RESIDUAL_VERSION!r}")
        layers_meta = json.loads(str(data["layers_json"]))
        layers: list[ResidualLayer] = []
        for index, meta in enumerate(layers_meta):
            prefix = f"layer_{index:02d}"
            layers.append(
                ResidualLayer(
                    layer_id=str(meta["layer_id"]),
                    part_id=int(meta["part_id"]),
                    render_order=int(meta["render_order"]),
                    depth_offset=float(meta["depth_offset"]),
                    thickness=float(meta["thickness"]),
                    verts=data[f"{prefix}_verts"],
                    faces=data[f"{prefix}_faces"],
                    uv=data[f"{prefix}_uv"],
                    alpha_map=data[f"{prefix}_alpha"],
                    feature_map=data[f"{prefix}_color"],
                    face_part=data[f"{prefix}_face_part"],
                    anchor=str(meta["anchor"]),
                    anchor_point=np.asarray(meta["anchor_point"], dtype=np.float32),
                    weights=data[f"{prefix}_weights"],
                    blend_mode=str(meta.get("blend_mode", "alpha_over")),
                    bbox_px=tuple(meta["bbox_px"]) if meta.get("bbox_px") else None,
                    atlas_name=meta.get("atlas_name"),
                    meta=dict(meta.get("meta", {})),
                )
            )
        anchors = {
            name: np.asarray(value, dtype=np.float32)
            for name, value in json.loads(str(data["anchors_json"])).items()
        }
        return ResidualAsset(
            character=str(data["character"]),
            layers=layers,
            anchors=anchors,
            ldi_rgba=data["ldi_rgba"] if "ldi_rgba" in data else None,
            ldi_depth=data["ldi_depth"] if "ldi_depth" in data else None,
            metrics=json.loads(str(data["metrics_json"])),
            meta=json.loads(str(data["meta_json"])),
        )
