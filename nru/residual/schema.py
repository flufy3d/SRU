"""residual-v1 schema, layer order and validation."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

RESIDUAL_VERSION = "residual-v1"
LDI_K = 4
MAX_LAYERS = 8
MAX_CARDS_PER_LAYER = 64
MAX_VERTS_PER_LAYER = 20000

#: Back-to-front render order.  The tuple is the *only* source of layer order.
LAYER_ORDER: tuple[str, ...] = (
    "L00_hair_back",
    "L01_clothes",
    "L02_hair_side_R",
    "L03_hair_side_L",
    "L04_ear_fin_R",
    "L05_ear_fin_L",
    "L06_headband",
    "L07_hair_front",
)

LAYER_PART_IDS: dict[str, int] = {
    "L00_hair_back": 15,
    "L01_clothes": 25,
    "L02_hair_side_R": 18,
    "L03_hair_side_L": 17,
    "L04_ear_fin_R": 22,
    "L05_ear_fin_L": 21,
    "L06_headband": 23,
    "L07_hair_front": 16,
}

LAYER_ANCHORS: dict[str, str] = {
    "L00_hair_back": "head",
    "L01_clothes": "chest",
    "L02_hair_side_R": "head",
    "L03_hair_side_L": "head",
    "L04_ear_fin_R": "head",
    "L05_ear_fin_L": "head",
    "L06_headband": "head",
    "L07_hair_front": "head",
}

#: Depth offset in metres along the view axis (negative = toward viewer).
LAYER_DEPTH_OFFSET: dict[str, float] = {
    # Card bias, not physical thickness.  The geometry is deliberately
    # simple, so these biases enforce the intended back-to-front order at
    # +/-30 deg (verified by the inversion metric).
    "L00_hair_back": -0.020,
    "L01_clothes": -0.020,
    "L02_hair_side_R": -0.080,
    "L03_hair_side_L": -0.080,
    "L04_ear_fin_R": -0.045,
    "L05_ear_fin_L": -0.045,
    "L06_headband": -0.120,
    "L07_hair_front": -0.160,
}

LAYER_THICKNESS: dict[str, float] = {
    "L00_hair_back": 0.006,
    "L01_clothes": 0.010,
    "L02_hair_side_R": 0.004,
    "L03_hair_side_L": 0.004,
    "L04_ear_fin_R": 0.003,
    "L05_ear_fin_L": 0.003,
    "L06_headband": 0.005,
    "L07_hair_front": 0.004,
}


@dataclass
class ResidualLayer:
    layer_id: str
    part_id: int
    render_order: int
    depth_offset: float
    thickness: float
    verts: np.ndarray  # (N,3) float32
    faces: np.ndarray  # (F,3) int32
    uv: np.ndarray  # (N,2) float32
    alpha_map: np.ndarray  # (A,A) uint8
    feature_map: np.ndarray  # (3,A,A) uint8
    face_part: np.ndarray  # (F,) uint8
    anchor: str
    anchor_point: np.ndarray  # (3,) float32
    weights: np.ndarray  # (N,) float32, rigid weight to anchor
    blend_mode: str = "alpha_over"
    bbox_px: tuple[float, float, float, float] | None = None
    atlas_name: str | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.verts = np.asarray(self.verts, dtype=np.float32)
        self.faces = np.asarray(self.faces, dtype=np.int32)
        self.uv = np.asarray(self.uv, dtype=np.float32)
        self.alpha_map = np.asarray(self.alpha_map, dtype=np.uint8)
        self.feature_map = np.asarray(self.feature_map, dtype=np.uint8)
        self.weights = np.asarray(self.weights, dtype=np.float32)
        self.anchor_point = np.asarray(self.anchor_point, dtype=np.float32)
        if self.face_part.size == 0:
            self.face_part = np.full(len(self.faces), self.part_id, dtype=np.uint8)
        else:
            self.face_part = np.asarray(self.face_part, dtype=np.uint8)

    @property
    def num_verts(self) -> int:
        return int(len(self.verts))

    @property
    def num_faces(self) -> int:
        return int(len(self.faces))

    @property
    def alpha_size(self) -> int:
        return int(self.alpha_map.shape[0])

    def to_meta(self) -> dict:
        return {
            "layer_id": self.layer_id,
            "part_id": int(self.part_id),
            "render_order": int(self.render_order),
            "depth_offset": float(self.depth_offset),
            "thickness": float(self.thickness),
            "anchor": self.anchor,
            "anchor_point": [float(v) for v in self.anchor_point],
            "blend_mode": self.blend_mode,
            "num_verts": self.num_verts,
            "num_faces": self.num_faces,
            "alpha_size": self.alpha_size,
            "atlas_name": self.atlas_name,
            "bbox_px": list(self.bbox_px) if self.bbox_px else None,
            "face_part_ids": sorted({int(v) for v in np.unique(self.face_part)}),
            "meta": dict(self.meta),
        }


@dataclass
class ResidualAsset:
    character: str
    layers: list[ResidualLayer]
    anchors: dict[str, np.ndarray]
    ldi_rgba: np.ndarray | None = None  # (K,H,W,4)
    ldi_depth: np.ndarray | None = None  # (K,H,W)
    metrics: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    def layer(self, layer_id: str) -> ResidualLayer:
        for layer in self.layers:
            if layer.layer_id == layer_id:
                return layer
        raise KeyError(layer_id)


def validate_asset(asset: ResidualAsset, *, strict: bool = True) -> list[str]:
    errors: list[str] = []
    if len(asset.layers) > MAX_LAYERS:
        errors.append(f"{len(asset.layers)} layers > max {MAX_LAYERS}")
    seen = [layer.layer_id for layer in asset.layers]
    if len(set(seen)) != len(seen):
        errors.append("duplicate layer ids")
    order = [
        LAYER_ORDER.index(layer.layer_id)
        for layer in asset.layers
        if layer.layer_id in LAYER_ORDER
    ]
    if order != sorted(order):
        errors.append("layers are not in back-to-front render order")
    expected_orders = {name: i for i, name in enumerate(LAYER_ORDER)}
    for layer in asset.layers:
        if layer.layer_id not in LAYER_ORDER:
            errors.append(f"unknown layer {layer.layer_id}")
            continue
        if expected_orders[layer.layer_id] != layer.render_order:
            errors.append(
                f"{layer.layer_id}: render_order {layer.render_order} != "
                f"{expected_orders[layer.layer_id]}"
            )
        if layer.part_id != LAYER_PART_IDS[layer.layer_id]:
            errors.append(
                f"{layer.layer_id}: part_id {layer.part_id} != "
                f"{LAYER_PART_IDS[layer.layer_id]}"
            )
        if layer.anchor != LAYER_ANCHORS[layer.layer_id]:
            errors.append(
                f"{layer.layer_id}: anchor {layer.anchor} != "
                f"{LAYER_ANCHORS[layer.layer_id]}"
            )
        if layer.num_verts > MAX_VERTS_PER_LAYER:
            errors.append(
                f"{layer.layer_id}: {layer.num_verts} verts > {MAX_VERTS_PER_LAYER}"
            )
        if layer.verts.ndim != 2 or layer.verts.shape[1] != 3:
            errors.append(f"{layer.layer_id}: verts shape {layer.verts.shape}")
        if layer.faces.ndim != 2 or layer.faces.shape[1] != 3:
            errors.append(f"{layer.layer_id}: faces shape {layer.faces.shape}")
        if len(layer.faces) and (
            layer.faces.min() < 0 or layer.faces.max() >= layer.num_verts
        ):
            errors.append(f"{layer.layer_id}: face index out of range")
        if layer.uv.shape != (layer.num_verts, 2):
            errors.append(f"{layer.layer_id}: uv shape {layer.uv.shape}")
        if layer.face_part.shape != (layer.num_faces,):
            errors.append(
                f"{layer.layer_id}: face_part shape {layer.face_part.shape} != "
                f"({layer.num_faces},)"
            )
        if layer.alpha_map.dtype != np.uint8 or layer.alpha_map.ndim != 2:
            errors.append(f"{layer.layer_id}: alpha_map must be uint8 (A,A)")
        if layer.feature_map.shape != (3,) + layer.alpha_map.shape:
            errors.append(
                f"{layer.layer_id}: feature_map shape {layer.feature_map.shape}"
            )
        if layer.weights.shape != (layer.num_verts,):
            errors.append(f"{layer.layer_id}: weights shape {layer.weights.shape}")
    if asset.ldi_rgba is not None:
        if asset.ldi_rgba.shape[0] != LDI_K:
            errors.append(f"LDI K={asset.ldi_rgba.shape[0]} != {LDI_K}")
        if asset.ldi_rgba.ndim != 4 or asset.ldi_rgba.shape[-1] != 4:
            errors.append(f"LDI rgba shape {asset.ldi_rgba.shape}")
        if asset.ldi_depth is None or asset.ldi_depth.shape != asset.ldi_rgba.shape[:3]:
            errors.append("LDI depth shape mismatch")
    if strict and errors:
        raise ValueError("invalid residual asset:\n- " + "\n- ".join(errors))
    return errors
