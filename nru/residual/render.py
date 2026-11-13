"""Canonical residual preview renderer using D's ``Rasterizer``.

The base is A's production ``head_anime`` mesh (plus the ``head_real`` shoulder
shell below the neck), not a grey ellipsoid.  Residual layers are rendered in
canonical 3D space with the same camera as A's control maps; head-anchored
layers are posed around A's head bone pivot.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from nru.runtime_mesh import Rasterizer

from .canonical import (
    BODY_MESH,
    HEAD_MESH,
    HEAD_PIVOT,
    HeadContext,
    _numpy_asset,
    load_camera,
    make_body_context,
    make_head_context,
    transform_pose,
)
from .schema import LDI_K, ResidualAsset, ResidualLayer

PREVIEW_SIZE = 384
CAMERA_PATH = None
PREVIEW_ZOOM = 1.0
PREVIEW_CENTER = (256.0, 245.0)


@dataclass
class RenderBuffers:
    color: np.ndarray
    alpha: np.ndarray
    depth: np.ndarray
    normal: np.ndarray
    uv: np.ndarray
    part: np.ndarray


def _camera():
    from .canonical import CAMERA, load_camera
    return load_camera(CAMERA_PATH or CAMERA)


def _scaled_camera(camera: dict, size: int, zoom: float = 1.0) -> dict:
    native = float(camera.get("resolution", [512, 512])[0])
    s = size / native * zoom
    cx0, cy0 = PREVIEW_CENTER
    return {
        **camera,
        "fx": float(camera["fx"]) * s,
        "fy": float(camera["fy"]) * s,
        "cx": (float(camera["cx"]) - cx0) * s + size * 0.5,
        "cy": (float(camera["cy"]) - cy0) * s + size * 0.5,
        "resolution": [size, size],
    }


def _rasterizer(camera: dict, size: int, zoom: float = 1.0) -> Rasterizer:
    c = _scaled_camera(camera, size, zoom)
    return Rasterizer(
        size, fx=c["fx"], fy=c["fy"], cx=c["cx"], cy=c["cy"],
        near=float(c["near"]), far=float(c["far"]), aa=1, device="cpu", validate=False,
    )


def _rasterize(
    verts: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    part_ids: np.ndarray,
    *,
    camera: dict,
    R_wc: np.ndarray,
    C_world: np.ndarray,
    size: int,
    yaw_deg: float = 0.0,
    roll_deg: float = 0.0,
    anchor: str = "head",
    zoom: float = 1.0,
) -> RenderBuffers:
    posed = transform_pose(verts, yaw_deg=yaw_deg, roll_deg=roll_deg, anchor=anchor)
    vc = (R_wc @ (posed - C_world).T).T.astype(np.float32)
    r = _rasterizer(camera, size, zoom)
    out = r(
        torch.from_numpy(vc),
        torch.from_numpy(np.asarray(faces, np.int64)),
        torch.from_numpy(np.asarray(uvs, np.float32)),
        torch.from_numpy(np.asarray(part_ids, np.uint8)),
        None,
        aa=1,
    )
    def _squeeze(value):
        arr = value[0].numpy() if value.ndim == 4 else value.numpy()
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        return arr

    return RenderBuffers(
        color=np.zeros((size, size, 3), np.float32),
        alpha=_squeeze(out["alpha"]),
        depth=_squeeze(out["depth"]),
        normal=_squeeze(out["normal"]),
        uv=_squeeze(out["uv"]),
        part=_squeeze(out["part"]),
    )


def _sample_atlas(atlas: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    h, w = atlas.shape[:2]
    x = np.clip(u, 0, w - 1.001) * (w - 1)
    y = np.clip(v, 0, h - 1.001) * (h - 1)
    data = atlas.astype(np.float32) / 255.0
    if data.ndim == 2:
        return ndi.map_coordinates(data, [y, x], order=1, mode="nearest")
    return np.stack(
        [ndi.map_coordinates(data[..., c], [y, x], order=1, mode="nearest") for c in range(data.shape[-1])],
        axis=-1,
    )


def _part_palette() -> np.ndarray:
    from nru.segmentation.parts import debug_palette

    pal = debug_palette().astype(np.float32) / 255.0
    # head_anime material overrides (debug palette is too saturated for a base)
    pal[1] = (0.62, 0.55, 0.52)
    pal[2] = (0.72, 0.62, 0.58)
    pal[3] = (0.22, 0.18, 0.16)
    pal[6] = pal[8] = (0.92, 0.92, 0.90)
    pal[7] = pal[9] = (0.18, 0.42, 0.68)
    pal[12] = (0.18, 0.06, 0.08)
    pal[13] = (0.90, 0.89, 0.86)
    pal[14] = (0.55, 0.16, 0.18)
    return pal


def _base_mesh(size: int, mesh_path=HEAD_MESH) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    hv, hf, huv, hp = _numpy_asset(mesh_path)
    bv, bf, buv, bp = _numpy_asset(BODY_MESH)
    # keep head_anime whole; add head_real shoulders below the neck seam
    keep = (bp == 1) & (bv[bf][..., 2].max(axis=1) < 1.43)
    bf2 = bf[keep]
    idx = np.unique(bf2)
    remap = np.full(len(bv), -1, np.int32)
    remap[idx] = np.arange(len(idx))
    bv2 = bv[idx]
    bf2 = remap[bf2] + len(hv)
    verts = np.concatenate([hv, bv2], axis=0)
    faces = np.concatenate([hf, bf2], axis=0)
    uvs = np.concatenate([huv, buv[idx]], axis=0)
    parts = np.concatenate([hp, bp[keep]], axis=0)
    return verts, faces, uvs, parts


def _render_base(size: int, yaw_deg: float, zoom: float = 1.0, base_mesh=HEAD_MESH, roll_deg: float = 0.0, control7=None, angle_scale: float = 30.0, translation_scale: float = 0.10) -> RenderBuffers:
    camera, R, C = _camera()
    verts, faces, uvs, parts = _base_mesh(size, base_mesh)
    # only the head mesh rotates; the shoulder/body shell remains at rest
    posed = verts.copy()
    head_verts = int(np.load(base_mesh)["verts"].shape[0])
    head_mask = np.arange(len(verts)) < head_verts
    if control7 is not None:
        from .canonical import transform_pose_control
        posed[head_mask] = transform_pose_control(
            verts[head_mask], control7, angle_scale=angle_scale,
            translation_scale=translation_scale,
        )
    else:
        posed[head_mask] = transform_pose(
            verts[head_mask], yaw_deg=yaw_deg, roll_deg=roll_deg, anchor="head"
        )
    vc = (R @ (posed - C).T).T.astype(np.float32)
    r = _rasterizer(camera, size, zoom)
    out = r(
        torch.from_numpy(vc),
        torch.from_numpy(faces.astype(np.int64)),
        torch.from_numpy(uvs.astype(np.float32)),
        torch.from_numpy(parts.astype(np.uint8)),
        None,
        aa=1,
    )
    pal = _part_palette()
    part = out["part"][0].numpy()
    alpha = out["alpha"][0].numpy()
    color = pal[part]
    color[alpha < 0.5] = 0
    depth = out["depth"][0].numpy()
    depth = np.where(alpha > 0.5, depth, np.inf).astype(np.float32)
    return RenderBuffers(
        color=color,
        alpha=alpha,
        depth=depth,
        normal=out["normal"][0].numpy(),
        uv=out["uv"][0].numpy(),
        part=part,
    )


def _render_layer(layer: ResidualLayer, size: int, yaw_deg: float, zoom: float = 1.0) -> RenderBuffers:
    camera, R, C = _camera()
    buf = _rasterize(
        layer.verts, layer.faces, layer.uv, layer.face_part,
        camera=camera, R_wc=R, C_world=C, size=size,
        yaw_deg=yaw_deg, anchor=layer.anchor, zoom=zoom,
    )
    uv = buf.uv
    buf.depth = np.where(buf.alpha > 0.01, np.maximum(0.0, buf.depth + layer.depth_offset), np.inf).astype(np.float32)
    rgb = _sample_atlas(np.moveaxis(layer.feature_map, 0, -1), uv[0], uv[1])
    alpha = _sample_atlas(layer.alpha_map, uv[0], uv[1])
    alpha = np.where(buf.alpha > 0.02, alpha, 0.0).astype(np.float32)
    buf.color = np.clip(rgb, 0, 1)
    buf.alpha = alpha
    buf.color[alpha < 0.01] = 0
    return buf


def render_asset(
    asset: ResidualAsset, *, yaw_deg: float, size: int = PREVIEW_SIZE,
    background: bool = True, zoom: float = PREVIEW_ZOOM, base_mesh=HEAD_MESH
) -> tuple[np.ndarray, RenderBuffers, dict[str, RenderBuffers]]:
    base = _render_base(size, yaw_deg, zoom, base_mesh)
    color = base.color.copy()
    alpha = base.alpha.copy()
    depth = base.depth.copy()
    layers: dict[str, RenderBuffers] = {}
    for layer in asset.layers:
        buf = _render_layer(layer, size, yaw_deg, zoom)
        layers[layer.layer_id] = buf
        visible = (buf.alpha > 0.01) & (buf.depth < depth - 1e-4)
        if not visible.any():
            continue
        sa = buf.alpha[visible]
        da = alpha[visible]
        oa = sa + da * (1 - sa)
        color[visible] = (
            buf.color[visible] * sa[:, None]
            + color[visible] * da[:, None] * (1 - sa[:, None])
        ) / np.maximum(1e-6, oa[:, None])
        alpha[visible] = oa
        depth[visible] = np.minimum(depth[visible], buf.depth[visible])
    rgb = np.clip(color, 0, 1)
    if background:
        grad = np.linspace(0.06, 0.16, size, dtype=np.float32)[:, None]
        bg = np.stack([grad * 0.65, grad * 0.85, grad * 1.2], axis=-1) * np.ones((1, size, 1), np.float32)
        rgb = rgb * alpha[..., None] + bg * (1 - alpha[..., None])
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8), base, layers


def layer_inversion_metric(asset: ResidualAsset, *, yaw_deg: float, size: int = 160) -> dict:
    _, _, layers = render_asset(asset, yaw_deg=yaw_deg, size=size, background=False)
    ordered = [layer.layer_id for layer in asset.layers]
    pairs = []
    total_overlap = total_inverted = 0
    for i, back_id in enumerate(ordered):
        for front_id in ordered[i + 1 :]:
            back, front = layers[back_id], layers[front_id]
            overlap = (back.alpha > 0.5) & (front.alpha > 0.5)
            count = int(overlap.sum())
            if count < 20:
                continue
            inv = int((overlap & (back.depth < front.depth - 1e-4)).sum())
            pairs.append({
                "back": back_id, "front": front_id, "overlap": count,
                "inverted": inv, "fraction": float(inv / count),
            })
            total_overlap += count
            total_inverted += inv
    return {
        "yaw_deg": yaw_deg,
        "pairs": pairs,
        "overlap_pixels": total_overlap,
        "inverted_pixels": total_inverted,
        "inversion_fraction": float(total_inverted / total_overlap) if total_overlap else 0.0,
    }


def face_occlusion_metric(
    asset: ResidualAsset, *, yaws: tuple[float, ...] = (-30.0, 0.0, 30.0), size: int = 384
) -> dict:
    out = {}
    for yaw in yaws:
        _, base, layers = render_asset(asset, yaw_deg=yaw, size=size, background=False)
        face = np.isin(base.part, [6, 7, 8, 9, 12, 13, 14]) & (base.alpha > 0.5)
        if not face.any():
            out[f"yaw_{int(yaw):+d}"] = None
            continue
        zbuf = base.depth.copy()
        occ = np.zeros_like(face)
        for layer in asset.layers:
            buf = layers[layer.layer_id]
            visible = (buf.alpha > 0.5) & (buf.depth < zbuf - 1e-4)
            if layer.layer_id != "L07_hair_front":
                occ |= visible
            zbuf = np.where(buf.alpha > 0.5, np.minimum(zbuf, buf.depth), zbuf)
        out[f"yaw_{int(yaw):+d}"] = float(occ[face].sum() / face.sum())
    values = [v for v in out.values() if v is not None]
    return {"yaws": out, "max": float(max(values)) if values else None}


def render_ldi(asset: ResidualAsset, *, size: int = 256, k: int = LDI_K) -> tuple[np.ndarray, np.ndarray]:
    _, _, layers = render_asset(asset, yaw_deg=0.0, size=size, background=False, zoom=1.0)
    names = [layer.layer_id for layer in asset.layers]
    depths = np.stack([layers[n].depth for n in names], 0)
    alphas = np.stack([layers[n].alpha for n in names], 0)
    normals = np.stack([layers[n].normal for n in names], 0)
    uvs = np.stack([layers[n].uv for n in names], 0)
    parts = np.stack([layers[n].part for n in names], 0)
    colors = np.stack([layers[n].color for n in names], 0)
    order = np.argsort(np.where(alphas > 0.05, depths, np.inf), axis=0)
    rgba = np.zeros((k, size, size, 4), np.float32)
    depth_out = np.zeros((k, size, size), np.float32)
    for b in range(k):
        if b >= order.shape[0]:
            continue
        idx = order[b]
        a = np.take_along_axis(alphas, idx[None], 0)[0]
        valid = a > 0.05
        col = np.take_along_axis(colors, idx[..., None, None], 0)[..., 0, :]
        dep = np.take_along_axis(depths, idx[None], 0)[0]
        rgba[b][..., :3][valid] = col[valid]
        rgba[b][..., 3][valid] = a[valid]
        depth_out[b][valid] = dep[valid]
    return (np.clip(rgba, 0, 1) * 255).astype(np.uint8), depth_out.astype(np.float16)


def _project_anchor(point: np.ndarray, yaw_deg: float, size: int) -> tuple[float, float]:
    camera, R, C = _camera()
    p = transform_pose(np.asarray([point], np.float64), yaw_deg=yaw_deg, roll_deg=0.0, anchor="head")[0]
    pc = R @ (p - C)
    u = camera["fx"] * pc[0] / pc[2] + camera["cx"]
    v = camera["cy"] - camera["fy"] * pc[1] / pc[2]
    s = size / float(camera.get("resolution", [512, 512])[0])
    return float(u * s), float(v * s)


def save_previews(asset: ResidualAsset, out_dir, *, size: int = PREVIEW_SIZE, base_mesh=HEAD_MESH) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, yaw in (
        ("front", 0.0), ("three_quarter_L", 30.0), ("three_quarter_R", -30.0),
        ("side_L", 60.0), ("side_R", -60.0),
    ):
        rgb, _, _ = render_asset(asset, yaw_deg=yaw, size=size, background=True, base_mesh=base_mesh)
        path = out_dir / f"{name}.png"
        Image.fromarray(rgb).save(path)
        paths[name] = str(path)
    tile = size // 2
    cols = 4
    rows = int(math.ceil(len(asset.layers) / cols))
    sheet = Image.new("RGB", (cols * tile, rows * tile + 24), (18, 18, 22))
    draw = ImageDraw.Draw(sheet)
    draw.text((6, 4), "canonical residual layer stack (back -> front)", fill=(235, 235, 235))
    _, _, all_layers = render_asset(asset, yaw_deg=0.0, size=size, background=False, base_mesh=base_mesh)
    for index, layer in enumerate(asset.layers):
        buf = all_layers[layer.layer_id]
        rgb = buf.color * buf.alpha[..., None] + 0.08 * (1 - buf.alpha[..., None])
        tile_img = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).resize((tile, tile), Image.LANCZOS)
        sheet.paste(tile_img, ((index % cols) * tile, 24 + (index // cols) * tile))
        draw.text(((index % cols) * tile + 4, 24 + (index // cols) * tile + 4), layer.layer_id, fill=(255, 255, 255))
    path = out_dir / "layer_stack.png"
    sheet.save(path)
    paths["layer_stack"] = str(path)
    front, _, _ = render_asset(asset, yaw_deg=0.0, size=size, background=True, base_mesh=base_mesh)
    image = Image.fromarray(front)
    draw = ImageDraw.Draw(image)
    for name, point in (("head", HEAD_PIVOT), ("chest", np.asarray([0.0, 0.0, 1.40]))):
        x, y = _project_anchor(point, 0.0, size)
        draw.ellipse([x - 5, y - 5, x + 5, y + 5], outline=(255, 220, 80), width=2)
        draw.text((x + 7, y - 6), f"anchor:{name}", fill=(255, 220, 80))
    path = out_dir / "anchors.png"
    image.save(path)
    paths["anchors"] = str(path)
    diagram = Image.new("RGB", (760, 60 + 42 * len(asset.layers)), (18, 18, 22))
    draw = ImageDraw.Draw(diagram)
    draw.text((12, 10), "residual-v1 layer order (back -> front), canonical 3D", fill=(235, 235, 235))
    for index, layer in enumerate(asset.layers):
        y = 40 + index * 42
        draw.rectangle([12, y, 32, y + 24], fill=(80, 120, 200))
        draw.text(
            (42, y + 4),
            f"{index}  {layer.layer_id}  part={layer.part_id}  "
            f"depth={layer.depth_offset:+.3f}m  anchor={layer.anchor}  "
            f"verts={layer.num_verts}",
            fill=(220, 220, 220),
        )
    path = out_dir / "layer_order.png"
    diagram.save(path)
    paths["layer_order"] = str(path)
    return paths
