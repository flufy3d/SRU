"""Minimal smooth residual v3 (4 layers max).

Layers: hair_back (continuous scalp cap + smooth back curtain), clothes
(smooth torso shell with a procedural neckline/shoulder silhouette),
hair_side (one layer, smooth tapered L/R ribbons), hair_front (separate curved
bangs cards).  Ear fins/headband/accessories are deliberately absent.

Geometry is smooth 3D shells/cards fitted to A's head_anime/head_real meshes;
the B1 masks are used only to estimate the hairline/neckline, never as raw
blocky alpha.
"""

from __future__ import annotations

import json
import math

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .canonical import (
    BODY_CENTER,
    HEAD_CENTER,
    HEAD_MESH,
    HEAD_PIVOT,
    HEAD_RADII,
    HeadContext,
    _solid_atlas,
    b1_to_base_affine,
    load_camera,
    make_body_context,
    make_head_context,
)
from .schema import LAYER_DEPTH_OFFSET, LAYER_ORDER, LAYER_THICKNESS, ResidualLayer


def _grid_faces(rows: int, cols: int) -> np.ndarray:
    faces = []
    for i in range(rows - 1):
        for j in range(cols - 1):
            a = i * cols + j
            faces.append((a, a + 1, a + cols + 1))
            faces.append((a, a + cols + 1, a + cols))
    return np.asarray(faces, np.int32)


def _textured_atlas(mask: np.ndarray, color_full: np.ndarray, bbox, *, size=512, fill_white=False):
    """Crop the B1 reference, fill only masked pixels, feather alpha at edges."""
    from PIL import Image
    from scipy import ndimage as ndi
    x0, y0, x1, y1 = [int(v) for v in bbox]
    crop_mask = mask[y0:y1, x0:x1].astype(np.float32)
    alpha = np.asarray(
        Image.fromarray((crop_mask * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR)
    ).astype(np.float32)
    alpha = ndi.gaussian_filter(alpha, 1.0)
    alpha = np.clip(alpha, 0, 255)
    alpha[alpha < 8] = 0
    scale = color_full.shape[1] / mask.shape[1]
    cx0, cy0, cx1, cy1 = [int(round(v * scale)) for v in (x0, y0, x1, y1)]
    crop_color = color_full[cy0:cy1, cx0:cx1]
    color = np.asarray(Image.fromarray(crop_color).resize((size, size), Image.LANCZOS)).astype(np.uint8)
    keep = np.asarray(Image.fromarray((crop_mask * 255).astype(np.uint8)).resize((size, size), Image.NEAREST)) > 0
    if fill_white:
        color[~keep] = np.asarray([225, 232, 242], dtype=np.uint8)
    elif keep.any():
        median = np.median(color[keep], axis=0).astype(np.uint8)
        color[~keep] = median
    else:
        color[:] = 220
    return alpha.astype(np.uint8), np.moveaxis(color, -1, 0), (x0, y0, x1, y1)


def _laplacian_smooth(verts: np.ndarray, faces: np.ndarray, iterations: int = 4, lam: float = 0.25) -> np.ndarray:
    n = len(verts)
    rows, cols = [], []
    for f in faces:
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            rows.extend([a, b])
            cols.extend([b, a])
    adj = sparse.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsr()
    deg = np.asarray(adj.sum(axis=1)).reshape(-1)
    isolated = deg == 0
    deg[isolated] = 1
    v = verts.astype(np.float64).copy()
    for _ in range(iterations):
        avg = (adj @ v) / deg[:, None]
        avg[isolated] = v[isolated]
        v = (1.0 - lam) * v + lam * avg
    return v.astype(np.float32)


def _hairline_z(labels: np.ndarray, face_box: np.ndarray) -> tuple[float, float]:
    """Estimate a smooth front/back hairline from the automatic B1 masks."""
    x1, y1, x2, y2 = [float(v) for v in face_box]
    fcx = 0.5 * (x1 + x2)
    fcy = 0.5 * (y1 + y2)
    scale = 0.140 / max(8.0, x2 - x1)
    front = labels == 16
    central = np.zeros_like(front)
    cx = int(round(fcx))
    central[:, max(0, cx - 30) : min(labels.shape[1], cx + 30)] = True
    ys = np.where(front & central)[0]
    z_front = 1.556 + (fcy - float(ys.max())) * scale if len(ys) else 1.585
    side = np.isin(labels, [17, 18])
    ys2 = np.where(side)[0]
    z_side = 1.556 + (fcy - float(ys2.min())) * scale if len(ys2) else 1.565
    return float(np.clip(z_front, 1.565, 1.615)), float(np.clip(z_side, 1.53, 1.60))


def _clean_components(verts: np.ndarray, faces: np.ndarray, min_frac: float = 0.02):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(verts)
    rows, cols = [], []
    for f in faces:
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            rows.extend([a, b]); cols.extend([b, a])
    adj = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsr()
    _, labels = connected_components(adj, directed=False)
    sizes = np.bincount(labels)
    keep_labels = {i for i, s in enumerate(sizes) if s >= max(4, min_frac * n)}
    keep_faces = faces[np.isin(labels[faces[:, 0]], list(keep_labels))]
    used = np.unique(keep_faces)
    remap = np.full(n, -1, np.int32); remap[used] = np.arange(len(used))
    return verts[used], remap[keep_faces]


def _hair_cap(ctx: HeadContext, labels: np.ndarray, face_box: np.ndarray, color_full: np.ndarray) -> ResidualLayer:
    """Scalp shell offset from the actual Vita/head_anime skull surface."""
    from .multiview import _vertex_normals
    tri = ctx.verts[ctx.faces].mean(axis=1)
    cx, cy, cz = [float(v) for v in ctx.center]
    keep = ((ctx.part_ids == 3) & ((tri[:, 1] > 0.0) | (tri[:, 2] > 1.600))) | ((ctx.part_ids == 2) & (tri[:, 2] > 1.580))
    faces = ctx.faces[keep]
    if len(faces) == 0:
        raise ValueError("no scalp faces selected")
    idx = np.unique(faces)
    remap = np.full(len(ctx.verts), -1, np.int32)
    remap[idx] = np.arange(len(idx))
    verts = ctx.verts[idx].astype(np.float64)
    normals = _vertex_normals(ctx.verts.astype(np.float64), ctx.faces.astype(np.int32))[idx]
    radial = verts - np.asarray(ctx.center, np.float64)
    if float(np.mean(np.sum(normals * radial, axis=1))) < 0:
        normals = -normals
    verts = (verts + normals * 0.012).astype(np.float32)
    front_crown = (verts[:, 1] < -0.02) & (verts[:, 2] > 1.600)
    verts[front_crown, 1] -= 0.090
    faces = remap[faces].astype(np.int32)
    verts = _laplacian_smooth(verts, faces, iterations=5, lam=0.25)
    verts, faces = _clean_components(verts, faces, min_frac=0.01)
    from .canonical import mask_bbox
    hair_mask = np.isin(labels, [15, 16, 17, 18])
    bbox = mask_bbox(hair_mask, pad=12)
    alpha, feature, bbox = _textured_atlas(hair_mask, color_full, bbox, size=512)
    alpha = np.full_like(alpha, 255)
    sx, sy, tx, ty = b1_to_base_affine(face_box, ctx.face_bbox)
    cam, R, C = ctx.camera, ctx.R_wc, ctx.C_world
    vc = (R @ (verts - C).T).T
    u = cam["fx"] * vc[:, 0] / vc[:, 2] + cam["cx"]
    v = cam["cy"] - cam["fy"] * vc[:, 1] / vc[:, 2]
    px = (u - tx) / sx
    py = (v - ty) / sy
    x0, y0, x1, y1 = bbox
    uv = np.stack([(px - x0) / max(1, x1 - 1 - x0), (py - y0) / max(1, y1 - 1 - y0)], -1)
    uv = np.clip(uv, 0, 1).astype(np.float32)
    # solid under-cap: covers any scalp hole the textured shell leaves
    tri_all = ctx.verts[ctx.faces].mean(axis=1)
    under_keep = (ctx.part_ids == 3) | ((ctx.part_ids == 2) & (tri_all[:, 2] > 1.580))
    uf = ctx.faces[under_keep]
    uidx = np.unique(uf)
    urem = np.full(len(ctx.verts), -1, np.int32); urem[uidx] = np.arange(len(uidx))
    uvts = ctx.verts[uidx].astype(np.float64)
    un = _vertex_normals(ctx.verts.astype(np.float64), ctx.faces.astype(np.int32))[uidx]
    urad = uvts - np.asarray(ctx.center, np.float64)
    if float(np.mean(np.sum(un * urad, axis=1))) < 0:
        un = -un
    uvts = (uvts + un * 0.006).astype(np.float32)
    uf = urem[uf].astype(np.int32)
    uvts = _laplacian_smooth(uvts, uf, iterations=3, lam=0.2)
    n0 = len(verts)
    verts = np.concatenate([verts, uvts], 0)
    faces = np.concatenate([faces, uf + n0], 0)
    uv = np.concatenate([uv, np.full((len(uvts), 2), [2.0 / 512, 2.0 / 512], np.float32)], 0)
    alpha[:8, :8] = 255
    feature[:, :8, :8] = np.asarray([20, 32, 66], np.uint8)[:, None, None]
    # closed top dome: guarantees no scalp hole at the crown
    lat = np.deg2rad(np.linspace(18.0, 85.0, 14))
    phi = np.deg2rad(np.linspace(-180.0, 180.0, 65))
    ph, la = np.meshgrid(phi, lat)
    cx, cy, cz = [float(v) for v in ctx.center]
    rx, ry, rz = [float(v) * 1.055 for v in ctx.radii]
    tx = rx * np.cos(la) * np.sin(ph)
    ty = cy - ry * np.cos(la) * np.cos(ph) - 0.012
    tz = cz + rz * np.sin(la)
    tv = np.stack([tx, ty, tz], -1).reshape(-1, 3).astype(np.float32)
    tf = []
    for i in range(len(lat) - 1):
        for j in range(len(phi) - 1):
            a = i * len(phi) + j
            tf.append((a, a + 1, a + len(phi) + 1))
            tf.append((a, a + len(phi) + 1, a + len(phi)))
    tf = np.asarray(tf, np.int32)
    n1 = len(verts)
    verts = np.concatenate([verts, tv], 0)
    faces = np.concatenate([faces, tf + n1], 0)
    uv = np.concatenate([uv, np.full((len(tv), 2), [2.0 / 512, 2.0 / 512], np.float32)], 0)
    return ResidualLayer(
        layer_id="L00_hair_back", part_id=15, render_order=LAYER_ORDER.index("L00_hair_back"),
        depth_offset=LAYER_DEPTH_OFFSET["L00_hair_back"], thickness=LAYER_THICKNESS["L00_hair_back"],
        verts=verts, faces=faces, uv=uv,
        alpha_map=alpha, feature_map=feature, face_part=np.full(len(faces), 15, np.uint8),
        anchor="head", anchor_point=HEAD_PIVOT.astype(np.float32),
        weights=np.ones(len(verts), np.float32), bbox_px=tuple(float(v) for v in bbox),
        atlas_name="L00_hair_back.png", meta={"mode": "skull_offset_shell", "parts": [15]},
    )


def _bangs(ctx: HeadContext, labels: np.ndarray, color_full: np.ndarray) -> ResidualLayer:
    # one curved fringe shell with a wavy lower edge (no rectangular alpha)
    cols, rows = 29, 7
    xs = np.linspace(-0.115, 0.115, cols)
    verts = []
    for i in range(rows):
        t = i / (rows - 1)
        for x in xs:
            ztop = 1.605
            zbot = 1.555 + 0.012 * math.cos(3 * math.pi * x / 0.115) + 0.005 * math.cos(math.pi * x / 0.115)
            z = ztop + (zbot - ztop) * t
            nx = x / max(1e-6, ctx.radii[0])
            nz = (z - ctx.center[2]) / max(1e-6, ctx.radii[2])
            y = ctx.center[1] - ctx.radii[1] * math.sqrt(max(0.02, 1.0 - nx * nx - nz * nz)) - 0.006 + 0.006 * t
            verts.append([x, y, z])
    verts = np.asarray(verts, np.float32)
    faces = []
    for i in range(rows - 1):
        for j in range(cols - 1):
            a = i * cols + j
            faces.append((a, a + 1, a + cols + 1))
            faces.append((a, a + cols + 1, a + cols))
    faces = np.asarray(faces, np.int32)
    uv = []
    for i in range(rows):
        for j in range(cols):
            uv.append([j / (cols - 1), i / (rows - 1)])
    uv = np.asarray(uv, np.float32)
    from .canonical import mask_bbox
    bbox = mask_bbox(labels == 16, pad=8)
    alpha, feature, bbox = _textured_atlas(labels == 16, color_full, bbox, size=512)
    return ResidualLayer(
        layer_id="L07_hair_front", part_id=16, render_order=LAYER_ORDER.index("L07_hair_front"),
        depth_offset=LAYER_DEPTH_OFFSET["L07_hair_front"], thickness=LAYER_THICKNESS["L07_hair_front"],
        verts=verts, faces=faces, uv=uv, alpha_map=alpha, feature_map=feature,
        face_part=np.full(len(faces), 16, np.uint8), anchor="head",
        anchor_point=HEAD_PIVOT.astype(np.float32), weights=np.ones(len(verts), np.float32),
        bbox_px=tuple(float(v) for v in bbox), atlas_name="L07_hair_front.png",
        meta={"mode": "smooth_fringe_shell", "parts": [16]},
    )


def _side_locks(ctx: HeadContext) -> ResidualLayer:
    verts, faces, uvs, fparts = [], [], [], []
    base = 0
    for sign, pid in ((1.0, 17), (-1.0, 18)):
        rows, cols = 9, 4
        grid = []
        for i in range(rows):
            t = i / (rows - 1)
            z = 1.595 + (1.345 - 1.595) * t
            w = 0.022 * (1.0 - 0.78 * t)
            xc = sign * (0.104 + 0.006 * (1.0 - t))
            for j in range(cols):
                s = j / (cols - 1)
                x = xc + (s - 0.5) * 2 * w
                y = -0.105 - 0.018 * (1.0 - abs(z - 1.47) / 0.13) ** 2
                grid.append([x, y, z])
        grid = np.asarray(grid, np.float32)
        ff = []
        for i in range(rows - 1):
            for j in range(cols - 1):
                a = i * cols + j
                ff.append((a, a + 1, a + cols + 1))
                ff.append((a, a + cols + 1, a + cols))
        ff = np.asarray(ff, np.int32) + base
        uv = []
        for i in range(rows):
            for j in range(cols):
                uv.append([j / (cols - 1), i / (rows - 1)])
        verts.append(grid); faces.append(ff); uvs.append(np.asarray(uv, np.float32))
        fparts.append(np.full(len(ff), pid, np.uint8))
        base += len(grid)
    verts = np.concatenate(verts, 0); faces = np.concatenate(faces, 0); uvs = np.concatenate(uvs, 0)
    alpha, feature = _solid_atlas((20, 32, 66), size=8)
    return ResidualLayer(
        layer_id="L02_hair_side_R", part_id=18, render_order=LAYER_ORDER.index("L02_hair_side_R"),
        depth_offset=LAYER_DEPTH_OFFSET["L02_hair_side_R"], thickness=LAYER_THICKNESS["L02_hair_side_R"],
        verts=verts, faces=faces, uv=uvs, alpha_map=alpha, feature_map=feature,
        face_part=np.concatenate(fparts, 0), anchor="head",
        anchor_point=HEAD_PIVOT.astype(np.float32), weights=np.ones(len(verts), np.float32),
        bbox_px=None, atlas_name="L02_hair_side_R.png",
        meta={"mode": "smooth_tapered_ribbons", "parts": [17, 18]},
    )


def _clothes(ctx_body: HeadContext, labels: np.ndarray, color_full: np.ndarray) -> ResidualLayer:
    theta = np.linspace(-math.pi * 0.58, math.pi * 0.58, 65)
    rows = 22
    verts = []
    uv = []
    for i in range(rows):
        t = i / (rows - 1)
        for th in theta:
            z_top = 1.500 - 0.040 * math.cos(th) ** 2
            z_bot = 1.280
            z = z_top + (z_bot - z_top) * t
            x = 0.250 * math.sin(th)
            y = -0.020 - 0.120 * math.cos(th)
            verts.append([x, y, z])
            uv.append([(th / math.pi + 0.5), (z_top - z) / max(1e-6, z_top - z_bot)])
    verts = np.asarray(verts, np.float32)
    uv = np.asarray(uv, np.float32)
    faces = []
    for i in range(rows - 1):
        for j in range(len(theta) - 1):
            a = i * len(theta) + j
            faces.append((a, a + 1, a + len(theta) + 1))
            faces.append((a, a + len(theta) + 1, a + len(theta)))
    faces = np.asarray(faces, np.int32)
    verts = _laplacian_smooth(verts, faces, iterations=3, lam=0.20)
    from .canonical import mask_bbox
    bbox = mask_bbox(np.isin(labels, [25, 26]), pad=8)
    _, feature, bbox = _textured_atlas(np.isin(labels, [25, 26]), color_full, bbox, size=512, fill_white=True)
    alpha = np.full((feature.shape[1], feature.shape[2]), 255, np.uint8)
    return ResidualLayer(
        layer_id="L01_clothes", part_id=25, render_order=LAYER_ORDER.index("L01_clothes"),
        depth_offset=LAYER_DEPTH_OFFSET["L01_clothes"], thickness=LAYER_THICKNESS["L01_clothes"],
        verts=verts, faces=faces, uv=uv, alpha_map=alpha, feature_map=feature,
        face_part=np.full(len(faces), 25, np.uint8), anchor="chest",
        anchor_point=BODY_CENTER.astype(np.float32), weights=np.ones(len(verts), np.float32),
        bbox_px=tuple(float(v) for v in bbox), atlas_name="L01_clothes.png",
        meta={"mode": "smooth_torso_shell", "parts": [25]},
    )


def build_v3_layers(*, labels: np.ndarray, b1_face_box: np.ndarray, color_full: np.ndarray, mesh_path=HEAD_MESH, camera_path=None) -> list[ResidualLayer]:
    ctx = make_head_context(512, mesh_path=mesh_path, camera_path=camera_path)
    body = make_body_context(512)
    layers = {
        "L00_hair_back": _hair_cap(ctx, labels, b1_face_box, color_full),
        "L01_clothes": _clothes(body, labels, color_full),
        "L07_hair_front": _bangs(ctx, labels, color_full),
    }
    # v3 intentionally omits side locks: the procedural ribbons still read as
    # bars at 3/4/side, and the scope says omit rather than ship blocky cards.
    return [layers[k] for k in ("L00_hair_back", "L01_clothes", "L07_hair_front")]


def visual_gate_v3(asset, preview_dir=None, size: int = 384, base_mesh=HEAD_MESH) -> dict:
    """Automatic visual gate for the minimal smooth residual.

    Fails on blocky/rectangular alpha, disconnected floating hair, or face
    occlusion.  This is a structural check, not a replacement for human review.
    """
    from scipy import ndimage as ndi
    from .render import render_asset

    checks = {}
    reasons = []
    for yaw in (0.0, 30.0, 60.0):
        _, base, layers = render_asset(asset, yaw_deg=yaw, size=size, background=False, base_mesh=base_mesh)
        for layer in asset.layers:
            buf = layers[layer.layer_id]
            mask = buf.alpha > 0.5
            if mask.sum() < 50:
                continue
            ys, xs = np.where(mask)
            bbox_area = (xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)
            fill = float(mask.sum() / max(1, bbox_area))
            # compactness via boundary perimeter
            er = ndi.binary_erosion(mask)
            boundary = mask & ~er
            per = float(boundary.sum())
            compact = per * per / max(1.0, 4 * math.pi * mask.sum())
            lab, n = ndi.label(mask)
            if n:
                sizes = ndi.sum(mask, lab, range(1, n + 1))
                largest = float(sizes.max() / mask.sum())
            else:
                largest = 1.0
            checks[f"yaw_{int(yaw):+d}_{layer.layer_id}"] = {
                "fill": fill, "compactness": compact, "largest_component": largest,
                "area": int(mask.sum()),
            }
            if layer.layer_id == "L00_hair_back":
                # cap + back curtain are intentionally two overlapping shells
                if fill > 0.92 or (n and largest < 0.90) or (n > 8 and largest < 0.95):
                    reasons.append(f"hair cap blocky/floating at yaw {yaw}: fill={fill:.2f} components={n} largest={largest:.2f}")
            if layer.layer_id == "L07_hair_front":
                # a flat band has no bottom-edge variation
                bottom = []
                for xx in range(mask.shape[1]):
                    yy = np.where(mask[:, xx])[0]
                    if len(yy):
                        bottom.append(yy.max())
                if len(bottom) > 10 and float(np.std(bottom)) < 1.0:
                    reasons.append(f"bangs flat band at yaw {yaw}: bottom std={np.std(bottom):.2f}")
            if layer.layer_id == "L01_clothes":
                top = []
                for xx in range(mask.shape[1]):
                    yy = np.where(mask[:, xx])[0]
                    if len(yy):
                        top.append(yy.min())
                if fill > 0.90:
                    reasons.append(f"clothes rectangular at yaw {yaw}: bbox fill={fill:.2f}")
                if len(top) > 10 and float(np.std(top)) < 1.0:
                    reasons.append(f"clothes flat top at yaw {yaw}: top std={np.std(top):.2f}")
        # face-feature occlusion
        face = np.isin(base.part, [6, 7, 8, 9, 12, 13, 14]) & (base.alpha > 0.5)
        if face.any():
            zbuf = base.depth.copy()
            occ = np.zeros_like(face)
            for layer in asset.layers:
                buf = layers[layer.layer_id]
                vis = (buf.alpha > 0.5) & (buf.depth < zbuf - 1e-4)
                if layer.layer_id != "L07_hair_front":
                    occ |= vis
                zbuf = np.where(buf.alpha > 0.5, np.minimum(zbuf, buf.depth), zbuf)
            fp = float(occ[face].sum() / face.sum())
            checks[f"yaw_{int(yaw):+d}_face_feature_occlusion"] = fp
            if fp >= 0.05:
                reasons.append(f"face-feature occlusion {fp:.3f} at yaw {yaw}")
    # every layer must be non-empty and textured (not a flat fill)
    for layer in asset.layers:
        if (layer.alpha_map > 8).mean() <= 0.005:
            reasons.append(f"empty layer {layer.layer_id}")
        mask = layer.alpha_map > 8
        if mask.any():
            rgb = np.moveaxis(layer.feature_map, 0, -1).astype(np.float32)
            std = float(rgb[mask].std())
            checks[f"layer_{layer.layer_id}_color_std"] = std
            if std < 3.0:
                reasons.append(f"flat-color layer {layer.layer_id}: std={std:.2f}")
    result = {
        "version": "residual-v3-visual-gate",
        "visual_pass": len(reasons) == 0,
        "reasons": reasons,
        "checks": checks,
        "note": "Structural gate; human review still required.",
    }
    if preview_dir is not None:
        from pathlib import Path
        p = Path(preview_dir)
        p.mkdir(parents=True, exist_ok=True)
        (p / "visual_gate_v3.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def save_h3_comparisons(asset, out_dir, *, size: int = 384, base_mesh=HEAD_MESH) -> dict:
    """Side-by-side v3 render vs H3 frame + automatic part-mask overlay."""
    from pathlib import Path
    from PIL import Image, ImageDraw
    from .render import render_asset
    from nru.segmentation.parts import debug_palette

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    palette = debug_palette()
    cases = [
        ("front", 0.0, "pilot_05_heldout", 0),
        ("three_quarter", 30.0, "pilot_04_turn_pitch", 20),
        ("side", 60.0, "pilot_04_turn_pitch", 55),
    ]
    paths = {}
    for name, yaw, clip, frame in cases:
        render, _, _ = render_asset(asset, yaw_deg=yaw, size=size, background=True, base_mesh=base_mesh)
        h3_path = Path("data/residual/h3_cache") / clip / "frames" / f"{frame:06d}.png"
        if not h3_path.is_file():
            continue
        h3 = Image.open(h3_path).convert("RGB").resize((size, size), Image.LANCZOS)
        labels_path = Path("data/residual/mingyue/segmentation") / clip / "labels.npy"
        labels = np.load(labels_path, mmap_mode="r")[frame]
        overlay = palette[labels]
        overlay = np.asarray(
            Image.fromarray(overlay).resize((size, size), Image.NEAREST)
        )
        blend = (np.asarray(h3, np.float32) * 0.45 + overlay.astype(np.float32) * 0.55)
        blend = Image.fromarray(np.clip(blend, 0, 255).astype(np.uint8))
        sheet = Image.new("RGB", (3 * size, size + 24), (18, 18, 22))
        sheet.paste(Image.fromarray(render), (0, 24))
        sheet.paste(h3, (size, 24))
        sheet.paste(blend, (2 * size, 24))
        d = ImageDraw.Draw(sheet)
        d.text((8, 6), f"v3 residual yaw {yaw:+.0f}", fill=(235, 235, 235))
        d.text((size + 8, 6), f"H3 {clip} f{frame}", fill=(235, 235, 235))
        d.text((2 * size + 8, 6), "H3 automatic part mask", fill=(235, 235, 235))
        path = out_dir / f"compare_h3_{name}.png"
        sheet.save(path)
        paths[name] = str(path)
    return paths
