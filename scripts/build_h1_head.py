"""Build the H1 prototype Mingyue head from H3 front evidence + Vita cap.

The preferred visual-hull route was attempted with the four H3 masks/cameras,
but those cameras are all frontal and the yaw frames include large head
translation; silhouette intersection produced a coarse blocky volume.  This
fallback builds a new H3-mask-derived face shell (not a Vita face deformation)
and closes the back/top/neck/ears with the shared Vita skull/neck/ears.

Output:
  data/base_family/head_anime_mingyue_h1/
    mesh.npz, parts.json, texture.png, meta.json

Run:
  PYTHONPATH=. .venv/Scripts/python.exe scripts/build_h1_head.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_closing, binary_fill_holes, distance_transform_edt, gaussian_filter
from skimage.morphology import convex_hull_image

ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nru.base.export import PAYLOAD_FILES, aggregate_hash, sha256_file  # noqa: E402
from nru.base.parts import parts_json  # noqa: E402

VITA = ROOT / "data" / "base_family" / "head_anime_vita"
OUT = ROOT / "data" / "base_family" / "head_anime_mingyue_h1"
H3 = ROOT / "data" / "base_family" / "h3_vita"
B8 = ROOT / "data" / "b8" / "mingyue" / "clips"
HEAD_HASH = "a437f4e0aa2fd8fd6096b99bd248df327efa93f4201d742c7061596f8bedc628"
CLIP, FRAME = "pilot_07_neutral", 0
H1_FILES = ("mesh.npz", "parts.json", "texture.png")


def ray_ellipsoid(cam: dict, u: float, v: float) -> np.ndarray | None:
    r = np.asarray(cam["R_wc"], dtype=np.float64)
    t = np.asarray(cam["t_wc"], dtype=np.float64)
    origin = -r.T @ t
    xc = (u - cam["cx"]) / cam["fx"]
    yc = -(v - cam["cy"]) / cam["fy"]
    direction = r.T @ np.array([xc, yc, 1.0])
    center = np.array([0.0, 0.0, 1.535])
    radii = np.array([0.105, 0.115, 0.140])
    oc = (origin - center) / radii
    dc = direction / radii
    a = float(dc @ dc)
    b = 2.0 * float(oc @ dc)
    c = float(oc @ oc) - 1.0
    disc = b * b - 4 * a * c
    if disc < 0:
        return None
    s = (-b - np.sqrt(disc)) / (2 * a)
    if s <= 0:
        s = (-b + np.sqrt(disc)) / (2 * a)
    if s <= 0:
        return None
    return origin + s * direction


def build_face_shell():
    c = B8 / CLIP
    pm = np.load(c / "part_masks.npy", mmap_mode="r")
    visible = np.asarray(pm[FRAME, 2]) > 0
    visible = binary_fill_holes(binary_closing(visible, iterations=1))
    # Smooth the observed hairline/cheek contour; do not invent a larger oval.
    mask = binary_fill_holes(gaussian_filter(visible.astype(np.float32), 2.0) > 0.5)
    ys, xs = np.where(mask)
    u0, u1 = int(xs.min()) - 1, int(xs.max()) + 2
    v0, v1 = int(ys.min()) - 1, int(ys.max()) + 2
    step = 2
    us = np.arange(u0, u1, step)
    vs = np.arange(v0, v1, step)
    cam = json.loads((H3 / CLIP / "camera.json").read_text(encoding="utf-8"))
    verts = []
    uvs = []
    index = {}
    for iv, v in enumerate(vs):
        for iu, u in enumerate(us):
            if not mask[int(v), int(u)]:
                continue
            p = ray_ellipsoid(cam, float(u), float(v))
            if p is None:
                continue
            index[(iu, iv)] = len(verts)
            verts.append(p)
            uvs.append([(u - u0) / max(u1 - u0, 1), 1.0 - (v - v0) / max(v1 - v0, 1)])
    faces = []
    for iv in range(len(vs) - 1):
        for iu in range(len(us) - 1):
            q = [(iu, iv), (iu + 1, iv), (iu + 1, iv + 1), (iu, iv + 1)]
            if all(k in index for k in q):
                a, b, c_, d = (index[k] for k in q)
                faces.append((a, b, c_))
                faces.append((a, c_, d))
    return (np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64),
            np.asarray(uvs), visible, mask, (u0, u1, v0, v1))


def vita_cap():
    d = np.load(VITA / "mesh.npz")
    v, f, uv, pid = d["verts"], d["faces"], d["uvs"], d["part_id"]
    keep = np.isin(pid, [1, 3, 4, 5])
    used = np.unique(f[keep])
    remap = -np.ones(len(v), dtype=np.int64)
    remap[used] = np.arange(len(used))
    return v[used], remap[f[keep]], uv[used], pid[keep]


def save_texture(visible, mask, bbox):
    u0, u1, v0, v1 = bbox
    img = np.asarray(Image.open(B8 / CLIP / f"frames/{FRAME:06d}.png").convert("RGB"))
    crop = img[v0:v1, u0:u1].copy()
    vis = visible[v0:v1, u0:u1]
    med = np.median(crop[vis], axis=0) if vis.any() else np.array([210, 195, 185])
    # Neutral skin base; retain only the automatic H3 eye/mouth feature patches.
    out = np.empty_like(crop)
    out[:] = med.astype(np.uint8)
    regions = np.load(B8 / CLIP / "regions.npz")
    for key in ("eye_l", "eye_r", "mouth"):
        x0, y0, x1, y1 = regions[key][FRAME]
        pu0, pu1 = int(x0 * 512), int(x1 * 512)
        pv0, pv1 = int(y0 * 512), int(y1 * 512)
        cu0, cu1 = max(0, pu0 - u0), min(u1 - u0, pu1 - u0)
        cv0, cv1 = max(0, pv0 - v0), min(v1 - v0, pv1 - v0)
        if cu1 > cu0 and cv1 > cv0:
            out[cv0:cv1, cu0:cu1] = crop[cv0:cv1, cu0:cu1]
    rgba = np.dstack([out, np.full(out.shape[:2], 255, dtype=np.uint8)])
    im = Image.fromarray(rgba, "RGBA").resize((1024, 1024), Image.Resampling.LANCZOS)
    im.save(OUT / "texture.png")
    return med.tolist()

def raster_mask(V, F, cam):
    from PIL import ImageDraw
    im = Image.new("L", (512, 512), 0)
    d = ImageDraw.Draw(im)
    for tri in F:
        pts = []
        for idx in tri:
            p = np.asarray(V[idx], dtype=np.float64)
            r = np.asarray(cam["R_wc"], dtype=np.float64)
            t = np.asarray(cam["t_wc"], dtype=np.float64)
            pc = r @ p + t
            pts.append((cam["fx"] * pc[0] / pc[2] + cam["cx"],
                        cam["cy"] - cam["fy"] * pc[1] / pc[2]))
        d.polygon(pts, fill=1)
    return np.asarray(im) > 0


def main():
    head_hash = aggregate_hash([VITA / n for n in PAYLOAD_FILES])
    if head_hash != HEAD_HASH:
        raise RuntimeError(f"head hash changed before H1 build: {head_hash}")
    OUT.mkdir(parents=True, exist_ok=True)
    fv, ff, fuv, visible, mask, bbox = build_face_shell()
    # Keep the new face shell just in front of the Vita skull to avoid z-fighting.
    fv = fv.copy()
    fv[:, 1] -= 0.004
    cv, cf, cuv, cpid = vita_cap()
    n_face = len(fv)
    verts = np.concatenate([fv, cv])
    faces = np.concatenate([ff, cf + n_face])
    uvs = np.concatenate([fuv, cuv])
    part = np.concatenate([np.full(len(ff), 2, dtype=np.uint8), cpid])
    np.savez(OUT / "mesh.npz", verts=verts.astype(np.float32),
             faces=faces.astype(np.int32), uvs=uvs.astype(np.float32),
             part_id=part.astype(np.uint8))
    (OUT / "parts.json").write_text(json.dumps(parts_json(), indent=2) + "\n", encoding="utf-8")
    skin_rgb = save_texture(visible, mask, bbox)

    cam = json.loads((H3 / CLIP / "camera.json").read_text(encoding="utf-8"))
    face_mask = raster_mask(fv, ff, cam)
    target = visible
    iou_face = float((target & face_mask).sum() / max((target | face_mask).sum(), 1))
    # H3 skin target (face+neck) vs H1 face/neck/ear skin parts.
    pm = np.load(B8 / CLIP / "part_masks.npy", mmap_mode="r")
    skin_target = ((np.asarray(pm[FRAME, 1]) > 0) | (np.asarray(pm[FRAME, 2]) > 0))
    skin_faces = faces[np.isin(part, [1, 2, 4, 5])]
    skin_pred = raster_mask(verts, skin_faces, cam)
    iou_skin = float((skin_target & skin_pred).sum() / max((skin_target | skin_pred).sum(), 1))

    # Nearest projected shell vertex to each H3 landmark (24 visible points).
    labels = np.load(H3 / CLIP / "labels.npz")
    lm = labels["landmarks"][FRAME].astype(np.float64)
    names = ["eye_l_outer", "eye_l_inner", "eye_l_top", "eye_l_bottom",
             "eye_r_outer", "eye_r_inner", "eye_r_top", "eye_r_bottom",
             "brow_l_inner", "brow_l_mid", "brow_l_outer",
             "brow_r_inner", "brow_r_mid", "brow_r_outer",
             "nose_tip", "nose_bridge", "mouth_l", "mouth_r",
             "mouth_top", "mouth_bottom", "chin", "forehead", "face_l", "face_r"]
    idx = [263, 362, 386, 374, 33, 133, 159, 145, 336, 334, 293,
           107, 105, 70, 1, 168, 291, 61, 13, 14, 152, 10, 454, 234]
    target_lm = lm[idx, :2] * 512.0
    proj = np.zeros((len(verts), 2))
    r = np.asarray(cam["R_wc"], dtype=np.float64)
    t = np.asarray(cam["t_wc"], dtype=np.float64)
    pc = verts @ r.T + t
    proj[:, 0] = cam["fx"] * pc[:, 0] / pc[:, 2] + cam["cx"]
    proj[:, 1] = cam["cy"] - cam["fy"] * pc[:, 1] / pc[:, 2]
    errs = []
    for p in target_lm:
        errs.append(float(np.min(np.linalg.norm(proj - p, axis=1))))
    errs = np.asarray(errs)
    meta = {
        "version": "h1-prototype-v1",
        "head_id": "head_anime_mingyue_h1",
        "status": "prototype",
        "method": "H3 front mask-derived face shell + Vita skull/neck/ear cap",
        "base_head": "head_anime_vita",
        "head_hash": head_hash,
        "source_frames": {CLIP: [FRAME]},
        "camera_json": (H3 / CLIP / "camera.json").relative_to(ROOT).as_posix(),
        "face_shell": {"verts": int(n_face), "faces": int(len(ff)),
                       "mask_bbox_px": [int(x) for x in bbox],
                       "depth_prior": "smooth ellipsoid (0,0,1.535), radii (0.105,0.115,0.140)"},
        "vita_cap": {"verts": int(len(cv)), "faces": int(len(cf)),
                     "parts": [1, 3, 4, 5]},
        "num_verts": int(len(verts)), "num_faces": int(len(faces)),
        "bbox_min": verts.min(0).tolist(), "bbox_max": verts.max(0).tolist(),
        "parts_version": "parts-v1",
        "part_ids": [int(x) for x in sorted(set(int(v) for v in part))],
        "texture": "texture.png",
        "texture_source": "H3 front neutral skin with automatic eye/mouth feature patches",
        "skin_rgb": skin_rgb,
        "metrics": {
            "face_silhouette_iou_front": iou_face,
            "skin_silhouette_iou_front": iou_skin,
            "landmark_rmse_px_24_nearest": float(np.sqrt(np.mean(errs ** 2))),
            "landmark_max_px_24_nearest": float(errs.max()),
            "landmark_names": names,
            "note": "landmarks are nearest shell vertices; face shell is mask-anchored, so this is not an independent shape test",
        },
        "limitations": [
            "visual hull was too coarse: all h3_vita cameras are frontal and yaw frames include large head translation",
            "H3 has no true side/back skin views; back/top/neck/ears use Vita cap",
            "face shell is an open 2.5D mask surface, not a watertight retopo mesh",
            "no eyelids/mouth topology, no 7D expressions, no rig/weights yet",
        ],
        "h2": {"feasible": False, "reason": "requires retopo/weld, eyelid/mouth topology and skinning before 7D; current H1 is a visual/identity prototype only"},
    }
    meta["hash"] = aggregate_hash([OUT / n for n in H1_FILES])
    meta["files"] = {n: sha256_file(OUT / n) for n in H1_FILES}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    if aggregate_hash([VITA / n for n in PAYLOAD_FILES]) != HEAD_HASH:
        raise RuntimeError("head hash changed during H1 build")
    print("H1", OUT, meta["hash"], "verts", len(verts), "faces", len(faces))
    print("face IoU", iou_face, "skin IoU", iou_skin, "landmark RMSE", np.sqrt(np.mean(errs ** 2)))


if __name__ == "__main__":
    main()
