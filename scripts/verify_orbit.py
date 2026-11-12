"""A6: sanity-check the orbit renders against the camera metadata.

Projects the neutral-pose mesh vertices with the stored world-to-camera
matrices and checks that they land inside the rendered silhouette.  A large
fraction outside means the intrinsics/extrinsics in ``meta.json`` are wrong
(and therefore that the Gaussian camera model would be wrong too).

    python scripts/verify_orbit.py --root data/gauss/orbit [--views 1,19,37,55,73,91]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def project(points: np.ndarray, view: dict) -> tuple[np.ndarray, np.ndarray]:
    w2c = np.asarray(view["world_to_camera"], dtype=np.float64)
    cam = points @ w2c[:3, :3].T + w2c[:3, 3]
    z = -cam[:, 2]
    fx, fy = view["fx_px"], view["fy_px"]
    cx, cy = view["cx_px"], view["cy_px"]
    u = fx * cam[:, 0] / np.maximum(z, 1e-9) + cx
    v = cy - fy * cam[:, 1] / np.maximum(z, 1e-9)
    return np.stack([u, v], axis=1), z


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/gauss/orbit"))
    parser.add_argument("--views", type=str, default="1,19,37,55,73,91,109")
    parser.add_argument("--dilate", type=int, default=2)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    root = args.root
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    mesh = np.load(root / "mesh.npz")
    verts = mesh["vertices"].astype(np.float64)
    res = int(meta["resolution"][0])

    indices = [int(v) for v in args.views.split(",") if v.strip()]
    indices = [i for i in indices if 0 <= i < len(meta["views"])]
    print(f"mesh vertices={len(verts)}  views={len(indices)}")
    rows = []
    for i in indices:
        view = meta["views"][i]
        mask_path = Path(view["mask"])
        if not mask_path.is_absolute():
            mask_path = PROJECT_ROOT / mask_path
        mask = np.asarray(Image.open(mask_path).convert("L"), dtype=np.float32) / 255.0
        mask = mask > 0.5
        assert mask.shape == (res, res), f"mask shape {mask.shape}"
        safe = binary_dilation(mask, iterations=int(args.dilate))

        uv, z = project(verts, view)
        inside_image = (z > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < res) & (uv[:, 1] >= 0) & (uv[:, 1] < res)
        uv_in = uv[inside_image]
        pix = np.rint(uv_in).astype(np.int64)
        pix[:, 0] = np.clip(pix[:, 0], 0, res - 1)
        pix[:, 1] = np.clip(pix[:, 1], 0, res - 1)
        hits = safe[pix[:, 1], pix[:, 0]]
        frac = float(hits.mean()) if len(hits) else float("nan")

        ys, xs = np.nonzero(mask)
        mask_centroid = np.array([xs.mean(), ys.mean()])
        proj_centroid = uv_in.mean(axis=0) if len(uv_in) else np.array([np.nan, np.nan])
        centroid_err = float(np.linalg.norm(mask_centroid - proj_centroid))
        rows.append((i, view["azimuth_deg"], view["elevation_deg"], len(uv_in), frac, centroid_err))
        print(f"view {i:3d} az={view['azimuth_deg']:6.1f} el={view['elevation_deg']:+5.1f} "
              f"verts_in={len(uv_in):5d} inside_mask={frac*100:6.2f}% centroid_err={centroid_err:.2f}px")

    fracs = [r[4] for r in rows]
    print(f"mean inside_mask={np.mean(fracs)*100:.2f}%  min={np.min(fracs)*100:.2f}%")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "views": [
                {"index": int(r[0]), "azimuth_deg": r[1], "elevation_deg": r[2],
                 "vertices_in_frame": int(r[3]), "inside_mask_fraction": float(r[4]),
                 "centroid_error_px": float(r[5])}
                for r in rows
            ],
            "mean_inside_mask_fraction": float(np.mean(fracs)),
        }, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
