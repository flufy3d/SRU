"""Surface sampling / Gaussian initialisation for A6."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from .model import quat_from_normal

__all__ = ["sample_surface", "smooth_features", "init_gaussians"]

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Objects whose triangles are inside the mouth / behind the lips.  They are not
# visible in the neutral neutral-pose bust and would only add occluders.
DEFAULT_EXCLUDE = ("Human.teeth_base", "Human.tongue01", "NRU_MouthInterior")


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _triangle_areas(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    e1 = vertices[triangles[:, 1]] - vertices[triangles[:, 0]]
    e2 = vertices[triangles[:, 2]] - vertices[triangles[:, 0]]
    return 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)


def sample_surface(
    mesh_path: str | Path,
    num: int,
    *,
    seed: int = 0,
    region_min: tuple[float, float, float] = (-0.5, -0.5, 1.0),
    region_max: tuple[float, float, float] = (0.5, 0.5, 1.85),
    exclude: tuple[str, ...] = DEFAULT_EXCLUDE,
) -> dict:
    """Area-weighted surface samples inside an axis-aligned bust region.

    Returns positions, normals (triangle normal of the sampled face), the area
    that was sampled and nearest-neighbour spacing statistics.
    """
    root = _resolve(mesh_path)
    mesh = np.load(root)
    vertices = mesh["vertices"].astype(np.float64)
    triangles = mesh["triangles"].astype(np.int64)
    meta = json.loads((root.parent / "meta.json").read_text(encoding="utf-8"))
    objects = meta["mesh"]["objects"]

    if "triangle_object" in mesh:
        tri_object = np.asarray(mesh["triangle_object"], dtype=np.int64)
    else:
        tri_object = np.full(len(triangles), -1, dtype=np.int64)
        for oi, obj in enumerate(objects):
            lo = int(obj["vertex_offset"])
            hi = lo + int(obj["vertices"])
            tri_object[(triangles[:, 0] >= lo) & (triangles[:, 0] < hi)] = oi

    excluded = {i for i, obj in enumerate(objects) if obj["name"] in set(exclude)}
    areas = _triangle_areas(vertices, triangles)
    centroid = vertices[triangles].mean(axis=1)
    inside = np.all(centroid >= np.asarray(region_min), axis=1) & np.all(
        centroid <= np.asarray(region_max), axis=1
    )
    allowed = np.ones(len(triangles), dtype=bool)
    for oi in excluded:
        allowed &= tri_object != oi
    keep = np.nonzero(inside & allowed & (areas > 1e-10))[0]
    if len(keep) == 0:
        raise RuntimeError("no triangles left after region/object filtering")

    keep_areas = areas[keep]
    probabilities = keep_areas / keep_areas.sum()
    rng = np.random.default_rng(int(seed))
    chosen = rng.choice(keep, size=int(num), replace=True, p=probabilities)

    u = rng.random((int(num), 2))
    flip = u.sum(axis=1) > 1.0
    u[flip] = 1.0 - u[flip]
    bary = np.stack([1.0 - u.sum(axis=1), u[:, 0], u[:, 1]], axis=1)  # (N,3)
    tri_vertices = vertices[triangles[chosen]]  # (N,3,3)
    positions = (tri_vertices * bary[:, :, None]).sum(axis=1)

    e1 = tri_vertices[:, 1] - tri_vertices[:, 0]
    e2 = tri_vertices[:, 2] - tri_vertices[:, 0]
    normals = np.cross(e1, e2)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
    # The character mesh is a closed, consistently oriented surface (every
    # directed edge has an opposite), with outward winding.  Do not "fix"
    # normals with a radial heuristic: that flips concave regions (nose, ears,
    # neck) and would punch holes in back-face culling.

    tree = cKDTree(positions)
    k = min(8, int(num) - 1)
    distances, _ = tree.query(positions, k=k + 1, workers=-1)
    nn = distances[:, 1:]
    spacing = float(np.mean(nn[:, : min(4, nn.shape[1])]))
    spacing_median = float(np.median(nn[:, min(4, nn.shape[1]) - 1]))

    return {
        "positions": positions.astype(np.float32),
        "normals": normals.astype(np.float32),
        "sampled_area_m2": float(keep_areas.sum()),
        "spacing_mean_m": spacing,
        "spacing_median_m": spacing_median,
        "num_triangles_used": int(len(keep)),
        "excluded_objects": list(exclude),
        "region_min": list(region_min),
        "region_max": list(region_max),
    }


def smooth_features(
    positions: np.ndarray,
    channels: int,
    *,
    seed: int = 0,
    wavelength_min: float = 0.12,
    wavelength_max: float = 0.5,
    noise: float = 0.03,
) -> np.ndarray:
    """Smooth, per-channel normalised features (a few random plane waves)."""
    rng = np.random.default_rng(int(seed) + 17)
    n = positions.shape[0]
    features = np.zeros((n, int(channels)), dtype=np.float64)
    for harmonic in range(2):
        direction = rng.normal(size=(int(channels), 3))
        direction /= np.linalg.norm(direction, axis=1, keepdims=True) + 1e-12
        wavelength = rng.uniform(wavelength_min, wavelength_max, size=(int(channels), 1))
        wave = positions @ (direction * (2.0 * np.pi / wavelength)).T
        phase = rng.uniform(0.0, 2.0 * np.pi, size=int(channels))
        features += np.sin(wave + phase) / (harmonic + 1)
    features -= features.mean(axis=0, keepdims=True)
    features /= features.std(axis=0, keepdims=True) + 1e-6
    features += rng.normal(scale=float(noise), size=features.shape)
    return features.astype(np.float32)


def init_gaussians(
    mesh_path: str | Path,
    num: int,
    *,
    seed: int = 0,
    scale_mult: float = 1.0,
    normal_scale: float = 0.2,
    channels: int = 16,
    opacity_logit: float = 2.0,
    region_min: tuple[float, float, float] = (-0.5, -0.5, 1.0),
    region_max: tuple[float, float, float] = (0.5, 0.5, 1.85),
) -> dict:
    """Surface samples + scales/quaternions/features/opacity for a GaussianModel."""
    sample = sample_surface(
        mesh_path, num, seed=seed, region_min=region_min, region_max=region_max
    )
    tangent = float(scale_mult) * max(sample["spacing_median_m"], 1e-5)
    normal = float(normal_scale) * tangent
    scales = np.tile(np.array([tangent, tangent, normal], dtype=np.float32), (int(num), 1))
    quats = quat_from_normal(torch.from_numpy(sample["normals"]))
    features = smooth_features(sample["positions"], channels, seed=seed)
    return {
        **sample,
        "scales": scales,
        "quats": quats.numpy().astype(np.float32),
        "features": features,
        "opacity_logits": np.full((int(num),), float(opacity_logit), dtype=np.float32),
        "tangent_scale_m": tangent,
        "normal_scale_m": normal,
    }
