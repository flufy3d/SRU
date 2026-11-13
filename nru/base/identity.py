"""Per-character identity deformation for the shared Vita head.

Prototype identity fit: a smooth Gaussian RBF displacement field anchored at
the 24 visible H3 face landmarks.  The shared ``head_anime_vita`` payload is
never modified; the identity is a separate coefficient asset.

Apply to a rest mesh::

    ident = load_identity(".../identity/mingyue.npz")
    verts_id = apply_identity(verts, ident)

For a 7D delta, use ``apply_identity_delta`` (finite difference of the same
smooth field) so expressions follow the identity shape.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

IDENTITY_VERSION = "identity-rbf-v1"


def _rbf_weights(verts: np.ndarray, control_points: np.ndarray,
                 sigma_m: float) -> np.ndarray:
    d2 = ((verts[:, None, :] - control_points[None, :, :]) ** 2).sum(axis=2)
    w = np.exp(-d2 / (2.0 * float(sigma_m) ** 2))
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    return w


def apply_identity(verts: np.ndarray, identity: dict) -> np.ndarray:
    verts = np.asarray(verts, dtype=np.float64)
    cp = np.asarray(identity["control_points"], dtype=np.float64)
    disp = np.asarray(identity["displacements"], dtype=np.float64)
    sigma = float(identity["sigma_m"])
    if cp.shape != disp.shape or cp.shape[1] != 3:
        raise ValueError("control_points/displacements must both be (K,3)")
    return verts + _rbf_weights(verts, cp, sigma) @ disp


def apply_identity_delta(verts: np.ndarray, delta: np.ndarray,
                         identity: dict) -> np.ndarray:
    """Apply the identity field to a blendshape delta (smooth finite difference)."""
    verts = np.asarray(verts, dtype=np.float64)
    delta = np.asarray(delta, dtype=np.float64)
    return apply_identity(verts + delta, identity) - apply_identity(verts, identity)


def load_identity(path: str | Path) -> dict:
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        identity = {k: np.array(data[k]) for k in data.files}
    for key in ("control_points", "displacements", "sigma_m"):
        if key not in identity:
            raise KeyError(f"{path}: missing {key}")
    return identity


def save_identity(path: str | Path, *, control_points: np.ndarray,
                  displacements: np.ndarray, sigma_m: float,
                  head_hash: str, base_head: str = "head_anime_vita",
                  landmark_names=None, landmark_indices=None,
                  source_frames=None, metrics=None, notes: str = "") -> dict:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": IDENTITY_VERSION,
        "base_head": base_head,
        "head_hash": head_hash,
        "method": "gaussian_rbf_landmark_identity",
        "sigma_m": np.float32(sigma_m),
        "control_points": np.asarray(control_points, dtype=np.float32),
        "displacements": np.asarray(displacements, dtype=np.float32),
    }
    if landmark_names is not None:
        payload["landmark_names"] = np.asarray(landmark_names, dtype=str)
    if landmark_indices is not None:
        payload["landmark_indices"] = np.asarray(landmark_indices, dtype=np.int32)
    if source_frames is not None:
        payload["source_frames_json"] = np.asarray(
            json.dumps(source_frames, sort_keys=True), dtype=str)
    if metrics is not None:
        payload["metrics_json"] = np.asarray(
            json.dumps(metrics, sort_keys=True), dtype=str)
    if notes:
        payload["notes"] = np.asarray(notes, dtype=str)
    np.savez(path, **payload)
    return payload
