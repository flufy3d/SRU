"""Optional Base Family bust asset (CLDA).

The bust is a separate base asset, not a residual card or a patch.  It carries
its own mesh/parts/rig/meta payload and uses the shared MPFB rig; there is no
Vita armature in the export.  Weights are authored in MPFB bone names:
``spine01`` for chest/shoulders and ``neck01/neck02/neck03`` for the neck.

On-disk layout::

    data/base_family/<bust_id>/
      mesh.npz     verts (N,3), faces (F,3), uvs (N,2), part_id (F,),
                   weights (N,B), bone_names (B,)
      rig.json     shared MPFB rig
      parts.json   parts-v1 table
      meta.json    source/license/hashes/bbox/weights/neck seam

``meta.hash`` is SHA256 over mesh.npz, rig.json and parts.json in that order.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .export import (_json_dump, aggregate_hash, save_mesh, save_parts,
                     save_rig, sha256_file)
from .parts import PARTS_VERSION, part_name

BUST_VERSION = "base-family-bust-v1"
BUST_ID = "body_anime_vita_bust"
BUST_PAYLOAD_FILES = ("mesh.npz", "rig.json", "parts.json")
BUST_BONES = ("spine01", "neck01", "neck02", "neck03")
DATE = "2026-11-13"


def save_bust(out_dir: Path, verts, faces, uvs, part_id, weights, *,
              rig: dict, source: str, license: str,
              extra: dict | None = None) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    verts = np.asarray(verts, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int32)
    uvs = np.asarray(uvs, dtype=np.float32)
    part_id = np.asarray(part_id, dtype=np.uint8)
    save_mesh(out_dir / "mesh.npz", verts, faces, uvs, part_id, weights)
    save_rig(out_dir / "rig.json", rig)
    save_parts(out_dir / "parts.json")
    files = {name: sha256_file(out_dir / name) for name in BUST_PAYLOAD_FILES}
    aggregate = aggregate_hash([out_dir / name for name in BUST_PAYLOAD_FILES])
    bones = sorted(weights)
    sums = np.stack([np.asarray(weights[b], dtype=np.float32) for b in bones],
                    axis=1).sum(axis=1)
    meta = {
        "version": BUST_VERSION,
        "bust_id": BUST_ID,
        "role": "optional_anime_bust",
        "date": DATE,
        "source": source,
        "license": license,
        "hash": aggregate,
        "files": files,
        "bbox_min": [float(v) for v in verts.min(axis=0)],
        "bbox_max": [float(v) for v in verts.max(axis=0)],
        "num_verts": int(len(verts)),
        "num_faces": int(len(faces)),
        "units": "metres",
        "coordinate_system": {
            "x": "character left (viewer right in a frontal image)",
            "y": "behind the character (faces -Y)",
            "z": "up",
        },
        "uv": "per-vertex (N,2); cut/cap vertices may use flat UVs",
        "parts_version": PARTS_VERSION,
        "part_ids": [int(v) for v in sorted(set(int(x) for x in part_id))],
        "bone_names": bones,
        "weight_sum_min": float(sums.min()),
        "weight_sum_max": float(sums.max()),
        "weights": {
            "bones": bones,
            "method": "region blend in final head space: chest/shoulders -> spine01; "
                      "central neck -> neck01/02/03",
            "no_vita_armature": True,
            "mpfb_mapping": {"chest": "spine01", "neck": ["neck01", "neck02", "neck03"]},
        },
    }
    if extra:
        meta.update(extra)
    _json_dump(out_dir / "meta.json", meta)
    return meta


def load_bust(out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    with np.load(out_dir / "mesh.npz", allow_pickle=False) as data:
        mesh = {k: np.array(data[k]) for k in data.files}
    rig = json.loads((out_dir / "rig.json").read_text(encoding="utf-8"))
    parts = json.loads((out_dir / "parts.json").read_text(encoding="utf-8"))
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    return {"mesh": mesh, "rig": rig, "parts": parts, "meta": meta, "dir": out_dir}


def validate_bust(out_dir: Path) -> list[str]:
    """Return schema/hash/weight/seam problems; empty means valid."""
    out_dir = Path(out_dir)
    problems: list[str] = []
    for name in BUST_PAYLOAD_FILES + ("meta.json",):
        if not (out_dir / name).exists():
            problems.append(f"missing {name}")
    if problems:
        return problems
    bust = load_bust(out_dir)
    mesh, rig, meta = bust["mesh"], bust["rig"], bust["meta"]
    if meta.get("version") != BUST_VERSION:
        problems.append(f"meta version {meta.get('version')}")
    if meta.get("bust_id") != BUST_ID:
        problems.append(f"bust_id {meta.get('bust_id')} != {BUST_ID}")
    if meta.get("parts_version") != PARTS_VERSION:
        problems.append("parts version mismatch")
    files = meta.get("files", {})
    for name in BUST_PAYLOAD_FILES:
        if name not in files:
            problems.append(f"meta missing hash for {name}")
        elif sha256_file(out_dir / name) != files[name]:
            problems.append(f"hash mismatch for {name}")
    if meta.get("hash") != aggregate_hash([out_dir / n for n in BUST_PAYLOAD_FILES]):
        problems.append("aggregate hash mismatch")

    verts = mesh["verts"]
    faces = mesh["faces"]
    uvs = mesh["uvs"]
    part_id = mesh["part_id"]
    weights = mesh["weights"].astype(np.float32)
    bone_names = [str(b) for b in mesh["bone_names"]]
    if verts.ndim != 2 or verts.shape[1] != 3:
        problems.append(f"verts shape {verts.shape}")
        return problems
    n = len(verts)
    if faces.ndim != 2 or faces.shape[1] != 3:
        problems.append(f"faces shape {faces.shape}")
    if uvs.shape != (n, 2):
        problems.append(f"uvs shape {uvs.shape} != {(n, 2)}")
    if len(part_id) != len(faces):
        problems.append(f"part_id length {len(part_id)} != faces {len(faces)}")
    if faces.size and (faces.min() < 0 or faces.max() >= n):
        problems.append("face index out of range")
    if not np.isfinite(verts).all():
        problems.append("non-finite verts")
    if not np.isfinite(uvs).all():
        problems.append("non-finite uvs")
    if uvs.size and (uvs.min() < -1e-4 or uvs.max() > 1.0 + 1e-4):
        problems.append(f"uv range [{uvs.min()}, {uvs.max()}]")
    if part_id.size and set(int(v) for v in part_id.ravel()) != {1}:
        problems.append(f"bust part ids must all be body_skin(1), got {sorted(set(int(v) for v in part_id.ravel()))}")
    try:
        part_name(1)
    except ValueError as exc:
        problems.append(str(exc))
    if weights.shape[0] != n:
        problems.append(f"weights rows {weights.shape[0]} != {n}")
    if weights.shape[1] != len(bone_names):
        problems.append("weights columns != bone_names")
    if not np.isfinite(weights).all():
        problems.append("non-finite weights")
    if any(b not in BUST_BONES for b in bone_names):
        problems.append(f"non-MPFB bust bones: {[b for b in bone_names if b not in BUST_BONES]}")
    for bone in ("spine01", "neck01", "neck02", "neck03"):
        if bone not in bone_names:
            problems.append(f"missing bust weight bone {bone}")
    sums = weights.sum(axis=1)
    if np.any(sums <= 1e-6):
        problems.append(f"{int((sums <= 1e-6).sum())} unweighted vertices")
    elif np.max(np.abs(sums - 1.0)) > 5e-3:
        problems.append(f"weight sums off by {np.max(np.abs(sums - 1.0)):.4g}")
    rig_names = {b["name"] for b in rig["bones"]}
    missing = [b for b in bone_names if b not in rig_names]
    if missing:
        problems.append(f"bust bones missing from rig: {missing}")
    bbox_min = np.asarray(meta.get("bbox_min", []), dtype=np.float64)
    bbox_max = np.asarray(meta.get("bbox_max", []), dtype=np.float64)
    if bbox_min.shape != (3,) or bbox_max.shape != (3,):
        problems.append("bbox shape")
    elif not (np.allclose(bbox_min, verts.min(axis=0), atol=1e-6)
              and np.allclose(bbox_max, verts.max(axis=0), atol=1e-6)):
        problems.append("bbox does not match mesh")
    seam = meta.get("neck_seam", {})
    if not seam:
        problems.append("missing neck_seam")
    else:
        ring = seam.get("head_ring_z_m")
        if not (isinstance(ring, list) and len(ring) == 2):
            problems.append("neck_seam.head_ring_z_m")
        else:
            if not (abs(float(ring[0]) - 1.36) < 1e-4 and abs(float(ring[1]) - 1.475) < 1e-4):
                problems.append(f"head ring {ring} != [1.36, 1.475]")
        top = seam.get("bust_top_z_m")
        if top is None or abs(float(top) - float(verts[:, 2].max())) > 1e-4:
            problems.append("neck_seam.bust_top_z_m does not match mesh")
        overlap = seam.get("overlap_z_m")
        if not (isinstance(overlap, list) and len(overlap) == 2 and float(overlap[1]) >= 1.47):
            problems.append("neck_seam.overlap_z_m does not reach the head ring top")
    return problems
