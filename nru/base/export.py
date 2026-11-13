"""Base Family v1 export/load/validation.

Common on-disk format per branch::

    data/base_family/<head_id>/
      mesh.npz          verts (N,3), faces (F,3), uvs (N,2), part_id (F,),
                        weights (N,B), bone_names (B,)
      blendshapes.npz   names (K,), <name> (N,3) deltas, control7 (7,N,3),
                        control7_names (7,)
      rig.json          bone hierarchy, rest transforms, bind matrices
      parts.json        parts-v1 table
      meta.json         version, source, license, hashes, bbox, counts

All arrays are deterministic; ``meta.hash`` is SHA256 over the four payload
files in the fixed order mesh, blendshapes, rig, parts.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .anime_head import ANIME_BLENDSHAPES, MeshData
from .parts import NUM_PARTS, PARTS_VERSION, part_name, parts_json

BASE_FAMILY_VERSION = "base-family-v1"
CONTROL7_NAMES = (
    "head_yaw", "head_pitch", "head_roll",
    "eye_blink_l", "eye_blink_r", "mouth_open", "mouth_smile",
)
HEAD_IDS = ("head_real", "head_anime", "head_anime_vita")
PAYLOAD_FILES = ("mesh.npz", "blendshapes.npz", "rig.json", "parts.json")
DATE = "2026-11-13"

# Fixed 7D -> MPFB ARKit composition used by head_real.
ARKIT_7D_MAP = {
    "eye_blink_l": ("eyeBlinkLeft",),
    "eye_blink_r": ("eyeBlinkRight",),
    "mouth_open": ("jawOpen",),
    "mouth_smile": ("mouthSmileLeft", "mouthSmileRight"),
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def aggregate_hash(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for path in paths:
        h.update(bytes.fromhex(sha256_file(path)))
    return h.hexdigest()


def _json_dump(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True,
                               ensure_ascii=False) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
def save_mesh(path: Path, verts: np.ndarray, faces: np.ndarray, uvs: np.ndarray,
              part_id: np.ndarray, weights: dict[str, np.ndarray]) -> None:
    verts = np.asarray(verts, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int32)
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"mesh.faces must be triangles, got {faces.shape}")
    uvs = np.asarray(uvs, dtype=np.float32)
    part_id = np.asarray(part_id, dtype=np.uint8)
    bones = sorted(weights)
    w = np.stack([np.asarray(weights[b], dtype=np.float32) for b in bones], axis=1)
    w16 = w.astype(np.float16)
    np.savez(path, verts=verts, faces=faces, uvs=uvs, part_id=part_id,
             weights=w16, bone_names=np.asarray(bones, dtype=str))


def save_blendshapes(path: Path, deltas: dict[str, np.ndarray],
                     control7: np.ndarray) -> None:
    names = sorted(deltas)
    control7 = np.asarray(control7, dtype=np.float32)
    if control7.shape != (7, len(next(iter(deltas.values()))), 3):
        raise ValueError(f"control7 shape {control7.shape} is not (7,N,3)")
    payload = {name: np.asarray(deltas[name], dtype=np.float32) for name in names}
    payload["names"] = np.asarray(names, dtype=str)
    payload["control7"] = control7
    payload["control7_names"] = np.asarray(CONTROL7_NAMES, dtype=str)
    np.savez(path, **payload)


def save_rig(path: Path, rig: dict) -> dict:
    """Validate and write a rig dict with MPFB bone names/rest transforms."""
    bones = rig.get("bones")
    if not bones:
        raise ValueError("rig has no bones")
    out_bones = []
    for b in bones:
        matrix = np.asarray(b["matrix_local"], dtype=np.float64).reshape(4, 4)
        bind = np.linalg.inv(matrix)
        out_bones.append({
            "name": str(b["name"]),
            "parent": b.get("parent"),
            "head": [float(v) for v in b["head"]],
            "tail": [float(v) for v in b["tail"]],
            "length": float(b.get("length", 0.0)),
            "matrix_local": matrix.reshape(-1).tolist(),
            "bind_matrix": bind.reshape(-1).tolist(),
        })
    payload = {
        "version": BASE_FAMILY_VERSION,
        "rig": rig.get("rig", "mpfb-default"),
        "rig_version": rig.get("rig_version", "mpfb-2.0.18-default"),
        "root": rig.get("root", "root"),
        "bone_count": len(out_bones),
        "bones": out_bones,
        "skinning": ("p_armature = sum_i w_i * (pose_matrix_i @ bind_matrix_i) @ p_rest; "
                     "row-major 4x4, armature space"),
    }
    _json_dump(path, payload)
    return payload


def save_parts(path: Path) -> dict:
    payload = parts_json()
    _json_dump(path, payload)
    return payload


def save_meta(path: Path, *, head_id: str, out_dir: Path, source: str,
              license: str, bbox_min, bbox_max, num_verts: int, num_faces: int,
              blendshape_names: list[str], control7: np.ndarray,
              extra: dict | None = None) -> dict:
    if head_id not in HEAD_IDS:
        raise ValueError(f"unknown head_id {head_id!r}")
    files = {name: sha256_file(out_dir / name) for name in PAYLOAD_FILES}
    aggregate = aggregate_hash([out_dir / name for name in PAYLOAD_FILES])
    meta = {
        "version": BASE_FAMILY_VERSION,
        "head_id": head_id,
        "source": source,
        "license": license,
        "date": DATE,
        "hash": aggregate,
        "files": files,
        "bbox_min": [float(v) for v in bbox_min],
        "bbox_max": [float(v) for v in bbox_max],
        "num_verts": int(num_verts),
        "num_faces": int(num_faces),
        "units": "metres",
        "coordinate_system": {
            "x": "character left (viewer right in a frontal image)",
            "y": "behind the character (faces -Y)",
            "z": "up",
        },
        "uv": "per-vertex (N,2); the sphere seam column is duplicated",
        "parts_version": PARTS_VERSION,
        "blendshapes": list(blendshape_names),
        "control7_names": list(CONTROL7_NAMES),
        "control7_shape": [7, int(num_verts), 3],
        "control7_max_abs": float(np.abs(control7).max()),
    }
    if extra:
        meta.update(extra)
    _json_dump(path, meta)
    return meta


def export_anime(out_dir: Path, rig: dict, mesh: MeshData | None = None,
                 deltas: dict[str, np.ndarray] | None = None) -> dict:
    """Write data/base_family/head_anime."""
    from .anime_head import build_anime_head, compute_blendshapes

    mesh = mesh or build_anime_head()
    deltas = deltas or compute_blendshapes(mesh)
    missing = [n for n in ANIME_BLENDSHAPES if n not in deltas]
    if missing:
        raise ValueError(f"missing anime blendshapes: {missing}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_mesh(out_dir / "mesh.npz", mesh.verts, mesh.faces, mesh.uvs,
              mesh.part_id, mesh.weights)
    control7 = np.zeros((7, mesh.num_verts, 3), dtype=np.float32)
    for i, name in enumerate(ANIME_BLENDSHAPES, start=3):
        control7[i] = deltas[name]
    # head_yaw/pitch/roll are bone-driven, not blendshapes.
    save_blendshapes(out_dir / "blendshapes.npz", deltas, control7)
    save_rig(out_dir / "rig.json", rig)
    save_parts(out_dir / "parts.json")
    meta = save_meta(
        out_dir / "meta.json", head_id="head_anime", out_dir=out_dir,
        source="procedural nru.base.anime_head v1 (no external asset)",
        license="project-internal, generated",
        bbox_min=mesh.verts.min(axis=0), bbox_max=mesh.verts.max(axis=0),
        num_verts=mesh.num_verts, num_faces=mesh.num_faces,
        blendshape_names=list(deltas),
        control7=control7,
        extra={
            "control_set": "7d",
            "neck_attachment": {
                "bone_names": ["head", "neck03", "neck02"],
                "ring_z_m": [1.315, 1.478],
                "bottom_radius_m": [0.041, 0.0375],
                "top_radius_m": [0.047, 0.043],
                "seam_note": "neck tube overlaps the MPFB body neck; seam hidden under jaw/collar",
            },
            "material_note": "render materials are not part of the asset; part_id carries semantics",
        },
    )
    return meta


# ---------------------------------------------------------------------------
# Load / validate
# ---------------------------------------------------------------------------
def load_branch(out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    with np.load(out_dir / "mesh.npz", allow_pickle=False) as data:
        mesh = {k: np.array(data[k]) for k in data.files}
    with np.load(out_dir / "blendshapes.npz", allow_pickle=False) as data:
        shapes = {k: np.array(data[k]) for k in data.files}
    rig = json.loads((out_dir / "rig.json").read_text(encoding="utf-8"))
    parts = json.loads((out_dir / "parts.json").read_text(encoding="utf-8"))
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    return {"mesh": mesh, "blendshapes": shapes, "rig": rig, "parts": parts,
            "meta": meta, "dir": out_dir}


def validate_branch(out_dir: Path, *, expect_head_id: str | None = None) -> list[str]:
    """Return a list of problems; empty means the branch is valid."""
    out_dir = Path(out_dir)
    problems: list[str] = []
    for name in PAYLOAD_FILES + ("meta.json",):
        if not (out_dir / name).exists():
            problems.append(f"missing {name}")
    if problems:
        return problems
    branch = load_branch(out_dir)
    mesh, shapes, rig, parts, meta = (branch["mesh"], branch["blendshapes"],
                                      branch["rig"], branch["parts"], branch["meta"])
    meta_problems = _validate_meta(out_dir, meta)
    problems.extend(meta_problems)
    if expect_head_id and meta.get("head_id") != expect_head_id:
        problems.append(f"head_id {meta.get('head_id')} != {expect_head_id}")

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
    if part_id.size and (part_id.max() >= NUM_PARTS):
        problems.append(f"part id {part_id.max()} >= {NUM_PARTS}")
    for pid in sorted(set(int(p) for p in part_id.ravel())):
        try:
            part_name(pid)
        except ValueError as exc:
            problems.append(str(exc))
    if weights.shape[0] != n:
        problems.append(f"weights rows {weights.shape[0]} != {n}")
    if weights.shape[1] != len(bone_names):
        problems.append("weights columns != bone_names")
    if not np.isfinite(weights).all():
        problems.append("non-finite weights")
    sums = weights.sum(axis=1)
    if np.any(sums <= 1e-6):
        problems.append(f"{int((sums <= 1e-6).sum())} unweighted vertices")
    elif np.max(np.abs(sums - 1.0)) > 5e-3:
        problems.append(f"weight sums off by {np.max(np.abs(sums - 1.0)):.4g}")
    rig_names = {b["name"] for b in rig["bones"]}
    missing = [b for b in bone_names if b not in rig_names]
    if missing:
        problems.append(f"mesh bones missing from rig: {missing}")

    # Blendshapes.
    names = [str(s) for s in shapes["names"]]
    for name in names:
        arr = shapes[name]
        if arr.shape != (n, 3):
            problems.append(f"blendshape {name} shape {arr.shape}")
        if not np.isfinite(arr).all():
            problems.append(f"blendshape {name} non-finite")
    if "control7" not in shapes:
        problems.append("missing control7")
    else:
        c7 = shapes["control7"]
        if c7.shape != (7, n, 3):
            problems.append(f"control7 shape {c7.shape}")
        if not np.isfinite(c7).all():
            problems.append("control7 non-finite")
        if list(shapes["control7_names"]) != list(CONTROL7_NAMES):
            problems.append("control7_names mismatch")
    if meta.get("head_id") == "head_anime":
        missing7 = [x for x in ANIME_BLENDSHAPES if x not in names]
        if missing7:
            problems.append(f"anime blendshapes missing: {missing7}")
        # Left/right blink must not be collapsed.
        if np.allclose(shapes["blink_l"], shapes["blink_r"]):
            problems.append("blink_l and blink_r are identical (collapsed blink)")
    if meta.get("head_id") == "head_real":
        if len(names) != 52:
            problems.append(f"head_real expected 52 ARKit shapes, got {len(names)}")
    return problems


def _validate_meta(out_dir: Path, meta: dict) -> list[str]:
    problems = []
    if meta.get("version") != BASE_FAMILY_VERSION:
        problems.append(f"meta version {meta.get('version')}")
    if meta.get("parts_version") != PARTS_VERSION:
        problems.append("parts version mismatch")
    files = meta.get("files", {})
    for name in PAYLOAD_FILES:
        if name not in files:
            problems.append(f"meta missing hash for {name}")
            continue
        if sha256_file(out_dir / name) != files[name]:
            problems.append(f"hash mismatch for {name}")
    if meta.get("hash") != aggregate_hash([out_dir / n for n in PAYLOAD_FILES]):
        problems.append("aggregate hash mismatch")
    return problems


def compose_control7_arkit(deltas: dict[str, np.ndarray]) -> np.ndarray:
    """Build the 7D (7,N,3) tensor from 52 ARKit deltas."""
    n = len(next(iter(deltas.values())))
    out = np.zeros((7, n, 3), dtype=np.float32)
    for i, dim in enumerate(CONTROL7_NAMES):
        if dim in ("head_yaw", "head_pitch", "head_roll", "mouth_smile"):
            continue
        for key in ARKIT_7D_MAP[dim]:
            out[i] += np.asarray(deltas[key], dtype=np.float32)
    if "mouthSmileLeft" in deltas and "mouthSmileRight" in deltas:
        out[6] = 0.5 * (np.asarray(deltas["mouthSmileLeft"], dtype=np.float32)
                        + np.asarray(deltas["mouthSmileRight"], dtype=np.float32))
    return out
