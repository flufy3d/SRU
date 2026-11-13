"""Identity-head swap hook.

The generic Vita head is intentionally left untouched.  A per-character
identity fit can be supplied as either:

* ``data/base_family/head_anime_mingyue/mesh.npz`` (or another direct mesh),
* an identity deformation NPZ with ``delta`` (same vertex count as Vita) or
  ``verts``, applied to the Vita mesh and cached under ``runs/residual``.

Nothing here modifies A/C/D/public files.  Phase-1b/1c remain diagnostic and
must not be used to claim an identity-aligned result.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VITA_MESH = ROOT / "data/base_family/head_anime_vita/mesh.npz"
CACHE_ROOT = ROOT / "runs/residual/identity"
MESH_CANDIDATES = (
    ROOT / "data/base_family/head_anime_mingyue_h1/mesh.npz",
    ROOT / "data/base_family/head_anime_mingyue/mesh.npz",
    ROOT / "data/base_family/head_anime_mingyue_identity/mesh.npz",
    ROOT / "data/base_family/head_anime_vita/identity_mingyue/mesh.npz",
    ROOT / "data/base_family/head_anime_vita/identity/mesh.npz",
)
DEFORM_CANDIDATES = (
    ROOT / "data/base_family/head_anime_vita/identity_mingyue.npz",
    ROOT / "data/base_family/head_anime_vita/identity_deform.npz",
    ROOT / "data/base_family/head_anime_vita/identity_mingyue/identity_deform.npz",
)
CONTROL_CANDIDATES = (
    ROOT / "runs/base_family/control_maps_identity",
    ROOT / "runs/base_family/control_maps_mingyue",
    ROOT / "runs/base_family/control_maps_vita",
)


class IdentityHeadMissing(FileNotFoundError):
    pass


@dataclass(frozen=True)
class IdentityHead:
    mesh_path: Path
    head_id: str
    source: str
    source_hash: str
    control_root: Path | None


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()


def _env_path(name: str) -> Path | None:
    value = os.environ.get(name)
    return Path(value).expanduser() if value else None


def _apply_deform(path: Path) -> Path:
    data = np.load(path, allow_pickle=False)
    vita = np.load(VITA_MESH, allow_pickle=False)
    verts = np.asarray(vita["verts"], np.float32).copy()
    if "verts" in data:
        new = np.asarray(data["verts"], np.float32)
        if new.shape != verts.shape:
            raise ValueError(f"identity verts shape {new.shape} != Vita {verts.shape}")
        verts = new
    elif "delta" in data:
        delta = np.asarray(data["delta"], np.float32)
        if delta.shape != verts.shape:
            raise ValueError(f"identity delta shape {delta.shape} != Vita {verts.shape}")
        verts = verts + delta
    else:
        raise ValueError(f"{path} has neither verts nor delta")
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    out = CACHE_ROOT / "head_anime_mingyue_mesh.npz"
    np.savez(out, verts=verts, faces=np.asarray(vita["faces"], np.int32),
             uvs=np.asarray(vita["uvs"], np.float32),
             part_id=np.asarray(vita["part_id"], np.uint8))
    return out


def resolve_identity_head(*, allow_vita_diagnostic: bool = False) -> IdentityHead:
    env = _env_path("NRU_IDENTITY_HEAD_MESH")
    candidates = ((env,) if env else ()) + MESH_CANDIDATES
    for path in candidates:
        if path.is_file():
            head_id = path.parent.name if path.parent.name else "head_anime_mingyue"
            return IdentityHead(path, head_id, "direct_mesh", _sha(path), _control_root())
    env_deform = _env_path("NRU_IDENTITY_HEAD_DEFORM")
    deform_candidates = ((env_deform,) if env_deform else ()) + DEFORM_CANDIDATES
    for path in deform_candidates:
        if path.is_file():
            out = _apply_deform(path)
            return IdentityHead(out, "head_anime_mingyue", f"deform:{path}", _sha(path), _control_root())
    if allow_vita_diagnostic:
        return IdentityHead(VITA_MESH, "head_anime_vita", "diagnostic_vita", _sha(VITA_MESH), _control_root())
    checked = [str(p) for p in candidates + deform_candidates]
    raise IdentityHeadMissing("identity-fitted head not found; checked: " + "; ".join(checked))


def _control_root() -> Path | None:
    env = _env_path("NRU_IDENTITY_CONTROL_ROOT")
    for path in ((env,) if env else ()) + CONTROL_CANDIDATES:
        if path and path.is_dir():
            return path
    return None


def identity_manifest(head: IdentityHead) -> dict:
    return {
        "head_id": head.head_id,
        "mesh_path": str(head.mesh_path),
        "mesh_sha256": head.source_hash,
        "source": head.source,
        "control_root": str(head.control_root) if head.control_root else None,
        "vita_mesh_unchanged": str(VITA_MESH),
        "note": "swap hook only; phase-1b/1c diagnostics are not identity-aligned",
    }
