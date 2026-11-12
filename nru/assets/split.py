"""Split a :class:`~nru.models.student.StudentModel` state dict into base + asset.

Ownership policy (frozen in ``docs/results/base_asset_format.md``):

base — shared by every character:

* ``frame_net.*`` — motion (18) + velocity (18) -> z / char_warp / scene_warp /
  dyn coefficients.  Motion semantics are shared across characters.
* ``renderer.char_decoder.*`` / ``renderer.scene_decoder.*`` — the shared 1x1
  pixel decoders.  They turn sampled features into RGB/alpha; identity lives in
  the tables, not in the decoder.
* ``renderer.char_film.*`` / ``renderer.scene_film.*`` — FiLM(z) for both
  decoders.  Also shared motion -> modulation.

asset — per character:

* ``renderer.char_feature_table`` — character appearance table.
* ``renderer.scene_feature_table`` — per-character scene / background table.
* ``renderer.char_dyn_basis`` — per-character expression basis (when
  ``dyn_basis > 0``).
* ``iris.*`` — iris texture, iris mask and the per-character eye aligner/head
  (when ``iris_layer`` is enabled).  The aligner predicts screen eye boxes from
  motion, which is a property of the character's face.  Note that
  ``StudentModel`` keeps the iris layer at the top level (``iris.*``), not
  under ``renderer`` as the phase-B plan sketch wrote; both prefixes are
  accepted here, the state dict uses ``iris.*``.

Everything else raises ``ValueError``.  A new architecture branch must be
assigned explicitly; defaulting an unknown key to base would silently leak
per-character weights into the shared file.

The split is intentionally *lossless*: merging the two returned dicts gives a
state dict that is bit-identical to ``state`` (``load_state_dict`` does not care
about key order).
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping

import torch

__all__ = [
    "BASE_FORMAT_VERSION",
    "SPLIT_FORMAT_VERSION",
    "BASE_PREFIXES",
    "ASSET_PREFIXES",
    "ASSET_KEYS",
    "split_state_dict",
    "merge_state",
    "model_config_hash",
    "state_sha256",
    "save_base",
    "load_base",
]

# Bump the major version only for a breaking layout change.
BASE_FORMAT_VERSION = "1.0.0"
SPLIT_FORMAT_VERSION = "1.0.0"

BASE_PREFIXES: tuple[str, ...] = (
    "frame_net.",
    "renderer.char_decoder.",
    "renderer.scene_decoder.",
    "renderer.char_film.",
    "renderer.scene_film.",
)

ASSET_PREFIXES: tuple[str, ...] = ("iris.", "renderer.iris.")

ASSET_KEYS: tuple[str, ...] = (
    "renderer.char_feature_table",
    "renderer.scene_feature_table",
    "renderer.char_dyn_basis",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _check_version(value: str, supported: str, what: str) -> None:
    """Accept any minor revision of the supported major version."""
    value = str(value)
    if value.split(".")[0] != supported.split(".")[0]:
        raise ValueError(f"unsupported {what} version {value!r} (expected {supported})")


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serialisable: {type(value)!r}")


def model_config_hash(config: Mapping | dict) -> str:
    """Stable SHA256 of a model config (order-independent)."""
    blob = json.dumps(
        dict(config), sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        default=_json_default,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _raw_tensor_bytes(tensor: torch.Tensor) -> bytes:
    t = tensor.detach().cpu().contiguous()
    if t.dtype == torch.bfloat16:
        # numpy has no bfloat16; hash the underlying 16-bit payload.
        t = t.view(torch.int16)
    return t.numpy().tobytes()


def state_sha256(state: Mapping[str, torch.Tensor]) -> str:
    """Content hash of a state dict (keys, dtype, shape and raw values).

    This is deliberately a *content* hash, not a file hash: re-saving the same
    base through ``torch.save`` keeps an existing asset valid, while a single
    changed value breaks the pairing check.
    """
    digest = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key]
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"state[{key!r}] is not a tensor: {type(tensor)!r}")
        digest.update(key.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(b"\0")
        digest.update(",".join(str(int(v)) for v in tensor.shape).encode("ascii"))
        digest.update(b"\0")
        digest.update(_raw_tensor_bytes(tensor))
        digest.update(b"\x01")
    return digest.hexdigest()


def _key_owner(key: str) -> str:
    if key in ASSET_KEYS or key.startswith(ASSET_PREFIXES):
        return "asset"
    if key.startswith(BASE_PREFIXES):
        return "base"
    return "unknown"


def _summarise(state: Mapping[str, torch.Tensor]) -> tuple[int, int]:
    numel = sum(int(t.numel()) for t in state.values())
    size = sum(int(t.numel() * t.element_size()) for t in state.values())
    return numel, size


def split_state_dict(
    state: Mapping[str, torch.Tensor], config: Mapping
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict]:
    """Split ``state`` into ``(base_state, asset_state, meta)``.

    ``config`` is the model config that reproduces the architecture
    (``StudentModel.to_config()`` / checkpoint ``model_config``).  It is stored
    in ``meta`` and hashed; the split itself only depends on key names.

    Raises ``ValueError`` on an unassigned key, so architecture changes cannot
    silently land in the shared base.
    """
    if not isinstance(state, Mapping):
        raise TypeError(f"state must be a mapping, got {type(state)!r}")
    if not state:
        raise ValueError("state dict is empty")
    if not isinstance(config, Mapping):
        raise TypeError(f"config must be a mapping, got {type(config)!r}")

    base: dict[str, torch.Tensor] = {}
    asset: dict[str, torch.Tensor] = {}
    unknown: list[str] = []
    for key, tensor in state.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"state[{key!r}] is not a tensor: {type(tensor)!r}")
        owner = _key_owner(key)
        if owner == "base":
            base[key] = tensor
        elif owner == "asset":
            asset[key] = tensor
        else:
            unknown.append(key)
    if unknown:
        hint = ""
        if any(k.startswith(("module.", "_orig_mod.")) for k in unknown):
            hint = " (strip module./_orig_mod. prefixes before splitting)"
        raise ValueError(
            f"unassigned state keys: {sorted(unknown)}{hint}; extend the ownership "
            "policy in nru/assets/split.py deliberately"
        )
    if not base:
        raise ValueError("split produced an empty base state")
    if not asset:
        raise ValueError("split produced an empty asset state")

    base_numel, base_bytes = _summarise(base)
    asset_numel, asset_bytes = _summarise(asset)
    meta = {
        "split_format_version": SPLIT_FORMAT_VERSION,
        "model_config": dict(config),
        "model_config_hash": model_config_hash(config),
        "base_keys": sorted(base),
        "asset_keys": sorted(asset),
        "base_shapes": {k: list(v.shape) for k, v in base.items()},
        "asset_shapes": {k: list(v.shape) for k, v in asset.items()},
        "base_numel": base_numel,
        "base_bytes": base_bytes,
        "asset_numel": asset_numel,
        "asset_bytes": asset_bytes,
    }
    return base, asset, meta


def merge_state(
    base_state: Mapping[str, torch.Tensor],
    asset_state: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Recombine base + asset; keys must be disjoint."""
    if not isinstance(base_state, Mapping) or not isinstance(asset_state, Mapping):
        raise TypeError("base_state and asset_state must be mappings")
    overlap = set(base_state) & set(asset_state)
    if overlap:
        raise ValueError(f"base and asset share keys: {sorted(overlap)}")
    merged: dict[str, torch.Tensor] = {}
    merged.update(dict(base_state))
    merged.update(dict(asset_state))
    if not merged:
        raise ValueError("merged state dict is empty")
    for key, tensor in merged.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"merged[{key!r}] is not a tensor: {type(tensor)!r}")
    return merged


def save_base(
    path: str | Path,
    base_state: Mapping[str, torch.Tensor],
    meta: Mapping,
    *,
    source: str = "",
    created: str | None = None,
) -> Path:
    """Write ``base.pth`` (shared weights + config + expected asset key layout)."""
    path = Path(path)
    plan = dict(meta)
    for field in ("model_config", "model_config_hash", "asset_keys", "asset_shapes"):
        if field not in plan:
            raise ValueError(f"meta is missing {field!r}; use split_state_dict()")
    base_state = dict(base_state)
    payload = {
        "format": "nru.base",
        "format_version": BASE_FORMAT_VERSION,
        "created": created or _utc_now(),
        "source": str(source),
        "model_config": dict(plan["model_config"]),
        "model_config_hash": str(plan["model_config_hash"]),
        "base_state": base_state,
        "base_keys": sorted(base_state),
        "asset_keys": list(plan["asset_keys"]),
        "asset_shapes": {k: list(v) for k, v in plan["asset_shapes"].items()},
        "base_numel": int(plan.get("base_numel", sum(t.numel() for t in base_state.values()))),
        "asset_numel": int(plan.get("asset_numel", 0)),
        "state_sha256": state_sha256(base_state),
    }
    if payload["model_config_hash"] != model_config_hash(payload["model_config"]):
        raise ValueError("meta model_config_hash does not match meta model_config")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return path


def load_base(path: str | Path) -> dict:
    """Load and validate a ``base.pth`` produced by :func:`save_base`."""
    path = Path(path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} is not a base checkpoint (expected dict)")
    if payload.get("format") != "nru.base":
        raise ValueError(f"{path} is not a base checkpoint (format={payload.get('format')!r})")
    _check_version(payload.get("format_version", ""), BASE_FORMAT_VERSION, "base")
    state = payload.get("base_state")
    if not isinstance(state, dict) or not state:
        raise ValueError(f"{path} has no base_state")
    for key, tensor in state.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"base_state[{key!r}] is not a tensor")
    config = payload.get("model_config")
    if not isinstance(config, dict):
        raise ValueError(f"{path} has no model_config")
    if payload.get("model_config_hash") != model_config_hash(config):
        raise ValueError(f"{path}: model_config_hash does not match model_config")
    stored_hash = payload.get("state_sha256")
    if stored_hash and stored_hash != state_sha256(state):
        raise ValueError(f"{path}: base weights do not match state_sha256")
    expected_asset = payload.get("asset_keys")
    if expected_asset is not None and len(expected_asset) != len(set(expected_asset)):
        raise ValueError(f"{path}: duplicate asset_keys")
    return payload
