"""Per-character asset metadata and (de)serialisation.

Layout written by :func:`save_asset` (also see ``docs/results/base_asset_format.md``)::

    runs/assets/mingyue/
      base.pth        # shared base, written by nru.assets.save_base
      asset.npz       # per-character tensors (float32, no pickle)
      asset.json      # Asset metadata (this module)

The JSON carries the complete model config, so ``base.pth`` + ``asset.json`` +
``asset.npz`` reconstruct a :class:`~nru.models.student.StudentModel` without
the original training run.  ``model_config_hash`` and ``base_sha256`` bind the
three files together; the values are *content* hashes, so re-saving an
identical base does not invalidate the asset.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping

import numpy as np
import torch

from ..motion import MOTION_VERSION
from ..models.student import StudentModel
from .split import (
    load_base,
    merge_state,
    model_config_hash,
)

__all__ = [
    "ASSET_FORMAT_VERSION",
    "Asset",
    "save_asset",
    "load_asset",
    "load_asset_model",
]

ASSET_FORMAT_VERSION = "1.0.0"

_JSON_NAME = "asset.json"
_NPZ_NAME = "asset.npz"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _as_pair(value) -> tuple[int, int]:
    if isinstance(value, (int, np.integer)):
        return int(value), int(value)
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return int(value[0]), int(value[1])
    raise ValueError(f"resolution must be an int or (h, w), got {value!r}")


def _check_version(value: str, supported: str, what: str) -> None:
    value = str(value)
    if value.split(".")[0] != supported.split(".")[0]:
        raise ValueError(f"unsupported {what} version {value!r} (expected {supported})")


@dataclass
class Asset:
    """Metadata for one character asset.

    ``model_config`` is the full architecture config (same dict as the base
    checkpoint) and is required to instantiate the model.  ``face_box`` is
    metadata for camera / face-crop consumers and does not affect the network;
    ``None`` means "unknown", not the legacy 256 framing box.
    """

    name: str = ""
    resolution: tuple[int, int] | None = None
    face_box: tuple[float, float, float, float] | None = None
    motion_version: str = MOTION_VERSION
    created: str = field(default_factory=_utc_now)
    source: str = ""
    model_config: dict = field(default_factory=dict)
    model_config_hash: str = ""
    base_sha256: str = ""
    asset_format_version: str = ASSET_FORMAT_VERSION
    asset_keys: list[str] = field(default_factory=list)
    asset_shapes: dict[str, list[int]] = field(default_factory=dict)
    notes: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Asset.name must be a non-empty string")
        self.name = self.name.strip()
        if self.resolution is None:
            raise ValueError("Asset.resolution is required")
        self.resolution = _as_pair(self.resolution)

        if self.face_box is not None:
            if len(self.face_box) != 4:
                raise ValueError("face_box must be (x0, y0, x1, y1)")
            box = tuple(float(v) for v in self.face_box)
            if any(v < -1e-6 or v > 1.0 + 1e-6 for v in box):
                raise ValueError(f"face_box values must be in [0, 1], got {box}")
            if box[2] - box[0] < 0.02 or box[3] - box[1] < 0.02:
                raise ValueError(f"face_box is degenerate: {box}")
            self.face_box = box  # type: ignore[assignment]

        if not isinstance(self.model_config, dict):
            raise ValueError("Asset.model_config must be a dict")
        digest = model_config_hash(self.model_config)
        if self.model_config_hash and self.model_config_hash != digest:
            raise ValueError("Asset.model_config_hash does not match model_config")
        self.model_config_hash = digest

        _check_version(self.asset_format_version, ASSET_FORMAT_VERSION, "asset")
        self.created = str(self.created or _utc_now())
        # Validates the ISO-8601 timestamp early; stored as the original string.
        datetime.fromisoformat(self.created.replace("Z", "+00:00"))

        if len(self.asset_keys) != len(set(self.asset_keys)):
            raise ValueError("Asset.asset_keys contains duplicates")
        self.asset_keys = sorted(self.asset_keys)
        self.asset_shapes = {
            str(k): [int(v) for v in shape] for k, shape in self.asset_shapes.items()
        }
        if self.asset_keys and set(self.asset_keys) != set(self.asset_shapes):
            raise ValueError("Asset.asset_keys and Asset.asset_shapes disagree")

    # -- JSON ------------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "asset_format_version": self.asset_format_version,
            "motion_version": self.motion_version,
            "created": self.created,
            "source": self.source,
            "resolution": list(self.resolution or ()),
            "face_box": list(self.face_box) if self.face_box is not None else None,
            "model_config": self.model_config,
            "model_config_hash": self.model_config_hash,
            "base_sha256": self.base_sha256,
            "asset_keys": list(self.asset_keys),
            "asset_shapes": {k: list(v) for k, v in self.asset_shapes.items()},
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Mapping) -> "Asset":
        if not isinstance(data, Mapping):
            raise TypeError(f"asset metadata must be a mapping, got {type(data)!r}")
        known = {item.name for item in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown asset metadata keys: {sorted(unknown)}")
        payload = dict(data)
        if "resolution" in payload and payload["resolution"] is not None:
            payload["resolution"] = tuple(payload["resolution"])
        if "face_box" in payload and payload["face_box"] is not None:
            payload["face_box"] = tuple(payload["face_box"])
        return cls(**payload)

    # -- misc ------------------------------------------------------------
    def with_asset_state(self, asset_state: Mapping[str, torch.Tensor]) -> "Asset":
        """Return a copy with ``asset_keys`` / ``asset_shapes`` filled from tensors."""
        keys = sorted(asset_state)
        shapes = {k: list(v.shape) for k, v in asset_state.items()}
        return Asset(
            name=self.name,
            resolution=self.resolution,
            face_box=self.face_box,
            motion_version=self.motion_version,
            created=self.created,
            source=self.source,
            model_config=self.model_config,
            model_config_hash=self.model_config_hash,
            base_sha256=self.base_sha256,
            asset_format_version=self.asset_format_version,
            asset_keys=keys,
            asset_shapes=shapes,
            notes=self.notes,
        )


def _resolve_paths(path: str | Path) -> tuple[Path, Path]:
    path = Path(path)
    suffix = path.suffix.lower()
    if path.is_dir() or suffix == "":
        return path / _NPZ_NAME, path / _JSON_NAME
    if suffix == ".json":
        return path.with_suffix(".npz"), path
    if suffix == ".npz":
        return path, path.with_suffix(".json")
    raise ValueError(f"expected an asset directory, .json or .npz, got {path}")


def save_asset(
    directory: str | Path,
    asset: Asset,
    asset_state: Mapping[str, torch.Tensor],
) -> tuple[Path, Path]:
    """Write ``asset.npz`` and ``asset.json``; return ``(npz, json)``.

    When ``asset.asset_keys`` is empty it is filled from ``asset_state``;
    otherwise the key set and shapes must match exactly.
    """
    npz_path, json_path = _resolve_paths(directory)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(asset, Asset):
        raise TypeError(f"asset must be an Asset, got {type(asset)!r}")
    if not asset_state:
        raise ValueError("asset_state is empty")

    if not asset.asset_keys:
        asset = asset.with_asset_state(asset_state)
    else:
        expected = set(asset.asset_keys)
        actual = set(asset_state)
        if expected != actual:
            raise ValueError(
                "asset tensors do not match metadata: "
                f"missing={sorted(expected - actual)} unexpected={sorted(actual - expected)}"
            )
        for key, tensor in asset_state.items():
            shape = list(tensor.shape)
            if asset.asset_shapes.get(key) != shape:
                raise ValueError(
                    f"asset tensor {key!r} shape {shape} != metadata "
                    f"{asset.asset_shapes.get(key)}"
                )

    arrays: dict[str, np.ndarray] = {}
    for key in sorted(asset_state):
        tensor = asset_state[key]
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"asset_state[{key!r}] is not a tensor")
        if tensor.layout != torch.strided:
            raise TypeError(f"asset_state[{key!r}] must be a dense tensor")
        if tensor.dtype == torch.bfloat16:
            raise TypeError("bfloat16 assets are not supported; save float32")
        arrays[key] = tensor.detach().cpu().contiguous().numpy()
    np.savez(npz_path, **arrays)
    json_path.write_text(
        json.dumps(asset.to_dict(), indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return npz_path, json_path


def load_asset(path: str | Path) -> tuple[Asset, dict[str, torch.Tensor]]:
    """Load ``(Asset, asset_state)`` from a directory, ``asset.json`` or ``asset.npz``."""
    npz_path, json_path = _resolve_paths(path)
    if not json_path.is_file():
        raise FileNotFoundError(f"missing asset metadata: {json_path}")
    if not npz_path.is_file():
        raise FileNotFoundError(f"missing asset tensors: {npz_path}")
    metadata = json.loads(json_path.read_text(encoding="utf-8"))
    asset = Asset.from_dict(metadata)

    with np.load(npz_path, allow_pickle=False) as npz:
        tensors = {
            key: torch.from_numpy(np.asarray(npz[key])).clone() for key in npz.files
        }
    if not tensors:
        raise ValueError(f"{npz_path} contains no tensors")
    if set(tensors) != set(asset.asset_keys):
        raise ValueError(
            f"{npz_path} keys do not match asset.json: "
            f"missing={sorted(set(asset.asset_keys) - set(tensors))} "
            f"unexpected={sorted(set(tensors) - set(asset.asset_keys))}"
        )
    for key, tensor in tensors.items():
        if list(tensor.shape) != asset.asset_shapes.get(key):
            raise ValueError(
                f"{npz_path}[{key!r}] shape {list(tensor.shape)} != metadata "
                f"{asset.asset_shapes.get(key)}"
            )
    return asset, tensors


def load_asset_model(
    base: str | Path,
    asset: str | Path,
    *,
    device: str | torch.device = "cpu",
    eval: bool = True,
) -> tuple[StudentModel, Asset]:
    """Build a ``StudentModel`` from ``base.pth`` + an asset directory/file.

    Verifies that the config hash and base content hash agree, merges the state
    dict and loads it strictly.  The model is moved to ``device``.
    """
    payload = load_base(base)
    asset_obj, asset_state = load_asset(asset)

    base_hash = payload.get("model_config_hash")
    if base_hash != asset_obj.model_config_hash:
        raise ValueError(
            "base.pth and asset.json were built from different model configs "
            f"({base_hash} != {asset_obj.model_config_hash})"
        )
    stored_base = payload.get("state_sha256")
    if asset_obj.base_sha256 and stored_base and asset_obj.base_sha256 != stored_base:
        raise ValueError(
            "asset.json is bound to a different base (base content hash mismatch); "
            "re-run scripts/split_checkpoint.py"
        )
    expected_asset = payload.get("asset_keys")
    if expected_asset and set(expected_asset) != set(asset_state):
        raise ValueError(
            "base.pth and asset.npz disagree on asset keys: "
            f"missing={sorted(set(expected_asset) - set(asset_state))} "
            f"unexpected={sorted(set(asset_state) - set(expected_asset))}"
        )

    state = merge_state(payload["base_state"], asset_state)
    model = StudentModel.from_config(payload["model_config"])
    model.load_state_dict(state, strict=True)
    model.to(torch.device(device))
    if eval:
        model.eval()
    return model, asset_obj
