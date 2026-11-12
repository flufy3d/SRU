"""Base + per-character asset format for the NRU student (phase B, W4).

* :mod:`nru.assets.split` — state-dict split/merge and ``base.pth`` I/O.
* :mod:`nru.assets.asset` — :class:`Asset` metadata + ``asset.npz``/``asset.json``.
* :mod:`nru.assets.verify` — fixed verification motion and numeric diff helpers.

See ``docs/results/base_asset_format.md`` for the frozen file layout.
"""

from .asset import ASSET_FORMAT_VERSION, Asset, load_asset, load_asset_model, save_asset
from .split import (
    BASE_FORMAT_VERSION,
    SPLIT_FORMAT_VERSION,
    load_base,
    merge_state,
    model_config_hash,
    save_base,
    split_state_dict,
    state_sha256,
)
from .verify import fixed_motion_sequence, render_compare, state_diff

__all__ = [
    "ASSET_FORMAT_VERSION",
    "BASE_FORMAT_VERSION",
    "SPLIT_FORMAT_VERSION",
    "Asset",
    "load_asset",
    "load_asset_model",
    "save_asset",
    "load_base",
    "merge_state",
    "model_config_hash",
    "save_base",
    "split_state_dict",
    "state_sha256",
    "fixed_motion_sequence",
    "render_compare",
    "state_diff",
]
