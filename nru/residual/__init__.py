"""Per-character residual asset (cards + shells, residual-v1).

The residual is built from automatic part masks and the B1 character
reference.  No manual part mask is loaded; human review is limited to the
preview images.
"""

from .schema import (
    LAYER_ORDER,
    LDI_K,
    ResidualLayer,
    ResidualAsset,
    validate_asset,
)
from .io import load_residual, save_residual
from .ldi import render_residual_ldi, save_per_frame

__all__ = [
    "LAYER_ORDER",
    "LDI_K",
    "ResidualLayer",
    "ResidualAsset",
    "validate_asset",
    "load_residual",
    "save_residual",
    "render_residual_ldi",
    "save_per_frame",
]
