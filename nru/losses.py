"""Losses for NRU student training.

Spec (model-v0.md section 4)::

    L = 1.0 * MSE(out, target)
      + 0.5 * L1(out, target)
      + 0.1 * BCE(alpha, mask)

The optional composite term ``0.05 * MSE(alpha * char_rgb, mask * target)`` is
implemented but off by default.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

__all__ = ["LossWeights", "reconstruction_loss"]


@dataclass(frozen=True)
class LossWeights:
    mse: float = 1.0
    l1: float = 0.5
    bce: float = 0.1
    composite: float = 0.0


def _per_sample_bce(alpha: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """BCE summed over pixels, one value per batch element."""
    alpha = alpha.reshape(alpha.shape[0], -1)
    mask = mask.reshape(mask.shape[0], -1)
    return F.binary_cross_entropy(
        alpha.clamp(1e-6, 1.0 - 1e-6), mask, reduction="none"
    ).mean(dim=1)


def reconstruction_loss(
    image: torch.Tensor,
    target: torch.Tensor,
    alpha: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    has_mask: torch.Tensor | None = None,
    char_rgb: torch.Tensor | None = None,
    weights: LossWeights | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Composite reconstruction loss.

    ``has_mask`` is an optional per-sample boolean tensor.  Samples without a
    mask are excluded from the alpha BCE term; if no sample has a mask the term
    is skipped entirely (as required for clips without ``masks/``).
    """
    weights = weights or LossWeights()
    if image.shape != target.shape:
        raise ValueError(f"image/target shape mismatch: {tuple(image.shape)} vs {tuple(target.shape)}")
    if not torch.isfinite(image).all():
        raise FloatingPointError("model produced non-finite pixels")

    mse = F.mse_loss(image, target)
    l1 = F.l1_loss(image, target)
    loss = weights.mse * mse + weights.l1 * l1
    parts = {
        "mse": float(mse.detach()),
        "l1": float(l1.detach()),
        "bce": 0.0,
        "composite": 0.0,
    }

    if weights.bce > 0.0 and alpha is not None and mask is not None:
        if alpha.shape != mask.shape:
            raise ValueError(f"alpha/mask shape mismatch: {tuple(alpha.shape)} vs {tuple(mask.shape)}")
        per_sample = _per_sample_bce(alpha, mask)
        if has_mask is not None:
            valid = has_mask.to(device=per_sample.device, dtype=torch.bool).reshape(-1)
            if valid.numel() != per_sample.numel():
                raise ValueError("has_mask must have one entry per sample")
        else:
            valid = torch.ones_like(per_sample, dtype=torch.bool)
        if bool(valid.any()):
            bce = per_sample[valid].mean()
            loss = loss + weights.bce * bce
            parts["bce"] = float(bce.detach())

    if weights.composite > 0.0 and alpha is not None and mask is not None and char_rgb is not None:
        composite_mse = F.mse_loss(alpha * char_rgb, mask * target)
        loss = loss + weights.composite * composite_mse
        parts["composite"] = float(composite_mse.detach())

    parts["loss"] = float(loss.detach())
    return loss, parts
