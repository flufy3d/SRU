"""Losses for NRU student training.

Spec (model-v0.md section 4)::

    L = 1.0 * MSE(out, target)
      + 0.5 * L1(out, target)
      + 0.1 * BCE(alpha, mask)

The optional composite term ``0.05 * MSE(alpha * char_rgb, mask * target)`` is
implemented but off by default.

A2+ additions (all off by default; the default code path is unchanged):

* region-weighted MSE / L1: per-pixel weight ``w`` = max of ``face_weight``
  (face box), ``eye_weight`` (padded eye boxes), ``mouth_weight`` (padded mouth
  box), 1 elsewhere; both terms are divided by ``mean(w)`` over the batch so
  the loss scale stays comparable.  Samples without regions get ``w = 1``.
* ``ssim``: ``weight * (1 - SSIM)`` with a gaussian window, computed on the
  face crop (resampled to ``ssim_size``) when regions exist, else on the full
  image.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .regions import REGION_INDEX, crop_resize, region_weight_map, ssim_torch

__all__ = ["LossWeights", "reconstruction_loss"]


@dataclass(frozen=True)
class LossWeights:
    mse: float = 1.0
    l1: float = 0.5
    bce: float = 0.1
    composite: float = 0.0
    # Region weighting (1.0 = off) and face-crop SSIM (0.0 = off).
    face_weight: float = 1.0
    eye_weight: float = 1.0
    mouth_weight: float = 1.0
    region_pad: float = 0.25
    ssim: float = 0.0
    ssim_size: int = 128

    @property
    def region_weighted(self) -> bool:
        return not (self.face_weight == 1.0 and self.eye_weight == 1.0 and self.mouth_weight == 1.0)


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
    regions: torch.Tensor | None = None,
    has_regions: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Composite reconstruction loss.

    ``has_mask`` is an optional per-sample boolean tensor.  Samples without a
    mask are excluded from the alpha BCE term; if no sample has a mask the term
    is skipped entirely (as required for clips without ``masks/``).

    ``regions`` ``(B, 5, 4)`` / ``has_regions`` ``(B,)`` enable the region
    weighted terms (see module docstring).  ``parts["mse"]`` / ``parts["l1"]``
    are always the *unweighted* values so PSNR trends stay comparable;
    ``parts["mse_w"]`` / ``parts["l1_w"]`` are the values that enter the loss.
    """
    weights = weights or LossWeights()
    if image.shape != target.shape:
        raise ValueError(f"image/target shape mismatch: {tuple(image.shape)} vs {tuple(target.shape)}")
    if not torch.isfinite(image).all():
        raise FloatingPointError("model produced non-finite pixels")

    mse = F.mse_loss(image, target)
    l1 = F.l1_loss(image, target)

    any_regions = False
    if regions is not None:
        if has_regions is None:
            has_regions = torch.ones(regions.shape[0], dtype=torch.bool, device=regions.device)
        has_regions = has_regions.to(device=image.device, dtype=torch.bool).reshape(-1)
        if has_regions.numel() != image.shape[0]:
            raise ValueError("has_regions must have one entry per sample")
        regions = regions.to(device=image.device, dtype=torch.float32)
        any_regions = bool(has_regions.any())

    mse_term, l1_term = mse, l1
    weight_mean = 1.0
    if weights.region_weighted and any_regions:
        weight_map = region_weight_map(
            regions,
            has_regions,
            image.shape[-2],
            image.shape[-1],
            face_weight=weights.face_weight,
            eye_weight=weights.eye_weight,
            mouth_weight=weights.mouth_weight,
            region_pad=weights.region_pad,
        )
        norm = weight_map.mean()
        diff = image.float() - target.float()
        mse_term = (weight_map * diff * diff).mean() / norm
        l1_term = (weight_map * diff.abs()).mean() / norm
        weight_mean = float(norm.detach())

    loss = weights.mse * mse_term + weights.l1 * l1_term
    parts = {
        "mse": float(mse.detach()),
        "l1": float(l1.detach()),
        "bce": 0.0,
        "composite": 0.0,
        "mse_w": float(mse_term.detach()),
        "l1_w": float(l1_term.detach()),
        "weight_mean": weight_mean,
        "ssim": 0.0,
    }

    if weights.ssim > 0.0:
        pred_f = image.float()
        target_f = target.float()
        if any_regions:
            face = regions[:, REGION_INDEX["face"]].clamp(0.0, 1.0)
            # A sample without a usable face box falls back to the full frame.
            min_w = 4.0 / float(image.shape[-1])
            min_h = 4.0 / float(image.shape[-2])
            usable = (
                has_regions
                & ((face[:, 2] - face[:, 0]) >= min_w)
                & ((face[:, 3] - face[:, 1]) >= min_h)
            )
            full = torch.tensor([0.0, 0.0, 1.0, 1.0], device=face.device).expand_as(face)
            boxes = torch.where(usable[:, None], face, full)
            pred_f = crop_resize(pred_f, boxes, weights.ssim_size)
            target_f = crop_resize(target_f, boxes, weights.ssim_size)
        ssim_value = ssim_torch(pred_f, target_f).mean()
        loss = loss + weights.ssim * (1.0 - ssim_value)
        parts["ssim"] = float(ssim_value.detach())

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
