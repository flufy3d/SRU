"""Losses for the B4.5 middle teacher.

Composite objective:

    L = w_l1   * face-weighted L1(pred, target)
      + w_perc * VGG16 perceptual(pred, target)
      + w_temp * |(pred_t - pred_{t-1}) - (target_t - target_{t-1})|
      + w_flicker * |pred_t - pred_{t-1}|          (optional, default off)

The temporal term uses batches of consecutive frames (see
``ConsecutiveBatchSampler`` in ``train.py``); non-adjacent pairs are skipped.

Perceptual backbone policy: torchvision VGG16 with pretrained ImageNet weights
when available (cached or reachable).  If the download is unavailable we fall
back to a **frozen randomly initialised VGG16** and record
``status="vgg16_random"`` plus the exception in the checkpoint/metrics so the
result is never silently mislabelled.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["MidTeacherLoss", "PerceptualLoss", "face_weight_map"]

_VGG16_URL = "https://download.pytorch.org/models/vgg16-397923af.pth"
_VGG16_FILENAME = "vgg16-397923af.pth"
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _smoothstep(edge0: float, edge1: float, x: torch.Tensor) -> torch.Tensor:
    t = ((x - edge0) / max(edge1 - edge0, 1e-6)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def face_weight_map(
    height: int,
    width: int,
    box: Sequence[float] = (0.27, 0.30, 0.72, 0.72),
    feather: float = 0.08,
    weight: float = 2.0,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Soft box weight map ``(1, H, W)``; ``weight`` inside the face box.

    ``box`` is ``(x0, y0, x1, y1)`` in normalised image coordinates.  The
    transition is a smoothstep of width ``feather`` centred on each box edge,
    so there is no hard seam in the weighted L1.
    """
    x0, y0, x1, y1 = (float(v) for v in box)
    if not (x1 > x0 and y1 > y0):
        raise ValueError(f"bad face box {tuple(box)}")
    feather = max(float(feather), 1e-4)
    ys = torch.linspace(0.0, 1.0, int(height), device=device, dtype=dtype)
    xs = torch.linspace(0.0, 1.0, int(width), device=device, dtype=dtype)
    mask_x = _smoothstep(x0 - feather, x0 + feather, xs) * (
        1.0 - _smoothstep(x1 - feather, x1 + feather, xs)
    )
    mask_y = _smoothstep(y0 - feather, y0 + feather, ys) * (
        1.0 - _smoothstep(y1 - feather, y1 + feather, ys)
    )
    mask = mask_y[:, None] * mask_x[None, :]
    return (1.0 + (float(weight) - 1.0) * mask).unsqueeze(0)


def _pretrained_weights_reachable() -> bool:
    cache = Path(torch.hub.get_dir()) / "checkpoints" / _VGG16_FILENAME
    if cache.exists() and cache.stat().st_size > 1_000_000:
        return True
    try:
        request = urllib.request.Request(_VGG16_URL, method="HEAD")
        with urllib.request.urlopen(request, timeout=6) as response:
            return 200 <= int(response.status) < 300
    except Exception:
        return False


def _build_vgg16_features(pretrained: bool) -> tuple[nn.Module, str, str | None]:
    """Return ``(features, status, error)``; never raises on download failure."""
    from torchvision.models import VGG16_Weights, vgg16

    status = "vgg16_random"
    error: str | None = None
    if pretrained and _pretrained_weights_reachable():
        try:
            model = vgg16(weights=VGG16_Weights.DEFAULT)
            return model.features, "vgg16_pretrained", None
        except Exception as exc:  # download/decode failure -> random fallback
            error = f"{type(exc).__name__}: {exc}"
    elif pretrained:
        error = "pretrained weights not cached and download.pytorch.org unreachable"
    model = vgg16(weights=None)
    return model.features, status, error


class PerceptualLoss(nn.Module):
    """Multi-layer VGG16 feature L1 loss (ImageNet normalisation)."""

    def __init__(
        self,
        layers: Sequence[int] = (3, 8, 15),
        layer_weights: Sequence[float] = (1.0, 1.0, 1.0),
        resize: int | None = 256,
        pretrained: bool = True,
        feature_extractor: nn.Module | None = None,
    ) -> None:
        super().__init__()
        layers = tuple(int(v) for v in layers)
        weights = tuple(float(v) for v in layer_weights)
        if len(layers) != len(weights):
            raise ValueError("layers and layer_weights must have the same length")
        if not layers:
            raise ValueError("at least one feature layer is required")
        if min(layers) < 0:
            raise ValueError("layer indices must be >= 0")
        self.layers = layers
        self.layer_weights = weights
        self.resize = None if resize in (None, 0) else int(resize)

        if feature_extractor is not None:
            self.features = feature_extractor
            self.status = "custom"
            self.error = None
        else:
            features, status, error = _build_vgg16_features(bool(pretrained))
            self.features = features
            self.status = status
            self.error = error
        self.features.eval()
        for parameter in self.features.parameters():
            parameter.requires_grad_(False)

        self.register_buffer(
            "mean", torch.tensor(_IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor(_IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
        )

    def _prepare(self, image: torch.Tensor) -> torch.Tensor:
        if image.shape[1] != 3:
            raise ValueError(f"perceptual loss expects RGB, got {image.shape[1]} channels")
        if self.resize is not None and (
            image.shape[-1] > self.resize or image.shape[-2] > self.resize
        ):
            image = F.interpolate(
                image,
                size=(self.resize, self.resize),
                mode="bilinear",
                align_corners=False,
                antialias=False,
            )
        mean = self.mean.to(dtype=image.dtype, device=image.device)
        std = self.std.to(dtype=image.dtype, device=image.device)
        return (image.clamp(0.0, 1.0) - mean) / std

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = self._prepare(pred)
        target = self._prepare(target)
        batch = pred.shape[0]
        h = torch.cat([pred, target], dim=0)
        wanted = set(self.layers)
        max_layer = max(self.layers)
        features: dict[int, torch.Tensor] = {}
        for index, layer in enumerate(self.features):
            h = layer(h)
            if index in wanted:
                features[index] = h
            if index >= max_layer:
                break
        missing = wanted - set(features)
        if missing:
            raise ValueError(
                f"feature extractor has {len(self.features)} layers; missing indices {sorted(missing)}"
            )
        loss = pred.new_zeros(())
        total_weight = sum(self.layer_weights)
        for index, weight in zip(self.layers, self.layer_weights):
            feature = features[index]
            loss = loss + weight * F.l1_loss(feature[:batch], feature[batch:])
        return loss / max(total_weight, 1e-6)

    def status_dict(self) -> dict:
        return {
            "status": self.status,
            "error": self.error,
            "layers": list(self.layers),
            "layer_weights": list(self.layer_weights),
            "resize": self.resize,
        }


class MidTeacherLoss(nn.Module):
    """Composite middle-teacher loss (see module docstring)."""

    def __init__(
        self,
        l1_weight: float = 1.0,
        perceptual_weight: float = 0.05,
        temporal_weight: float = 0.5,
        flicker_weight: float = 0.0,
        face_weight: float = 2.0,
        face_box: Sequence[float] = (0.27, 0.30, 0.72, 0.72),
        face_feather: float = 0.08,
        perceptual: dict | None = None,
    ) -> None:
        super().__init__()
        self.l1_weight = float(l1_weight)
        self.perceptual_weight = float(perceptual_weight)
        self.temporal_weight = float(temporal_weight)
        self.flicker_weight = float(flicker_weight)
        self.face_weight = float(face_weight)
        self.face_box = tuple(float(v) for v in face_box)
        self.face_feather = float(face_feather)
        self.perceptual: PerceptualLoss | None = None
        if self.perceptual_weight > 0.0:
            self.perceptual = PerceptualLoss(**(perceptual or {}))
        self._face_cache: dict[tuple, torch.Tensor] = {}

    # -- helpers ---------------------------------------------------------
    def _weight_map(self, height: int, width: int, reference: torch.Tensor) -> torch.Tensor:
        key = (
            int(height),
            int(width),
            str(reference.device),
            reference.dtype,
            self.face_box,
            self.face_feather,
            self.face_weight,
        )
        weight = self._face_cache.get(key)
        if weight is None:
            weight = face_weight_map(
                height,
                width,
                box=self.face_box,
                feather=self.face_feather,
                weight=self.face_weight,
                device=reference.device,
                dtype=reference.dtype,
            )
            self._face_cache[key] = weight
        return weight

    @staticmethod
    def _adjacent_terms(
        pred: torch.Tensor,
        target: torch.Tensor,
        frame_ids: Sequence[int] | torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        zero = pred.new_zeros(())
        if frame_ids is None or pred.shape[0] < 2:
            return zero, zero
        ids = torch.as_tensor(frame_ids, device=pred.device, dtype=torch.long).reshape(-1)
        if ids.numel() != pred.shape[0]:
            return zero, zero
        adjacent = ids[1:] == ids[:-1] + 1
        if not bool(adjacent.any()):
            return zero, zero
        pred_delta = pred[1:][adjacent] - pred[:-1][adjacent]
        target_delta = target[1:][adjacent] - target[:-1][adjacent]
        temporal = (pred_delta - target_delta).abs().mean()
        flicker = pred_delta.abs().mean()
        return temporal, flicker

    # -- forward ---------------------------------------------------------
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        frame_ids: Sequence[int] | torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if pred.shape != target.shape:
            raise ValueError(f"pred/target shape mismatch {tuple(pred.shape)} vs {tuple(target.shape)}")
        l1_unweighted = F.l1_loss(pred, target)
        weight = self._weight_map(pred.shape[-2], pred.shape[-1], pred)
        l1_weighted = ((pred - target).abs() * weight).mean()

        if self.perceptual is not None:
            perceptual = self.perceptual(pred, target)
        else:
            perceptual = pred.new_zeros(())

        temporal, flicker = self._adjacent_terms(pred, target, frame_ids)

        total = (
            self.l1_weight * l1_weighted
            + self.perceptual_weight * perceptual
            + self.temporal_weight * temporal
            + self.flicker_weight * flicker
        )
        return {
            "total": total,
            "l1": l1_weighted,
            "l1_unweighted": l1_unweighted,
            "perceptual": perceptual,
            "temporal": temporal,
            "flicker": flicker,
        }

    def status_dict(self) -> dict:
        return {
            "l1_weight": self.l1_weight,
            "perceptual_weight": self.perceptual_weight,
            "temporal_weight": self.temporal_weight,
            "flicker_weight": self.flicker_weight,
            "face_weight": self.face_weight,
            "face_box": list(self.face_box),
            "face_feather": self.face_feather,
            "perceptual": None if self.perceptual is None else self.perceptual.status_dict(),
        }
