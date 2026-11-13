"""Losses for the conditional neural shader (phase 1, no GAN).

Terms
-----
* masked MSE + L1 in sRGB, weighted by coverage and by part class
  (body/face/eye/mouth/hair/accessory);
* VGG16 perceptual L1/MSE on the character over black, at a configurable
  working resolution (default 128; weights are the torchvision ImageNet ones);
* temporal consistency between consecutive frames (smooth L1 on RGB + alpha,
  weighted by the overlap of the two predicted alphas);
* alpha BCE against the coverage mask and part BCE against the 32 soft part
  masks.

The part BCE normalises per sample by the number of active part classes, so
the 31 mostly-empty classes do not dominate the term.  No adversarial loss.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "ShaderLossWeights",
    "ShaderLoss",
    "VGGPerceptual",
    "build_part_weight_table",
    "masked_rgb_loss",
    "alpha_bce",
    "part_alpha_bce",
    "temporal_consistency",
]


@dataclass(frozen=True)
class ShaderLossWeights:
    mse: float = 1.0
    l1: float = 0.5
    alpha_bce: float = 0.1
    part_bce: float = 0.2
    perceptual: float = 0.0
    temporal: float = 0.0
    # Part weights (parts-v1 ids; see build_part_weight_table).
    body_weight: float = 1.0
    face_weight: float = 2.0
    eye_weight: float = 3.0
    mouth_weight: float = 3.0
    hair_weight: float = 1.5
    accessory_weight: float = 1.2
    # VGG.
    perceptual_size: int = 128
    perceptual_layer_weights: Sequence[float] = (1.0, 1.0, 1.0)
    # Temporal smooth-L1 beta.
    temporal_beta: float = 0.01

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any] | None) -> "ShaderLossWeights":
        cfg = dict(cfg or {})
        allowed = {
            "mse", "l1", "alpha_bce", "part_bce", "perceptual", "temporal",
            "body_weight", "face_weight", "eye_weight", "mouth_weight",
            "hair_weight", "accessory_weight", "perceptual_size",
            "perceptual_layer_weights", "temporal_beta",
        }
        unknown = set(cfg) - allowed
        if unknown:
            raise ValueError(f"unknown shader loss keys: {sorted(unknown)}")
        if "perceptual_layer_weights" in cfg:
            cfg["perceptual_layer_weights"] = tuple(float(v) for v in cfg["perceptual_layer_weights"])
        return cls(**cfg)


def build_part_weight_table(
    *,
    body_weight: float = 1.0,
    face_weight: float = 2.0,
    eye_weight: float = 3.0,
    mouth_weight: float = 3.0,
    hair_weight: float = 1.5,
    accessory_weight: float = 1.2,
) -> torch.Tensor:
    """32-entry weight table indexed by parts-v1 id."""
    table = torch.ones(32, dtype=torch.float32)
    table[1] = float(body_weight)
    table[2] = float(face_weight)  # face_skin
    table[[10, 11]] = float(face_weight)  # brows
    table[[6, 7, 8, 9]] = float(eye_weight)  # eye white/iris L/R
    table[[12, 13, 14]] = float(mouth_weight)  # mouth inner/teeth/tongue
    table[15:21] = float(hair_weight)  # hair back/front/side/tail
    table[[23, 24, 25, 26, 27]] = float(accessory_weight)
    # Part 3 scalp / ears / background keep 1.0.
    return table


def _weighted_mean(values: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    weight = weight.to(device=values.device, dtype=values.dtype)
    while weight.ndim < values.ndim:
        weight = weight.unsqueeze(1)
    denom = weight.expand_as(values).sum().clamp_min(1e-8)
    return (values * weight).sum() / denom


def masked_rgb_loss(
    rgb: torch.Tensor,
    target_rgb: torch.Tensor,
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Coverage/part-weighted MSE and L1, normalised per RGB channel."""
    if rgb.shape != target_rgb.shape:
        raise ValueError(f"rgb/target shape mismatch: {tuple(rgb.shape)} vs {tuple(target_rgb.shape)}")
    diff = rgb - target_rgb
    # ``weight`` is (B,1,H,W); divide by 3 channels so the scale matches a
    # per-pixel mean rather than a sum over RGB.
    mse = _weighted_mean(diff * diff, weight) / 3.0
    l1 = _weighted_mean(diff.abs(), weight) / 3.0
    return mse, l1


def alpha_bce(alpha: torch.Tensor, target_alpha: torch.Tensor) -> torch.Tensor:
    if alpha.shape != target_alpha.shape:
        raise ValueError(f"alpha/target shape mismatch: {tuple(alpha.shape)} vs {tuple(target_alpha.shape)}")
    return F.binary_cross_entropy(
        alpha.clamp(1e-6, 1.0 - 1e-6), target_alpha.clamp(0.0, 1.0)
    )


def part_alpha_bce(part_alpha: torch.Tensor, target_masks: torch.Tensor) -> torch.Tensor:
    """Per-sample, per-active-class BCE for the 32 part channels."""
    if target_masks.shape[1] != part_alpha.shape[1]:
        raise ValueError(
            f"part mask channels {target_masks.shape[1]} != {part_alpha.shape[1]}"
        )
    if target_masks.shape[-2:] != part_alpha.shape[-2:]:
        target_masks = F.interpolate(
            target_masks, size=part_alpha.shape[-2:], mode="bilinear", align_corners=False
        )
    bce = F.binary_cross_entropy(
        part_alpha.clamp(1e-6, 1.0 - 1e-6),
        target_masks.clamp(0.0, 1.0),
        reduction="none",
    )
    active = (target_masks > 0.01).to(bce.dtype).mean(dim=(2, 3))  # (B,32)
    per_sample = (bce.mean(dim=(2, 3)) * active).sum(dim=1) / active.sum(dim=1).clamp_min(1.0)
    return per_sample.mean()


def temporal_consistency(
    out: Mapping[str, torch.Tensor],
    out_next: Mapping[str, torch.Tensor],
    beta: float = 0.01,
) -> torch.Tensor:
    """Smooth-L1 between predicted consecutive frames, weighted by overlap."""
    rgb = out["rgb"]
    rgb_next = out_next["rgb"]
    alpha = out["alpha"]
    alpha_next = out_next["alpha"]
    if rgb.shape != rgb_next.shape or alpha.shape != alpha_next.shape:
        raise ValueError("temporal predictions disagree on shape")
    weight = (alpha * alpha_next).clamp(0.0, 1.0)
    rgb_term = _weighted_mean(
        F.smooth_l1_loss(rgb, rgb_next, beta=float(beta), reduction="none"), weight
    ) / 3.0
    alpha_term = _weighted_mean(
        F.smooth_l1_loss(alpha, alpha_next, beta=float(beta), reduction="none"), weight
    )
    return rgb_term + alpha_term


class VGGPerceptual(nn.Module):
    """Frozen VGG16 feature loss (ImageNet weights by default).

    The network is an auxiliary training loss only; it is not exported with the
    shader and is not part of the shader parameter/MAC budget.
    """

    def __init__(
        self,
        weights: str | None = "imagenet",
        layers: Sequence[str] = ("relu1_2", "relu2_2", "relu3_3"),
        layer_weights: Sequence[float] = (1.0, 1.0, 1.0),
        size: int = 128,
    ) -> None:
        super().__init__()
        import torchvision

        weight_enum = None
        if weights in ("imagenet", "imagenet1k", "v1"):
            weight_enum = torchvision.models.VGG16_Weights.IMAGENET1K_V1
        elif weights in (None, "none", "random", "scratch"):
            weight_enum = None
        else:
            raise ValueError(f"unknown VGG weights {weights!r}")
        vgg = torchvision.models.vgg16(weights=weight_enum).features
        # torchvision VGG16 features:
        # 0 conv1_1, 1 relu, 2 conv1_2, 3 relu, 4 pool,
        # 5 conv2_1, 6 relu, 7 conv2_2, 8 relu, 9 pool,
        # 10 conv3_1, 11 relu, 12 conv3_2, 13 relu, 14 conv3_3, 15 relu
        ends = {"relu1_2": 4, "relu2_2": 9, "relu3_3": 16}
        try:
            end = max(int(ends[name]) for name in layers)
        except KeyError as exc:
            raise ValueError(f"unsupported VGG layer {exc}") from exc
        self.features = vgg[:end]
        self.features.eval()
        for parameter in self.features.parameters():
            parameter.requires_grad_(False)
        self.layers = tuple(str(name) for name in layers)
        self.layer_ends = tuple(int(ends[name]) for name in self.layers)
        self.layer_weights = tuple(float(v) for v in layer_weights)
        if len(self.layer_weights) != len(self.layers):
            raise ValueError("layer_weights must match layers")
        self.size = int(size)
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False
        )

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.shape != target.shape:
            raise ValueError("perceptual inputs must have the same shape")
        if pred.shape[-2:] != (self.size, self.size):
            pred = F.interpolate(
                pred, size=(self.size, self.size), mode="bilinear", align_corners=False
            )
            target = F.interpolate(
                target, size=(self.size, self.size), mode="bilinear", align_corners=False
            )
        pred = (pred - self.mean) / self.std
        target = (target - self.mean) / self.std
        loss = pred.new_zeros(())
        prev = 0
        for end, weight in zip(self.layer_ends, self.layer_weights):
            pred_feat = self.features[prev:end](pred if prev == 0 else pred_feat)
            with torch.no_grad():
                target_feat = self.features[prev:end](target if prev == 0 else target_feat)
            loss = loss + float(weight) * F.mse_loss(pred_feat, target_feat)
            prev = end
        return loss


class ShaderLoss(nn.Module):
    """Full phase-1 shader objective."""

    def __init__(
        self,
        weights: ShaderLossWeights | None = None,
        *,
        part_weight_table: torch.Tensor | None = None,
        perceptual: VGGPerceptual | None = None,
    ) -> None:
        super().__init__()
        self.weights = weights or ShaderLossWeights()
        if part_weight_table is None:
            part_weight_table = build_part_weight_table(
                body_weight=self.weights.body_weight,
                face_weight=self.weights.face_weight,
                eye_weight=self.weights.eye_weight,
                mouth_weight=self.weights.mouth_weight,
                hair_weight=self.weights.hair_weight,
                accessory_weight=self.weights.accessory_weight,
            )
        self.register_buffer("part_weights", part_weight_table.float(), persistent=False)
        self.perceptual = perceptual

    def part_weight_map(self, part: torch.Tensor) -> torch.Tensor:
        if part.ndim == 4 and part.shape[1] == 1:
            part = part[:, 0]
        index = part.long().clamp(0, 31)
        return self.part_weights.to(part.device)[index].unsqueeze(1)

    def forward(
        self,
        out: Mapping[str, torch.Tensor],
        target: Mapping[str, torch.Tensor],
        *,
        out_next: Mapping[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        w = self.weights
        if "rgb" not in out or "alpha" not in out or "part_alpha" not in out:
            raise ValueError("model output must contain rgb/alpha/part_alpha")
        target_rgb = target["rgb"]
        target_alpha = target.get("alpha", target.get("mask"))
        if target_alpha is None:
            raise ValueError("target must contain alpha or mask")
        mask = target.get("mask", target_alpha)
        part = target.get("part")
        if part is None:
            weight = mask.clamp(0.0, 1.0)
        else:
            weight = mask.clamp(0.0, 1.0) * self.part_weight_map(part)

        mse, l1 = masked_rgb_loss(out["rgb"], target_rgb, weight)
        loss = w.mse * mse + w.l1 * l1
        parts: dict[str, float] = {
            "mse": float(mse.detach()),
            "l1": float(l1.detach()),
            "alpha_bce": 0.0,
            "part_bce": 0.0,
            "perceptual": 0.0,
            "temporal": 0.0,
        }

        if w.alpha_bce > 0.0:
            ab = alpha_bce(out["alpha"], target_alpha)
            loss = loss + w.alpha_bce * ab
            parts["alpha_bce"] = float(ab.detach())

        if w.part_bce > 0.0:
            if "part_masks" not in target:
                raise ValueError("part_bce requires target['part_masks']")
            pb = part_alpha_bce(out["part_alpha"], target["part_masks"])
            loss = loss + w.part_bce * pb
            parts["part_bce"] = float(pb.detach())

        if w.perceptual > 0.0:
            if self.perceptual is None:
                raise ValueError("perceptual weight is set but no VGGPerceptual was supplied")
            pred_char = out["rgb"] * out["alpha"]
            target_char = target_rgb * target_alpha
            pc = self.perceptual(pred_char, target_char)
            loss = loss + w.perceptual * pc
            parts["perceptual"] = float(pc.detach())

        if w.temporal > 0.0:
            if out_next is None:
                raise ValueError("temporal weight is set but out_next is None")
            tc = temporal_consistency(out, out_next, beta=w.temporal_beta)
            loss = loss + w.temporal * tc
            parts["temporal"] = float(tc.detach())

        parts["loss"] = float(loss.detach())
        parts["weight_mean"] = float(weight.mean().detach())
        return loss, parts
