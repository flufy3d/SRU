"""W2 model: ImageNet backbone -> 15 supervised Motion State dims (+ 3 camera zeros).

Architecture
------------
``resnet18`` (or ``mobilenet_v3_small``) backbone, then three small heads:

* ``pose``  -> 3 dims (head yaw/pitch/roll), ``tanh`` (range [-1, 1]);
* ``expr``  -> 12 dims (blink, gaze, brow, mouth), per-dim activation:
  ``sigmoid`` for the [0, 1] dims and ``tanh`` for gaze;
* ``blink`` -> 2 auxiliary logits for BCE (computed from the expression head's
  raw blink outputs, no extra parameters beyond a linear probe on the feature).

The final 18D tensor appends three exact zeros for the camera dims, matching the
W1 baseline and the fixed-camera H3 domain.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from nru.motion import NUM_DIMS

__all__ = [
    "LabelRegressor",
    "RegressionLoss",
    "build_model",
    "DEFAULT_DIM_WEIGHTS",
]

# Motion State order:
# 0 yaw, 1 pitch, 2 roll,
# 3 blink_l, 4 blink_r, 5 gaze_x, 6 gaze_y,
# 7 brow_raise, 8 brow_furrow,
# 9 mouth_open, 10 smile, 11 frown, 12 o, 13 u, 14 close,
# 15..17 camera.
DEFAULT_DIM_WEIGHTS: tuple[float, ...] = (
    2.0, 2.0, 2.0,          # head pose
    1.5, 1.5,               # blink
    1.0, 1.0,               # gaze
    0.5, 0.5,               # brow
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0,  # mouth
    0.0, 0.0, 0.0,          # camera (not supervised)
)


def _resnet18(pretrained: bool) -> tuple[nn.Module, int]:
    from torchvision.models import ResNet18_Weights, resnet18

    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Identity()
    return model, 512


def _mobilenet_v3_small(pretrained: bool) -> tuple[nn.Module, int]:
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    model.classifier = nn.Identity()
    return model, 576


_BACKBONES = {
    "resnet18": _resnet18,
    "mobilenet_v3_small": _mobilenet_v3_small,
}


class LabelRegressor(nn.Module):
    """Image ``(B, 3, H, W)`` -> 18D Motion State (camera dims exactly zero)."""

    def __init__(
        self,
        backbone: str = "resnet18",
        pretrained: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if backbone not in _BACKBONES:
            raise ValueError(f"unknown backbone {backbone!r}; choose from {sorted(_BACKBONES)}")
        self.backbone_name = backbone
        self.backbone, feature_dim = _BACKBONES[backbone](bool(pretrained))
        self.dropout = nn.Dropout(float(dropout)) if dropout and dropout > 0 else nn.Identity()
        self.pose_head = nn.Linear(feature_dim, 3)
        self.expr_head = nn.Linear(feature_dim, 12)
        # Dedicated 2-way logits keep the BCE numerically independent of the
        # tanh/sigmoid bounded expression output.
        self.blink_head = nn.Linear(feature_dim, 2)

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.backbone(image)
        if features.ndim > 2:
            features = F.adaptive_avg_pool2d(features, 1).flatten(1)
        features = self.dropout(features)

        pose = torch.tanh(self.pose_head(features))
        expr_raw = self.expr_head(features)
        expr = torch.empty_like(expr_raw)
        expr[:, 0:2] = torch.sigmoid(expr_raw[:, 0:2])  # blink l/r
        expr[:, 2:4] = torch.tanh(expr_raw[:, 2:4])  # gaze x/y
        expr[:, 4:12] = torch.sigmoid(expr_raw[:, 4:12])  # brow + mouth
        camera = pose.new_zeros((image.shape[0], 3))
        motion = torch.cat([pose, expr, camera], dim=1)
        return {
            "motion": motion,
            "pose": pose,
            "expr": expr,
            "blink_logits": self.blink_head(features),
        }


class RegressionLoss(nn.Module):
    """Masked MSE on the 15 predicted dims + BCE on blink.

    ``head_mask`` is ``(B, 3)``; yaw/pitch are masked out on frames whose
    camera orbit makes the image-space head pose ambiguous.  Expression dims are
    always supervised.
    """

    def __init__(
        self,
        dim_weights: Any = DEFAULT_DIM_WEIGHTS,
        blink_weight: float = 0.1,
    ) -> None:
        super().__init__()
        weights = torch.tensor(list(dim_weights), dtype=torch.float32)
        if weights.numel() != NUM_DIMS:
            raise ValueError(f"dim_weights must have {NUM_DIMS} entries, got {weights.numel()}")
        if float(weights[3:15].sum()) <= 0:
            raise ValueError("expression dim weights must be positive")
        self.register_buffer("dim_weights", weights)
        self.blink_weight = float(blink_weight)

    def forward(
        self,
        output: dict[str, torch.Tensor],
        target: torch.Tensor,
        head_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        pred = output["motion"]
        weights = self.dim_weights.to(device=pred.device, dtype=pred.dtype)
        head_mask = head_mask.to(device=pred.device, dtype=pred.dtype)
        if head_mask.shape != (pred.shape[0], 3):
            raise ValueError(f"head_mask must be (B,3), got {tuple(head_mask.shape)}")

        pose_err = (pred[:, :3] - target[:, :3]) ** 2 * head_mask * weights[:3]
        pose_loss = pose_err.sum() / head_mask.sum().clamp_min(1.0)

        expr_err = (pred[:, 3:15] - target[:, 3:15]) ** 2 * weights[3:15]
        expr_loss = expr_err.sum() / (pred.shape[0] * 12.0)

        blink_target = target[:, 3:5].clamp(0.0, 1.0)
        blink_loss = F.binary_cross_entropy_with_logits(output["blink_logits"], blink_target)

        total = pose_loss + expr_loss + self.blink_weight * blink_loss
        return {
            "loss": total,
            "pose": pose_loss.detach(),
            "expr": expr_loss.detach(),
            "blink": blink_loss.detach(),
        }


def build_model(config: dict[str, Any] | None = None) -> LabelRegressor:
    config = dict(config or {})
    return LabelRegressor(
        backbone=str(config.get("backbone", "resnet18")),
        pretrained=bool(config.get("pretrained", True)),
        dropout=float(config.get("dropout", 0.1)),
    )
