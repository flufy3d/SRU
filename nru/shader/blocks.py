"""Small, ONNX-friendly building blocks for the conditional neural shader.

Deliberately restricted to the ops allowed by ``docs/spec/base_family_v1.md``
section 10: 1x1 / 3x3 convolutions, FiLM, bilinear sampling, part embedding.
No attention, no BatchNorm, no data-dependent control flow.

Everything here is a plain ``nn.Module`` so the ONNX export wrapper only has to
flatten the dict inputs; the graph itself is static for a fixed resolution.
"""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["Conv1x1", "Conv3x3", "FiLM", "film_init_"]


def _init_conv(conv: nn.Conv2d) -> nn.Conv2d:
    nn.init.kaiming_normal_(conv.weight, mode="fan_in", nonlinearity="relu")
    if conv.bias is not None:
        nn.init.zeros_(conv.bias)
    return conv


def Conv1x1(in_channels: int, out_channels: int, bias: bool = True) -> nn.Conv2d:
    """A 1x1 convolution (per-pixel linear map)."""
    return _init_conv(nn.Conv2d(int(in_channels), int(out_channels), 1, bias=bias))


def Conv3x3(in_channels: int, out_channels: int, bias: bool = True) -> nn.Conv2d:
    """A 3x3 convolution with ``padding=1`` (stride 1, same size)."""
    return _init_conv(
        nn.Conv2d(int(in_channels), int(out_channels), 3, padding=1, bias=bias)
    )


def film_init_(linear: nn.Linear, std: float) -> None:
    """Small random FiLM projection.

    A zero-initialised FiLM would make style/motion conditioning a no-op at
    step 0, which hides broken conditioning paths.  A small random projection
    keeps the initial modulation weak (~few percent) but testable and
    trainable.
    """
    nn.init.normal_(linear.weight, mean=0.0, std=float(std))
    nn.init.zeros_(linear.bias)


class FiLM(nn.Module):
    """Feature-wise linear modulation from a per-frame conditioning vector.

    ``feat = feat * (1 + gamma) + beta`` with ``[gamma, beta] = Linear(cond)``.
    The projection is per frame, so its cost is negligible compared with the
    per-pixel convolutional path.
    """

    def __init__(self, cond_dim: int, channels: int, std: float = 0.02) -> None:
        super().__init__()
        self.cond_dim = int(cond_dim)
        self.channels = int(channels)
        self.to_scale_bias = nn.Linear(self.cond_dim, 2 * self.channels)
        film_init_(self.to_scale_bias, std)

    def forward(self, features: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        if features.ndim != 4:
            raise ValueError(f"FiLM expects (B,C,H,W), got {tuple(features.shape)}")
        if cond.ndim != 2 or cond.shape[1] != self.cond_dim:
            raise ValueError(
                f"FiLM expects cond (B,{self.cond_dim}), got {tuple(cond.shape)}"
            )
        scale_bias = self.to_scale_bias(cond.to(features.dtype))
        gamma, beta = scale_bias.chunk(2, dim=1)
        return features * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
