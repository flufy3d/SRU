"""Compact residual U-Net for B4.5 grey-model -> whale-girl translation.

Input  : 15 channels (5 grey-model RGB frames, centre frame in the middle)
Output : 3 channels RGB in [0, 1], same resolution

The model is deliberately small (target 5-10 M parameters) because the mapping
is narrow: the grey frame already supplies silhouette, facial landmarks and
shading; the network only has to replace appearance.  GroupNorm + SiLU keeps
the model stable at the small batch sizes used for overfitting.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["MidTeacherUNet", "ResidualBlock", "count_parameters"]


def _norm(channels: int, groups: int = 8) -> nn.GroupNorm:
    groups = max(1, min(int(groups), int(channels)))
    while channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class ResidualBlock(nn.Module):
    """Pre-norm residual block: GN -> SiLU -> 3x3 -> GN -> SiLU -> 3x3."""

    def __init__(self, in_channels: int, out_channels: int, groups: int = 8) -> None:
        super().__init__()
        self.norm1 = _norm(in_channels, groups)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm2 = _norm(out_channels, groups)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class MidTeacherUNet(nn.Module):
    """Residual U-Net with ``depth`` downsamples (3 or 4 typical).

    Channels are ``base * 2**level`` capped at ``base * 2**max_channels_level``
    so 4-level models do not explode in size.  Inputs whose spatial size is not
    divisible by ``2**depth`` are replicate-padded and cropped back.
    """

    def __init__(
        self,
        in_channels: int = 15,
        out_channels: int = 3,
        base: int = 48,
        depth: int = 3,
        blocks: int = 2,
        bottleneck_blocks: int = 1,
        max_level: int = 3,
        groups: int = 8,
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be >= 1")
        if blocks < 1 or bottleneck_blocks < 1:
            raise ValueError("blocks/bottleneck_blocks must be >= 1")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.base = int(base)
        self.depth = int(depth)
        self.blocks = int(blocks)
        self.bottleneck_blocks = int(bottleneck_blocks)
        self.max_level = int(max_level)

        def level_channels(level: int) -> int:
            return int(base) * (2 ** min(level, self.max_level))

        self.stem = nn.Conv2d(self.in_channels, level_channels(0), 3, padding=1)
        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        for level in range(self.depth):
            c_in = level_channels(level)
            c_out = level_channels(level)
            self.encoders.append(
                nn.ModuleList(
                    [ResidualBlock(c_in if i == 0 else c_out, c_out, groups) for i in range(blocks)]
                )
            )
            self.downs.append(nn.Conv2d(c_out, level_channels(level + 1), 3, stride=2, padding=1))

        bottleneck_channels = level_channels(self.depth)
        bottleneck_in = level_channels(self.depth)
        self.bottleneck = nn.ModuleList(
            [
                ResidualBlock(
                    bottleneck_in if i == 0 else bottleneck_channels,
                    bottleneck_channels,
                    groups,
                )
                for i in range(bottleneck_blocks)
            ]
        )

        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for level in reversed(range(self.depth)):
            c_skip = level_channels(level)
            c_out = level_channels(level)
            c_in = level_channels(level + 1)
            self.ups.append(nn.Conv2d(c_in, c_out, 3, padding=1))
            self.decoders.append(
                nn.ModuleList(
                    [
                        ResidualBlock(c_out + c_skip if i == 0 else c_out, c_out, groups)
                        for i in range(blocks)
                    ]
                )
            )

        self.head_norm = _norm(level_channels(0), groups)
        self.head = nn.Conv2d(level_channels(0), self.out_channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(f"expected input (B,{self.in_channels},H,W), got {tuple(x.shape)}")
        height, width = int(x.shape[-2]), int(x.shape[-1])
        multiple = 2 ** self.depth
        pad_h = (-height) % multiple
        pad_w = (-width) % multiple
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")

        h = self.stem(x)
        skips: list[torch.Tensor] = []
        for level in range(self.depth):
            for block in self.encoders[level]:
                h = block(h)
            skips.append(h)
            h = self.downs[level](h)

        for block in self.bottleneck:
            h = block(h)

        for position, level in enumerate(reversed(range(self.depth))):
            h = F.interpolate(h, scale_factor=2.0, mode="bilinear", align_corners=False)
            h = self.ups[position](h)
            h = torch.cat([h, skips[level]], dim=1)
            for block in self.decoders[position]:
                h = block(h)

        h = self.head(self.head_norm(h))
        out = torch.sigmoid(h)
        if pad_h or pad_w:
            out = out[..., :height, :width]
        return out

    def to_config(self) -> dict:
        return {
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "base": self.base,
            "depth": self.depth,
            "blocks": self.blocks,
            "bottleneck_blocks": self.bottleneck_blocks,
            "max_level": self.max_level,
        }


def count_parameters(module: nn.Module, trainable_only: bool = False) -> int:
    params = module.parameters()
    return int(sum(p.numel() for p in params if (p.requires_grad or not trainable_only)))
