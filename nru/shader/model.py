"""Conditional neural shader for Base Family v2 (skeleton, phase 1).

Contract: ``docs/spec/base_family_v1.md`` section 10.

    forward(base_buffers, residual_buffers, style_code, motion, camera)
      -> {rgb, alpha, part_alpha, optional layer_rgb/layer_alpha}

Design notes
------------
* The full-resolution path is deliberately 1x1 only: at 512x512 a 3x3 conv
  with 48 channels already costs ~85 MMAC per layer, so local mixing happens in
  a 1/8-resolution context branch whose result is bilinearly upsampled.
* Residual LDI layers are projected per layer at 1/4 resolution with a shared
  1x1 conv, alpha-composited back-to-front, then upsampled and added to the
  base feature.  This keeps K=4 affordable and keeps the layer order explicit.
* Style + motion (+ landmarks) produce one FiLM vector per block.  The
  per-character appearance adapter additionally modulates the decoder from the
  128-d style code and adds a small sampled neural texture, so both the shared
  backbone and the adapter are trained through the same loss.
* All spatial sizes are static for a given exported resolution.  The model
  raises on a resolution mismatch by default; this is intentional so an ONNX
  export cannot silently be used with another LOD.

The model does not composite over a background: ``rgb`` is the character
layer in straight alpha and sRGB, as required by the sample/asset contract.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import Conv1x1, Conv3x3, FiLM

__all__ = [
    "SHADER_VERSION",
    "ShaderModelConfig",
    "ConditionEncoder",
    "AppearanceAdapter",
    "NeuralShader",
    "count_parameters",
    "estimate_macs",
]

SHADER_VERSION = "shader-v1"


def _as_pair(value: int | Sequence[int]) -> tuple[int, int]:
    if isinstance(value, int):
        return int(value), int(value)
    if isinstance(value, Sequence) and len(value) == 2:
        return int(value[0]), int(value[1])
    raise ValueError(f"expected int or (H,W), got {value!r}")


@dataclass(frozen=True)
class ShaderModelConfig:
    """Configuration of the shared shader + per-character appearance adapter."""

    resolution: int | Sequence[int] = 512
    style_dim: int = 128
    motion_dim: int = 18
    landmark_dim: int = 478
    parts: int = 32
    part_embed_dim: int = 16
    # Full-resolution stem/detail width.
    base_channels: int = 16
    # Optional per-character base RGB from the 4096 UV texture (HiTem3D).
    # False keeps the original geometry-only stem and old checkpoints/ONNX
    # schema; True adds 3 channels to the stem input.
    base_rgb: bool = False
    # Low-resolution local-mixing branch.
    context_channels: int = 48
    context_scale: int = 8
    # Decoder width; also the width of the fused per-pixel feature.
    decoder_channels: int = 16
    # Residual LDI projection.
    residual_layers: int = 4
    residual_channels: int = 8
    residual_scale: int = 4
    residual_feature_dim: int = 4
    # Conditioning.
    cond_dim: int = 64
    cond_hidden: int = 64
    film_std: float = 0.02
    # Appearance adapter.
    adapter_latent: int = 32
    adapter_film_std: float = 0.05
    texture_channels: int = 16
    texture_size: int = 64
    # Outputs.
    part_alpha_scale: float = 1.0
    return_layers: bool = False
    # Depth normalization.  The shader uses fixed near/far, not per-frame
    # min-max, so ONNX is independent of the camera input.
    near: float = 0.1
    far: float = 2.0
    strict_resolution: bool = True

    def __post_init__(self) -> None:
        h, w = _as_pair(self.resolution)
        object.__setattr__(self, "resolution", (h, w))
        if not 0.0 < float(self.part_alpha_scale) <= 1.0:
            raise ValueError(
                f"part_alpha_scale must be in (0,1], got {self.part_alpha_scale}"
            )
        if int(self.parts) != 32:
            raise ValueError(f"parts-v1 requires 32 part ids, got {self.parts}")
        if int(self.part_embed_dim) != 16:
            raise ValueError(
                f"parts-v1 requires a 32x16 part embedding, got {self.part_embed_dim}"
            )
        if int(self.residual_layers) < 1:
            raise ValueError("residual_layers must be >= 1")
        if int(self.context_scale) < 1 or int(self.residual_scale) < 1:
            raise ValueError("context_scale and residual_scale must be >= 1")
        for name in ("style_dim", "motion_dim", "landmark_dim", "base_channels",
                     "context_channels", "decoder_channels", "residual_channels",
                     "cond_dim", "cond_hidden", "adapter_latent",
                     "texture_channels", "texture_size"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be >= 1")
        if not float(self.far) > float(self.near) > 0.0:
            raise ValueError(f"expected 0 < near < far, got {self.near}, {self.far}")

    @property
    def height(self) -> int:
        return int(self.resolution[0])

    @property
    def width(self) -> int:
        return int(self.resolution[1])

    @property
    def full_resolution(self) -> tuple[int, int]:
        return self.height, self.width

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any] | None) -> "ShaderModelConfig":
        cfg = dict(cfg or {})
        known = {field.name for field in fields(cls)}
        unknown = set(cfg) - known
        if unknown:
            raise ValueError(f"unknown shader model config keys: {sorted(unknown)}")
        return cls(**cfg)

    def to_config(self) -> dict[str, Any]:
        cfg = asdict(self)
        cfg["resolution"] = list(self.resolution)
        return cfg


class ConditionEncoder(nn.Module):
    """style(128) + motion(18) + landmarks(478*3) -> per-frame FiLM vector."""

    def __init__(
        self,
        style_dim: int,
        motion_dim: int,
        landmark_dim: int,
        cond_dim: int,
        hidden: int = 64,
    ) -> None:
        super().__init__()
        self.style_dim = int(style_dim)
        self.motion_dim = int(motion_dim)
        self.landmark_dim = int(landmark_dim)
        self.cond_dim = int(cond_dim)
        self.style_mlp = nn.Sequential(
            nn.Linear(self.style_dim, int(hidden)),
            nn.SiLU(),
            nn.Linear(int(hidden), self.cond_dim),
        )
        self.motion_mlp = nn.Sequential(
            nn.Linear(self.motion_dim, int(hidden)),
            nn.SiLU(),
            nn.Linear(int(hidden), self.cond_dim),
        )
        self.landmark_mlp = nn.Sequential(
            nn.Linear(self.landmark_dim * 3, int(hidden)),
            nn.SiLU(),
            nn.Linear(int(hidden), self.cond_dim),
        )
        # Gentle initial scale: the sum of three tanh branches should not
        # saturate FiLM at step 0.
        for module in (self.style_mlp[2], self.motion_mlp[2], self.landmark_mlp[2]):
            nn.init.normal_(module.weight, mean=0.0, std=0.05)
            nn.init.zeros_(module.bias)

    def forward(
        self,
        style: torch.Tensor,
        motion: torch.Tensor,
        landmark: torch.Tensor,
    ) -> torch.Tensor:
        if style.ndim != 2 or style.shape[1] != self.style_dim:
            raise ValueError(f"style must be (B,{self.style_dim}), got {tuple(style.shape)}")
        if motion.ndim != 2 or motion.shape[1] != self.motion_dim:
            raise ValueError(f"motion must be (B,{self.motion_dim}), got {tuple(motion.shape)}")
        if landmark.numel() != style.shape[0] * self.landmark_dim * 3:
            raise ValueError(
                f"landmark must hold (B,{self.landmark_dim},3) values, got {tuple(landmark.shape)}"
            )
        cond = (
            self.style_mlp(style)
            + self.motion_mlp(motion)
            + self.landmark_mlp(landmark.reshape(style.shape[0], -1))
        )
        return torch.tanh(cond)


class AppearanceAdapter(nn.Module):
    """Per-character appearance path (<= 0.5M params).

    Phase 1 stores the neural texture as a learned parameter in the training
    model.  At asset-build time it is written to ``neural_texture.npz`` next to
    ``style_code.npy`` (contract section 6); the runtime then binds it as a
    constant.  The adapter is intentionally small: the shared backbone carries
    the geometry/part reasoning, the adapter carries identity/appearance.
    """

    def __init__(
        self,
        style_dim: int,
        channels: int,
        latent: int = 32,
        film_std: float = 0.05,
        texture_channels: int = 16,
        texture_size: int = 64,
    ) -> None:
        super().__init__()
        self.style_dim = int(style_dim)
        self.channels = int(channels)
        self.texture_channels = int(texture_channels)
        self.texture_size = int(texture_size)
        self.style_latent = nn.Sequential(
            nn.Linear(self.style_dim, int(latent)),
            nn.Tanh(),
        )
        self.film = FiLM(int(latent), self.channels, std=float(film_std))
        self.texture = nn.Parameter(
            torch.randn(self.texture_channels, self.texture_size, self.texture_size)
            * 0.02
        )
        self.texture_proj = Conv1x1(self.texture_channels, self.channels)
        # Small but non-zero so the texture receives gradient from step 1.
        nn.init.normal_(self.texture_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.texture_proj.bias)

    def sample_texture(self, uv: torch.Tensor) -> torch.Tensor:
        """Bilinear sample of the neural texture with base UV in [0,1]."""
        batch = uv.shape[0]
        grid = uv.permute(0, 2, 3, 1) * 2.0 - 1.0
        table = self.texture.unsqueeze(0).expand(batch, -1, -1, -1)
        return F.grid_sample(
            table,
            grid.to(table.dtype),
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )

    def forward(self, features: torch.Tensor, uv: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        latent = self.style_latent(style.to(features.dtype))
        features = self.film(features, latent)
        texture = self.sample_texture(uv)
        return features + self.texture_proj(texture)


class NeuralShader(nn.Module):
    """Base buffers + residual LDI + style + motion -> character RGB/alpha."""

    def __init__(self, config: ShaderModelConfig | None = None, **overrides: Any) -> None:
        super().__init__()
        if config is None:
            config = ShaderModelConfig.from_config(overrides)
        elif overrides:
            raise ValueError("pass either config= or keyword overrides, not both")
        if not isinstance(config, ShaderModelConfig):
            raise TypeError(f"config must be ShaderModelConfig, got {type(config)!r}")
        self.config = config

        # --- inputs -----------------------------------------------------
        self.part_embedding = nn.Embedding(config.parts, config.part_embed_dim)
        nn.init.normal_(self.part_embedding.weight, mean=0.0, std=0.5)

        base_in = 1 + 3 + 2 + 1 + 1 + config.part_embed_dim
        if config.base_rgb:
            base_in += 3
        self.base_stem = Conv1x1(base_in, config.base_channels)
        self.base_detail = Conv1x1(config.base_channels, config.base_channels)

        # --- low-resolution local context -------------------------------
        self.context_in = Conv1x1(config.base_channels, config.context_channels)
        self.context_conv1 = Conv3x3(config.context_channels, config.context_channels)
        self.context_conv2 = Conv3x3(config.context_channels, config.context_channels)
        self.context_out = Conv1x1(config.context_channels, config.base_channels)
        self.film_context1 = FiLM(config.cond_dim, config.context_channels, std=config.film_std)
        self.film_context2 = FiLM(config.cond_dim, config.context_channels, std=config.film_std)

        # --- residual LDI projection ------------------------------------
        residual_in = 1 + 1 + 3 + 2 + config.part_embed_dim + config.residual_feature_dim
        self.residual_proj = Conv1x1(residual_in, config.residual_channels)
        self.residual_out = Conv1x1(config.residual_channels, config.decoder_channels)

        # --- per-pixel decoder ------------------------------------------
        fuse_in = 2 * config.base_channels + config.part_embed_dim
        self.fuse = Conv1x1(fuse_in, config.decoder_channels)
        self.film_fuse = FiLM(config.cond_dim, config.decoder_channels, std=config.film_std)
        self.decoder1 = Conv1x1(config.decoder_channels, config.decoder_channels)
        self.decoder2 = Conv1x1(config.decoder_channels, config.decoder_channels)
        self.film_decoder1 = FiLM(config.cond_dim, config.decoder_channels, std=config.film_std)
        self.film_decoder2 = FiLM(config.cond_dim, config.decoder_channels, std=config.film_std)

        self.rgba_head = Conv1x1(config.decoder_channels, 4)
        self.part_head = Conv1x1(config.decoder_channels, config.parts)
        self.layer_head = Conv1x1(config.residual_channels, 4)

        # --- conditioning / adapter -------------------------------------
        self.cond_encoder = ConditionEncoder(
            style_dim=config.style_dim,
            motion_dim=config.motion_dim,
            landmark_dim=config.landmark_dim,
            cond_dim=config.cond_dim,
            hidden=config.cond_hidden,
        )
        self.adapter = AppearanceAdapter(
            style_dim=config.style_dim,
            channels=config.decoder_channels,
            latent=config.adapter_latent,
            film_std=config.adapter_film_std,
            texture_channels=config.texture_channels,
            texture_size=config.texture_size,
        )

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any] | None) -> "NeuralShader":
        return cls(ShaderModelConfig.from_config(cfg))

    def to_config(self) -> dict[str, Any]:
        return self.config.to_config()

    # ------------------------------------------------------------------
    # Input handling
    # ------------------------------------------------------------------
    @property
    def resolution(self) -> tuple[int, int]:
        return self.config.full_resolution

    def _check_map(self, name: str, value: torch.Tensor, channels: int, batch: int, hw: tuple[int, int]) -> None:
        if value.ndim != 4:
            raise ValueError(f"{name} must be (B,C,H,W), got {tuple(value.shape)}")
        if value.shape[0] != batch or value.shape[1] != channels:
            raise ValueError(
                f"{name} must be ({batch},{channels},H,W), got {tuple(value.shape)}"
            )
        if tuple(value.shape[2:]) != hw:
            raise ValueError(f"{name} spatial size {tuple(value.shape[2:])} != {hw}")

    def _embed_part(self, part: torch.Tensor) -> torch.Tensor:
        if part.ndim == 4 and part.shape[1] == 1:
            part = part[:, 0]
        if part.ndim != 3:
            raise ValueError(f"part must be (B,1,H,W) or (B,H,W), got {tuple(part.shape)}")
        index = part.long().clamp(0, self.config.parts - 1)
        emb = self.part_embedding(index)  # (B,H,W,E)
        return emb.permute(0, 3, 1, 2).contiguous()

    @staticmethod
    def _stack_layers(value: torch.Tensor | Sequence[torch.Tensor], channels: int, name: str) -> torch.Tensor:
        if isinstance(value, (list, tuple)):
            if not value:
                raise ValueError(f"{name} list is empty")
            parts = []
            for item in value:
                if item.ndim == 3:
                    item = item.unsqueeze(0)
                if item.ndim != 4 or item.shape[1] != channels:
                    raise ValueError(f"{name} layer must be (1,{channels},H,W), got {tuple(item.shape)}")
                parts.append(item)
            value = torch.stack(parts, dim=1)
        elif not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} must be a tensor or a list of tensors")
        if value.ndim == 4:
            if value.shape[1] != channels:
                raise ValueError(f"{name} must have {channels} channels, got {tuple(value.shape)}")
            value = value.unsqueeze(1)
        if value.ndim != 5 or value.shape[2] != channels:
            raise ValueError(
                f"{name} must be (B,K,{channels},H,W), got {tuple(value.shape)}"
            )
        return value

    # ------------------------------------------------------------------
    # Residual LDI
    # ------------------------------------------------------------------
    def _fuse_residual(
        self,
        residual_buffers: Mapping[str, torch.Tensor | Sequence[torch.Tensor]],
        height: int,
        width: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(residual_buffers, Mapping):
            raise TypeError("residual_buffers must be a mapping")
        missing = {"depth", "alpha", "normal", "uv", "part"} - set(residual_buffers)
        if missing:
            raise ValueError(f"residual_buffers missing {sorted(missing)}")

        depth = self._stack_layers(residual_buffers["depth"], 1, "residual.depth").to(
            device=device, dtype=dtype
        )
        alpha = self._stack_layers(residual_buffers["alpha"], 1, "residual.alpha").to(
            device=device, dtype=dtype
        )
        normal = self._stack_layers(residual_buffers["normal"], 3, "residual.normal").to(
            device=device, dtype=dtype
        )
        uv = self._stack_layers(residual_buffers["uv"], 2, "residual.uv").to(
            device=device, dtype=dtype
        )
        part = self._stack_layers(residual_buffers["part"], 1, "residual.part").long().to(device=device)
        feature = residual_buffers.get("feature")
        if feature is None:
            feature = torch.zeros(
                alpha.shape[0],
                alpha.shape[1],
                self.config.residual_feature_dim,
                alpha.shape[-2],
                alpha.shape[-1],
                device=alpha.device,
                dtype=dtype,
            )
        else:
            feature = self._stack_layers(
                feature, self.config.residual_feature_dim, "residual.feature"
            ).to(device=device, dtype=dtype)

        layers = alpha.shape[1]
        if layers != self.config.residual_layers:
            raise ValueError(
                f"expected K={self.config.residual_layers} residual layers, got {layers}"
            )
        if any(t.shape[0] != alpha.shape[0] for t in (depth, alpha, normal, uv, part, feature)):
            raise ValueError("residual tensors disagree on batch size")
        if any(tuple(t.shape[-2:]) != (height, width) for t in (depth, alpha, normal, uv, part, feature)):
            raise ValueError(
                f"residual tensors must be {(height, width)}, got "
                f"{tuple(alpha.shape[-2:])}"
            )

        scale = int(self.config.residual_scale)
        # Nearest decimation is valid for part ids and cheap for the rest.  The
        # low-res projection then smooths local detail; the full-resolution
        # detail comes from the base buffers.
        depth = depth[..., ::scale, ::scale]
        alpha = alpha[..., ::scale, ::scale].clamp(0.0, 1.0)
        normal = F.normalize(normal[..., ::scale, ::scale], p=2, dim=2, eps=1e-6)
        uv = uv[..., ::scale, ::scale]
        part = part[..., ::scale, ::scale]
        feature = feature[..., ::scale, ::scale]

        batch, layers, _, low_h, low_w = alpha.shape
        transmittance = torch.ones(batch, 1, low_h, low_w, device=alpha.device, dtype=dtype)
        accum = torch.zeros(
            batch, self.config.residual_channels, low_h, low_w, device=alpha.device, dtype=dtype
        )
        layer_features: list[torch.Tensor] = []
        for index in range(layers):
            a = alpha[:, index]
            emb = self._embed_part(part[:, index])
            inp = torch.cat(
                [
                    a,
                    depth[:, index] / float(self.config.far),
                    normal[:, index],
                    uv[:, index],
                    emb,
                    feature[:, index],
                ],
                dim=1,
            )
            layer_feature = F.silu(self.residual_proj(inp))
            layer_features.append(layer_feature)
            weight = a * transmittance
            accum = accum + layer_feature * weight
            transmittance = transmittance * (1.0 - a)

        # Alpha-weighted average (not premultiplied), so an empty LDI still
        # contributes exactly zero.
        accum = accum / (1.0 - transmittance).clamp_min(1e-3)
        return accum, torch.stack(layer_features, dim=1)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(
        self,
        base_buffers: Mapping[str, torch.Tensor],
        residual_buffers: Mapping[str, torch.Tensor | Sequence[torch.Tensor]],
        style_code: torch.Tensor,
        motion: torch.Tensor,
        camera: Mapping[str, Any] | None = None,
        return_layers: bool | None = None,
    ) -> dict[str, torch.Tensor]:
        if not isinstance(base_buffers, Mapping):
            raise TypeError("base_buffers must be a mapping")
        missing = {"depth", "normal", "uv", "part", "alpha", "visibility"} - set(base_buffers)
        if missing:
            raise ValueError(f"base_buffers missing {sorted(missing)}")

        depth = base_buffers["depth"]
        normal = base_buffers["normal"]
        uv = base_buffers["uv"]
        part = base_buffers["part"]
        base_alpha = base_buffers["alpha"]
        visibility = base_buffers["visibility"]
        landmark = base_buffers.get("landmark")
        base_rgb = base_buffers.get("rgb") if self.config.base_rgb else None

        if depth.ndim != 4:
            raise ValueError(f"base.depth must be (B,1,H,W), got {tuple(depth.shape)}")
        batch, _, height, width = depth.shape
        if self.config.strict_resolution and (height, width) != self.resolution:
            raise ValueError(
                f"fixed resolution {self.resolution}, got {(height, width)}; "
                "export/instantiate a model for this LOD"
            )
        if height < int(self.config.context_scale) or width < int(self.config.context_scale):
            raise ValueError(
                f"resolution {(height, width)} is smaller than context_scale="
                f"{self.config.context_scale}"
            )
        hw = (height, width)
        self._check_map("base.depth", depth, 1, batch, hw)
        self._check_map("base.normal", normal, 3, batch, hw)
        self._check_map("base.uv", uv, 2, batch, hw)
        self._check_map("base.alpha", base_alpha, 1, batch, hw)
        self._check_map("base.visibility", visibility, 1, batch, hw)
        if self.config.base_rgb:
            if base_rgb is None:
                raise ValueError(
                    "model.base_rgb=true but base_buffers['rgb'] is missing; "
                    "control.npz must provide rgb (T,3,512,512)"
                )
            self._check_map("base.rgb", base_rgb, 3, batch, hw)
        if part.ndim == 4:
            self._check_map("base.part", part, 1, batch, hw)
        elif part.ndim != 3 or tuple(part.shape) != (batch, height, width):
            raise ValueError(
                f"base.part must be (B,1,H,W) or (B,H,W), got {tuple(part.shape)}"
            )

        tensor = self.base_stem.weight
        dtype = tensor.dtype
        device = tensor.device
        depth = depth.to(device=device, dtype=dtype)
        normal = normal.to(device=device, dtype=dtype)
        uv = uv.to(device=device, dtype=dtype)
        base_alpha = base_alpha.to(device=device, dtype=dtype)
        visibility = visibility.to(device=device, dtype=dtype)
        if base_rgb is not None:
            if base_rgb.dtype == torch.uint8:
                base_rgb = base_rgb.float() / 255.0
            base_rgb = base_rgb.to(device=device, dtype=dtype).clamp(0.0, 1.0)
        part = part.to(device=device)
        style_code = style_code.to(device=device, dtype=dtype)
        motion = motion.to(device=device, dtype=dtype)
        if style_code.ndim != 2 or style_code.shape[0] != batch:
            raise ValueError(f"style_code must be ({batch},style_dim), got {tuple(style_code.shape)}")
        if motion.ndim != 2 or motion.shape[0] != batch:
            raise ValueError(f"motion must be ({batch},motion_dim), got {tuple(motion.shape)}")
        if landmark is None:
            landmark = torch.zeros(
                batch,
                self.config.landmark_dim,
                3,
                device=device,
                dtype=dtype,
            )
        else:
            landmark = landmark.to(device=device, dtype=dtype)
            if landmark.ndim == 3:
                if tuple(landmark.shape[:2]) != (batch, self.config.landmark_dim):
                    raise ValueError(
                        f"landmark must be ({batch},{self.config.landmark_dim},3), "
                        f"got {tuple(landmark.shape)}"
                    )
            elif landmark.ndim == 2:
                if tuple(landmark.shape) != (batch, self.config.landmark_dim * 3):
                    raise ValueError(f"bad flattened landmark shape {tuple(landmark.shape)}")
            else:
                raise ValueError(f"bad landmark shape {tuple(landmark.shape)}")

        # Phase-1 camera is fixed; the argument is accepted for API parity and
        # future parallax.  Only near/far are used, from the model config, so
        # the ONNX graph is independent of camera tensors.
        if camera is not None and not isinstance(camera, Mapping):
            raise TypeError("camera must be a mapping or None")

        cond = self.cond_encoder(style_code, motion, landmark)

        # --- full-resolution base path ---------------------------------
        part_embedding = self._embed_part(part)
        stem_parts = []
        if base_rgb is not None:
            stem_parts.append(base_rgb)
        stem_parts.extend(
            [
                (depth / float(self.config.far)).clamp(0.0, 1.0),
                F.normalize(normal, p=2, dim=1, eps=1e-6),
                uv,
                base_alpha.clamp(0.0, 1.0),
                visibility.clamp(0.0, 1.0),
                part_embedding,
            ]
        )
        base_in = torch.cat(stem_parts, dim=1)
        features = F.silu(self.base_stem(base_in))
        detail = F.silu(self.base_detail(features))

        # --- low-resolution context branch -----------------------------
        scale = int(self.config.context_scale)
        context = F.avg_pool2d(features, kernel_size=scale, stride=scale, ceil_mode=True)
        context = F.silu(self.context_in(context))
        context = F.silu(self.context_conv1(context))
        context = self.film_context1(context, cond)
        context = F.silu(self.context_conv2(context))
        context = self.film_context2(context, cond)
        context = F.silu(self.context_out(context))
        context = F.interpolate(
            context, size=(height, width), mode="bilinear", align_corners=False
        )

        # --- residual LDI ----------------------------------------------
        residual, layer_features = self._fuse_residual(
            residual_buffers, height, width, dtype, device
        )
        residual = F.silu(self.residual_out(residual))
        residual = F.interpolate(
            residual, size=(height, width), mode="bilinear", align_corners=False
        )

        # --- fuse + decode ---------------------------------------------
        fused = torch.cat([detail, context, part_embedding], dim=1)
        fused = F.silu(self.film_fuse(self.fuse(fused), cond))
        fused = fused + residual

        decoded = F.silu(self.film_decoder1(self.decoder1(fused), cond))
        decoded = F.silu(self.film_decoder2(self.decoder2(decoded), cond))
        decoded = self.adapter(decoded, uv, style_code)

        rgba = torch.sigmoid(self.rgba_head(decoded))
        rgb = rgba[:, :3]
        alpha = rgba[:, 3:4]

        part_scale = float(self.config.part_alpha_scale)
        if part_scale == 1.0:
            part_logits = self.part_head(decoded)
        else:
            # ``scale_factor`` keeps the graph static under tracing (a Python
            # ``round(height * scale)`` becomes a symbolic tensor in trace).
            part_input = F.interpolate(
                decoded,
                scale_factor=part_scale,
                mode="bilinear",
                align_corners=False,
                recompute_scale_factor=False,
            )
            part_logits = self.part_head(part_input)
        part_alpha = torch.sigmoid(part_logits)

        out: dict[str, torch.Tensor] = {
            "rgb": rgb,
            "alpha": alpha,
            "part_alpha": part_alpha,
        }

        want_layers = self.config.return_layers if return_layers is None else bool(return_layers)
        if want_layers:
            batch_layers, layers, channels, low_h, low_w = layer_features.shape
            flat = layer_features.reshape(batch_layers * layers, channels, low_h, low_w)
            layer_rgba = torch.sigmoid(self.layer_head(flat))
            layer_rgba = layer_rgba.reshape(batch_layers, layers, 4, low_h, low_w)
            layer_rgb = F.interpolate(
                layer_rgba[:, :, :3].reshape(batch_layers * layers, 3, low_h, low_w),
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            ).reshape(batch_layers, layers, 3, height, width)
            layer_alpha = F.interpolate(
                layer_rgba[:, :, 3:4].reshape(batch_layers * layers, 1, low_h, low_w),
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            ).reshape(batch_layers, layers, 1, height, width)
            out["layer_rgb"] = layer_rgb
            out["layer_alpha"] = layer_alpha
        return out

    # ------------------------------------------------------------------
    # Accounting
    # ------------------------------------------------------------------
    def count_parameters(self, detail: bool = False) -> int | dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        adapter = sum(p.numel() for p in self.adapter.parameters())
        backbone = total - adapter
        if not detail:
            return total
        groups: dict[str, int] = {
            "total": total,
            "backbone": backbone,
            "adapter": adapter,
            "part_embedding": sum(p.numel() for p in self.part_embedding.parameters()),
            "conditioning": sum(p.numel() for p in self.cond_encoder.parameters()),
            "base": sum(p.numel() for p in self.base_stem.parameters())
            + sum(p.numel() for p in self.base_detail.parameters()),
            "context": sum(p.numel() for p in self.context_in.parameters())
            + sum(p.numel() for p in self.context_conv1.parameters())
            + sum(p.numel() for p in self.context_conv2.parameters())
            + sum(p.numel() for p in self.context_out.parameters()),
            "residual": sum(p.numel() for p in self.residual_proj.parameters())
            + sum(p.numel() for p in self.residual_out.parameters()),
            "decoder": sum(p.numel() for p in self.fuse.parameters())
            + sum(p.numel() for p in self.decoder1.parameters())
            + sum(p.numel() for p in self.decoder2.parameters()),
            "heads": sum(p.numel() for p in self.rgba_head.parameters())
            + sum(p.numel() for p in self.part_head.parameters())
            + sum(p.numel() for p in self.layer_head.parameters()),
            "film": sum(p.numel() for p in self.film_context1.parameters())
            + sum(p.numel() for p in self.film_context2.parameters())
            + sum(p.numel() for p in self.film_fuse.parameters())
            + sum(p.numel() for p in self.film_decoder1.parameters())
            + sum(p.numel() for p in self.film_decoder2.parameters()),
            "adapter_texture": self.adapter.texture.numel(),
            "trainable": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }
        return groups

    def estimate_macs(
        self,
        resolution: int | Sequence[int] | None = None,
        part_alpha_scale: float | None = None,
        detail: bool = False,
    ) -> float | dict[str, float]:
        """Analytical multiply-accumulate count for one frame.

        Per-pixel 1x1/3x3 conv MACs, bilinear sampling (4 taps per output
        channel) and FiLM/conditioning projections are included.  Embedding
        gathers and element-wise adds are not MACs.  The result is checked
        against ``torch.utils.flop_counter`` in the report.
        """
        cfg = self.config
        height, width = _as_pair(resolution) if resolution is not None else self.resolution
        scale = cfg.part_alpha_scale if part_alpha_scale is None else float(part_alpha_scale)
        if not 0.0 < scale <= 1.0:
            raise ValueError(f"part_alpha_scale must be in (0,1], got {scale}")
        px = float(height * width)
        ctx_px = float(
            math.ceil(height / cfg.context_scale) * math.ceil(width / cfg.context_scale)
        )
        res_px = float(
            math.ceil(height / cfg.residual_scale) * math.ceil(width / cfg.residual_scale)
        )
        base, ctx, dec = cfg.base_channels, cfg.context_channels, cfg.decoder_channels
        res = cfg.residual_channels
        residual_in = 1 + 1 + 3 + 2 + cfg.part_embed_dim + cfg.residual_feature_dim

        macs: dict[str, float] = {}
        stem_in = 1 + 3 + 2 + 1 + 1 + cfg.part_embed_dim + (3 if cfg.base_rgb else 0)
        macs["base_stem"] = stem_in * base * px
        macs["base_detail"] = base * base * px
        macs["context"] = (
            base * px  # average pool reads
            + base * ctx * ctx_px
            + 2.0 * ctx * ctx * 9.0 * ctx_px
            + ctx * base * ctx_px
            + 4.0 * base * px  # bilinear upsample
        )
        macs["residual"] = (
            cfg.residual_layers * residual_in * res * res_px
            + 3.0 * cfg.residual_layers * res * res_px  # alpha composite
            + res * dec * res_px
            + 4.0 * dec * px  # bilinear upsample
        )
        macs["fuse"] = (2 * base + cfg.part_embed_dim) * dec * px
        macs["decoder"] = 2.0 * dec * dec * px
        macs["heads"] = dec * 4 * px + dec * cfg.parts * px * (scale * scale)
        if scale < 1.0:
            macs["heads"] += dec * px  # area/bilinear downsample read
        macs["adapter"] = (
            4.0 * cfg.texture_channels * px  # bilinear texture fetch
            + cfg.texture_channels * dec * px
        )
        film_blocks = 2 * ctx + 2 * ctx + dec + dec + dec
        macs["conditioning"] = (
            cfg.style_dim * cfg.cond_hidden
            + cfg.cond_hidden * cfg.cond_dim
            + cfg.motion_dim * cfg.cond_hidden
            + cfg.cond_hidden * cfg.cond_dim
            + cfg.landmark_dim * 3 * cfg.cond_hidden
            + cfg.cond_hidden * cfg.cond_dim
            + 2 * cfg.cond_dim * film_blocks
            + cfg.style_dim * cfg.adapter_latent
            + cfg.adapter_latent * 2 * dec
        )
        if cfg.return_layers:
            macs["layer_head"] = cfg.residual_layers * res * 4 * res_px + 4.0 * 4 * cfg.residual_layers * px
        total = float(sum(macs.values()))
        macs["total"] = total
        if detail:
            return macs
        return total

    def gmacs_per_frame(
        self,
        resolution: int | Sequence[int] | None = None,
        part_alpha_scale: float | None = None,
    ) -> float:
        return float(self.estimate_macs(resolution, part_alpha_scale)) / 1e9


# ---------------------------------------------------------------------------
# Module-level helpers (stable import surface for tests/report scripts)
# ---------------------------------------------------------------------------


def count_parameters(module: nn.Module, detail: bool = False):
    if isinstance(module, NeuralShader):
        return module.count_parameters(detail=detail)
    total = sum(p.numel() for p in module.parameters())
    if not detail:
        return total
    return {"total": total, "trainable": sum(p.numel() for p in module.parameters() if p.requires_grad)}


def estimate_macs(module: nn.Module, resolution: int | Sequence[int] | None = None, part_alpha_scale: float | None = None) -> float:
    if not isinstance(module, NeuralShader):
        raise TypeError(f"estimate_macs expects NeuralShader, got {type(module)!r}")
    return float(module.estimate_macs(resolution, part_alpha_scale))
