"""Conditional neural shader data adapters (phase 1).

``DummyShaderDataset`` is the smoke/integration fallback.  ``NpzShaderDataset``
is a schema-tolerant per-frame loader, and ``BaseFamilyShaderDataset`` wraps the
main-agent ``BaseFamilyDataset`` (clip-level ``control.npz`` / ``residual.npz``
/ ``part_masks``) once agents A/B/D deliver real buffers.
"""

from __future__ import annotations

import math
import zipfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

__all__ = [
    "BaseFamilyShaderDataset",
    "DummyShaderDataset",
    "NpzShaderDataset",
    "collate_shader_batch",
    "control7_to_motion",
    "make_dummy_sample",
    "normalise_base_rgb",
    "stack_residual_layers",
]


def _parse_resolution(value: int | Sequence[int]) -> tuple[int, int]:
    if isinstance(value, int):
        return int(value), int(value)
    if isinstance(value, Sequence) and len(value) == 2:
        return int(value[0]), int(value[1])
    raise ValueError(f"bad resolution {value!r}")


def control7_to_motion(control7: torch.Tensor, motion_dim: int = 18) -> torch.Tensor:
    """Pad the validated phase-1 7D control into the 18D legacy motion vector.

    The shader keeps the 18D interface (``base_family_v1.md`` section 3.3) but
    phase 1 only supervises the first seven dims.  Padding with zeros is the
    documented fallback; the runtime clamps or ignores unsupported dims.
    """
    if not isinstance(control7, torch.Tensor):
        control7 = torch.as_tensor(control7, dtype=torch.float32)
    if control7.shape[-1] != 7:
        raise ValueError(f"control7 must end in 7, got {tuple(control7.shape)}")
    if int(motion_dim) < 7:
        raise ValueError(f"motion_dim must be >= 7, got {motion_dim}")
    out = control7.new_zeros(*control7.shape[:-1], int(motion_dim))
    out[..., :7] = control7
    return out


def stack_residual_layers(layers: Sequence[Mapping[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Stack the sample-v1 ``residual.layers`` list into batched LDI tensors.

    Each layer is ``{depth, alpha, normal, uv, part, feature}`` with shapes
    ``(C,H,W)`` or ``(1,C,H,W)``.  The returned dict matches what
    :class:`~nru.shader.model.NeuralShader` expects: ``(B,K,C,H,W)`` per field
    (``B=1`` for a single frame).
    """
    if not layers:
        raise ValueError("residual.layers is empty")
    keys = ("depth", "alpha", "normal", "uv", "part", "feature")
    out: dict[str, torch.Tensor] = {}
    for key in keys:
        if key == "feature" and any(key not in layer for layer in layers):
            # Optional field: omit it entirely; the model substitutes zeros.
            continue
        values = []
        for index, layer in enumerate(layers):
            if key not in layer:
                raise ValueError(f"residual layer {index} missing {key}")
            value = layer[key]
            if value.ndim == 3:
                value = value.unsqueeze(0)
            if value.ndim != 4:
                raise ValueError(f"residual.{key}[{index}] must be (C,H,W), got {tuple(value.shape)}")
            values.append(value)
        if values:
            out[key] = torch.stack(values, dim=1)
    return out


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def _smoothstep(edge0: float, edge1: float, x: torch.Tensor) -> torch.Tensor:
    # edge0 < edge1; clamp to [0,1] then 3t^2 - 2t^3.
    t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _ellipse(xx: torch.Tensor, yy: torch.Tensor, cx: float, cy: float, rx: float, ry: float) -> torch.Tensor:
    return ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2


def _color_from_style(style: torch.Tensor, index: int, lo: float, hi: float) -> float:
    value = float(torch.tanh(style[index]))
    return lo + (hi - lo) * (0.5 + 0.5 * value)


def normalise_base_rgb(rgb: torch.Tensor) -> torch.Tensor:
    """Normalise base RGB to float32 ``[0,1]`` (uint8 0/255 or float)."""
    if rgb.ndim != 3 or rgb.shape[0] != 3:
        raise ValueError(f"base rgb must be (3,H,W), got {tuple(rgb.shape)}")
    tensor = rgb.float()
    if float(tensor.max()) > 1.5:
        tensor = tensor / 255.0
    return tensor.clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Synthetic sample
# ---------------------------------------------------------------------------


def make_dummy_sample(
    index: int,
    *,
    resolution: int | Sequence[int] = 256,
    seed: int = 0,
    frames_per_clip: int = 32,
    num_clips: int = 4,
    style_dim: int = 128,
    motion_dim: int = 18,
    landmark_dim: int = 478,
    residual_layers: int = 4,
    residual_feature_dim: int = 4,
) -> dict[str, Any]:
    """Build one deterministic synthetic frame (and its successor).

    The target is a fixed procedural function of style, control, part id and
    the residual hair masks.  It is intentionally smooth and low-frequency so
    a 100-500 step smoke run has a clear downward loss trend; it is *not* a
    learned teacher and says nothing about final appearance quality.
    """
    height, width = _parse_resolution(resolution)
    clip = int(index) // int(frames_per_clip)
    frame = int(index) % int(frames_per_clip)
    clip_seed = int(seed) * 1_000_003 + clip * 7919 + 17

    ys = (torch.arange(height, dtype=torch.float32) + 0.5) / float(height)
    xs = (torch.arange(width, dtype=torch.float32) + 0.5) / float(width)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")

    # Per-clip style code.  Only the first six dims carry the synthetic
    # identity; the rest is small noise so shape/range checks see 128 dims.
    style_gen = torch.Generator().manual_seed(clip_seed)
    style = torch.randn(style_dim, generator=style_gen) * 0.05
    palette = torch.tensor(
        [
            torch.rand(1, generator=style_gen).item() * 2.0 - 1.0,  # skin
            torch.rand(1, generator=style_gen).item() * 2.0 - 1.0,
            torch.rand(1, generator=style_gen).item() * 2.0 - 1.0,
            torch.rand(1, generator=style_gen).item() * 2.0 - 1.0,  # hair
            torch.rand(1, generator=style_gen).item() * 2.0 - 1.0,  # eyes
            torch.rand(1, generator=style_gen).item() * 2.0 - 1.0,  # mouth
        ]
    )
    style[:6] = palette

    def control(frame_index: int) -> torch.Tensor:
        phase = 2.0 * math.pi * float(frame_index % 48) / 48.0
        blink_l = max(0.0, math.sin(phase * 1.7 + 0.3)) ** 8
        blink_r = max(0.0, math.sin(phase * 1.7 + 2.1)) ** 8
        values = [
            0.65 * math.sin(phase),
            0.35 * math.sin(phase * 0.7 + 0.4),
            0.25 * math.sin(phase * 1.3 + 0.2),
            blink_l,
            blink_r,
            0.5 + 0.5 * math.sin(phase * 0.9),
            0.5 + 0.5 * math.sin(phase * 0.5 + 1.0),
        ]
        return torch.tensor(values, dtype=torch.float32)

    def make_frame(frame_index: int) -> dict[str, Any]:
        ctrl = control(frame_index)
        yaw, pitch, roll, blink_l, blink_r, mouth_open, smile = [float(v) for v in ctrl]

        # A head-like ellipse, slightly narrower at the chin.
        dx = (xx - 0.5) / 0.31
        dy = (yy - 0.50) / 0.37
        r2 = dx * dx + dy * dy
        r = torch.sqrt(r2.clamp_min(1e-8))
        coverage = _smoothstep(1.03, 0.94, r).clamp(0.0, 1.0)

        depth = 0.85 + 0.15 * torch.sqrt((1.0 - r2).clamp_min(0.0))
        depth = torch.where(coverage > 0.0, depth, torch.zeros_like(depth))
        nx = dx * 0.8
        ny = dy * 0.8
        nz = torch.sqrt((1.0 - 0.64 * r2).clamp_min(0.04))
        normal = torch.stack([nx, ny, nz], dim=0)
        normal = torch.nn.functional.normalize(normal, p=2, dim=0, eps=1e-6)
        normal = normal * coverage.unsqueeze(0)
        uv = torch.stack([xx, yy], dim=0) * coverage.unsqueeze(0)

        part = torch.zeros(height, width, dtype=torch.long)
        part = torch.where(coverage > 0.5, torch.full_like(part, 2), part)  # face_skin

        # Eyes: viewer-left is character-right (parts 8/9), viewer-right 6/7.
        eye_r2 = _ellipse(xx, yy, 0.405, 0.435, 0.062, 0.038)
        eye_l2 = _ellipse(xx, yy, 0.595, 0.435, 0.062, 0.038)
        eye_mask_r = (eye_r2 < 1.0) & (coverage > 0.5)
        eye_mask_l = (eye_l2 < 1.0) & (coverage > 0.5)
        part = torch.where(eye_mask_r, torch.full_like(part, 8), part)
        part = torch.where(eye_mask_l, torch.full_like(part, 6), part)
        iris_r = (eye_r2 < 0.20) & (coverage > 0.5)
        iris_l = (eye_l2 < 0.20) & (coverage > 0.5)
        part = torch.where(iris_r, torch.full_like(part, 9), part)
        part = torch.where(iris_l, torch.full_like(part, 7), part)

        # Brows and mouth.
        brow_r = (torch.abs(yy - 0.375) < 0.012) & (torch.abs(xx - 0.405) < 0.075) & (coverage > 0.5)
        brow_l = (torch.abs(yy - 0.375) < 0.012) & (torch.abs(xx - 0.595) < 0.075) & (coverage > 0.5)
        part = torch.where(brow_r, torch.full_like(part, 11), part)
        part = torch.where(brow_l, torch.full_like(part, 10), part)
        mouth_r2 = _ellipse(xx, yy, 0.5, 0.665, 0.085, 0.045)
        mouth_mask = (mouth_r2 < 1.0) & (coverage > 0.5)
        part = torch.where(mouth_mask, torch.full_like(part, 12), part)
        teeth = mouth_mask & (torch.abs(yy - 0.650) < 0.012) & (mouth_open > 0.45)
        part = torch.where(teeth, torch.full_like(part, 13), part)
        tongue = mouth_mask & (yy > 0.675) & (mouth_open > 0.55)
        part = torch.where(tongue, torch.full_like(part, 14), part)

        # Residual hair/headband layers.  Each layer has its own alpha and part
        # id; layer order is back-to-front, matching residual-v1.
        hair_back = _smoothstep(0.92, 1.02, r) * _smoothstep(0.10, 0.24, 1.0 - yy)
        hair_back = torch.where(yy < 0.66, hair_back, hair_back * 0.25)
        fringe = _smoothstep(0.10, 0.21, 1.0 - yy) * _smoothstep(0.90, 1.00, r)
        fringe = torch.clamp(fringe, 0.0, 1.0)
        side = _smoothstep(0.20, 0.31, torch.abs(xx - 0.5)) * (
            1.0 - _smoothstep(0.34, 0.48, torch.abs(yy - 0.47))
        )
        side = side * coverage
        band = _smoothstep(
            0.035, 0.060, torch.abs(yy - 0.315 - 0.01 * torch.sin(6.0 * xx))
        )
        band = (1.0 - band) * _smoothstep(0.74, 0.82, r) * (r < 1.02).float()
        layer_alphas = [hair_back, fringe, side, band]
        layer_parts = [15, 16, 17, 23]
        layer_colors = [
            torch.tensor(
                [
                    _color_from_style(style, 3, 0.10, 0.55),
                    _color_from_style(style, 0, 0.10, 0.45),
                    _color_from_style(style, 1, 0.10, 0.40),
                ]
            ),
            torch.tensor(
                [
                    _color_from_style(style, 3, 0.15, 0.65),
                    _color_from_style(style, 0, 0.15, 0.55),
                    _color_from_style(style, 1, 0.15, 0.50),
                ]
            ),
            torch.tensor(
                [
                    _color_from_style(style, 3, 0.08, 0.45),
                    _color_from_style(style, 0, 0.08, 0.40),
                    _color_from_style(style, 1, 0.08, 0.38),
                ]
            ),
            torch.tensor([0.75, 0.80, 0.90]),
        ]
        layer_colors = [c.clamp(0.0, 1.0) for c in layer_colors]

        layer_alphas = [a.clamp(0.0, 0.9) for a in layer_alphas]
        res_depth = []
        res_alpha = []
        res_normal = []
        res_uv = []
        res_part = []
        res_feature = []
        layer_gen = torch.Generator().manual_seed(clip_seed + frame_index * 101 + 3)
        for layer_index, (a, pid) in enumerate(zip(layer_alphas, layer_parts)):
            a = a * coverage
            res_alpha.append(a.unsqueeze(0))
            # Hair sits slightly in front of the base surface.
            d = torch.where(a > 0.01, depth + 0.008 * float(layer_index + 1), torch.zeros_like(depth))
            res_depth.append(d.unsqueeze(0))
            n = normal + 0.15 * torch.randn(3, height, width, generator=layer_gen)
            n = torch.nn.functional.normalize(n, p=2, dim=0, eps=1e-6) * (a > 0.01).float()
            res_normal.append(n)
            res_uv.append(uv)
            p = torch.where(a > 0.02, torch.full_like(part, int(pid)), torch.zeros_like(part))
            res_part.append(p.unsqueeze(0))
            f = torch.stack(
                [
                    torch.sin(11.0 * xx + 0.7 * layer_index) * a,
                    torch.cos(9.0 * yy + 1.3 * layer_index) * a,
                    torch.sin(7.0 * (xx + yy) + 0.2 * layer_index) * a,
                    torch.cos(13.0 * (xx - yy) + 0.5 * layer_index) * a,
                ],
                dim=0,
            )[: int(residual_feature_dim)]
            if f.shape[0] < int(residual_feature_dim):
                pad = torch.zeros(
                    int(residual_feature_dim) - f.shape[0], height, width
                )
                f = torch.cat([f, pad], dim=0)
            res_feature.append(f)

        base_rgb = torch.stack(
            [
                torch.full((height, width), _color_from_style(style, 0, 0.52, 0.78)),
                torch.full((height, width), _color_from_style(style, 1, 0.36, 0.62)),
                torch.full((height, width), _color_from_style(style, 2, 0.30, 0.58)),
            ],
            dim=0,
        )
        shade = 0.72 + 0.22 * nz + 0.05 * torch.sin(9.0 * xx + style[0]) + 0.05 * torch.cos(9.0 * yy + style[1])
        shade = shade + 0.06 * yaw * (xx - 0.5) * 2.0 + 0.04 * pitch * (yy - 0.5) * 2.0
        rgb = base_rgb * shade.unsqueeze(0)

        eye_white = torch.tensor([0.92, 0.92, 0.94]).view(3, 1, 1) * shade.unsqueeze(0)
        iris_color = torch.stack(
            [
                torch.full((height, width), _color_from_style(style, 4, 0.08, 0.45)),
                torch.full((height, width), _color_from_style(style, 4, 0.18, 0.60)),
                torch.full((height, width), _color_from_style(style, 4, 0.25, 0.75)),
            ],
            dim=0,
        )
        mouth_color = torch.stack(
            [
                torch.full((height, width), _color_from_style(style, 5, 0.22, 0.62)),
                torch.full((height, width), 0.05 + 0.10 * mouth_open),
                torch.full((height, width), 0.06 + 0.08 * mouth_open),
            ],
            dim=0,
        )
        brow_color = torch.tensor([0.18, 0.13, 0.10]).view(3, 1, 1) * shade.unsqueeze(0)
        teeth_color = torch.tensor([0.92, 0.90, 0.82]).view(3, 1, 1) * shade.unsqueeze(0)
        tongue_color = torch.tensor([0.72, 0.28, 0.30]).view(3, 1, 1) * shade.unsqueeze(0)

        rgb = torch.where((part == 6).unsqueeze(0) | (part == 8).unsqueeze(0), eye_white, rgb)
        rgb = torch.where((part == 7).unsqueeze(0) | (part == 9).unsqueeze(0), iris_color, rgb)
        rgb = torch.where((part == 10).unsqueeze(0) | (part == 11).unsqueeze(0), brow_color, rgb)
        rgb = torch.where((part == 12).unsqueeze(0), mouth_color, rgb)
        rgb = torch.where((part == 13).unsqueeze(0), teeth_color, rgb)
        rgb = torch.where((part == 14).unsqueeze(0), tongue_color, rgb)

        # Eyelid blend (blink) and smile tint, both smooth scalar controls.
        eye_r_region = (part == 8).unsqueeze(0) | (part == 9).unsqueeze(0)
        eye_l_region = (part == 6).unsqueeze(0) | (part == 7).unsqueeze(0)
        skin = base_rgb * shade.unsqueeze(0)
        rgb = torch.where(eye_r_region, rgb * (1.0 - blink_r) + skin * blink_r, rgb)
        rgb = torch.where(eye_l_region, rgb * (1.0 - blink_l) + skin * blink_l, rgb)
        smile_tint = torch.tensor([0.08, 0.0, 0.0]).view(3, 1, 1) * smile
        rgb = torch.where((part == 12).unsqueeze(0), rgb + smile_tint, rgb)

        # Composite hair layers over the base (back-to-front alpha over).
        hair_alpha = torch.zeros(height, width)
        hair_rgb = torch.zeros(3, height, width)
        hair_part = torch.zeros(height, width, dtype=torch.long)
        max_alpha = torch.zeros(height, width)
        for a, color, pid in zip(layer_alphas, layer_colors, layer_parts):
            a = a * coverage
            hair_rgb = hair_rgb * (1.0 - a).unsqueeze(0) + color.view(3, 1, 1) * a.unsqueeze(0)
            hair_alpha = hair_alpha + a * (1.0 - hair_alpha)
            update = a > max_alpha
            hair_part = torch.where(update, torch.full_like(hair_part, int(pid)), hair_part)
            max_alpha = torch.maximum(max_alpha, a)

        target_rgb = rgb * (1.0 - hair_alpha).unsqueeze(0) + hair_rgb
        target_alpha = (1.0 - (1.0 - coverage) * (1.0 - hair_alpha)).clamp(0.0, 1.0)
        target_part = torch.where(max_alpha > 0.12, hair_part, part)
        target_part = torch.where(target_alpha > 0.02, target_part, torch.zeros_like(target_part))

        part_masks = torch.zeros(32, height, width)
        for pid in range(32):
            part_masks[pid] = torch.where(target_part == pid, target_alpha, torch.zeros_like(target_alpha))
        part_masks[0] = 1.0 - target_alpha

        # Landmarks: deterministic points around the face oval + brow/mouth
        # anchors, padded to landmark_dim.  Values are image-space x,y and
        # depth in metres, matching the geometry-buffer convention.
        lm = torch.zeros(landmark_dim, 3)
        count = min(landmark_dim, 64)
        angles = torch.linspace(0.0, 2.0 * math.pi, count + 1)[:-1]
        lm[:count, 0] = 0.5 + 0.31 * torch.cos(angles)
        lm[:count, 1] = 0.50 + 0.37 * torch.sin(angles)
        lm[:count, 2] = 0.90
        if landmark_dim > 64:
            angles2 = torch.linspace(0.0, 2.0 * math.pi, landmark_dim - 64 + 1)[:-1]
            lm[64:, 0] = 0.5 + 0.10 * torch.cos(angles2)
            lm[64:, 1] = 0.45 + 0.18 * torch.sin(angles2)
            lm[64:, 2] = 0.92

        motion = torch.zeros(motion_dim)
        motion[:7] = ctrl

        return {
            "base": {
                "depth": depth.unsqueeze(0),
                "normal": normal,
                "uv": uv,
                "part": part.unsqueeze(0),
                "alpha": coverage.unsqueeze(0),
                "visibility": (coverage > 0.5).float().unsqueeze(0),
                "landmark": lm,
            },
            "residual": {
                "depth": torch.stack(res_depth, dim=0),
                "alpha": torch.stack(res_alpha, dim=0),
                "normal": torch.stack(res_normal, dim=0),
                "uv": torch.stack(res_uv, dim=0),
                "part": torch.stack(res_part, dim=0),
                "feature": torch.stack(res_feature, dim=0),
            },
            "style_code": style,
            "motion": motion,
            "control7": ctrl,
            "target": {
                "rgb": target_rgb.clamp(0.0, 1.0),
                "alpha": target_alpha.unsqueeze(0),
                "part_masks": part_masks,
                "part": target_part.unsqueeze(0),
                "mask": target_alpha.unsqueeze(0),
            },
        }

    frame_t = make_frame(frame)
    frame_next = make_frame((frame + 1) % max(1, int(frames_per_clip)))
    frame_t["next"] = frame_next
    return frame_t


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------


class DummyShaderDataset(Dataset):
    """Deterministic synthetic shader frames with (t, t+1) pairs."""

    def __init__(
        self,
        *,
        resolution: int | Sequence[int] = 256,
        num_clips: int = 4,
        frames_per_clip: int = 32,
        seed: int = 0,
        style_dim: int = 128,
        motion_dim: int = 18,
        landmark_dim: int = 478,
        residual_layers: int = 4,
        residual_feature_dim: int = 4,
        limit: int | None = None,
    ) -> None:
        self.resolution = _parse_resolution(resolution)
        self.num_clips = int(num_clips)
        self.frames_per_clip = int(frames_per_clip)
        self.seed = int(seed)
        self.style_dim = int(style_dim)
        self.motion_dim = int(motion_dim)
        self.landmark_dim = int(landmark_dim)
        self.residual_layers = int(residual_layers)
        self.residual_feature_dim = int(residual_feature_dim)
        length = self.num_clips * self.frames_per_clip
        if limit is not None:
            length = min(length, int(limit))
        self.length = max(1, length)
        if self.frames_per_clip < 2:
            raise ValueError("frames_per_clip must be >= 2 for temporal pairs")

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> dict[str, Any]:
        index = int(index) % self.length
        return make_dummy_sample(
            index,
            resolution=self.resolution,
            seed=self.seed,
            frames_per_clip=self.frames_per_clip,
            num_clips=self.num_clips,
            style_dim=self.style_dim,
            motion_dim=self.motion_dim,
            landmark_dim=self.landmark_dim,
            residual_layers=self.residual_layers,
            residual_feature_dim=self.residual_feature_dim,
        )


def _npz_get(npz: Mapping[str, np.ndarray], *names: str) -> np.ndarray | None:
    for name in names:
        if name in npz:
            return npz[name]
    return None


def _to_tensor(value: np.ndarray | torch.Tensor | None, dtype: torch.dtype | None = None) -> torch.Tensor | None:
    if value is None:
        return None
    tensor = value if isinstance(value, torch.Tensor) else torch.from_numpy(np.asarray(value))
    if dtype is not None:
        tensor = tensor.to(dtype)
    return tensor


class NpzShaderDataset(Dataset):
    """Integration stub for real per-frame ``.npz`` buffers.

    Expected flat keys (aliases in parentheses)::

        base_depth (depth), base_normal (normal), base_uv (uv),
        base_part (part), base_alpha (alpha), base_visibility (visibility),
        landmark
        residual_depth, residual_alpha, residual_normal, residual_uv,
        residual_part, residual_feature        # (K,C,H,W) or (K,H,W)
        style_code (style), motion (control7)   # 7D control is padded to 18
        target_rgb (image), target_alpha (mask), target_part_masks (part_masks),
        target_part (part)
        clip_id, frame_index (optional, used for temporal pairs)

    The file may live under ``<root>/<split>/``; ``split=None`` reads all
    files.  This is intentionally schema-tolerant until agent A freezes the
    real buffer writer.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        split: str | None = None,
        motion_dim: int = 18,
        style_dim: int = 128,
        landmark_dim: int = 478,
        limit: int | None = None,
    ) -> None:
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(self.root)
        search_root = self.root / split if split and (self.root / split).is_dir() else self.root
        self.files = sorted(search_root.rglob("*.npz"))
        if limit is not None:
            self.files = self.files[: int(limit)]
        if not self.files:
            raise FileNotFoundError(f"no .npz frames under {search_root}")
        self.motion_dim = int(motion_dim)
        self.style_dim = int(style_dim)
        self.landmark_dim = int(landmark_dim)
        self._meta: dict[int, tuple[str, int]] = {}
        for i, path in enumerate(self.files):
            with np.load(path, allow_pickle=False) as npz:
                clip_value = _npz_get(npz, "clip_id", "clip")
                clip = str(clip_value) if clip_value is not None else path.parent.name
                frame_value = _npz_get(npz, "frame_index", "frame")
                frame = int(frame_value) if frame_value is not None else 0
            self._meta[i] = (clip, frame)

    def __len__(self) -> int:
        return len(self.files)

    def _next_index(self, index: int) -> int:
        clip, _ = self._meta[index]
        for offset in range(1, len(self.files)):
            candidate = index + offset
            if candidate >= len(self.files):
                break
            if self._meta[candidate][0] != clip:
                break
            return candidate
        return index

    def _load(self, index: int) -> dict[str, Any]:
        with np.load(self.files[index], allow_pickle=False) as npz:
            def get(*names: str) -> np.ndarray | None:
                return _npz_get(npz, *names)

            base = {
                "depth": _to_tensor(get("base_depth", "depth"), torch.float32),
                "normal": _to_tensor(get("base_normal", "normal"), torch.float32),
                "uv": _to_tensor(get("base_uv", "uv"), torch.float32),
                "part": _to_tensor(get("base_part", "part"), torch.long),
                "alpha": _to_tensor(get("base_alpha", "alpha"), torch.float32),
                "visibility": _to_tensor(get("base_visibility", "visibility"), torch.float32),
                "landmark": _to_tensor(get("landmark"), torch.float32),
            }
            base_rgb = _to_tensor(get("base_rgb", "rgb"), torch.float32)
            if base_rgb is not None:
                base["rgb"] = normalise_base_rgb(base_rgb)
            residual = {
                "depth": _to_tensor(get("residual_depth", "res_depth"), torch.float32),
                "alpha": _to_tensor(get("residual_alpha", "res_alpha"), torch.float32),
                "normal": _to_tensor(get("residual_normal", "res_normal"), torch.float32),
                "uv": _to_tensor(get("residual_uv", "res_uv"), torch.float32),
                "part": _to_tensor(get("residual_part", "res_part"), torch.long),
                "feature": _to_tensor(get("residual_feature", "res_feature"), torch.float32),
            }
            style = _to_tensor(get("style_code", "style"), torch.float32)
            motion = _to_tensor(get("motion", "control7"), torch.float32)
            if style is None:
                style = torch.zeros(self.style_dim)
            else:
                style = style.reshape(-1)
                if style.numel() < self.style_dim:
                    style = torch.cat(
                        [style, torch.zeros(self.style_dim - style.numel())]
                    )
            if motion is None:
                motion = torch.zeros(self.motion_dim)
            if motion.numel() < self.motion_dim:
                motion = torch.cat([motion.reshape(-1), torch.zeros(self.motion_dim - motion.numel())])
            target = {
                "rgb": _to_tensor(get("target_rgb", "image"), torch.float32),
                "alpha": _to_tensor(get("target_alpha", "mask"), torch.float32),
                "part_masks": _to_tensor(get("target_part_masks", "part_masks"), torch.float32),
                "part": _to_tensor(get("target_part", "part_id"), torch.long),
                "mask": _to_tensor(get("target_alpha", "mask"), torch.float32),
            }
            if any(v is None for v in base.values()):
                missing = [k for k, v in base.items() if v is None and k != "landmark"]
                if missing:
                    raise ValueError(f"{self.files[index]}: base buffers missing {missing}")
            if any(v is None for v in residual.values()):
                missing = [k for k, v in residual.items() if v is None]
                raise ValueError(f"{self.files[index]}: residual buffers missing {missing}")
            if target["rgb"] is None or target["alpha"] is None or target["part_masks"] is None:
                raise ValueError(f"{self.files[index]}: target rgb/alpha/part_masks are missing")
            if base["landmark"] is None:
                base["landmark"] = torch.zeros(self.landmark_dim, 3)
            return {
                "base": base,
                "residual": residual,
                "style_code": style.reshape(-1)[: self.style_dim],
                "motion": motion.reshape(-1)[: self.motion_dim],
                "control7": motion.reshape(-1)[:7],
                "target": target,
            }

    def __getitem__(self, index: int) -> dict[str, Any]:
        index = int(index)
        frame = self._load(index)
        frame["next"] = self._load(self._next_index(index))
        return frame


class _ResidualFrameReader:
    """Read one frame from a per-clip ``residual.npz`` without loading 3 GB.

    B writes uncompressed ``.npy`` members (``ZIP_STORED``), so a frame can be
    read by seeking to ``header_end + frame_index * frame_bytes``.  This keeps
    real M2 training/validation from materialising the whole clip.
    """

    KEYS = ("depth", "alpha", "normal", "uv", "part", "feature")
    REQUIRED = ("depth", "alpha", "normal", "uv", "part")

    def __init__(self, path: str | Path, *, expected_frames: int) -> None:
        self.path = Path(path)
        self.expected_frames = int(expected_frames)
        self._zip = zipfile.ZipFile(self.path)
        self.meta: dict[str, tuple[zipfile.ZipInfo, tuple[int, ...], Any, int, int]] = {}
        self.errors: list[str] = []
        names = set(self._zip.namelist())
        missing = [key for key in self.REQUIRED if f"{key}.npy" not in names]
        if missing:
            self.errors.append(f"missing keys {missing}")
        for key in self.KEYS:
            member = f"{key}.npy"
            if member not in names:
                continue
            info = self._zip.getinfo(member)
            if info.compress_type != zipfile.ZIP_STORED:
                self.errors.append(
                    f"{key}.npy is compressed (type {info.compress_type}); "
                    "per-frame LDI must be ZIP_STORED"
                )
                continue
            with self._zip.open(info) as handle:
                version = np.lib.format.read_magic(handle)
                if version == (1, 0):
                    shape, _, dtype = np.lib.format.read_array_header_1_0(handle)
                elif version == (2, 0):
                    shape, _, dtype = np.lib.format.read_array_header_2_0(handle)
                else:
                    self.errors.append(f"{key}.npy has unsupported npy version {version}")
                    continue
                header_end = int(handle.tell())
            shape = tuple(int(v) for v in shape)
            if len(shape) != 5:
                self.errors.append(f"{key} shape {shape} is not (T,K,C,H,W)")
                continue
            if shape[0] != self.expected_frames:
                self.errors.append(
                    f"{key} T={shape[0]} != clip frames {self.expected_frames}"
                )
                continue
            if shape[1] != 4:
                self.errors.append(f"{key} K={shape[1]} != 4")
                continue
            frame_shape = shape[1:]
            frame_bytes = int(np.prod(frame_shape)) * int(dtype.itemsize)
            self.meta[key] = (info, frame_shape, dtype, header_end, frame_bytes)

    @property
    def valid(self) -> bool:
        return not self.errors and all(key in self.meta for key in self.REQUIRED)

    def read(self, frame_index: int) -> dict[str, torch.Tensor]:
        index = int(frame_index)
        if not 0 <= index < self.expected_frames:
            raise IndexError(f"residual frame {index} outside [0,{self.expected_frames})")
        out: dict[str, torch.Tensor] = {}
        for key, (info, frame_shape, dtype, header_end, frame_bytes) in self.meta.items():
            with self._zip.open(info) as handle:
                handle.seek(header_end + index * frame_bytes)
                data = handle.read(frame_bytes)
            if len(data) != frame_bytes:
                raise zipfile.BadZipFile(
                    f"{self.path}:{key} short read at frame {index} "
                    f"({len(data)} != {frame_bytes}); file is being rewritten?"
                )
            array = np.frombuffer(data, dtype=dtype).reshape(frame_shape)
            out[key] = torch.from_numpy(np.array(array, copy=True))
        return out

    def close(self) -> None:
        self._zip.close()

    def __del__(self):  # pragma: no cover - best effort
        try:
            self.close()
        except Exception:
            pass


class BaseFamilyShaderDataset(Dataset):
    """Wrap the main-agent ``BaseFamilyDataset`` for shader training.

    Requires real ``control.npz`` base buffers; ``residual.npz`` (K=4 LDI) and
    automatic ``part_masks`` are checked per clip.  ``require_residual=False``
    is used by ``--check-data`` so the report can list missing LDI files before
    B lands them.  Part masks are memory-mapped per clip instead of being
    loaded into RAM (each 512 clip is ~1 GB as uint8).

    The per-character style code is read from ``data.style_code`` (an npy path)
    or defaults to zeros.  ``part_masks`` is used both for the target 32-channel
    BCE and (via argmax) for the part-weighted RGB loss.  Optional
    ``control.npz['rgb']`` is exposed as ``base['rgb']``; when absent the
    dataset supplies zeros and ``has_base_rgb=False`` (geometry-only shader).
    """

    def __init__(
        self,
        root: str | Path,
        *,
        split: str | None = None,
        resolution: int | Sequence[int] = 512,
        style_code: str | Path | None = None,
        style_dim: int = 128,
        motion_dim: int = 18,
        limit: int | None = None,
        require_residual: bool = True,
        require_part_masks: bool = True,
        require_base_rgb: bool = False,
    ) -> None:
        from ..data.base_family_dataset import BaseFamilyDataset

        # BaseFamilyDataset eagerly probes part_masks.npy during __init__ even
        # when load_part_masks=False (each 512 clip is ~1 GB), and loads the
        # whole 3 GB residual.npz.  Suppress both; this wrapper loads masks with
        # mmap and residual frames with a zip seek below.
        class _LazyBaseFamily(BaseFamilyDataset):
            def _part_masks(self, clip_path):  # noqa: ANN001
                return None

            def _residual(self, clip_path):  # noqa: ANN001
                return None

        self.dataset = _LazyBaseFamily(
            root,
            split=split,
            resolution=resolution,
            load_mask=True,
            load_control=True,
            load_residual=True,
            # Loaded per frame with mmap below; the eager loader would keep
            # ~1 GB per clip resident.
            load_part_masks=False,
        )
        if len(self.dataset) == 0:
            raise ValueError(f"BaseFamilyDataset is empty under {root} (split={split})")
        if not self.dataset.has_control:
            raise FileNotFoundError(
                f"{root}: no control.npz with base buffers; shader training needs A's buffers"
            )

        clips = list(getattr(self.dataset, "clips", []))
        self._part_cache: dict[Path, np.ndarray] = {}
        self._npz_part_cache: dict[Path, np.ndarray] = {}
        self.missing_residual = [
            str(clip.path / "residual.npz")
            for clip in clips
            if not (clip.path / "residual.npz").is_file()
        ]
        self.missing_part_masks = [
            str(clip.path / "part_masks.npy")
            for clip in clips
            if not (clip.path / "part_masks.npy").is_file()
            and not (clip.path / "part_masks.npz").is_file()
        ]
        self.missing_base_rgb: list[str] = []
        self.base_rgb_errors: dict[str, list[str]] = {}
        for clip in clips:
            control = self._control_for_clip(clip)
            rgb = control.get("rgb") if control is not None else None
            path = clip.path / "control.npz"
            if rgb is None:
                self.missing_base_rgb.append(str(path))
                continue
            errors: list[str] = []
            if rgb.ndim != 4 or int(rgb.shape[1]) != 3:
                errors.append(f"rgb shape {tuple(rgb.shape)} is not (T,3,H,W)")
            elif int(rgb.shape[0]) != len(clip.frame_files):
                errors.append(
                    f"rgb T={int(rgb.shape[0])} != clip frames {len(clip.frame_files)}"
                )
            if errors:
                self.base_rgb_errors[str(path)] = errors
        self.has_base_rgb = bool(clips) and not self.missing_base_rgb and not self.base_rgb_errors
        if require_base_rgb and not self.has_base_rgb:
            lines: list[str] = []
            lines.extend(f"  - {path}: missing key 'rgb'" for path in self.missing_base_rgb)
            lines.extend(
                f"  - {path}: " + "; ".join(errors)
                for path, errors in self.base_rgb_errors.items()
            )
            if not lines:
                lines.append("  - no clips/control.npz with rgb found")
            raise FileNotFoundError(
                "model.base_rgb=true requires control.npz['rgb'] with shape"
                " (T,3,512,512) uint8/float16 on every clip:\n" + "\n".join(lines)
            )
        self.has_residual = not self.missing_residual
        self.has_part_masks = not self.missing_part_masks
        self._residual_readers: dict[Path, _ResidualFrameReader] = {}
        self.residual_schema_errors: dict[str, list[str]] = {}
        for clip in clips:
            path = clip.path / "residual.npz"
            if not path.is_file():
                continue
            try:
                reader = _ResidualFrameReader(path, expected_frames=len(clip.frame_files))
                errors = list(reader.errors)
                reader.close()
            except Exception as exc:
                errors = [f"unreadable residual zip: {type(exc).__name__}: {exc}"]
            if errors:
                self.residual_schema_errors[str(path)] = errors
        if self.residual_schema_errors:
            self.has_residual = False
        if require_residual and self.residual_schema_errors:
            lines = [
                f"  - {path}: " + "; ".join(errors)
                for path, errors in self.residual_schema_errors.items()
            ]
            raise ValueError(
                "residual.npz schema mismatch for shader training "
                "(expected per-frame depth/alpha/normal/uv/part[/feature] with K=4):\n"
                + "\n".join(lines)
            )
        if require_residual and self.missing_residual:
            raise FileNotFoundError(
                "missing residual LDI for shader training (K=4 depth/alpha/normal/uv/part/feature):\n"
                + "\n".join(f"  - {path}" for path in self.missing_residual)
                + "\nRun --check-data for the full report; wait for agent B's per-frame LDI."
            )
        if require_part_masks and self.missing_part_masks:
            raise FileNotFoundError(
                "missing automatic part masks for shader training:\n"
                + "\n".join(f"  - {path}" for path in self.missing_part_masks)
            )

        if limit is not None:
            self.length = min(len(self.dataset), int(limit))
        else:
            self.length = len(self.dataset)
        self.style_dim = int(style_dim)
        self.motion_dim = int(motion_dim)
        self.style_code = torch.zeros(self.style_dim)
        if style_code:
            loaded = np.load(style_code, allow_pickle=False)
            values = torch.from_numpy(np.asarray(loaded, dtype=np.float32)).reshape(-1)
            if values.numel() < self.style_dim:
                values = torch.cat([values, torch.zeros(self.style_dim - values.numel())])
            self.style_code = values[: self.style_dim].clone()
        self.style_is_zero = bool(torch.count_nonzero(self.style_code) == 0)

    @property
    def clip_ids(self) -> list[str]:
        return list(getattr(self.dataset, "clip_ids", []))

    @property
    def clip_frame_counts(self) -> dict[str, int]:
        return {
            clip.clip_id: int(len(clip.frame_files))
            for clip in getattr(self.dataset, "clips", [])
        }

    def __len__(self) -> int:
        return self.length

    def _control_for_clip(self, clip) -> dict[str, np.ndarray] | None:
        loader = getattr(self.dataset, "_control", None)
        if callable(loader):
            return loader(clip.path)
        path = clip.path / "control.npz"
        if not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as npz:
            return {key: np.asarray(npz[key]) for key in npz.files}

    def _load_base_rgb(
        self,
        index: int,
        sample: Mapping[str, Any],
        height: int,
        width: int,
    ) -> torch.Tensor:
        direct = sample.get("base", {}).get("rgb")
        if direct is not None:
            tensor = normalise_base_rgb(direct)
            if tuple(tensor.shape[-2:]) != (height, width):
                raise ValueError(
                    f"base rgb {tuple(tensor.shape[-2:])} != {(height, width)}"
                )
            return tensor
        clips = getattr(self.dataset, "clips", None)
        if not clips:
            return torch.zeros(3, height, width)
        clip_index, frame_index = self.dataset.index[index]
        clip = clips[clip_index]
        control = self._control_for_clip(clip)
        rgb = control.get("rgb") if control is not None else None
        if rgb is None:
            return torch.zeros(3, height, width)
        array = np.asarray(rgb[int(frame_index)])
        if array.ndim != 3 or int(array.shape[0]) != 3:
            raise ValueError(f"base rgb frame shape {tuple(array.shape)} is not (3,H,W)")
        tensor = normalise_base_rgb(torch.from_numpy(np.array(array, copy=True)))
        if tuple(tensor.shape[-2:]) != (height, width):
            raise ValueError(
                f"base rgb {tuple(tensor.shape[-2:])} != {(height, width)}"
            )
        return tensor

    def _next_index(self, index: int) -> int:
        if index + 1 < len(self.dataset):
            clip_index, _ = self.dataset.index[index]
            next_clip, _ = self.dataset.index[index + 1]
            if next_clip == clip_index:
                return index + 1
        return index

    def _part_masks(self, index: int, sample: Mapping[str, Any]) -> torch.Tensor:
        # Fake/alternate datasets may already provide the tensor.
        direct = sample.get("part_masks")
        if direct is not None:
            return direct.float()
        clips = getattr(self.dataset, "clips", None)
        if not clips:
            raise KeyError(f"sample {index} has no part_masks")
        clip_index, frame_index = self.dataset.index[index]
        clip = clips[clip_index]
        npy_path = clip.path / "part_masks.npy"
        if npy_path.is_file():
            array = self._part_cache.get(npy_path)
            if array is None:
                array = np.load(npy_path, mmap_mode="r")
                self._part_cache[npy_path] = array
            return torch.from_numpy(np.array(array[int(frame_index)], copy=True)).float()
        npz_path = clip.path / "part_masks.npz"
        if npz_path.is_file():
            array = self._npz_part_cache.get(npz_path)
            if array is None:
                with np.load(npz_path, allow_pickle=False) as npz:
                    array = np.asarray(npz["part_masks"])
                self._npz_part_cache[npz_path] = array
            return torch.from_numpy(np.array(array[int(frame_index)], copy=True)).float()
        raise FileNotFoundError(f"{clip.path}: missing part_masks.npy / part_masks.npz")

    @staticmethod
    def _normalise_masks(masks: torch.Tensor) -> torch.Tensor:
        if masks.ndim != 3 or masks.shape[0] != 32:
            raise ValueError(f"part_masks must be (32,H,W), got {tuple(masks.shape)}")
        masks = masks.float()
        if float(masks.max()) > 1.5:
            masks = masks / 255.0
        return masks

    def _load_residual(self, index: int, sample: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        # Fake/alternate datasets may already provide the per-frame dict.
        direct = sample.get("residual")
        if direct:
            return dict(direct)
        clips = getattr(self.dataset, "clips", None)
        if not clips:
            return {}
        clip_index, frame_index = self.dataset.index[index]
        clip = clips[clip_index]
        path = clip.path / "residual.npz"
        if not path.is_file():
            return {}
        reader = self._residual_readers.get(path)
        if reader is None:
            reader = _ResidualFrameReader(path, expected_frames=len(clip.frame_files))
            if reader.errors:
                reader.close()
                raise ValueError(
                    f"{path}: invalid per-frame residual: " + "; ".join(reader.errors)
                )
            self._residual_readers[path] = reader
        return reader.read(int(frame_index))

    def __getstate__(self):
        # ``zipfile.ZipFile`` and ``np.memmap`` handles are not picklable; drop
        # them so DataLoader workers reopen lazily.
        state = self.__dict__.copy()
        state["_residual_readers"] = {}
        state["_part_cache"] = {}
        state["_npz_part_cache"] = {}
        return state

    def _frame(self, index: int) -> dict[str, Any]:
        sample = self.dataset[index]
        part_masks = self._normalise_masks(self._part_masks(index, sample))
        target_part = torch.argmax(part_masks, dim=0, keepdim=True).long()
        base = dict(sample["base"])
        depth = base.get("depth")
        if depth is None:
            raise KeyError(f"sample {index} has no base depth")
        height, width = int(depth.shape[-2]), int(depth.shape[-1])
        base["rgb"] = self._load_base_rgb(index, sample, height, width)
        return {
            "base": base,
            "residual": self._load_residual(index, sample),
            "style_code": self.style_code.clone(),
            "motion": control7_to_motion(sample["control7"], self.motion_dim),
            "control7": sample["control7"].float(),
            "target": {
                "rgb": sample["image"].float(),
                "alpha": sample["mask"].float(),
                "mask": sample["mask"].float(),
                "part_masks": part_masks,
                "part": target_part,
            },
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        index = int(index)
        frame = self._frame(index)
        frame["next"] = self._frame(self._next_index(index))
        return frame


# ---------------------------------------------------------------------------
# Collation
# ---------------------------------------------------------------------------


def collate_shader_batch(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Recursively stack tensors, keeping the nested frame/target/next layout."""

    def recurse(values: Sequence[Any]) -> Any:
        first = values[0]
        if isinstance(first, Mapping):
            return {key: recurse([value[key] for value in values]) for key in first}
        if isinstance(first, torch.Tensor):
            return torch.stack(list(values), dim=0)
        return list(values)

    return recurse(list(items))
