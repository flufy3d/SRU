"""Student model v0 (A2 float baseline).

Implements the two-stage, two-layer architecture frozen in
``docs/spec/model-v0.md``:

    Motion State (18) + velocity (18)
      -> FrameNet  -> z (16), char_warp (2x16x16), scene_warp (2x16x16)
      -> WarpedFeatureRenderer
           char : base grid + warp*0.15 -> grid_sample(char_table)
                  -> FiLM(z) -> pixel MLP -> RGB + alpha
           scene: base grid + warp*0.15 -> grid_sample(scene_table)
                  -> FiLM(z) -> pixel MLP -> RGB
           out = alpha * char_rgb + (1 - alpha) * scene_rgb

The feature tables are plain parameters, so the two stages can be saved and
quantised independently (``model.frame_net`` / ``model.renderer``).

Determinism note
----------------
``F.grid_sample`` forward is deterministic, but its CUDA backward uses
``atomicAdd`` over the feature table and PyTorch raises when
``torch.use_deterministic_algorithms(True)`` is enabled.  We therefore keep the
exact spec-mandated ``F.grid_sample(..., mode="bilinear",
padding_mode="border", align_corners=True)`` forward and provide a deterministic
custom backward (``grid_sample_deterministic``): the table gradient is
accumulated with ``index_put_(accumulate=True)`` (deterministic mode routes this
to the sort-based deterministic kernel), and the grid gradient is computed with
element-wise gathers (no atomics).  The replacement is mathematically identical
to ``F.grid_sample`` and is validated against ``torch.autograd.gradcheck`` in
``tests/test_model.py``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .iris import IrisLayer

__all__ = [
    "FrameNet",
    "WarpedFeatureRenderer",
    "StudentModel",
    "grid_sample_deterministic",
    "count_parameters",
    "macs_per_pixel",
]


# ---------------------------------------------------------------------------
# Deterministic grid_sample
# ---------------------------------------------------------------------------


class _DeterministicGridSample2D(torch.autograd.Function):
    """``F.grid_sample`` with an exact, deterministic CUDA backward.

    Forward is the upstream kernel (identical numerics).  Backward recomputes
    the bilinear source coordinates and accumulates the table gradient per
    corner.  Batch/channel layout follows ``grid_sample``:
    table ``(1, C, Ht, Wt)`` (broadcast over batch), grid ``(B, H, W, 2)``.
    """

    @staticmethod
    def forward(ctx, table: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        batch = grid.shape[0]
        out = F.grid_sample(
            table.expand(batch, -1, -1, -1),
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        ctx.save_for_backward(table, grid)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        table, grid = ctx.saved_tensors
        _, channels, table_h, table_w = table.shape
        batch, height, width, _ = grid.shape

        # Same coordinate mapping as grid_sampler_compute_source_index with
        # align_corners=True: ix = (gx + 1) * (Wt - 1) / 2.
        ix = (grid[..., 0] + 1.0) * (table_w - 1) * 0.5
        iy = (grid[..., 1] + 1.0) * (table_h - 1) * 0.5
        x0 = torch.floor(ix)
        y0 = torch.floor(iy)
        wx1 = ix - x0
        wy1 = iy - y0
        wx0 = 1.0 - wx1
        wy0 = 1.0 - wy1
        x0i = x0.to(torch.long).clamp_(0, table_w - 1)
        x1i = (x0 + 1.0).to(torch.long).clamp_(0, table_w - 1)
        y0i = y0.to(torch.long).clamp_(0, table_h - 1)
        y1i = (y0 + 1.0).to(torch.long).clamp_(0, table_h - 1)

        tbl = table.expand(batch, -1, -1, -1).reshape(-1)
        batch_offset = (
            torch.arange(batch, dtype=torch.long, device=table.device).view(batch, 1, 1, 1)
            * channels
        )
        channel_offset = (
            torch.arange(channels, dtype=torch.long, device=table.device).view(1, channels, 1, 1)
        )

        def gather(y_idx: torch.Tensor, x_idx: torch.Tensor) -> torch.Tensor:
            # (B,H,W) -> (B,C,H,W) flat table gather
            pos = (
                (batch_offset + channel_offset) * (table_h * table_w)
                + y_idx[:, None] * table_w
                + x_idx[:, None]
            )
            return tbl[pos]

        t00 = gather(y0i, x0i)
        t01 = gather(y0i, x1i)
        t10 = gather(y1i, x0i)
        t11 = gather(y1i, x1i)

        # d out / d ix and d out / d iy (source pixel units).
        # d(ix)/d(gx) = (Wt-1)/2, d(iy)/d(gy) = (Ht-1)/2 for align_corners=True.
        dx = (t01 - t00) * wy0[:, None] + (t11 - t10) * wy1[:, None]
        dy = (t10 - t00) * wx0[:, None] + (t11 - t01) * wx1[:, None]
        grad_grid_x = (dx * grad_out).sum(dim=1) * (0.5 * (table_w - 1))
        grad_grid_y = (dy * grad_out).sum(dim=1) * (0.5 * (table_h - 1))
        grad_grid = torch.stack([grad_grid_x, grad_grid_y], dim=-1)

        # d out / d table: splat grad_out * bilinear weight into the table.
        # Positions differ per batch element (the warp is per frame), so the
        # batch dimension cannot be pre-reduced.  index_put_ with accumulate
        # uses the deterministic sort-based kernel when deterministic
        # algorithms are enabled.
        flat_table = torch.zeros(
            channels * table_h * table_w, dtype=table.dtype, device=table.device
        )
        channel_base = (
            torch.arange(channels, dtype=torch.long, device=table.device)
            .view(channels, 1, 1)
            * (table_h * table_w)
        )
        for y_idx, x_idx, weight in (
            (y0i, x0i, wy0 * wx0),
            (y0i, x1i, wy0 * wx1),
            (y1i, x0i, wy1 * wx0),
            (y1i, x1i, wy1 * wx1),
        ):
            pos = channel_base + y_idx[:, None] * table_w + x_idx[:, None]
            values = grad_out * weight[:, None]
            flat_table.index_put_(
                (pos.reshape(-1),), values.reshape(-1), accumulate=True
            )
        grad_table = flat_table.view(1, channels, table_h, table_w)
        return grad_table, grad_grid


def grid_sample_deterministic(table: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """Spec-compliant bilinear/border ``grid_sample`` with deterministic backward.

    ``table``: ``(1, C, Ht, Wt)`` or ``(C, Ht, Wt)``.  ``grid``: ``(B, H, W, 2)``.

    Set ``NRU_FAST_GRID_SAMPLE=1`` to use PyTorch's native CUDA backward during
    long training runs.  It is faster but uses atomics, so it is not bit-wise
    reproducible; the default (deterministic) path is used for P2 acceptance.
    """
    import os

    squeeze = table.dim() == 3
    if squeeze:
        table = table.unsqueeze(0)
    if table.shape[0] != 1:
        raise ValueError(f"table must have batch 1, got shape {tuple(table.shape)}")
    if os.environ.get("NRU_FAST_GRID_SAMPLE", "0") == "1":
        return F.grid_sample(
            table.expand(grid.shape[0], -1, -1, -1),
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
    out = _DeterministicGridSample2D.apply(table, grid)
    return out


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


def _smooth_feature_table(shape: Sequence[int], lowres: int = 8, scale: float = 1.0) -> torch.Tensor:
    """Smooth random field, normalised per channel.

    A smooth initialisation matters: the pixel decoder is a 1x1 MLP, so all
    spatial structure has to come from the sampled feature table.
    """
    channels, height, width = int(shape[0]), int(shape[1]), int(shape[2])
    low_h = max(2, min(lowres, height))
    low_w = max(2, min(lowres, width))
    noise = torch.randn(1, channels, low_h, low_w)
    field = F.interpolate(noise, size=(height, width), mode="bilinear", align_corners=True)
    field = field - field.mean(dim=(2, 3), keepdim=True)
    field = field / (field.std(dim=(2, 3), keepdim=True) + 1e-6)
    return (field[0] * float(scale)).contiguous()


def _zero_init(linear: nn.Linear) -> None:
    nn.init.zeros_(linear.weight)
    nn.init.zeros_(linear.bias)


def _pos_enc_channels(value) -> int:
    """``pos_enc`` config value -> number of extra decoder input channels."""
    if value is None or value is False:
        return 0
    if value is True:
        return 2
    value = int(value)
    if value not in (0, 1, 2):
        raise ValueError(f"pos_enc must be 0 (off) or 1/2 (x,y position channels), got {value}")
    return 2 if value else 0


def _as_pair(value: int | Sequence[int]) -> tuple[int, int]:
    if isinstance(value, (int,)):
        return int(value), int(value)
    if isinstance(value, Sequence) and len(value) == 2:
        return int(value[0]), int(value[1])
    raise ValueError(f"expected int or (h, w), got {value!r}")


class FrameNet(nn.Module):
    """Motion (36) -> z, char_warp, scene_warp. Runs once per frame."""

    def __init__(
        self,
        input_dim: int = 36,
        z_dim: int = 16,
        warp_grid: int = 16,
        hidden: int = 64,
        dyn_basis: int = 0,
    ) -> None:
        super().__init__()
        self.dyn_basis = int(dyn_basis)
        self.input_dim = int(input_dim)
        self.z_dim = int(z_dim)
        self.warp_grid = int(warp_grid)
        self.hidden = int(hidden)

        self.trunk = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden),
            nn.SiLU(inplace=True),
            nn.Linear(self.hidden, self.hidden),
            nn.SiLU(inplace=True),
        )
        self.z_head = nn.Linear(self.hidden, self.z_dim)
        warp_dim = 2 * self.warp_grid * self.warp_grid
        self.char_warp_head = nn.Linear(self.hidden, warp_dim)
        self.scene_warp_head = nn.Linear(self.hidden, warp_dim)
        # Identity sampling at step 0 (model-v0.md section 3).
        _zero_init(self.char_warp_head)
        _zero_init(self.scene_warp_head)
        if self.dyn_basis:
            # Blend coefficients of the per-frame expression feature basis.
            self.dyn_head = nn.Linear(self.hidden, self.dyn_basis)

    def forward(self, motion_input: torch.Tensor) -> dict[str, torch.Tensor]:
        if motion_input.ndim != 2 or motion_input.shape[1] != self.input_dim:
            raise ValueError(
                f"expected motion input (B,{self.input_dim}), got {tuple(motion_input.shape)}"
            )
        h = self.trunk(motion_input)
        z = self.z_head(h)
        char_warp = self.char_warp_head(h).view(-1, 2, self.warp_grid, self.warp_grid)
        scene_warp = self.scene_warp_head(h).view(-1, 2, self.warp_grid, self.warp_grid)
        out = {"z": z, "char_warp": char_warp, "scene_warp": scene_warp}
        if self.dyn_basis:
            out["dyn"] = self.dyn_head(h)
        return out


class WarpedFeatureRenderer(nn.Module):
    """Warped feature tables + FiLM + per-pixel MLP decoder."""

    def __init__(
        self,
        channels: int = 16,
        char_table: int | Sequence[int] = 64,
        scene_table: int | Sequence[int] = 128,
        warp_grid: int = 16,
        warp_scale: float = 0.15,
        z_dim: int = 16,
        pixel_hidden: int = 32,
        resolution: int | Sequence[int] = 256,
        pos_enc: int = 0,
        dyn_basis: int = 0,
        dyn_table: int = 128,
        dyn_window: Sequence[float] = (0.0, 0.0, 1.0, 1.0),
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        # Optional (default off) per-frame expression layer: ``dyn_basis``
        # feature tables of ``dyn_table`` texels covering ``dyn_window`` (x0, y0,
        # x1, y1 in 0..1 of the character table).  Once per frame they are
        # blended with FrameNet coefficients into one small table that is
        # sampled with the character warp and added to the character features.
        # Global FiLM cannot express local appearance changes (lids, mouth
        # cavity, teeth); this can, at one extra bilinear fetch per pixel.
        self.dyn_basis = int(dyn_basis)
        self.dyn_table = int(dyn_table)
        self.dyn_window = tuple(float(v) for v in dyn_window)
        if self.dyn_basis:
            x0, y0, x1, y1 = self.dyn_window
            if not (x1 > x0 and y1 > y0):
                raise ValueError(f"bad dyn_window {self.dyn_window}")
            self.char_dyn_basis = nn.Parameter(
                torch.zeros(self.dyn_basis, self.channels, self.dyn_table, self.dyn_table)
            )
            self.register_buffer(
                "dyn_center", torch.tensor([x0 + x1 - 1.0, y0 + y1 - 1.0]), persistent=False
            )
            self.register_buffer(
                "dyn_half", torch.tensor([x1 - x0, y1 - y0]), persistent=False
            )
        self.char_table_size = _as_pair(char_table)
        self.scene_table_size = _as_pair(scene_table)
        self.warp_grid = int(warp_grid)
        self.warp_scale = float(warp_scale)
        self.z_dim = int(z_dim)
        self.pixel_hidden = int(pixel_hidden)
        self.resolution = _as_pair(resolution)
        # Optional (default off): feed the output pixel position (x, y in
        # [-1, 1]) to both pixel decoders as two extra input channels.
        self.pos_enc = _pos_enc_channels(pos_enc)

        self.char_feature_table = nn.Parameter(
            _smooth_feature_table((self.channels, *self.char_table_size), lowres=8)
        )
        self.scene_feature_table = nn.Parameter(
            _smooth_feature_table((self.channels, *self.scene_table_size), lowres=8)
        )

        self.char_film = nn.Linear(self.z_dim, 2 * self.channels)
        self.scene_film = nn.Linear(self.z_dim, 2 * self.channels)
        # FiLM gamma (and beta) start at zero: z has no effect at step 0.
        _zero_init(self.char_film)
        _zero_init(self.scene_film)

        hid = self.pixel_hidden
        dec_in = self.channels + self.pos_enc
        self.char_decoder = nn.Sequential(
            nn.Conv2d(dec_in, hid, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hid, hid, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hid, 4, 1),
        )
        self.scene_decoder = nn.Sequential(
            nn.Conv2d(dec_in, hid, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hid, hid, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hid, 3, 1),
        )
        self._grid_cache: dict[tuple, torch.Tensor] = {}

    # -- helpers ---------------------------------------------------------
    def _base_grid(self, batch: int, height: int, width: int, device, dtype) -> torch.Tensor:
        key = (height, width, str(device), str(dtype))
        grid = self._grid_cache.get(key)
        if grid is None or grid.device != device or grid.dtype != dtype:
            ys = torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype)
            xs = torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype)
            grid = torch.stack(torch.meshgrid(xs, ys, indexing="xy"), dim=-1).unsqueeze(0)
            self._grid_cache[key] = grid
        return grid.expand(batch, -1, -1, -1)

    def _warp_grid(
        self, warp: torch.Tensor, height: int, width: int, base: torch.Tensor
    ) -> torch.Tensor:
        up = F.interpolate(
            warp, size=(height, width), mode="bilinear", align_corners=True
        )
        offset = up.permute(0, 2, 3, 1) * self.warp_scale
        return base + offset

    # -- forward ---------------------------------------------------------
    def forward(
        self,
        z: torch.Tensor,
        char_warp: torch.Tensor,
        scene_warp: torch.Tensor,
        resolution: int | Sequence[int] | None = None,
        dyn: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if z.ndim != 2 or z.shape[1] != self.z_dim:
            raise ValueError(f"expected z (B,{self.z_dim}), got {tuple(z.shape)}")
        if char_warp.shape[1:] != (2, self.warp_grid, self.warp_grid):
            raise ValueError(f"bad char_warp shape {tuple(char_warp.shape)}")
        if scene_warp.shape[1:] != (2, self.warp_grid, self.warp_grid):
            raise ValueError(f"bad scene_warp shape {tuple(scene_warp.shape)}")

        height, width = _as_pair(resolution) if resolution is not None else self.resolution
        batch = z.shape[0]
        base = self._base_grid(batch, height, width, z.device, z.dtype)

        char_grid = self._warp_grid(char_warp, height, width, base)
        scene_grid = self._warp_grid(scene_warp, height, width, base)

        char_feat = grid_sample_deterministic(self.char_feature_table, char_grid)
        scene_feat = grid_sample_deterministic(self.scene_feature_table, scene_grid)

        if self.dyn_basis:
            if dyn is None or dyn.shape[1] != self.dyn_basis:
                raise ValueError("dyn coefficients (B, dyn_basis) are required")
            # Per frame: blend the basis into one (C, D, D) table.
            dyn_table = torch.einsum("bk,kchw->bchw", dyn.to(char_feat.dtype), self.char_dyn_basis.to(char_feat.dtype))
            local = (char_grid - self.dyn_center.to(char_grid.dtype)) / self.dyn_half.to(char_grid.dtype)
            dyn_feat = F.grid_sample(
                dyn_table, local, mode="bilinear", padding_mode="zeros", align_corners=True
            )
            # Smooth fade to zero at the window border (no visible seam).
            taper = ((1.0 - local.abs()) * 10.0).clamp(0.0, 1.0)
            char_feat = char_feat + dyn_feat * (taper[..., 0] * taper[..., 1]).unsqueeze(1)

        gamma, beta = self.char_film(z).chunk(2, dim=1)
        char_feat = char_feat * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        gamma, beta = self.scene_film(z).chunk(2, dim=1)
        scene_feat = scene_feat * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]

        if self.pos_enc:
            # base is (B,H,W,2) with (x, y) of the *output* pixel grid.
            pos = base.permute(0, 3, 1, 2).to(char_feat.dtype)
            char_in = torch.cat([char_feat, pos], dim=1)
            scene_in = torch.cat([scene_feat, pos], dim=1)
        else:
            char_in, scene_in = char_feat, scene_feat
        char_out = torch.sigmoid(self.char_decoder(char_in))
        scene_rgb = torch.sigmoid(self.scene_decoder(scene_in))
        char_rgb = char_out[:, :3]
        alpha = char_out[:, 3:4]
        image = alpha * char_rgb + (1.0 - alpha) * scene_rgb
        return {
            "image": image,
            "alpha": alpha,
            "char_rgb": char_rgb,
            "scene_rgb": scene_rgb,
            "char_feat": char_feat,
            "scene_feat": scene_feat,
        }

    # -- accounting ------------------------------------------------------
    def macs_per_pixel(self, detail: bool = False):
        c = self.channels
        p = self.pixel_hidden
        cin = c + self.pos_enc
        char_mlp = cin * p + p * p + p * 4
        scene_mlp = cin * p + p * p + p * 3
        # Bilinear fetch: four taps per channel per layer.
        sampling = 4 * c * 2 + (4 * c + 2 if self.dyn_basis else 0)
        film = 2 * c * 2
        total = char_mlp + scene_mlp + sampling + film
        if detail:
            return {
                "char_mlp": char_mlp,
                "scene_mlp": scene_mlp,
                "feature_sampling": sampling,
                "film": film,
                "total": total,
            }
        return total


class StudentModel(nn.Module):
    """FrameNet + WarpedFeatureRenderer, the A2 float student."""

    def __init__(
        self,
        input_dim: int = 36,
        z_dim: int = 16,
        warp_grid: int = 16,
        warp_scale: float = 0.15,
        channels: int = 16,
        char_table: int | Sequence[int] = 64,
        scene_table: int | Sequence[int] = 128,
        frame_hidden: int = 64,
        pixel_hidden: int = 32,
        resolution: int | Sequence[int] = 256,
        pos_enc: int = 0,
        dyn_basis: int = 0,
        dyn_table: int = 128,
        dyn_window: Sequence[float] = (0.0, 0.0, 1.0, 1.0),
        iris_layer: bool = False,
        iris_boxes: Sequence[Sequence[float]] = (
            (0.5285, 0.4028, 0.5917, 0.4628),
            (0.4083, 0.4028, 0.4715, 0.4628),
        ),
        iris_texture_size: int = 64,
        iris_gaze_scale: float = 0.15,
        iris_alpha: float = 1.0,
        iris_blink_scale: float = 0.9,
        iris_only: bool = True,
        iris_warp: bool = False,
        iris_gaze_x_scale: float = 0.10,
        iris_gaze_y_scale: float = 0.06,
        iris_warp_mask: str = "iris",
        iris_warp_mask_center: Sequence[float] = (0.5, 0.5625),
        iris_warp_mask_radius: float = 0.28,
        iris_warp_mask_radius_y: float | None = None,
        iris_warp_mask_feather: float = 0.15,
        iris_warp_mask_union: bool = False,
        iris_gaze_soft_lo: float = 0.0,
        iris_gaze_soft_hi: float = 0.0,
        iris_gaze_soft_y_lo: float | None = None,
        iris_gaze_soft_y_hi: float | None = None,
    ) -> None:
        super().__init__()
        self.pos_enc = _pos_enc_channels(pos_enc)
        self.dyn_basis = int(dyn_basis)
        self.dyn_table = int(dyn_table)
        self.dyn_window = tuple(float(v) for v in dyn_window)
        self.iris_layer = bool(iris_layer)
        self.iris_boxes = tuple(tuple(float(v) for v in b) for b in iris_boxes)
        self.iris_texture_size = int(iris_texture_size)
        self.iris_gaze_scale = float(iris_gaze_scale)
        self.iris_alpha = float(iris_alpha)
        self.iris_blink_scale = float(iris_blink_scale)
        self.iris_only = bool(iris_only)
        self.iris_warp = bool(iris_warp)
        self.iris_gaze_x_scale = float(iris_gaze_x_scale)
        self.iris_gaze_y_scale = float(iris_gaze_y_scale)
        self.iris_warp_mask = str(iris_warp_mask)
        self.iris_warp_mask_center = tuple(float(v) for v in iris_warp_mask_center)
        self.iris_warp_mask_radius = float(iris_warp_mask_radius)
        self.iris_warp_mask_radius_y = (
            float(iris_warp_mask_radius)
            if iris_warp_mask_radius_y is None
            else float(iris_warp_mask_radius_y)
        )
        self.iris_warp_mask_feather = float(iris_warp_mask_feather)
        self.iris_warp_mask_union = bool(iris_warp_mask_union)
        self.iris_gaze_soft_lo = float(iris_gaze_soft_lo)
        self.iris_gaze_soft_hi = float(iris_gaze_soft_hi)
        self.iris_gaze_soft_y_lo = (
            self.iris_gaze_soft_lo
            if iris_gaze_soft_y_lo is None
            else float(iris_gaze_soft_y_lo)
        )
        self.iris_gaze_soft_y_hi = (
            self.iris_gaze_soft_hi
            if iris_gaze_soft_y_hi is None
            else float(iris_gaze_soft_y_hi)
        )
        self.iris = (
            IrisLayer(
                input_dim=int(input_dim),
                boxes=self.iris_boxes,
                texture_size=self.iris_texture_size,
                gaze_scale=self.iris_gaze_scale,
                alpha=self.iris_alpha,
                blink_scale=self.iris_blink_scale,
                iris_only=self.iris_only,
                warp_only=self.iris_warp,
                gaze_x_scale=self.iris_gaze_x_scale,
                gaze_y_scale=self.iris_gaze_y_scale,
                warp_mask_mode=self.iris_warp_mask,
                warp_mask_center=self.iris_warp_mask_center,
                warp_mask_radius=self.iris_warp_mask_radius,
                warp_mask_radius_y=self.iris_warp_mask_radius_y,
                warp_mask_feather=self.iris_warp_mask_feather,
                warp_mask_union=self.iris_warp_mask_union,
                gaze_soft_lo=self.iris_gaze_soft_lo,
                gaze_soft_hi=self.iris_gaze_soft_hi,
                gaze_soft_y_lo=self.iris_gaze_soft_y_lo,
                gaze_soft_y_hi=self.iris_gaze_soft_y_hi,
            )
            if self.iris_layer
            else None
        )
        self.input_dim = int(input_dim)
        self.z_dim = int(z_dim)
        self.warp_grid = int(warp_grid)
        self.warp_scale = float(warp_scale)
        self.channels = int(channels)
        self.char_table_size = _as_pair(char_table)
        self.scene_table_size = _as_pair(scene_table)
        self.frame_hidden = int(frame_hidden)
        self.pixel_hidden = int(pixel_hidden)
        self.resolution = _as_pair(resolution)

        self.frame_net = FrameNet(
            input_dim=self.input_dim,
            z_dim=self.z_dim,
            warp_grid=self.warp_grid,
            hidden=self.frame_hidden,
            dyn_basis=self.dyn_basis,
        )
        self.renderer = WarpedFeatureRenderer(
            channels=self.channels,
            char_table=self.char_table_size,
            scene_table=self.scene_table_size,
            warp_grid=self.warp_grid,
            warp_scale=self.warp_scale,
            z_dim=self.z_dim,
            pixel_hidden=self.pixel_hidden,
            resolution=self.resolution,
            pos_enc=self.pos_enc,
            dyn_basis=self.dyn_basis,
            dyn_table=self.dyn_table,
            dyn_window=self.dyn_window,
        )

    # -- config ----------------------------------------------------------
    @classmethod
    def from_config(cls, cfg: dict | None) -> "StudentModel":
        cfg = dict(cfg or {})
        known = {
            "input_dim",
            "z_dim",
            "warp_grid",
            "warp_scale",
            "channels",
            "char_table",
            "scene_table",
            "frame_hidden",
            "pixel_hidden",
            "resolution",
            "pos_enc",
            "dyn_basis",
            "dyn_table",
            "dyn_window",
            "iris_layer",
            "iris_boxes",
            "iris_texture_size",
            "iris_gaze_scale",
            "iris_alpha",
            "iris_blink_scale",
            "iris_only",
            "iris_warp",
            "iris_gaze_x_scale",
            "iris_gaze_y_scale",
            "iris_warp_mask",
            "iris_warp_mask_center",
            "iris_warp_mask_radius",
            "iris_warp_mask_radius_y",
            "iris_warp_mask_feather",
            "iris_warp_mask_union",
            "iris_gaze_soft_lo",
            "iris_gaze_soft_hi",
            "iris_gaze_soft_y_lo",
            "iris_gaze_soft_y_hi",
        }
        unknown = set(cfg) - known
        if unknown:
            raise ValueError(f"unknown model config keys: {sorted(unknown)}")
        return cls(**cfg)

    def to_config(self) -> dict:
        # ``pos_enc`` is only emitted when enabled so configs / manifests of
        # models without it stay byte-identical to the pre-A2+ format.
        extra = {"pos_enc": self.pos_enc} if self.pos_enc else {}
        if self.dyn_basis:
            extra.update(
                dyn_basis=self.dyn_basis, dyn_table=self.dyn_table, dyn_window=list(self.dyn_window)
            )
        if self.iris_layer:
            extra.update(
                iris_layer=True,
                iris_boxes=[list(b) for b in self.iris_boxes],
                iris_texture_size=self.iris_texture_size,
                iris_gaze_scale=self.iris_gaze_scale,
                iris_alpha=self.iris_alpha,
                iris_blink_scale=self.iris_blink_scale,
                iris_only=self.iris_only,
                iris_warp=self.iris_warp,
                iris_gaze_x_scale=self.iris_gaze_x_scale,
                iris_gaze_y_scale=self.iris_gaze_y_scale,
            )
            # Only emit the new (default-off) knobs when they differ, so old
            # checkpoints/configs keep their original byte-level shape.
            if self.iris_warp_mask != "iris":
                extra.update(
                    iris_warp_mask=self.iris_warp_mask,
                    iris_warp_mask_center=list(self.iris_warp_mask_center),
                    iris_warp_mask_radius=self.iris_warp_mask_radius,
                    iris_warp_mask_radius_y=self.iris_warp_mask_radius_y,
                    iris_warp_mask_feather=self.iris_warp_mask_feather,
                    iris_warp_mask_union=self.iris_warp_mask_union,
                )
            if self.iris_gaze_soft_hi > 0.0 or self.iris_gaze_soft_y_hi > 0.0:
                extra.update(
                    iris_gaze_soft_lo=self.iris_gaze_soft_lo,
                    iris_gaze_soft_hi=self.iris_gaze_soft_hi,
                )
                if self.iris_gaze_soft_y_hi != self.iris_gaze_soft_hi:
                    extra.update(
                        iris_gaze_soft_y_lo=self.iris_gaze_soft_y_lo,
                        iris_gaze_soft_y_hi=self.iris_gaze_soft_y_hi,
                    )
        return {
            "input_dim": self.input_dim,
            "z_dim": self.z_dim,
            "warp_grid": self.warp_grid,
            "warp_scale": self.warp_scale,
            "channels": self.channels,
            "char_table": list(self.char_table_size),
            "scene_table": list(self.scene_table_size),
            "frame_hidden": self.frame_hidden,
            "pixel_hidden": self.pixel_hidden,
            "resolution": list(self.resolution),
            **extra,
        }

    # -- forward ---------------------------------------------------------
    def forward(
        self,
        motion_input: torch.Tensor,
        resolution: int | Sequence[int] | None = None,
    ) -> dict[str, torch.Tensor]:
        frame = self.frame_net(motion_input)
        out = self.renderer(
            frame["z"],
            frame["char_warp"],
            frame["scene_warp"],
            resolution=resolution,
            dyn=frame.get("dyn"),
        )
        if self.iris is not None:
            eye_boxes = self.iris.predict_boxes(motion_input)
            out["image"] = self.iris(out["image"], motion_input, boxes=eye_boxes)
            out["eye_boxes"] = eye_boxes
        out.update(frame)
        return out

    # -- accounting ------------------------------------------------------
    def count_parameters(self, detail: bool = False):
        frame = sum(p.numel() for p in self.frame_net.parameters())
        renderer = sum(p.numel() for p in self.renderer.parameters())
        tables = self.renderer.char_feature_table.numel() + self.renderer.scene_feature_table.numel()
        decoders = sum(p.numel() for p in self.renderer.char_decoder.parameters()) + sum(
            p.numel() for p in self.renderer.scene_decoder.parameters()
        )
        total = sum(p.numel() for p in self.parameters())
        if detail:
            return {
                "total": total,
                "frame_net": frame,
                "renderer": renderer,
                "feature_tables": tables,
                "pixel_decoders": decoders,
                "trainable": sum(p.numel() for p in self.parameters() if p.requires_grad),
            }
        return total

    def macs_per_pixel(self, detail: bool = False):
        value = self.renderer.macs_per_pixel(detail=detail)
        if self.iris is None:
            return value
        extra = self.iris.macs_per_pixel()
        if detail:
            value = dict(value)
            value["iris"] = extra
            value["total"] = value["total"] + extra
            return value
        return value + extra

    def gmacs_per_frame(self, resolution: int | Sequence[int] | None = None, fps: float = 60.0) -> float:
        """Rough GFLOP/s estimate for the renderer at ``fps`` (2 ops per MAC)."""
        h, w = _as_pair(resolution) if resolution is not None else self.resolution
        macs = self.macs_per_pixel() * h * w
        return macs * 2.0 * fps / 1e9

    # -- independent save/load ------------------------------------------
    def save_parts(self, out_dir: str | Path, prefix: str = "") -> tuple[Path, Path]:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        frame_path = out_dir / f"{prefix}frame_net.pth"
        renderer_path = out_dir / f"{prefix}renderer.pth"
        torch.save(self.frame_net.state_dict(), frame_path)
        torch.save(self.renderer.state_dict(), renderer_path)
        return frame_path, renderer_path

    def load_parts(
        self,
        in_dir: str | Path,
        prefix: str = "",
        map_location="cpu",
        strict: bool = True,
    ) -> None:
        in_dir = Path(in_dir)
        self.frame_net.load_state_dict(
            torch.load(in_dir / f"{prefix}frame_net.pth", map_location=map_location, weights_only=True),
            strict=strict,
        )
        self.renderer.load_state_dict(
            torch.load(in_dir / f"{prefix}renderer.pth", map_location=map_location, weights_only=True),
            strict=strict,
        )


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def count_parameters(module: nn.Module, trainable_only: bool = False) -> int:
    params: Iterable[torch.nn.Parameter] = module.parameters()
    if trainable_only:
        return sum(p.numel() for p in params if p.requires_grad)
    return sum(p.numel() for p in params)


def macs_per_pixel(module: nn.Module | None = None) -> float:
    """Per-pixel multiply-accumulate estimate for the renderer."""
    if module is None:
        module = StudentModel()
    if isinstance(module, StudentModel):
        return float(module.macs_per_pixel())
    if isinstance(module, WarpedFeatureRenderer):
        return float(module.macs_per_pixel())
    if hasattr(module, "renderer"):
        return float(module.renderer.macs_per_pixel())
    raise TypeError(f"cannot estimate MACs for {type(module)!r}")
