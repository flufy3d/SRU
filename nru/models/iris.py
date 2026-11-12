"""High-resolution canonical iris layer with a learned per-eye screen alignment.

Each eye has a 64x64 RGBA texture in the neutral eye-box frame.  Two tiny heads
run from the 36-D motion input:

* ``aligner`` predicts the *screen-space* eye box ``(x0, y0, x1, y1)`` for each
  eye.  It is supervised directly by ``regions.npz`` during training, so the
  iris does not have to rely on the coarse global warp grid for placement.
* ``head`` predicts a 2-D iris translation inside that box (gaze).

The texture is sampled in the predicted box; a soft iris mask restricts the
gaze translation to the iris, and a blink-scaled elliptical aperture clips the
layer to the visible eye opening.

The optional screen-space warp (``warp_only``) resamples the *base image*
inside a mask.  Its legacy mask is the broad asset iris disc; ``warp_mask_mode
= "tight"`` replaces it with an analytic iris ellipse, optionally unioned with
its displaced footprint (``warp_mask_union``), and ``gaze_soft_*`` applies a
smooth dead-zone so tiny metadata noise does not move the iris.  All of these
are default-off; old checkpoints produce bit-identical output.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..motion import DIM_INDEX

__all__ = ["IrisLayer"]

DEFAULT_BOXES = (
    (0.5285, 0.4028, 0.5917, 0.4628),
    (0.4083, 0.4028, 0.4715, 0.4628),
)


class IrisLayer(nn.Module):
    def __init__(
        self,
        input_dim: int = 36,
        boxes: Sequence[Sequence[float]] = DEFAULT_BOXES,
        texture_size: int = 64,
        gaze_scale: float = 0.15,
        alpha: float = 1.0,
        blink_scale: float = 0.9,
        align_hidden: int = 64,
        align_center_scale: float = 0.25,
        align_size_scale: float = 0.35,
        iris_only: bool = True,
        warp_only: bool = False,
        gaze_x_scale: float = 0.10,
        gaze_y_scale: float = 0.06,
        warp_mask_mode: str = "iris",
        warp_mask_center: Sequence[float] = (0.5, 0.5625),
        warp_mask_radius: float = 0.28,
        warp_mask_radius_y: float | None = None,
        warp_mask_feather: float = 0.15,
        warp_mask_union: bool = False,
        gaze_soft_lo: float = 0.0,
        gaze_soft_hi: float = 0.0,
        gaze_soft_y_lo: float | None = None,
        gaze_soft_y_hi: float | None = None,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.texture_size = int(texture_size)
        self.gaze_scale = float(gaze_scale)
        self.alpha = float(alpha)
        self.blink_scale = float(blink_scale)
        self.align_center_scale = float(align_center_scale)
        self.align_size_scale = float(align_size_scale)
        # ``iris_only`` composites only the soft iris disc; the sclera and
        # eyelids stay from the base image.  Full-eye replacement proved too
        # sensitive to per-frame shading/eyelid differences.
        self.iris_only = bool(iris_only)
        self.warp_only = bool(warp_only)
        self.gaze_x_scale = float(gaze_x_scale)
        self.gaze_y_scale = float(gaze_y_scale)
        # Optional (default legacy) screen-space warp mask.  ``tight`` builds
        # an analytic iris ellipse instead of the broad asset mask, so the
        # warp keeps the sclera/eyelids bit-identical.
        self.warp_mask_mode = str(warp_mask_mode)
        if self.warp_mask_mode not in ("iris", "tight"):
            raise ValueError(f"warp_mask_mode must be 'iris' or 'tight', got {warp_mask_mode!r}")
        center = tuple(float(v) for v in warp_mask_center)
        if len(center) != 2:
            raise ValueError("warp_mask_center must be (cx, cy)")
        self.warp_mask_center = center
        self.warp_mask_radius = float(warp_mask_radius)
        self.warp_mask_radius_y = (
            float(warp_mask_radius) if warp_mask_radius_y is None else float(warp_mask_radius_y)
        )
        self.warp_mask_feather = float(warp_mask_feather)
        # Union mask: also cover the displaced iris footprint, so the leading
        # edge is not clipped and the vacated trailing region is repaired with
        # sclera sampled from behind the iris.
        self.warp_mask_union = bool(warp_mask_union)
        # Optional soft gaze response: |gaze| below ``lo`` is ignored, above
        # ``hi`` it is linear.  (0, 0) keeps the legacy linear wiring.
        self.gaze_soft_lo = float(gaze_soft_lo)
        self.gaze_soft_hi = float(gaze_soft_hi)
        self.gaze_soft_y_lo = (
            self.gaze_soft_lo if gaze_soft_y_lo is None else float(gaze_soft_y_lo)
        )
        self.gaze_soft_y_hi = (
            self.gaze_soft_hi if gaze_soft_y_hi is None else float(gaze_soft_y_hi)
        )
        boxes_t = torch.tensor(boxes, dtype=torch.float32)
        if boxes_t.shape != (2, 4):
            raise ValueError("boxes must be two (x0,y0,x1,y1) rows")
        self.register_buffer("boxes", boxes_t, persistent=False)

        # Predict (center dx, center dy, log-width, log-height) per eye.  The
        # last layer starts at zero, so the initial boxes are the neutral ones.
        self.aligner = nn.Sequential(
            nn.Linear(self.input_dim, int(align_hidden)),
            nn.SiLU(),
            nn.Linear(int(align_hidden), 8),
        )
        nn.init.zeros_(self.aligner[-1].weight)
        nn.init.zeros_(self.aligner[-1].bias)

        self.head = nn.Linear(self.input_dim, 4)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

        # RGB only: the alpha channel is fixed to 1 inside the aperture.  If it
        # were trainable the easiest descent is to switch the layer off.
        self.texture = nn.Parameter(torch.zeros(2, 3, self.texture_size, self.texture_size))
        self.register_buffer(
            "iris_mask", torch.zeros(2, 1, self.texture_size, self.texture_size)
        )
        if self.warp_mask_mode == "tight":
            # Analytic iris ellipse in the neutral eye-box frame.  Saved with
            # the checkpoint; the legacy ``iris_mask`` stays untouched.
            self.register_buffer(
                "warp_mask", self._build_tight_mask(), persistent=True
            )

    def _build_tight_mask(self) -> torch.Tensor:
        size = self.texture_size
        ys, xs = torch.meshgrid(
            torch.arange(size, dtype=torch.float32),
            torch.arange(size, dtype=torch.float32),
            indexing="ij",
        )
        cx = self.warp_mask_center[0] * size
        cy = self.warp_mask_center[1] * size
        rx = max(self.warp_mask_radius * size, 1e-3)
        ry = max(self.warp_mask_radius_y * size, 1e-3)
        # Elliptical radius normalised so r=1 is the nominal iris boundary.
        r = torch.sqrt(((xs + 0.5 - cx) / rx) ** 2 + ((ys + 0.5 - cy) / ry) ** 2)
        # Feather is a fraction of the mask radius, not of the box.
        feather = max(self.warp_mask_feather, 1e-3)
        mask = ((1.0 + feather - r) / feather).clamp(0.0, 1.0)
        return mask.unsqueeze(0).expand(2, -1, -1, -1).contiguous()

    # -- data ------------------------------------------------------------
    def load_init(self, path: str | Path) -> None:
        """Load the neutral eye texture / iris mask built by scripts/build_iris_asset.py."""
        with np.load(Path(path)) as data:
            texture = torch.from_numpy(np.asarray(data["texture"], dtype=np.float32))
            mask = torch.from_numpy(np.asarray(data["mask"], dtype=np.float32))
        texture = texture[:, :3]
        if texture.shape != self.texture.shape:
            raise ValueError(f"texture shape {tuple(texture.shape)} != {tuple(self.texture.shape)}")
        if mask.shape != self.iris_mask.shape:
            raise ValueError(f"mask shape {tuple(mask.shape)} != {tuple(self.iris_mask.shape)}")
        with torch.no_grad():
            self.texture.copy_(texture)
            self.iris_mask.copy_(mask)

    # -- heads -----------------------------------------------------------
    def predict_boxes(self, motion_input: torch.Tensor) -> torch.Tensor:
        """Return normalised ``(B, 2, 4)`` screen-space eye boxes."""
        batch = motion_input.shape[0]
        delta = self.aligner(motion_input).view(batch, 2, 4)
        base = self.boxes.to(delta.dtype)
        base_cx = (base[:, 0] + base[:, 2]) * 0.5
        base_cy = (base[:, 1] + base[:, 3]) * 0.5
        base_w = (base[:, 2] - base[:, 0]).clamp_min(1e-4)
        base_h = (base[:, 3] - base[:, 1]).clamp_min(1e-4)
        cx = base_cx + self.align_center_scale * torch.tanh(delta[..., 0])
        cy = base_cy + self.align_center_scale * torch.tanh(delta[..., 1])
        half_w = 0.5 * base_w * torch.exp(self.align_size_scale * torch.tanh(delta[..., 2]))
        half_h = 0.5 * base_h * torch.exp(self.align_size_scale * torch.tanh(delta[..., 3]))
        boxes = torch.stack(
            [cx - half_w, cy - half_h, cx + half_w, cy + half_h], dim=-1
        )
        return boxes.clamp(0.0, 1.0)

    def macs_per_pixel(self) -> float:
        # Warp: one bicubic RGB fetch + two bilinear mask fetches; the union
        # mask adds two more mask fetches.  Texture mode adds two RGBA
        # fetches.  The alignment MLP is per frame (~3k MAC), i.e.
        # <0.02 MAC/px at 512x512.
        extra = 8.0 if self.warp_mask_union else 0.0
        return 60.0 + extra

    @staticmethod
    def _soft_weight(magnitude: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
        if hi <= 0.0:
            return torch.ones_like(magnitude)
        if hi <= lo:
            weight = (magnitude >= hi).to(magnitude.dtype)
        else:
            weight = ((magnitude - lo) / (hi - lo)).clamp(0.0, 1.0)
        # Smoothstep keeps the response continuous at both ends.
        return weight * weight * (3.0 - 2.0 * weight)

    def _gaze_response(self, control: torch.Tensor) -> torch.Tensor:
        """Optional soft dead-zone on the gaze control (per axis)."""
        if self.gaze_soft_hi <= 0.0 and self.gaze_soft_y_hi <= 0.0:
            return control
        magnitude = control.abs()
        wx = self._soft_weight(magnitude[:, 0], self.gaze_soft_lo, self.gaze_soft_hi)
        wy = self._soft_weight(magnitude[:, 1], self.gaze_soft_y_lo, self.gaze_soft_y_hi)
        weight = torch.stack([wx, wy], dim=1)
        return control * weight

    # -- render ----------------------------------------------------------
    def forward(
        self,
        image: torch.Tensor,
        motion_input: torch.Tensor,
        boxes: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, _, height, width = image.shape
        if boxes is None:
            boxes = self.predict_boxes(motion_input)
        if boxes.shape != (batch, 2, 4):
            raise ValueError(f"expected boxes (B,2,4), got {tuple(boxes.shape)}")
        boxes = boxes.to(image.dtype)
        # Directly wire the eye_gaze controls to an iris displacement, plus a
        # small learned residual.  A learned-only head was too easy for the
        # image loss to leave at zero.
        control = motion_input[
            :, [DIM_INDEX["eye_gaze_x"], DIM_INDEX["eye_gaze_y"]]
        ].to(image.dtype)
        control = self._gaze_response(control)
        direct = torch.stack(
            [-self.gaze_x_scale * control[:, 0], -self.gaze_y_scale * control[:, 1]], dim=-1
        )
        direct = direct[:, None, :].expand(batch, 2, 2)
        offset = direct + (
            torch.tanh(self.head(motion_input)).view(batch, 2, 2) * self.gaze_scale
        ).to(image.dtype)
        blink = motion_input[
            :, [DIM_INDEX["eye_blink_l"], DIM_INDEX["eye_blink_r"]]
        ].clamp(0.0, 1.0).to(image.dtype)

        xs = (torch.arange(width, device=image.device, dtype=image.dtype) + 0.5) / float(width)
        ys = (torch.arange(height, device=image.device, dtype=image.dtype) + 0.5) / float(height)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        if self.warp_only:
            warp_mask = (
                self.warp_mask if self.warp_mask_mode == "tight" else self.iris_mask
            )
            dx = torch.zeros(batch, height, width, device=image.device, dtype=image.dtype)
            dy = torch.zeros(batch, height, width, device=image.device, dtype=image.dtype)
            mask_total = torch.zeros(batch, height, width, device=image.device, dtype=image.dtype)
            for index in range(2):
                x0, y0, x1, y1 = (
                    boxes[:, index, 0], boxes[:, index, 1],
                    boxes[:, index, 2], boxes[:, index, 3],
                )
                cx = (x0 + x1) * 0.5
                cy = (y0 + y1) * 0.5
                half_w = ((x1 - x0) * 0.5).clamp_min(1e-4)
                half_h = ((y1 - y0) * 0.5).clamp_min(1e-4)
                u = (grid_x[None] - cx.view(batch, 1, 1)) / half_w.view(batch, 1, 1)
                v = (grid_y[None] - cy.view(batch, 1, 1)) / half_h.view(batch, 1, 1)
                uv = torch.stack([u, v], dim=-1)
                mask = F.grid_sample(
                    warp_mask[index : index + 1].expand(batch, -1, -1, -1).to(image.dtype),
                    uv,
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=True,
                )[:, 0]
                if self.warp_mask_union:
                    displaced = F.grid_sample(
                        warp_mask[index : index + 1].expand(batch, -1, -1, -1).to(image.dtype),
                        uv - offset[:, index, :].view(batch, 1, 1, 2),
                        mode="bilinear",
                        padding_mode="zeros",
                        align_corners=True,
                    )[:, 0]
                    mask = torch.maximum(mask, displaced)
                dx = dx + offset[:, index, 0].view(batch, 1, 1) * half_w.view(batch, 1, 1) * mask
                dy = dy + offset[:, index, 1].view(batch, 1, 1) * half_h.view(batch, 1, 1) * mask
                mask_total = torch.maximum(mask_total, mask)
            sample_x = 2.0 * (grid_x[None] - dx) - 1.0
            sample_y = 2.0 * (grid_y[None] - dy) - 1.0
            sample = torch.stack([sample_x, sample_y], dim=-1)
            warped = F.grid_sample(
                image, sample, mode="bicubic", padding_mode="border", align_corners=False
            )
            blend = mask_total.unsqueeze(1)
            return (image * (1.0 - blend) + warped * blend).clamp(0.0, 1.0)
        out = image
        for index in range(2):
            x0, y0, x1, y1 = boxes[:, index, 0], boxes[:, index, 1], boxes[:, index, 2], boxes[:, index, 3]
            cx = (x0 + x1) * 0.5
            cy = (y0 + y1) * 0.5
            half_w = ((x1 - x0) * 0.5).clamp_min(1e-4)
            half_h = ((y1 - y0) * 0.5).clamp_min(1e-4)
            u = (grid_x[None] - cx.view(batch, 1, 1)) / half_w.view(batch, 1, 1)
            v = (grid_y[None] - cy.view(batch, 1, 1)) / half_h.view(batch, 1, 1)
            openness = (1.0 - self.blink_scale * blink[:, index].view(batch, 1, 1)).clamp_min(0.05)
            r2 = u * u + (v / (0.55 * openness)) ** 2
            aperture = ((1.0 - r2) * 4.0).clamp(0.0, 1.0)
            uv = torch.stack([u, v], dim=-1)
            mask = F.grid_sample(
                self.iris_mask[index : index + 1].expand(batch, -1, -1, -1).to(image.dtype),
                uv,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=True,
            )
            # Shift the whole eye patch.  Multiplying the offset by the
            # *base* mask anchors the original iris and cancels the gaze.
            uv_iris = uv - offset[:, index, :].view(batch, 1, 1, 2)
            rgb = F.grid_sample(
                self.texture[index : index + 1].expand(batch, -1, -1, -1).to(image.dtype),
                uv_iris,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=True,
            )
            if self.iris_only:
                # The disc moves with the iris, otherwise the gaze shift would
                # be clipped back to the neutral iris footprint.
                mask_shifted = F.grid_sample(
                    self.iris_mask[index : index + 1].expand(batch, -1, -1, -1).to(image.dtype),
                    uv_iris,
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=True,
                )
                layer_alpha = mask_shifted * aperture.unsqueeze(1) * self.alpha
            else:
                layer_alpha = aperture.unsqueeze(1) * self.alpha
            out = out * (1.0 - layer_alpha) + rgb * layer_alpha
        return out.clamp(0.0, 1.0)
