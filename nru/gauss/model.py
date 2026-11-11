"""Minimal 3D Gaussian feature splatting for NRU A6.

One Gaussian carries

    position (3), log_scale (3), quaternion (4), opacity logit (1), feature (16)

Features are rasterised at ``feature_res`` (64 or 128) with a vectorised EWA
splat, upsampled bilinearly to the output resolution (256), and decoded by the
A2 ``renderer.char_decoder`` 1x1-conv pixel MLP (16 -> 32 -> 32 -> 3/4).

The splat is *order independent*: per pixel we accumulate

    A(p) = sum_i opacity_i * exp(-0.5 (p-mu_i)^T Sigma_i^-1 (p-mu_i))
    alpha(p) = 1 - exp(-A(p))
    feat(p) = sum_i a_i f_i / (sum_i a_i + eps)

i.e. a soft-depth weighted average instead of a depth-sorted alpha composite.
This avoids a global sort (which is slow in pure PyTorch) and is differentiable
everywhere.  It is an approximation: overlapping front/back surfaces blend
instead of occluding.  With back-face culling enabled (default) the effect is
small for the closed grey-model bust.

Work is reduced with per-Gaussian 3-sigma bounding boxes, bucketed by integer
radius so each bucket is one batched tensor operation.  There is no Python loop
over individual Gaussians.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "Camera",
    "GaussianFeatureModel",
    "make_pixel_decoder",
    "load_a2_decoder",
    "quat_to_matrix",
    "quat_from_normal",
    "find_a2_checkpoint",
]


# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------


@dataclass
class Camera:
    """Pinhole camera; ``p_cam = R @ p_world + t`` with -Z forward, +Y up."""

    R: torch.Tensor  # (3,3) world -> camera rotation
    t: torch.Tensor  # (3,)  world -> camera translation
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    name: str = ""

    @classmethod
    def from_meta(cls, view: dict, feature_res: int | None = None,
                  device: str | torch.device = "cpu") -> "Camera":
        m = torch.as_tensor(view["world_to_camera"], dtype=torch.float32, device=device)
        width = int(view["resolution"][0])
        height = int(view["resolution"][1])
        scale = 1.0 if feature_res is None else float(feature_res) / float(width)
        return cls(
            R=m[:3, :3].contiguous(),
            t=m[:3, 3].contiguous(),
            fx=float(view["fx_px"]) * scale,
            fy=float(view["fy_px"]) * scale,
            cx=float(view["cx_px"]) * scale,
            cy=float(view["cy_px"]) * scale,
            width=int(round(width * scale)),
            height=int(round(height * scale)),
            name=str(view.get("index", "")),
        )

    @property
    def center(self) -> torch.Tensor:
        """Camera centre in world space."""
        return -(self.R.transpose(0, 1) @ self.t)


# ---------------------------------------------------------------------------
# Quaternion helpers
# ---------------------------------------------------------------------------


def quat_to_matrix(q: torch.Tensor) -> torch.Tensor:
    """(N,4) wxyz quaternion -> (N,3,3) rotation matrix (local -> world)."""
    q = q / (q.norm(dim=-1, keepdim=True) + 1e-9)
    w, x, y, z = q.unbind(-1)
    two = 2.0
    row0 = torch.stack([1 - two * (y * y + z * z), two * (x * y - w * z), two * (x * z + w * y)], -1)
    row1 = torch.stack([two * (x * y + w * z), 1 - two * (x * x + z * z), two * (y * z - w * x)], -1)
    row2 = torch.stack([two * (x * z - w * y), two * (y * z + w * x), 1 - two * (x * x + y * y)], -1)
    return torch.stack([row0, row1, row2], -2)


def quat_from_normal(normals: torch.Tensor) -> torch.Tensor:
    """Shortest-arc quaternion rotating local +Z onto each unit normal.

    The tangent roll is arbitrary; the tangent scales are isotropic so it does
    not matter.
    """
    n = normals / (normals.norm(dim=-1, keepdim=True) + 1e-9)
    q = torch.zeros(n.shape[0], 4, dtype=n.dtype, device=n.device)
    q[:, 0] = 1.0 + n[:, 2]
    q[:, 1] = -n[:, 1]
    q[:, 2] = n[:, 0]
    degenerate = n[:, 2] < -0.9999
    if degenerate.any():
        q[degenerate] = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=n.dtype, device=n.device)
    return q / (q.norm(dim=-1, keepdim=True) + 1e-9)


# ---------------------------------------------------------------------------
# Pixel decoder (A2 compatible)
# ---------------------------------------------------------------------------


def make_pixel_decoder(channels: int = 16, hidden: int = 32) -> nn.Sequential:
    """Same structure as ``WarpedFeatureRenderer.char_decoder``."""
    return nn.Sequential(
        nn.Conv2d(channels, hidden, 1),
        nn.SiLU(inplace=True),
        nn.Conv2d(hidden, hidden, 1),
        nn.SiLU(inplace=True),
        nn.Conv2d(hidden, 4, 1),
    )


def find_a2_checkpoint(preferred: Sequence[str] | None = None) -> Path | None:
    """Best A2 ``runs/*/best.pth`` (``runs/train_256`` first when present).

    ``runs/`` is shared with other agents, so transient smoke-test checkpoints
    appear and disappear.  Rank candidates by the checkpoint's own
    ``best_psnr`` (then mtime) instead of blindly taking the newest file.
    """
    root = Path(__file__).resolve().parent.parent.parent
    candidates: list[Path] = []
    if preferred:
        candidates += [root / p for p in preferred]
    train_256 = root / "runs" / "train_256" / "best.pth"
    if train_256.exists():
        candidates.append(train_256)
    runs = root / "runs"
    if runs.is_dir():
        for p in runs.glob("*/best.pth"):
            candidates.append(p)
    candidates = [p for p in candidates if p.exists()]
    if not candidates:
        return None

    def score(path: Path) -> tuple[float, float]:
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else {}
            has_decoder = any(k.startswith("renderer.char_decoder.") for k in state)
            psnr = float(ckpt.get("best_psnr", float("-inf"))) if has_decoder else float("-inf")
        except Exception:
            psnr = float("-inf")
        return psnr, float(path.stat().st_mtime)

    # runs/train_256 wins outright when present (spec preference).
    if train_256.exists():
        return train_256
    return max(candidates, key=score)


def load_a2_decoder(decoder: nn.Module, checkpoint: str | Path) -> dict:
    """Load ``renderer.char_decoder.*`` weights from an A2 checkpoint."""
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    prefix = "renderer.char_decoder."
    sub = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    if not sub:
        raise KeyError(f"no {prefix}* tensors in {checkpoint}")
    missing, unexpected = decoder.load_state_dict(sub, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"decoder load mismatch: missing={missing} unexpected={unexpected}")
    return {
        "checkpoint": str(checkpoint),
        "global_step": int(ckpt.get("global_step", -1)) if isinstance(ckpt, dict) else -1,
        "best_psnr": float(ckpt.get("best_psnr", float("nan"))) if isinstance(ckpt, dict) else float("nan"),
        "model_config": ckpt.get("model_config", {}) if isinstance(ckpt, dict) else {},
    }


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class GaussianFeatureModel(nn.Module):
    """A trainable set of 3D feature Gaussians + the A2 pixel decoder."""

    def __init__(
        self,
        means: torch.Tensor,
        scales: torch.Tensor,
        quats: torch.Tensor,
        opacity_logits: torch.Tensor,
        features: torch.Tensor,
        decoder: nn.Module | None = None,
        *,
        feature_dim: int = 16,
        feature_res: int = 128,
        output_res: int = 256,
        background: Sequence[float] = (0.35, 0.35, 0.35),
        backface_cull: bool = True,
        scale_min: float = 1e-4,
        scale_max: float = 0.02,
        radius_max: int = 12,
        window_radius: int = 6,
        weight_floor: float = 1e-4,
        low_pass_px2: float = 0.3,
    ) -> None:
        super().__init__()
        num = means.shape[0]
        self.num_gaussians = int(num)
        self.feature_dim = int(feature_dim)
        self.feature_res = int(feature_res)
        self.output_res = int(output_res)
        self.backface_cull = bool(backface_cull)
        self.scale_min = float(scale_min)
        self.scale_max = float(scale_max)
        self.radius_max = int(radius_max)
        self.window_radius = int(window_radius)
        self.weight_floor = float(weight_floor)
        self.low_pass_px2 = float(low_pass_px2)

        if means.shape != (num, 3) or scales.shape != (num, 3):
            raise ValueError("bad Gaussian mean/scale shape")
        if quats.shape != (num, 4) or features.shape != (num, self.feature_dim):
            raise ValueError("bad Gaussian quaternion/feature shape")
        if opacity_logits.shape != (num,):
            raise ValueError("bad opacity shape")

        self.means = nn.Parameter(means.float().contiguous())
        self.log_scales = nn.Parameter(torch.log(scales.float().clamp_min(1e-6)).contiguous())
        self.quats = nn.Parameter(quats.float().contiguous())
        self.opacity_logits = nn.Parameter(opacity_logits.float().contiguous())
        self.features = nn.Parameter(features.float().contiguous())
        self.decoder = decoder if decoder is not None else make_pixel_decoder(self.feature_dim)
        self.register_buffer("background", torch.tensor(list(background), dtype=torch.float32))
        self.register_buffer("_last_contrib", torch.zeros((), dtype=torch.float32))
        self.register_buffer("_last_visible", torch.zeros((), dtype=torch.float32))
        # Fixed splat window: cached offsets and Gaussian index per window pixel.
        k = 2 * self.window_radius + 1
        offs = torch.arange(-self.window_radius, self.window_radius + 1, dtype=torch.long)
        win_dy, win_dx = torch.meshgrid(offs, offs, indexing="ij")
        self.register_buffer("_win_dx", win_dx, persistent=False)
        self.register_buffer("_win_dy", win_dy, persistent=False)
        self.register_buffer("_gsel", torch.arange(num).repeat_interleave(k * k), persistent=False)

    # -- geometry --------------------------------------------------------
    def _scales(self) -> torch.Tensor:
        return torch.exp(self.log_scales).clamp(self.scale_min, self.scale_max)

    def _project(self, cam: Camera) -> dict:
        """Project all Gaussians. Everything is (N,...) in feature pixels."""
        means = self.means
        scales = self._scales()
        rot = quat_to_matrix(self.quats)
        # World covariance Sigma = R diag(s^2) R^T.
        s2 = scales * scales
        cov = rot * s2[:, None, :]  # (N,3,3) columns scaled
        cov = cov @ rot.transpose(1, 2)

        p = means @ cam.R.transpose(0, 1) + cam.t  # (N,3) camera space
        z = -p[:, 2]
        valid = z > 0.05

        fx, fy, cx, cy = cam.fx, cam.fy, cam.cx, cam.cy
        z_safe = z.clamp_min(1e-6)
        u = fx * p[:, 0] / z_safe + cx
        v = cy - fy * p[:, 1] / z_safe

        # d(u,v)/d(p_cam)
        j = torch.zeros(means.shape[0], 2, 3, dtype=means.dtype, device=means.device)
        j[:, 0, 0] = fx / z_safe
        j[:, 0, 2] = -fx * p[:, 0] / (z_safe * z_safe)
        j[:, 1, 1] = -fy / z_safe
        j[:, 1, 2] = fy * p[:, 1] / (z_safe * z_safe)
        # d(u,v)/d(world) = J @ R
        m = j @ cam.R  # (N,2,3)
        cov2 = (m @ cov) @ m.transpose(1, 2)
        eps = self.low_pass_px2
        cov2 = cov2 + torch.eye(2, dtype=cov2.dtype, device=cov2.device) * eps
        a = cov2[:, 0, 0]
        b = cov2[:, 0, 1]
        c = cov2[:, 1, 1]
        det = (a * c - b * b).clamp_min(1e-12)
        mid = 0.5 * (a + c)
        lam = mid + torch.sqrt((mid * mid - det).clamp_min(0.0))
        radius = torch.ceil(3.0 * torch.sqrt(lam.clamp_min(0.0))).clamp(1, self.radius_max)
        radius = radius.to(torch.long)

        if self.backface_cull:
            normal = rot[:, :, 2]  # local +Z is the surfel normal
            to_cam = cam.center[None, :] - means
            facing = (normal * to_cam).sum(-1) > 0.0
            valid = valid & facing

        # Only keep Gaussians whose 3-sigma box intersects the image.
        r = radius.to(means.dtype)
        in_image = (u + r >= 0) & (u - r < cam.width) & (v + r >= 0) & (v - r < cam.height)
        valid = valid & in_image
        return {
            "valid": valid,
            "u": u,
            "v": v,
            "radius": radius,
            "cov2": cov2,
            "inv_det": 1.0 / det,
        }

    @torch.no_grad()
    def coverage_stats(self, cam: Camera) -> dict:
        """Count visible Gaussians and (Gaussian, pixel) pairs without rasterising."""
        proj = self._project(cam)
        valid = proj["valid"]
        radius = proj["radius"][valid]
        # Pixels inside the 3-sigma square, clipped to the image, per radius bucket.
        pairs = torch.zeros((), dtype=torch.float64, device=self.means.device)
        u = proj["u"][valid]
        v = proj["v"][valid]
        for r in range(1, self.radius_max + 1):
            sel = radius == r
            if not bool(sel.any()):
                continue
            k = 2 * r + 1
            x0 = torch.round(u[sel] - 0.5).to(torch.long) - r
            y0 = torch.round(v[sel] - 0.5).to(torch.long) - r
            nx = (torch.clamp(x0 + k, max=cam.width) - torch.clamp(x0, min=0)).clamp_min(0)
            ny = (torch.clamp(y0 + k, max=cam.height) - torch.clamp(y0, min=0)).clamp_min(0)
            pairs += (nx * ny).double().sum()
        return {
            "visible_gaussians": int(valid.sum()),
            "contributions": int(pairs.item()),
            "feature_pixels": int(cam.width * cam.height),
        }

    # -- rasterisation ---------------------------------------------------
    def rasterize(self, cam: Camera) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (features (C,H,W), alpha (1,H,W)) at feature resolution.

        Single fixed window of ``window_radius`` pixels around every Gaussian.
        No per-radius bucketing, no boolean masking, no device-to-host sync:
        Gaussians outside the image get weight 0 (their clamped pixel index is
        harmless and their accumulated contribution is exactly zero).
        """
        proj = self._project(cam)
        valid = proj["valid"]
        u = proj["u"]
        v = proj["v"]
        cov2 = proj["cov2"]
        inv_det = proj["inv_det"]
        a_cov = cov2[:, 0, 0]
        b_cov = cov2[:, 0, 1]
        c_cov = cov2[:, 1, 1]
        opacity = torch.sigmoid(self.opacity_logits)

        h, w = cam.height, cam.width
        r = self.window_radius
        k = 2 * r + 1
        dx = self._win_dx.to(u.device)
        dy = self._win_dy.to(u.device)
        base_x = torch.round(u - 0.5).to(torch.long)[:, None, None]
        base_y = torch.round(v - 0.5).to(torch.long)[:, None, None]
        xs = base_x + dx[None, :, :]  # (N,k,k) pixel indices
        ys = base_y + dy[None, :, :]
        inb = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        xc = xs.clamp(0, w - 1)
        yc = ys.clamp(0, h - 1)

        # Offset from the continuous Gaussian mean to pixel centres.
        ddx = (xc.to(u.dtype) + 0.5) - u[:, None, None]
        ddy = (yc.to(u.dtype) + 0.5) - v[:, None, None]
        ia = inv_det[:, None, None]
        aa = a_cov[:, None, None]
        bb = b_cov[:, None, None]
        cc = c_cov[:, None, None]
        q = ia * (cc * ddx * ddx - 2.0 * bb * ddx * ddy + aa * ddy * ddy)
        weight = torch.exp(-0.5 * q)
        weight = weight * (inb & valid[:, None, None]).to(u.dtype)

        pix = (yc * w + xc).reshape(-1)
        wflat = weight.reshape(-1)
        gsel = self._gsel.to(u.device)
        a_val = wflat * opacity[gsel]
        contrib = torch.empty(a_val.shape[0], self.feature_dim + 1,
                              dtype=u.dtype, device=u.device)
        contrib[:, 0] = a_val
        contrib[:, 1:] = a_val[:, None] * self.features[gsel]

        acc = torch.zeros(h * w, self.feature_dim + 1, dtype=u.dtype, device=u.device)
        acc.index_add_(0, pix, contrib)

        acc_a = acc[:, 0]
        feat = acc[:, 1:] / (acc_a[:, None] + 1e-6)
        alpha = 1.0 - torch.exp(-acc_a)
        # Non-trainable counters for the compute report.
        self._last_contrib.fill_(contrib.shape[0])
        return (
            feat.transpose(0, 1).reshape(self.feature_dim, h, w),
            alpha.reshape(1, h, w),
        )

    # -- forward ---------------------------------------------------------
    def forward(self, cameras: Sequence[Camera]) -> dict[str, torch.Tensor]:
        """Render a batch of cameras.

        Returns ``image`` (B,3,H,W), ``alpha`` (B,1,H,W), ``rgb`` (B,3,H,W),
        ``splat_alpha`` (B,1,H,W), ``feat`` (B,C,H,W).
        """
        feats = []
        alphas = []
        for cam in cameras:
            f, a = self.rasterize(cam)
            feats.append(f)
            alphas.append(a)
        feat = torch.stack(feats, 0)
        splat_alpha = torch.stack(alphas, 0)

        size = (self.output_res, self.output_res)
        feat_up = F.interpolate(feat, size=size, mode="bilinear", align_corners=False)
        splat_alpha_up = F.interpolate(splat_alpha, size=size, mode="bilinear", align_corners=False)

        out = self.decoder(feat_up)
        rgb = torch.sigmoid(out[:, :3])
        alpha = torch.sigmoid(out[:, 3:4])
        bg = self.background[None, :, None, None]
        image = alpha * rgb + (1.0 - alpha) * bg
        return {
            "image": image,
            "alpha": alpha,
            "rgb": rgb,
            "splat_alpha": splat_alpha_up,
            "feat": feat,
        }

    # -- accounting ------------------------------------------------------
    def num_parameters(self, trainable_only: bool = False) -> int:
        params = self.parameters()
        return int(sum(p.numel() for p in params if (p.requires_grad or not trainable_only)))

    @torch.no_grad()
    def frame_macs(self, camera: Camera, projection_macs: int = 120,
                   contribution_macs: int = 24) -> dict:
        """Rough MAC count for one frame at this camera's feature resolution."""
        stats = self.coverage_stats(camera)
        c = self.feature_dim
        gauss = self.num_gaussians * projection_macs
        splat = stats["contributions"] * contribution_macs
        up_feat = 4 * c * self.output_res * self.output_res
        up_alpha = 4 * 1 * self.output_res * self.output_res
        decoder = (c * 32 + 32 * 32 + 32 * 4) * self.output_res * self.output_res
        total = gauss + splat + up_feat + up_alpha + decoder
        return {
            **stats,
            "feature_res": int(camera.width),
            "gaussian_macs": int(gauss),
            "splat_macs": int(splat),
            "upsample_macs": int(up_feat + up_alpha),
            "decoder_macs": int(decoder),
            "total_macs": int(total),
            "gmacs_per_frame": total / 1e9,
            "gmacs_per_second_60fps": total * 60.0 / 1e9,
        }
