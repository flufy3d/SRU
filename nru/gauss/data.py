"""Orbit dataset for A6 Gaussian feature splatting."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .model import Camera

__all__ = ["OrbitData", "load_orbit"]

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


@dataclass
class OrbitData:
    root: Path
    meta: dict
    images: torch.Tensor  # (V,3,H,W) float32 in [0,1]
    masks: torch.Tensor   # (V,1,H,W) float32 in [0,1]
    cameras: list[Camera]
    train_indices: list[int]
    val_indices: list[int]
    background: torch.Tensor  # (3,)

    @property
    def num_views(self) -> int:
        return int(self.images.shape[0])

    @property
    def resolution(self) -> int:
        return int(self.images.shape[-1])

    def view(self, index: int) -> tuple[torch.Tensor, torch.Tensor, Camera]:
        return self.images[index], self.masks[index], self.cameras[index]


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_orbit(
    root: str | Path = "data/gauss/orbit",
    *,
    feature_res: int = 128,
    device: str | torch.device = "cuda",
    val_azimuth_step: int = 9,
    load_images: bool = True,
) -> OrbitData:
    root = _resolve(root)
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    views = meta["views"]
    resolution = int(meta["resolution"][0])

    images = []
    masks = []
    if load_images:
        for view in views:
            img = Image.open(_resolve(view["view"])).convert("RGB")
            msk = Image.open(_resolve(view["mask"])).convert("L")
            if img.size != (resolution, resolution) or msk.size != (resolution, resolution):
                raise ValueError(f"unexpected image size for view {view['index']}")
            images.append(np.asarray(img, dtype=np.float32) / 255.0)
            masks.append(np.asarray(msk, dtype=np.float32)[None] / 255.0)
        images_t = torch.from_numpy(np.stack(images, 0)).permute(0, 3, 1, 2).contiguous()
        masks_t = torch.from_numpy(np.stack(masks, 0)).contiguous()
    else:
        images_t = torch.empty(0)
        masks_t = torch.empty(0)

    cameras = [
        Camera.from_meta(v, feature_res=feature_res, device=device)
        for v in views
    ]
    train_idx = []
    val_idx = []
    for i, view in enumerate(views):
        if int(view["azimuth_index"]) % int(val_azimuth_step) == 0:
            val_idx.append(i)
        else:
            train_idx.append(i)

    if load_images:
        bg_mask = (masks_t < 0.5).float()
        denom = bg_mask.sum().clamp_min(1.0)
        background = (images_t * bg_mask).sum(dim=(0, 2, 3)) / denom
        images_t = images_t.to(device)
        masks_t = masks_t.to(device)
        background = background.to(device)
    else:
        background = torch.tensor([0.35, 0.35, 0.35], device=device)

    return OrbitData(
        root=root,
        meta=meta,
        images=images_t,
        masks=masks_t,
        cameras=cameras,
        train_indices=train_idx,
        val_indices=val_idx,
        background=background,
    )
