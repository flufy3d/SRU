"""A6: minimal trainable 3D Gaussian feature splatting (pre-research)."""

from .model import (
    Camera,
    GaussianFeatureModel,
    find_a2_checkpoint,
    load_a2_decoder,
    make_pixel_decoder,
    quat_from_normal,
    quat_to_matrix,
)

__all__ = [
    "Camera",
    "GaussianFeatureModel",
    "find_a2_checkpoint",
    "load_a2_decoder",
    "make_pixel_decoder",
    "quat_from_normal",
    "quat_to_matrix",
]
