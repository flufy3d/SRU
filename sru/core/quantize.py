"""离线量化：浮点场景与相机 -> 整数定点输入（允许使用浮点）。"""

from __future__ import annotations

import numpy as np

from . import golden

CTRL_FRAC_BITS = 12
MATRIX_FRAC_BITS = 12


def quantize_scene(scene):
    ctrl_q = np.rint(np.asarray(scene.ctrl, dtype=np.float64) * (1 << CTRL_FRAC_BITS)).astype(np.int64)
    return ctrl_q, scene.index, scene.basis


def quantize_camera(cam, rate: float = 1.0):
    view = np.asarray(cam.view, dtype=np.float64)
    view_q = np.rint(view * (1 << MATRIX_FRAC_BITS)).astype(np.int64)
    focal_q = int(round(float(cam.focal)))
    near_q = int(round(float(cam.near) * (1 << CTRL_FRAC_BITS)))
    return golden.CameraI(
        width=int(cam.width),
        height=int(cam.height),
        view=view_q,
        focal=focal_q,
        near=near_q,
        rate=int(round(rate * 16)),
    )


def render_scene(scene, cam, rate: float = 1.0, max_k: int = None, k_cap: int = None, split_max_depth: int = None, order=None, density_mode=None, density_safety=None, visibility=None, g_px=None, **kwargs):
    """便捷封装：浮点场景 + 相机 -> 全定点 golden 帧。

    visibility=None 时用 `golden.VISIBILITY_DEFAULT`（M1.8 起是 microquad）。
    """
    if max_k is None:
        max_k = golden.MAX_K
    ctrl_q, index, basis = quantize_scene(scene)
    cam_q = quantize_camera(cam, rate=rate)
    return golden.render(ctrl_q, index, basis, cam_q, max_k=max_k, k_cap=k_cap, split_max_depth=split_max_depth, order=order, density_mode=density_mode, density_safety=density_safety, visibility=visibility, g_px=g_px, **kwargs)
