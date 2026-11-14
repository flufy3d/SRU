"""离线量化：浮点场景与相机 -> 整数定点输入（允许使用浮点）。"""

from __future__ import annotations

import numpy as np

from .golden import CameraI

CTRL_FRAC_BITS = 12
MATRIX_FRAC_BITS = 12


def quantize_scene(scene):
    ctrl_q = np.rint(np.asarray(scene.ctrl, dtype=np.float64) * (1 << CTRL_FRAC_BITS)).astype(np.int64)
    return ctrl_q, scene.index, scene.basis


def quantize_camera(cam, rate: float = 2.0):
    view = np.asarray(cam.view, dtype=np.float64)
    view_q = np.rint(view * (1 << MATRIX_FRAC_BITS)).astype(np.int64)
    focal_q = int(round(float(cam.focal)))
    near_q = int(round(float(cam.near) * (1 << CTRL_FRAC_BITS)))
    return CameraI(
        width=int(cam.width),
        height=int(cam.height),
        view=view_q,
        focal=focal_q,
        near=near_q,
        rate=int(round(rate)),
    )