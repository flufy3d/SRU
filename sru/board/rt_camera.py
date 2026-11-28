"""轨道相机的 ctypes 绑定（运行时库 `board/host/rt_camera.c`，`sru_live` 的鼠标视角）。

只给测试与对拍用：核对 C 的 look_at + 视图矩阵量化与视图空间灯光方向，和
`sru/scene/raster.py::look_at`、`sru/core/quantize.py::quantize_camera`、
`sru/shading/shade.py::viewer_lights` 相同（计划书已定事项第 68 条）。
"""

from __future__ import annotations

import ctypes as C

import numpy as np

from sru.board.rt import Shade


class Orbit(C.Structure):
    """`sru_orbit_t`。"""

    _fields_ = [("target", C.c_double * 3), ("distance", C.c_double),
                ("yaw_deg", C.c_double), ("pitch_deg", C.c_double)]


_DECLARED: set[int] = set()


def _lib(mock: bool = True) -> C.CDLL:
    from sru.board import rt

    lib = rt.load(mock)
    if id(lib) in _DECLARED:
        return lib
    P = C.POINTER
    sig = {
        "sru_camera_orbit_eye": (C.c_int, [P(Orbit), P(C.c_double)]),
        "sru_camera_view_q12": (C.c_int, [P(C.c_double), P(C.c_double), P(C.c_int64)]),
        "sru_camera_lights": (C.c_int, [P(C.c_int64), P(Shade)]),
    }
    for name, (res, args) in sig.items():
        f = getattr(lib, name)
        f.restype = res
        f.argtypes = args
    _DECLARED.add(id(lib))
    return lib


def _err(lib) -> str:
    return lib.sru_rt_last_error().decode("utf-8", "replace")


def orbit_eye(target, distance, yaw_deg, pitch_deg, mock: bool = True) -> np.ndarray:
    lib = _lib(mock)
    o = Orbit((C.c_double * 3)(*target), distance, yaw_deg, pitch_deg)
    eye = (C.c_double * 3)()
    if lib.sru_camera_orbit_eye(C.byref(o), eye) != 0:
        raise ValueError(_err(lib))
    return np.array(eye[:], dtype=np.float64)


def view_q12(eye, target, mock: bool = True) -> np.ndarray:
    lib = _lib(mock)
    out = (C.c_int64 * 16)()
    if lib.sru_camera_view_q12((C.c_double * 3)(*eye), (C.c_double * 3)(*target), out) != 0:
        raise ValueError(_err(lib))
    return np.array(out[:], dtype=np.int64).reshape(4, 4)


def lights(view_q, mock: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """(三盏方向光 (3,3) Q1.14, 半球光方向 (3,) Q1.14)。"""
    lib = _lib(mock)
    v = (C.c_int64 * 16)(*[int(x) for x in np.asarray(view_q).reshape(-1)])
    s = Shade()
    if lib.sru_camera_lights(v, C.byref(s)) != 0:
        raise ValueError(_err(lib))
    dirs = np.array([[s.light_dir[i][k] for k in range(3)] for i in range(3)], dtype=np.int64)
    return dirs, np.array(s.hemi_dir[:], dtype=np.int64)
