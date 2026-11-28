"""轨道相机（运行时库 `board/host/rt_camera.c`）与 Python 的相机量化、查看器灯光对拍。

计划书已定事项第 68 条：`sru_live` 的鼠标视角在 C 里算整数视图矩阵与视图空间灯光方向，
这一步属主机浮点段，以 C 为准；这里核对它与 `look_at` + `quantize_camera`、`viewer_lights`
在随机轨道参数上逐项相同。`rt` fixture 在 tests/conftest.py。
"""

from __future__ import annotations

import numpy as np
import pytest

from sru.core import quantize
from sru.scene.raster import Camera, look_at
from sru.shading import shade


@pytest.fixture(scope="module")
def cam(rt):
    from sru.board import rt_camera

    return rt_camera


def _python(eye, target):
    cq = quantize.quantize_camera(Camera(width=800, height=600, fov_y_deg=30.0,
                                         view=look_at(eye, target)))
    lt = shade.viewer_lights(cq.view)
    return np.asarray(cq.view, dtype=np.int64), lt


def test_upper_preset(cam):
    """初始机位（胸像）：与 tools/board_clip.py::shot 导出的视图矩阵、灯光相同。"""
    from sru.asset.bake import PRESETS

    eye, target, _ = PRESETS["upper"]
    got_eye = cam.orbit_eye(target, 1.75, 0.0, 0.0)
    np.testing.assert_allclose(got_eye, eye, atol=1e-12)
    view, lt = _python(eye, target)
    np.testing.assert_array_equal(cam.view_q12(eye, target), view)
    dirs, hemi = cam.lights(view)
    np.testing.assert_array_equal(dirs, lt.dirs_q14)
    np.testing.assert_array_equal(hemi, lt.hemi_dir_q14)


def test_random_orbits(cam):
    rng = np.random.default_rng(68)
    for _ in range(2000):
        target = rng.uniform([-0.5, 0.2, -0.5], [0.5, 1.8, 0.5])
        eye = cam.orbit_eye(target, rng.uniform(0.4, 5.0), rng.uniform(-180, 180),
                            rng.uniform(-85, 85))
        view, lt = _python(eye, target)
        np.testing.assert_array_equal(cam.view_q12(eye, target), view, err_msg=str(eye))
        dirs, hemi = cam.lights(view)
        np.testing.assert_array_equal(dirs, lt.dirs_q14, err_msg=str(eye))
        np.testing.assert_array_equal(hemi, lt.hemi_dir_q14, err_msg=str(eye))


def test_degenerate(cam):
    with pytest.raises(ValueError):
        cam.view_q12((0.0, 1.0, 0.0), (0.0, 1.0, 0.0))     # 与目标点重合
    with pytest.raises(ValueError):
        cam.view_q12((0.0, 3.0, 0.0), (0.0, 1.0, 0.0))     # 视线平行于 +Y
