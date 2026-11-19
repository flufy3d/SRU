"""共享的会话级夹具：800×600 点采样整帧（M1.3/M1.4 验收测试共用，省一次渲染）。"""

from __future__ import annotations

import pytest

from sru.core import quantize
from sru.scene.raster import Camera, look_at
from sru.scene.scenes import teapot, torus


def _cam():
    return Camera(width=800, height=600, view=look_at((0.0, 2.2, 4.0), (0, 0, 0)))


@pytest.fixture(scope="session")
def point_frame_teapot_800():
    scene = teapot()
    cam = _cam()
    return quantize.render_scene(scene, cam, rate=1.0, visibility="point"), scene, cam


@pytest.fixture(scope="session")
def point_frame_torus_800():
    scene = torus()
    cam = _cam()
    return quantize.render_scene(scene, cam, rate=1.0, visibility="point"), scene, cam
