"""SRU 测试的公共夹具。"""

from __future__ import annotations

import os

import pytest

from sru.core import quantize
from sru.scene.raster import Camera, look_at
from sru.scene.scenes import teapot, torus


def _cam():
    return Camera(width=800, height=600, view=look_at((0.0, 2.2, 4.0), (0, 0, 0)))


@pytest.fixture(scope="session")
def rtl_sim_level() -> str:
    """RTL 仿真级别：环境变量 `SRU_RTL_SIM` 取 `smoke`（默认）或 `all`。

    smoke：只跑 `tests/test_rtl_sim.py` 与 `tests/test_rtl_dice_front.py` 的仿真；
    all：跑全部 RTL 测试文件的仿真（`SRU_RTL_SIM=all`）。
    """
    level = os.environ.get("SRU_RTL_SIM", "smoke").strip().lower()
    if level not in ("smoke", "all"):
        level = "smoke"
    return level


@pytest.fixture(scope="session")
def asset_m41():
    """正式资产 `tmp/m41_shade.sru`，整个测试会话只读一次（读一次约 2 秒）；文件不在就跳过。"""
    from pathlib import Path

    from sru.asset.format import read_sru

    path = Path(__file__).resolve().parents[1] / "tmp" / "m41_shade.sru"
    if not path.exists():
        pytest.skip(f"缺少 {path}")
    return read_sru(path)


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
