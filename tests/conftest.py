"""SRU 测试的公共夹具。"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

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


# --------------------------------------------------------------------------- 主机运行时库

HOST = Path(__file__).resolve().parents[1] / "board" / "host"
RT_SOURCES = ["rt_asset.c", "rt_dev.c", "rt_skel.c", "rt_cage.c", "rt_face.c", "rt_camera.c",
              "third_party/cjson/cJSON.c", "bar_mock.c"]


@pytest.fixture(scope="session")
def rt(tmp_path_factory):
    """编出模拟后端的运行时库 DLL（与 build.ps1 -Lib 同样的源文件与选项），整个会话只编一次。"""
    from tests.test_board_host import _gcc_candidates

    gcc = next((p for p in _gcc_candidates() if Path(p).is_file()), None)
    if not gcc:
        pytest.skip("找不到 gcc")
    out_dir = tmp_path_factory.mktemp("sru_rt")
    out = out_dir / "sru_rt_mock.dll"
    cmd = [gcc, "-O2", "-mavx2", "-Wall", "-Wextra", "-std=c11", "-DSRU_RT_BUILD_DLL",
           "-shared", "-static", "-o", str(out)] + [str(HOST / s) for s in RT_SOURCES] + ["-lws2_32"]
    env = os.environ.copy()
    env["PATH"] = str(Path(gcc).parent) + os.pathsep + env.get("PATH", "")
    proc = subprocess.run(cmd, cwd=HOST, env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, f"编译运行时库失败：\n{proc.stdout}\n{proc.stderr}"
    assert "warning:" not in proc.stderr, f"编译有警告：\n{proc.stderr}"
    os.environ["SRU_RT_DLL_DIR"] = str(out_dir)
    os.environ["SRU_MOCK_DDR"] = str(out_dir / "mock_ddr.bin")
    from sru.board import rt as rtmod

    rtmod.load(mock=True)
    return rtmod
