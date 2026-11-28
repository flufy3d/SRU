"""tools/board_clip.py 的离线测试：机位导出与 inputs.bin 读取（不碰板卡、不渲染）。"""

from __future__ import annotations

import numpy as np

from tools import board_clip


def test_shot_upper_fields():
    sh = board_clip.shot("upper")
    assert sh["camera"]["width"] == 800 and sh["camera"]["height"] == 600
    assert sh["camera"]["bspline"] == 0 and sh["buckets"] == 64
    assert len(sh["view"]) == 16 and sh["view"][15] == 1 << sh["view_frac_bits"]
    assert 0 < sh["shade"]["inv2f"] <= 256
    assert sh["switches"] == 0x3E


def test_read_inputs_roundtrip(tmp_path):
    rng = np.random.default_rng(1)
    n, ne, nb = 3, 5, 4
    w = rng.integers(0, 65537, (n, ne)).astype("<u4")
    rot = rng.integers(-16384, 16385, (n, nb, 3, 3)).astype("<i4")
    tr = rng.integers(-(1 << 23), 1 << 23, (n, nb, 3)).astype("<i4")
    with open(tmp_path / "inputs.bin", "wb") as f:
        np.array([0x31504E49, n, ne, nb], "<u4").tofile(f)
        for k in range(n):
            w[k].tofile(f)
            rot[k].tofile(f)
            tr[k].tofile(f)
    gw, grot, gtr = board_clip.read_inputs(tmp_path / "inputs.bin")
    assert np.array_equal(gw, w) and np.array_equal(grot, rot) and np.array_equal(gtr, tr)
