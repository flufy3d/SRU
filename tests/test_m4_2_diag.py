"""M4.2 补做的对照工具单测（不读资产、不渲染）。

只测 A 里新加的两个纯函数：查看器可见性图（两张 Lambert 之比）与掩码度量，
以及查看器 target 抬高带来的光向差。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import m4_2_diag as D  # noqa: E402


def test_viewer_visibility_is_ratio(tmp_path):
    d = tmp_path
    lit = np.zeros((4, 4, 3), np.uint8)
    lit[..., :] = 100
    lit[0, :, :] = 0                       # 没有信号的行
    on = lit.copy()
    on[1, 1] = 50                          # 半亮 = 0.5
    on[2, 2] = 0                           # 全暗 = 0
    Image.fromarray(on).save(d / "case_0000.png")
    Image.fromarray(lit).save(d / "case_0000_lit.png")
    vis = D.viewer_visibility(d, "case")
    assert vis is not None
    assert abs(float(vis[1, 1]) - 0.5) < 1e-9
    assert float(vis[2, 2]) == 0.0
    assert abs(float(vis[3, 3]) - 1.0) < 1e-9
    assert np.isnan(vis[0, 0])             # lit=0 的行被排除


def test_metrics_identical_and_shifted():
    a = np.zeros((20, 20), bool)
    a[5:12, 5:12] = True
    reg = np.ones((20, 20), bool)
    m = D.metrics(a, a, reg)
    assert m["iou"] == 1.0 and m["boundary_mean_px"] == 0.0
    b = np.zeros_like(a)
    b[5:12, 7:14] = True
    m2 = D.metrics(a, b, reg)
    assert 0.0 < m2["iou"] < 1.0
    assert m2["boundary_mean_px"] > 0.5


def test_shadow_target_lift_is_about_11_degrees():
    a = D.dir_for_target(0.0)
    b = D.dir_for_target(0.9)
    ang = np.degrees(np.arccos(np.clip(float(a @ b), -1.0, 1.0)))
    assert 10.0 < ang < 12.0                   # 旧 target (0,0.9,0) 的光向差
    assert np.allclose(a, np.array([1.4, 2.8, 3.2]) / np.linalg.norm([1.4, 2.8, 3.2]))
