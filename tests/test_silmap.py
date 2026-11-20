"""阴影轮廓图（Sen et al. 2003）的整数查询：合成直边，小分辨率，< 2 s。"""

from __future__ import annotations

import numpy as np

from sru.shading import dsm, silmap
from tests.test_dsm import setup_scene


def _edge_case(a, b, res=64):
    """遮挡体在 x < a + b·y（纹素坐标）一侧；深度图在纹素中心采样。"""
    yy, xx = np.mgrid[0:res, 0:res] + 0.5
    depth = np.where(xx < a + b * yy, 100, dsm.DSM_DEPTH_EMPTY).astype(np.uint16)
    pt = np.full((res, res), silmap.EMPTY, np.uint8)
    for j in range(res - 1):
        xe = a + b * (j + 1.0)
        i = int(np.floor(xe - 0.5))
        if 0 <= i < res - 1:
            pt[j, i] = (min(int((xe - (i + 0.5)) * 16), 15) << 4) | 8
    return depth, pt


def test_silhouette_points_beat_plain_depth_map_on_slanted_edges():
    frame, camq, fr, _single, _inside = setup_scene(64)
    px, py, _zq, cov = dsm._light_coords(frame, camq, fr, np)
    X, Y = np.asarray(px) / 256.0, np.asarray(py) / 256.0
    region = np.asarray(cov) & (X > 2) & (X < 62) & (Y > 2) & (Y < 62)
    P = dsm.DSMParams(const_bias_lsb=0, slope=False)
    tot_sil = tot_plain = 0
    for a, b in ((20.3, 0.37), (30.7, -0.61), (25.1, 0.05)):
        depth, pt = _edge_case(a, b)
        truth = X < a + b * Y
        v_sil, st = silmap.query(frame, camq, silmap.SilhouetteMap(depth, pt, fr), P)
        v_pl, _ = silmap.query(frame, camq, silmap.SilhouetteMap(
            depth, np.full_like(pt, silmap.EMPTY), fr), P)
        assert set(np.unique(v_sil).tolist()) <= {0, 256}
        tot_sil += int((((v_sil == 0) != truth) & region).sum())
        tot_plain += int((((v_pl == 0) != truth) & region).sum())
        assert st["disagree_px"] > 0
    assert tot_sil < tot_plain * 0.6, (tot_sil, tot_plain)


def test_empty_silhouette_map_is_plain_depth_test_away_from_edge():
    """所有点为空 = 轮廓点都在中心：离边一个纹素以外与普通深度测试相同。"""
    frame, camq, fr, _single, _inside = setup_scene(64)
    depth, _pt = _edge_case(25.0, 0.0)
    v, _ = silmap.query(frame, camq, silmap.SilhouetteMap(
        depth, np.full((64, 64), silmap.EMPTY, np.uint8), fr),
        dsm.DSMParams(const_bias_lsb=0, slope=False))
    px, _py, _z, cov = dsm._light_coords(frame, camq, fr, np)
    X = np.asarray(px) / 256.0
    Y = np.asarray(_py) / 256.0
    far = (np.asarray(cov) & (np.abs(X - 25.0) > 1.5) & (X > 1) & (X < 63)
           & (Y > 1) & (Y < 63))
    assert far.sum() > 100
    assert np.array_equal(v[far] == 0, (X < 25.0)[far])
