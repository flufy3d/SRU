import numpy as np
import pytest

from sru import patch, normal, golden, quantize
from sru.reference import analytic_normal, analytic_tangents
from sru.raster import Camera, look_at
from sru.scenes import teapot, torus


def test_normal_from_tangents_unit_length():
    rng = np.random.default_rng(0)
    du = rng.integers(-1000, 1000, size=(10, 3)).astype(np.int64)
    dv = rng.integers(-1000, 1000, size=(10, 3)).astype(np.int64)
    n = normal.normal_from_tangents(du, dv)
    mag = np.linalg.norm(n.astype(np.float64), axis=1)
    # 退化点回退为 (0,0,2^14)，非退化点长度应为 2^14
    nz = mag > 0
    assert nz.all()
    # 非退化（叉乘非零）长度应为 16384 ± 2
    cross = np.cross(du.astype(np.int64), dv.astype(np.int64))
    cmag = np.linalg.norm(cross.astype(np.float64), axis=1)
    nondeg = cmag > 0
    if nondeg.any():
        mag2 = np.linalg.norm(n[nondeg].astype(np.float64), axis=1)
        assert np.max(np.abs(mag2 - (1 << 14))) < 5


def test_normal_angle_vs_analytic_random():
    rng = np.random.default_rng(1)
    maxang = 0.0
    for _ in range(5):
        ctrl = rng.integers(-50, 50, size=(4, 4, 3)).astype(np.int64)
        ku, kv = 3, 3
        pos, du, dv = patch.dice_with_tangents(ctrl[None, ...], ku, kv, basis="bezier")
        pos = pos[0]; du = du[0]; dv = dv[0]
        n_fixed = normal.normal_from_tangents(du, dv)
        us = np.arange((1 << ku) + 1) / (1 << ku)
        vs = np.arange((1 << kv) + 1) / (1 << kv)
        U, V = np.meshgrid(us, vs, indexing="xy")
        n_ref = analytic_normal(ctrl, U.ravel(), V.ravel(), basis="bezier").reshape((1<<kv)+1, (1<<ku)+1, 3)
        a = n_fixed.astype(np.float64) / (1 << 14)
        b = n_ref
        dot = (a * b).sum(axis=-1)
        dot = np.clip(dot, -1.0, 1.0)
        ang = np.degrees(np.arccos(np.abs(dot)))
        maxang = max(maxang, float(ang.max()))
    assert maxang < 1.0, maxang


def test_normal_degenerate_no_nan():
    du = np.zeros((3, 3), dtype=np.int64)
    dv = np.zeros((3, 3), dtype=np.int64)
    n = normal.normal_from_tangents(du, dv)
    assert not np.isnan(n.astype(np.float64)).any()
    # 回退规则生效：叉乘为零时法线为 (0,0,2^14)，单位长度
    assert np.all(n[..., 0] == 0)
    assert np.all(n[..., 1] == 0)
    assert np.all(n[..., 2] == (1 << 14))
    mag = np.linalg.norm(n.astype(np.float64), axis=-1)
    assert np.allclose(mag, 1 << 14)


def test_oct_roundtrip_angle():
    rng = np.random.default_rng(2)
    maxang = 0.0
    for _ in range(3):
        v = rng.normal(size=(1000, 3))
        v = v / np.linalg.norm(v, axis=1, keepdims=True)
        q = np.rint(v * (1 << 14)).astype(np.int64)
        tx, ty = normal.oct_encode(q[:, 0], q[:, 1], q[:, 2])
        dec = normal.oct_decode(tx, ty)
        decf = dec.astype(np.float64)
        mag = np.linalg.norm(decf, axis=1, keepdims=True)
        mag = np.where(mag == 0, 1.0, mag)
        decf = decf / mag
        dot = np.sum(q.astype(np.float64) / (1 << 14) * decf, axis=1)
        dot = np.clip(dot, -1, 1)
        ang = np.degrees(np.arccos(np.clip(np.abs(dot), 0, 1)))
        maxang = max(maxang, float(ang.max()))
    assert float(maxang) < 0.75, float(maxang)


# ---- 整帧法线精度 ----

@pytest.fixture(scope="session")
def teapot_frame():
    cam = Camera(width=800, height=600, view=look_at((0.0, 2.2, 4.0), (0, 0, 0)))
    scene = teapot()
    frame = quantize.render_scene(scene, cam, rate=1.0, visibility="point")
    return frame, scene, cam


@pytest.fixture(scope="session")
def torus_frame():
    cam = Camera(width=800, height=600, view=look_at((0.0, 2.2, 4.0), (0, 0, 0)))
    scene = torus()
    frame = quantize.render_scene(scene, cam, rate=1.0, visibility="point")
    return frame, scene, cam


def _whole_frame_normal_stats(frame, scene, cam):
    ctrl_q, idx, basis = quantize.quantize_scene(scene)
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    ctrl_view_q = golden.view_transform(ctrl_q, cam_q.view)

    H, W = frame.depth.shape
    cov = frame.depth != -1
    ys, xs = np.nonzero(cov)

    patch_ids_px = frame.patch_id[ys, xs].astype(np.int64)
    if hasattr(frame, "u_true"):
        us_true = frame.u_true[ys, xs].astype(np.float64)
        vs_true = frame.v_true[ys, xs].astype(np.float64)
    else:
        us_true = frame.u[ys, xs].astype(np.float64) * 256.0
        vs_true = frame.v[ys, xs].astype(np.float64) * 256.0

    # 解码 G-buffer 法线
    words = frame.gbuffer[ys, xs]
    dec = golden.unpack_gbuffer(words)
    n_decoded = dec["normal"].astype(np.float64)
    ndmag = np.linalg.norm(n_decoded, axis=1, keepdims=True)
    ndmag = np.where(ndmag == 0, 1.0, ndmag)
    n_decoded = n_decoded / ndmag

    # 编码前法线
    n_enc = frame.normal[ys, xs].astype(np.float64) / (1 << 14)
    nemag = np.linalg.norm(n_enc, axis=1, keepdims=True)
    nemag = np.where(nemag == 0, 1.0, nemag)
    n_enc = n_enc / nemag

    # 参考法线：按面片分组
    n_ref = np.zeros((ys.shape[0], 3), dtype=np.float64)
    cross_mag_all = np.zeros(ys.shape[0], dtype=np.float64)
    unique_patches = np.unique(patch_ids_px)
    for pid in unique_patches:
        mask = patch_ids_px == pid
        if not mask.any():
            continue
        ctrl_view = ctrl_view_q[scene.index[pid]]  # (4,4,3)
        uu = us_true[mask] / 65536.0
        vv = vs_true[mask] / 65536.0
        tu, tv = analytic_tangents(ctrl_view[None, ...], uu, vv, basis=scene.basis)
        tu = np.asarray(tu).reshape(-1, 3)
        tv = np.asarray(tv).reshape(-1, 3)
        cr = np.cross(tu, tv)
        cm = np.linalg.norm(cr, axis=1)
        cross_mag_all[mask] = cm
        cm_safe = np.where(cm == 0, 1.0, cm)
        n_ref[mask] = cr / cm_safe[:, None]

    # 退化判定：叉乘模长 < 1e-6 * 全局最大值
    max_cm = cross_mag_all.max() if cross_mag_all.size else 1.0
    degenerate = cross_mag_all < (1e-6 * max_cm)

    def ang(a, b):
        dot = np.sum(a * b, axis=1)
        dot = np.clip(np.abs(dot), 0.0, 1.0)
        return np.degrees(np.arccos(dot))

    ang_enc = ang(n_enc, n_ref)
    ang_dec = ang(n_decoded, n_ref)

    stats = {
        "n_pixels": int(ys.shape[0]),
        "n_degenerate": int(degenerate.sum()),
        "max_cm": float(max_cm),
        "enc": {
            "max": float(ang_enc[~degenerate].max()) if (~degenerate).any() else 0.0,
            "p999": float(np.percentile(ang_enc[~degenerate], 99.9)) if (~degenerate).any() else 0.0,
            "median": float(np.median(ang_enc[~degenerate])) if (~degenerate).any() else 0.0,
        },
        "dec": {
            "max": float(ang_dec[~degenerate].max()) if (~degenerate).any() else 0.0,
            "p999": float(np.percentile(ang_dec[~degenerate], 99.9)) if (~degenerate).any() else 0.0,
            "median": float(np.median(ang_dec[~degenerate])) if (~degenerate).any() else 0.0,
        },
    }
    return stats, degenerate, ang_enc, ang_dec


def test_normal_whole_frame_teapot(teapot_frame):
    frame, scene, cam = teapot_frame
    stats, deg, ae, ad = _whole_frame_normal_stats(frame, scene, cam)
    print("TEAPOT", stats)
    assert stats["enc"]["max"] < 1.0, stats
    assert stats["dec"]["max"] < 1.0, stats


def test_normal_whole_frame_torus(torus_frame):
    frame, scene, cam = torus_frame
    stats, deg, ae, ad = _whole_frame_normal_stats(frame, scene, cam)
    print("TORUS", stats)
    assert stats["enc"]["max"] < 1.0, stats
    assert stats["dec"]["max"] < 1.0, stats
