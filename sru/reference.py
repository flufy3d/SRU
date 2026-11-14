"""独立浮点参考实现（M1.3）。

孔洞率的参考必须独立于 golden 的自适应逻辑：这里用浮点暴力均匀求值
（patch.eval_float，每片每方向固定 N 步）+ 浮点相机投影，得到参考覆盖掩码
和参考最近深度图。允许使用浮点，属于参考实现。
"""

from __future__ import annotations

import numpy as np

from . import patch
from .raster import Camera


def _view_ctrl(scene, cam):
    ctrl = np.asarray(scene.ctrl, dtype=np.float64)
    ctrl_h = np.concatenate([ctrl, np.ones((ctrl.shape[0], 1))], axis=1)
    view_tbl = (ctrl_h @ np.asarray(cam.view, dtype=np.float64).T)[:, :3]
    return scene.patch_ctrl(view_tbl)


def render_reference(scene, cam, steps: int = 64, steps_v: int = None):
    """渲染一帧的独立浮点参考。

    steps: 每方向的采样间隔数（输出 steps+1 个点）。默认 64。
    返回 dict: coverage (H,W bool), depth (H,W float, inf if uncovered),
    covered_count, steps_u, steps_v.
    """
    if steps_v is None:
        steps_v = steps
    h = int(cam.height)
    w = int(cam.width)
    focal = float(cam.focal)
    near = float(cam.near)
    view = np.asarray(cam.view, dtype=np.float64)

    view_ctrl = _view_ctrl(scene, cam)  # (N,4,4,3)
    N = view_ctrl.shape[0]

    us = np.linspace(0.0, 1.0, steps + 1)
    vs = np.linspace(0.0, 1.0, steps_v + 1)
    U = us[None, :]          # (1, Su)
    V = vs[:, None]          # (Sv, 1)

    depth_map = np.full((h, w), np.inf, dtype=np.float64)
    # accumulate per-patch
    for n in range(N):
        ctrl_p = view_ctrl[n]  # (4,4,3)
        pts = patch.eval_float(ctrl_p, U, V, basis=scene.basis)  # (Sv, Su, 3)
        xs = pts[..., 0].ravel()
        ys = pts[..., 1].ravel()
        zs = pts[..., 2].ravel()
        depths = -zs  # positive forward
        # projection
        valid = depths > near
        # avoid div by zero
        safe = np.where(valid, depths, 1.0)
        x_px = (w / 2.0) + focal * (xs / safe)
        y_px = (h / 2.0) - focal * (ys / safe)
        pix_x = np.floor(x_px).astype(np.int64)
        pix_y = np.floor(y_px).astype(np.int64)
        valid = valid & (pix_x >= 0) & (pix_x < w) & (pix_y >= 0) & (pix_y < h)
        if not valid.any():
            continue
        pxv = pix_x[valid]
        pyv = pix_y[valid]
        dv = depths[valid]
        idx = pyv * w + pxv
        # update min depth per pixel
        # vectorized min via np.minimum.at
        cur = depth_map.ravel()
        np.minimum.at(cur, idx, dv)
        depth_map = cur.reshape(h, w)

    coverage = np.isfinite(depth_map)
    return {
        "coverage": coverage,
        "depth": depth_map,
        "covered_count": int(coverage.sum()),
        "steps_u": int(steps),
        "steps_v": int(steps_v),
    }


def analytic_tangents(ctrl, u, v, basis="bspline"):
    """解析切向量（浮点），ctrl (4,4,3) 或 (N,4,4,3)，u/v 可广播。"""
    ctrl = np.asarray(ctrl, dtype=np.float64)
    squeeze = False
    if ctrl.ndim == 3:
        ctrl = ctrl[None, ...]
        squeeze = True
    M = patch._basis_matrix(basis).astype(np.float64)  # M6
    # 系数 C (N,4,4,3)
    C = np.einsum("ia,nabk,jb->nijk", M, ctrl, M) / 36.0
    U = np.asarray(u, dtype=np.float64).reshape(-1)
    V = np.asarray(v, dtype=np.float64).reshape(-1)
    # 广播到相同长度
    if U.shape != V.shape:
        U = np.broadcast_to(U, np.broadcast(U, V).shape).ravel()
        V = np.broadcast_to(V, np.broadcast(U, V).shape).ravel()
    upow = np.stack([U**i for i in range(4)], axis=1)  # (P,4)
    vpow = np.stack([V**i for i in range(4)], axis=1)
    dupow = np.zeros((U.shape[0], 4), dtype=np.float64)
    for i in range(1, 4):
        dupow[:, i] = i * (U ** (i - 1))
    dvpow = np.zeros((V.shape[0], 4), dtype=np.float64)
    for j in range(1, 4):
        dvpow[:, j] = j * (V ** (j - 1))
    # tu: (N,P,3)
    tu = np.einsum("pi,pj,nijk->npk", dupow, vpow, C)
    tv = np.einsum("pi,pj,nijk->npk", upow, dvpow, C)
    if squeeze:
        tu = tu[0]
        tv = tv[0]
    return tu, tv


def analytic_normal(ctrl, u, v, basis="bspline"):
    tu, tv = analytic_tangents(ctrl, u, v, basis)
    tu = np.asarray(tu, dtype=np.float64)
    tv = np.asarray(tv, dtype=np.float64)
    orig_shape = tu.shape[:-1]
    tu = tu.reshape(-1, 3)
    tv = tv.reshape(-1, 3)
    n = np.cross(tu, tv)
    mag = np.linalg.norm(n, axis=1, keepdims=True)
    mag = np.where(mag == 0, 1.0, mag)
    n = n / mag
    return n.reshape(*orig_shape, 3)


def hole_metrics(golden_frame, ref, depth_threshold: float):
    """计算孔洞率等指标。

    golden_frame: GoldenFrame (has depth, stats)
    ref: render_reference result
    depth_threshold: float, in view-space distance units (same as depth).
    返回 dict.
    """
    g_depth = golden_frame.depth  # (H,W) int64 Q16 or -1
    g_cov = g_depth != -1
    ref_cov = ref["coverage"]
    ref_depth = ref["depth"]

    # golden depth to float
    g_depth_f = np.where(g_cov, g_depth.astype(np.float64) / 65536.0, np.inf)

    ref_covered = int(ref_cov.sum())
    cov_hole_px = int((ref_cov & ~g_cov).sum())
    coverage_hole_rate = cov_hole_px / max(ref_covered, 1)

    # depth hole: golden covered and depth farther than ref by > threshold
    both = ref_cov & g_cov
    depth_hole_px = 0
    if both.any():
        dd = g_depth_f[both] - ref_depth[both]
        depth_hole_px = int((dd > depth_threshold).sum())
    depth_hole_rate = depth_hole_px / max(ref_covered, 1)

    # golden covered but ref not covered
    golden_only_px = int((g_cov & ~ref_cov).sum())

    return {
        "ref_covered_pixels": ref_covered,
        "golden_covered_pixels": int(g_cov.sum()),
        "coverage_hole_pixels": cov_hole_px,
        "coverage_hole_rate": coverage_hole_rate,
        "depth_hole_pixels": depth_hole_px,
        "depth_hole_rate": depth_hole_rate,
        "total_hole_rate": coverage_hole_rate + depth_hole_rate,
        "golden_only_pixels": golden_only_px,
        "samples_per_covered_pixel_x100": golden_frame.stats["samples_per_covered_pixel_x100"],
    }


def normal_from_patch(ctrl, u, v, basis="bspline", uscale=65536, vscale=None):
    """浮点参考：从原始面片控制点与参数 (u,v) 计算单位法线（Q1.14 整数）。

    ctrl: (4,4,3) 浮点/整数视图空间控制点；u,v: 定点参数（整数）。
    """
    if vscale is None:
        vscale = uscale
    ctrl = np.asarray(ctrl, dtype=np.float64)
    M = patch._basis_matrix(basis).astype(np.float64)
    C = np.einsum("ia,abk,jb->ijk", M, ctrl, M) / 36.0  # (4,4,3) 幂基系数
    u = (np.asarray(u, dtype=np.float64).reshape(-1)) / float(uscale)
    v = (np.asarray(v, dtype=np.float64).reshape(-1)) / float(vscale)
    if u.shape != v.shape:
        u = np.broadcast_to(u, np.broadcast(u, v).shape).ravel()
        v = np.broadcast_to(v, np.broadcast(u, v).shape).ravel()
    Xu = np.zeros((u.shape[0], 3), dtype=np.float64)
    Xv = np.zeros((u.shape[0], 3), dtype=np.float64)
    for i in range(4):
        for j in range(4):
            coef = C[i, j]
            if i >= 1:
                Xu += i * coef[None, :] * (u ** (i - 1))[:, None] * (v ** j)[:, None]
            if j >= 1:
                Xv += j * coef[None, :] * (u ** i)[:, None] * (v ** (j - 1))[:, None]
    n = np.cross(Xu, Xv)
    mag = np.linalg.norm(n, axis=1, keepdims=True)
    mag = np.where(mag == 0, 1.0, mag)
    n = n / mag
    return np.rint(n * (1 << 14)).astype(np.int64)
