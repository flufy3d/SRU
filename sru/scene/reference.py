"""独立浮点参考实现（M1.3）。

孔洞率的参考必须独立于 golden 的自适应逻辑：这里用浮点暴力均匀求值
（patch.eval_float，每片每方向固定 N 步）+ 浮点相机投影，得到参考覆盖掩码
和参考最近深度图。允许使用浮点，属于参考实现。
"""

from __future__ import annotations

import numpy as np

from ..core import patch
from .raster import Camera


def _view_ctrl(scene, cam):
    ctrl = np.asarray(scene.ctrl, dtype=np.float64)
    ctrl_h = np.concatenate([ctrl, np.ones((ctrl.shape[0], 1))], axis=1)
    view_tbl = (ctrl_h @ np.asarray(cam.view, dtype=np.float64).T)[:, :3]
    return scene.patch_ctrl(view_tbl)


def render_reference(scene, cam, steps: int = 64, steps_v: int = None):
    """渲染一帧的独立浮点参考（M1.3 接口保持不变）。

    steps: 每方向的采样间隔数（输出 steps+1 个点）。默认 64。
    返回 dict: coverage (H,W bool), depth (H,W float, inf if uncovered),
    covered_count, steps_u, steps_v.
    """
    return render_reference_patches(_view_ctrl(scene, cam), scene.basis, cam,
                                    steps=steps, steps_v=steps_v,
                                    want_attributes=False)


def _patch_may_be_visible(ctrl_p, cam):
    """凸包性质：16 个控制点全在同一屏幕外侧或全在近平面后 -> 整片不可见。

    只有全部控制点都在近平面之前时才做屏幕侧剔除（有控制点在近平面后时
    投影值不可用，不能据此剔除，否则可能漏片）。
    """
    h = int(cam.height)
    w = int(cam.width)
    focal = float(cam.focal)
    near = float(cam.near)
    z = -np.asarray(ctrl_p[..., 2], dtype=np.float64)
    front = z > near
    if not bool(front.any()):
        return False
    if not bool(front.all()):
        return True
    sx = (w * 0.5) + focal * (np.asarray(ctrl_p[..., 0], dtype=np.float64) / z)
    sy = (h * 0.5) - focal * (np.asarray(ctrl_p[..., 1], dtype=np.float64) / z)
    if float(sx.max()) < 0 or float(sx.min()) >= w:
        return False
    if float(sy.max()) < 0 or float(sy.min()) >= h:
        return False
    return True


def _refine_uv_at_pixel_centers(ctrl_p, u0, v0, sx, sy, tx, ty, cam, basis,
                                iters: int = 2):
    """把 (u,v) 从「最近深度采样点」精化到像素中心（浮点牛顿，仅参考用）。

    用解析切向量构造屏幕空间 2x2 雅可比，迭代 2 次。参考采样点离像素中心
    不到半个采样间距，因此 2 次迭代后 u/v 误差远小于 1 纹素。
    """
    h = int(cam.height)
    w = int(cam.width)
    focal = float(cam.focal)
    u = np.clip(np.asarray(u0, dtype=np.float64), 0.0, 1.0)
    v = np.clip(np.asarray(v0, dtype=np.float64), 0.0, 1.0)
    for _ in range(iters):
        X = patch.eval_float(ctrl_p, u, v, basis=basis)
        tu, tv = analytic_tangents(ctrl_p, u, v, basis=basis)
        z = -X[:, 2]
        z = np.where(z > 1e-6, z, 1e-6)
        zz = z * z
        dxdu = focal * (tu[:, 0] * z + X[:, 0] * tu[:, 2]) / zz
        dxdv = focal * (tv[:, 0] * z + X[:, 0] * tv[:, 2]) / zz
        dydu = -focal * (tu[:, 1] * z + X[:, 1] * tu[:, 2]) / zz
        dydv = -focal * (tv[:, 1] * z + X[:, 1] * tv[:, 2]) / zz
        det = dxdu * dydv - dxdv * dydu
        det = np.where(np.abs(det) < 1e-12, 1e-12, det)
        ex = tx - ((w * 0.5) + focal * X[:, 0] / z)
        ey = ty - ((h * 0.5) - focal * X[:, 1] / z)
        du = (ex * dydv - ey * dxdv) / det
        dv = (-ex * dydu + ey * dxdu) / det
        u = np.clip(u + du, 0.0, 1.0)
        v = np.clip(v + dv, 0.0, 1.0)
    X = patch.eval_float(ctrl_p, u, v, basis=basis)
    z = -X[:, 2]
    z = np.where(z > 1e-6, z, 1e-6)
    rx = ((w * 0.5) + focal * X[:, 0] / z) - tx
    ry = ((h * 0.5) - focal * X[:, 1] / z) - ty
    ok = (rx * rx + ry * ry) < (0.75 * 0.75)
    return u, v, ok


def render_reference_patches(view_ctrl, basis, cam, steps: int = 64,
                             steps_v: int = None, want_attributes: bool = True,
                             cull: bool = True):
    """同一组面片的浮点暴力参考（M1.7 扩展）。

    与 render_reference 的区别：
    - 直接收视图空间浮点控制点 (N,4,4,3)，茶壶/圆环/.sru 资产都能用；
    - 记录每个像素最近采样点的面片编号、原始参数 (u,v) 与解析法线，
      供微面元方案的深度/法线/uv 误差统计；
    - 逐片路径先按控制点凸包做保守剔除（不影响结果，只省时间）。
    """
    if steps_v is None:
        steps_v = steps
    h = int(cam.height)
    w = int(cam.width)
    focal = float(cam.focal)
    near = float(cam.near)
    view_ctrl = np.asarray(view_ctrl, dtype=np.float64)
    N = view_ctrl.shape[0]

    us = np.linspace(0.0, 1.0, steps + 1)
    vs = np.linspace(0.0, 1.0, steps_v + 1)
    U = us[None, :]
    V = vs[:, None]
    ui_all = np.tile(np.arange(steps + 1, dtype=np.int64), steps_v + 1)
    vi_all = np.repeat(np.arange(steps_v + 1, dtype=np.int64), steps + 1)

    depth_map = np.full((h, w), np.inf, dtype=np.float64)
    patch_map = np.full((h, w), -1, dtype=np.int64)
    u_map = np.zeros((h, w), dtype=np.float64)
    v_map = np.zeros((h, w), dtype=np.float64)
    sx_map = np.zeros((h, w), dtype=np.float64)
    sy_map = np.zeros((h, w), dtype=np.float64)
    depth_flat = depth_map.reshape(-1)
    patch_flat = patch_map.reshape(-1)
    u_flat = u_map.reshape(-1)
    v_flat = v_map.reshape(-1)

    for n in range(N):
        ctrl_p = view_ctrl[n]
        if cull and not _patch_may_be_visible(ctrl_p, cam):
            continue
        pts = patch.eval_float(ctrl_p, U, V, basis=basis)  # (Sv, Su, 3)
        xs = pts[..., 0].ravel()
        ys = pts[..., 1].ravel()
        zs = pts[..., 2].ravel()
        depths = -zs
        valid = depths > near
        if not bool(valid.any()):
            continue
        safe = np.where(valid, depths, 1.0)
        x_px = (w / 2.0) + focal * (xs / safe)
        y_px = (h / 2.0) - focal * (ys / safe)
        pix_x = np.floor(x_px).astype(np.int64)
        pix_y = np.floor(y_px).astype(np.int64)
        valid = valid & (pix_x >= 0) & (pix_x < w) & (pix_y >= 0) & (pix_y < h)
        if not bool(valid.any()):
            continue
        idx = (pix_y[valid] * w + pix_x[valid])
        dv = depths[valid]
        ui = ui_all[valid]
        vi = vi_all[valid]
        order = np.lexsort((ui, vi, dv, idx))
        idx_s = idx[order]
        dv_s = dv[order]
        first = np.concatenate(([True], idx_s[1:] != idx_s[:-1]))
        sel_o = order[first]
        idx_s = idx_s[first]
        dv_s = dv_s[first]
        better = dv_s < depth_flat[idx_s]
        if bool(better.any()):
            sel = idx_s[better]
            pick = sel_o[better]
            depth_flat[sel] = dv_s[better]
            patch_flat[sel] = n
            u_flat[sel] = ui_all[valid][pick] / float(steps)
            v_flat[sel] = vi_all[valid][pick] / float(steps_v)
            sx_map.reshape(-1)[sel] = x_px[valid][pick]
            sy_map.reshape(-1)[sel] = y_px[valid][pick]

    coverage = np.isfinite(depth_map)
    covered_count = int(coverage.sum())
    out = {
        "coverage": coverage,
        "depth": depth_map,
        "covered_count": covered_count,
        "steps_u": int(steps),
        "steps_v": int(steps_v),
    }
    if want_attributes:
        normal_img = np.zeros((h, w, 3), dtype=np.float64)
        normal_ok = np.zeros((h, w), dtype=bool)
        cys, cxs = np.nonzero(coverage)
        if cys.size:
            pat = patch_map[cys, cxs]
            uu = u_map[cys, cxs]
            vv = v_map[cys, cxs]
            ssx = sx_map[cys, cxs]
            ssy = sy_map[cys, cxs]
            txp = cxs.astype(np.float64) + 0.5
            typ = cys.astype(np.float64) + 0.5
            order = np.argsort(pat, kind="stable")
            ps = pat[order]
            bounds = np.flatnonzero(np.diff(ps) != 0) + 1
            starts = np.concatenate(([0], bounds))
            ends = np.concatenate((bounds, [ps.size]))
            for a, b in zip(starts, ends):
                p = int(ps[a])
                idxs = order[a:b]
                u_r, v_r, uv_ok = _refine_uv_at_pixel_centers(
                    view_ctrl[p], uu[idxs], vv[idxs], ssx[idxs], ssy[idxs],
                    txp[idxs], typ[idxs], cam, basis, iters=2)
                nrm = analytic_normal(view_ctrl[p], u_r, v_r, basis=basis)
                py = cys[idxs]
                px = cxs[idxs]
                normal_img[py, px, :] = nrm
                u_map[py, px] = u_r
                v_map[py, px] = v_r
                mag = np.linalg.norm(nrm, axis=1)
                normal_ok[py, px] = (mag > 0.5) & uv_ok
        out["normal"] = normal_img
        out["normal_ok"] = normal_ok
        out["patch"] = patch_map
        out["u"] = u_map
        out["v"] = v_map
    return out


def _distance_counts(mask, max_dist=4):
    """mask 外像素到 mask 的 4 邻域步数计数（1..max_dist，超出记 0）。"""
    dist = np.full(mask.shape, max_dist + 1, dtype=np.int64)
    cur = mask.copy()
    dist[cur] = 0
    for k in range(1, max_dist + 1):
        nxt = np.zeros_like(cur)
        nxt[1:, :] |= cur[:-1, :]
        nxt[:-1, :] |= cur[1:, :]
        nxt[:, 1:] |= cur[:, :-1]
        nxt[:, :-1] |= cur[:, 1:]
        nxt = nxt & (dist > k)
        dist[nxt] = k
        cur = cur | nxt
    counts = {k: int((dist == k).sum()) for k in range(1, max_dist + 1)}
    counts["beyond"] = int((dist > max_dist).sum())
    return counts


def compare_render(depth, patch_id, u_q16, v_q16, normal, ref,
                   depth_threshold: float = 0.1, texels: int = 64,
                   exclude_patches=None):
    """把一帧（golden 或微面元）与 render_reference_patches 的结果逐项比较。

    深度单位是 Q16 视图距离；u/v 是 Q16 原始面片参数；法线是 Q1.14。

    exclude_patches: 可选 bool 数组（按原始面片编号）。参考帧某像素的最近
    面片被剔除时，该像素不进入统计。用于把「面片级剔除（crossing 保守丢弃）」
    的影响和「填充规则」的影响分开：剔除是 golden 原有的行为，不是本实验的变量。
    """
    depth = np.asarray(depth)
    patch_id = np.asarray(patch_id)
    u_q16 = np.asarray(u_q16)
    v_q16 = np.asarray(v_q16)
    normal = np.asarray(normal, dtype=np.float64)
    g_cov = depth != -1
    ref_cov = np.asarray(ref["coverage"], dtype=bool)
    ref_depth = np.asarray(ref["depth"], dtype=np.float64)
    region = np.ones(ref_cov.shape, dtype=bool)
    excluded_pixels = 0
    if exclude_patches is not None and "patch" in ref:
        ex = np.asarray(exclude_patches, dtype=bool)
        rp = np.asarray(ref["patch"], dtype=np.int64)
        safe_rp = np.clip(rp, 0, max(ex.shape[0] - 1, 0))
        ex_px = ref_cov & (rp >= 0) & ex[safe_rp]
        excluded_pixels = int(ex_px.sum())
        region = ~ex_px
        ref_cov = ref_cov & region

    g_depth_f = np.where(g_cov, depth.astype(np.float64) / 65536.0, np.inf)
    ref_covered = int(ref_cov.sum())
    g_covered = int(g_cov.sum())
    cov_hole_px = int((ref_cov & ~g_cov).sum())
    both = ref_cov & g_cov
    depth_hole_px = 0
    if bool(both.any()):
        dd = g_depth_f[both] - ref_depth[both]
        depth_hole_px = int((dd > depth_threshold).sum())
    golden_only = int((g_cov & region & ~ref_cov).sum())
    dist_counts = _distance_counts(ref_cov, 4)
    over_mask = g_cov & region & ~ref_cov
    over_by_dist = {}
    for k in range(1, 5):
        # 到参考轮廓的距离恰好 <= k
        over_by_dist[k] = 0
    if bool(over_mask.any()):
        dist_from_ref = np.full(ref_cov.shape, 99, dtype=np.int64)
        cur = ref_cov.copy()
        dist_from_ref[cur] = 0
        for k in range(1, 5):
            nxt = np.zeros_like(cur)
            nxt[1:, :] |= cur[:-1, :]
            nxt[:-1, :] |= cur[1:, :]
            nxt[:, 1:] |= cur[:, :-1]
            nxt[:, :-1] |= cur[:, 1:]
            nxt = nxt & (dist_from_ref > k)
            dist_from_ref[nxt] = k
            cur = cur | nxt
        od = dist_from_ref[over_mask]
        for k in range(1, 5):
            over_by_dist[k] = int((od <= k).sum())
        over_by_dist["beyond"] = int((od > 4).sum())

    out = {
        "ref_covered_pixels": ref_covered,
        "covered_pixels": g_covered,
        "coverage_hole_pixels": cov_hole_px,
        "coverage_hole_rate": cov_hole_px / max(ref_covered, 1),
        "depth_hole_pixels": depth_hole_px,
        "depth_hole_rate": depth_hole_px / max(ref_covered, 1),
        "total_hole_rate": (cov_hole_px + depth_hole_px) / max(ref_covered, 1),
        "overdraw_pixels": golden_only,
        "overdraw_rate_of_covered": golden_only / max(g_covered, 1),
        "overdraw_rate_of_ref": golden_only / max(ref_covered, 1),
        "overdraw_within_px": over_by_dist,
        "overdraw_distance_bins": dist_counts,
        "excluded_pixels": excluded_pixels,
    }

    if bool(both.any()):
        err = np.abs(g_depth_f[both] - ref_depth[both])
        out["depth_abs_median"] = float(np.median(err))
        out["depth_abs_p99"] = float(np.percentile(err, 99.0))
        out["depth_abs_p999"] = float(np.percentile(err, 99.9))
        out["depth_abs_max"] = float(err.max())
    else:
        for k in ("depth_abs_median", "depth_abs_p99", "depth_abs_p999", "depth_abs_max"):
            out[k] = 0.0

    # u/v 是每片自己的参数，只有「胜出的面片与参考相同」时比较才有意义。
    same_patch = both.copy()
    if "patch" in ref:
        same_patch = both & (patch_id == ref["patch"])
    out["patch_mismatch_pixels"] = int((both & ~same_patch).sum())
    out["same_patch_pixels"] = int(same_patch.sum())

    if bool(same_patch.any()):
        errs = np.abs(g_depth_f[same_patch] - ref_depth[same_patch])
        out["depth_samepatch_median"] = float(np.median(errs))
        out["depth_samepatch_p999"] = float(np.percentile(errs, 99.9))
        out["depth_samepatch_max"] = float(errs.max())
    else:
        for k in ("depth_samepatch_median", "depth_samepatch_p999", "depth_samepatch_max"):
            out[k] = 0.0

    # 属性误差只在「与参考是同一块表面」的像素上统计：同面片、深度与参考
    # 相差 < 0.05（排除 T 形接缝漏到背面、折面处胜出区域不同的像素），
    # 且参考法线可解析。
    depth_agree = np.zeros_like(both)
    if bool(both.any()):
        depth_agree[both] = np.abs(g_depth_f[both] - ref_depth[both]) < 0.05
    both_n = same_patch & depth_agree & (ref["normal_ok"] if "normal_ok" in ref else True)
    out["attr_pixels"] = int(both_n.sum())
    if bool(both_n.any()):
        n1 = normal[both_n] / float(1 << 14)
        n1 = n1 / np.maximum(np.linalg.norm(n1, axis=1, keepdims=True), 1e-12)
        n2 = ref["normal"][both_n]
        dot = np.clip((n1 * n2).sum(axis=1), -1.0, 1.0)
        ang = np.degrees(np.arccos(dot))
        out["normal_angle_median"] = float(np.median(ang))
        out["normal_angle_p99"] = float(np.percentile(ang, 99.0))
        out["normal_angle_p999"] = float(np.percentile(ang, 99.9))
        out["normal_angle_max"] = float(ang.max())
        out["normal_angle_over10_pixels"] = int((ang > 10.0).sum())
    else:
        for k in ("normal_angle_median", "normal_angle_p99", "normal_angle_p999",
                  "normal_angle_max"):
            out[k] = 0.0
        out["normal_angle_over10_pixels"] = 0

    if "u" in ref and bool(both_n.any()):
        du = np.abs(u_q16[both_n].astype(np.float64) / 65536.0 - ref["u"][both_n]) * texels
        dv = np.abs(v_q16[both_n].astype(np.float64) / 65536.0 - ref["v"][both_n]) * texels
        out["uv_texel_median"] = float(np.median(np.maximum(du, dv)))
        out["uv_texel_p99"] = float(np.percentile(np.maximum(du, dv), 99.0))
        out["uv_texel_p999"] = float(np.percentile(np.maximum(du, dv), 99.9))
        out["uv_texel_max"] = float(np.maximum(du, dv).max())
    else:
        for k in ("uv_texel_median", "uv_texel_p99", "uv_texel_p999", "uv_texel_max"):
            out[k] = 0.0
    return out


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


# ---------------------------------------------------------------- 像素中心口径的参考（M1.7 第三轮）
#
# `render_reference_patches` 是点采样参考：一个采样点落入哪个像素，那个像素就算覆盖。
# 这等价于「像素与投影的交集非空」，比「像素中心在投影内」多算了一圈半像素（轮廓膨胀）。
# 下面这套参考换成后者：把每片的参数域切成足够密的网格（屏幕间距 spacing 像素），
# 投影后在屏幕空间做逐像素中心的精确三角形判定。多边形逼近的残余偏差只有弦高
# O(spacing^2 * 曲率)，0.4 像素间距下约为 1e-2 像素量级（见第 10 节的自检）。
# 允许浮点：这里属于参考实现。


def tri_center_hits(tris, width, height):
    """三角形 vs 像素中心：返回命中的 (三角形号, px, py, 重心权重 w0,w1,w2)。

    tris: (T,3,3) 屏幕 x、y（像素单位，像素 x 覆盖 [x, x+1)）与视图深度。
    像素中心是 (px+0.5, py+0.5)。重心权重对三个顶点：w0 对 tris[:,0]，
    由另两点的边函数除以有符号面积得到，三点共线时该三角形跳过。
    边界（像素中心正好落在边上）两侧都算命中；概率为零，不影响统计。
    """
    tris = np.asarray(tris, dtype=np.float64)
    W = int(width)
    H = int(height)
    empty_i = np.zeros(0, dtype=np.int64)
    empty_f = np.zeros(0, dtype=np.float64)
    if tris.size == 0:
        return empty_i, empty_i, empty_i, empty_f, empty_f, empty_f
    x = tris[:, :, 0]
    y = tris[:, :, 1]
    # 候选像素：中心落在三角形包围盒内
    px0 = np.maximum(np.floor(x.min(axis=1) - 0.5).astype(np.int64), 0)
    px1 = np.minimum(np.floor(x.max(axis=1) - 0.5).astype(np.int64), W - 1)
    py0 = np.maximum(np.floor(y.min(axis=1) - 0.5).astype(np.int64), 0)
    py1 = np.minimum(np.floor(y.max(axis=1) - 0.5).astype(np.int64), H - 1)
    bw = px1 - px0 + 1
    bh = py1 - py0 + 1
    keep = (bw > 0) & (bh > 0)
    if not bool(keep.any()):
        return empty_i, empty_i, empty_i, empty_f, empty_f, empty_f
    tris = tris[keep]
    px0 = px0[keep]
    py0 = py0[keep]
    bw = bw[keep]
    bh = bh[keep]
    cnt = bw * bh
    # 防御：单个三角形的候选像素数不应超过几千（正常是 (spacing+2)^2）
    big = cnt > 8192
    if bool(big.any()):
        cnt = np.minimum(cnt, 8192)
    tot = int(cnt.sum())
    rep = np.repeat(np.arange(cnt.size), cnt)
    start = np.concatenate(([0], np.cumsum(cnt)[:-1]))
    local = np.arange(tot) - start[rep]
    pxc = px0[rep] + local % bw[rep]
    pyc = py0[rep] + local // bw[rep]
    cx = pxc.astype(np.float64) + 0.5
    cy = pyc.astype(np.float64) + 0.5
    a = tris[rep]
    ax, ay = a[:, 0, 0], a[:, 0, 1]
    bx, by = a[:, 1, 0], a[:, 1, 1]
    cx3, cy3 = a[:, 2, 0], a[:, 2, 1]
    e0 = (cx3 - bx) * (cy - by) - (cy3 - by) * (cx - bx)
    e1 = (ax - cx3) * (cy - cy3) - (ay - cy3) * (cx - cx3)
    e2 = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    inside = ((e0 >= 0) & (e1 >= 0) & (e2 >= 0)) | (
        (e0 <= 0) & (e1 <= 0) & (e2 <= 0))
    area = e0 + e1 + e2
    inside &= np.abs(area) > 1e-12
    if not bool(inside.any()):
        return empty_i, empty_i, empty_i, empty_f, empty_f, empty_f
    sl = np.nonzero(inside)[0]
    ar = area[sl]
    return (rep[sl], pxc[sl], pyc[sl],
            e0[sl] / ar, e1[sl] / ar, e2[sl] / ar)


def rasterize_center(tris_xy, width, height):
    """只做覆盖：像素中心在任一三角形内即为 True。tris_xy (T,3,2)。"""
    tris_xy = np.asarray(tris_xy, dtype=np.float64)
    z = np.zeros(tris_xy.shape[:2], dtype=np.float64)
    tris = np.concatenate([tris_xy, z[..., None]], axis=2)
    ti, px, py, _w0, _w1, _w2 = tri_center_hits(tris, width, height)
    mask = np.zeros((int(height), int(width)), dtype=bool)
    if ti.size:
        mask.reshape(-1)[py * int(width) + px] = True
    return mask


def render_reference_centers(view_ctrl, basis, cam, spacing: float = 0.4,
                             max_steps: int = 512, want_attributes: bool = True,
                             cull: bool = True):
    """像素中心口径的浮点参考（M1.7 第三轮）。

    与 `render_reference_patches` 的区别只有一处定义：**像素被覆盖，当且仅当它的
    中心落在真实曲面的投影内**。实现是把每片按屏幕尺寸自适应地切成 (nu,nv) 的
    参数网格（相邻采样点的屏幕间距 ≤ spacing 像素），投影后逐三角形做像素中心的
    精确判定（`tri_center_hits`），属性在三角形内用重心权重插值。
    u/v 因此就是像素中心处的原始面片参数（不需要牛顿迭代），法线由解析切向量给出。

    返回的 dict 与 `render_reference_patches` 兼容（coverage/depth/patch/u/v/
    normal/normal_ok），可直接喂给 `compare_render`；另有 triangles/samples/
    max_spacing_px 等诊断字段。
    """
    h = int(cam.height)
    w = int(cam.width)
    focal = float(cam.focal)
    near = float(cam.near)
    vc = np.asarray(view_ctrl, dtype=np.float64)
    N = vc.shape[0]
    spacing = float(spacing)
    max_steps = int(max_steps)

    depth_map = np.full((h, w), np.inf, dtype=np.float64)
    patch_map = np.full((h, w), -1, dtype=np.int64)
    u_map = np.zeros((h, w), dtype=np.float64)
    v_map = np.zeros((h, w), dtype=np.float64)
    depth_flat = depth_map.reshape(-1)
    patch_flat = patch_map.reshape(-1)
    u_flat = u_map.reshape(-1)
    v_flat = v_map.reshape(-1)

    n_tris = 0
    n_samples = 0
    n_capped = 0
    max_sp = 0.0
    edge_max = []
    for n in range(N):
        ctrl = vc[n]
        if cull and not _patch_may_be_visible(ctrl, cam):
            continue
        cp = ctrl.reshape(-1, 3)
        zc = -cp[:, 2]
        if bool((zc > near).all()):
            sxc = w * 0.5 + focal * cp[:, 0] / zc
            syc = h * 0.5 - focal * cp[:, 1] / zc
            ew = float(sxc.max() - sxc.min())
            eh = float(syc.max() - syc.min())
            nu = int(np.clip(np.ceil(ew / spacing), 2, max_steps))
            nv = int(np.clip(np.ceil(eh / spacing), 2, max_steps))
            if nu >= max_steps or nv >= max_steps:
                n_capped += 1
            if nu > 2:
                max_sp = max(max_sp, ew / nu)
            if nv > 2:
                max_sp = max(max_sp, eh / nv)
        else:
            nu = nv = max_steps
            n_capped += 1
        pts = None
        xs = ys = zs = valid = None
        for attempt in range(2):
            us = np.linspace(0.0, 1.0, nu + 1)
            vs = np.linspace(0.0, 1.0, nv + 1)
            pts = patch.eval_float(ctrl, us[None, :], vs[:, None], basis=basis)
            zs = -pts[..., 2]
            valid = zs > near
            if not bool(valid.any()):
                break
            safe = np.where(valid, zs, 1.0)
            xs = w * 0.5 + focal * (pts[..., 0] / safe)
            ys = h * 0.5 - focal * (pts[..., 1] / safe)
            if attempt or not bool(valid.all()) or nu <= 1 or nv <= 1:
                break
            n_samples += int(xs.size)
            eh_ = np.hypot(np.diff(xs, axis=1), np.diff(ys, axis=1))
            ev_ = np.hypot(np.diff(xs, axis=0), np.diff(ys, axis=0))
            worst = float(max(eh_.max(), ev_.max()))
            # 参数域上的屏幕雅可比不均匀时，包围盒估的步数会偏少：按实测边长再分一次
            if worst <= 1.6 * spacing or (nu >= max_steps and nv >= max_steps):
                break
            fu = max(float(eh_.max()) / spacing, 1.0)
            fv = max(float(ev_.max()) / spacing, 1.0)
            nu = int(min(max_steps, np.ceil(nu * fu)))
            nv = int(min(max_steps, np.ceil(nv * fv)))
        if pts is None or xs is None or not bool(valid.any()):
            continue
        n_samples += int(xs.size)
        if bool(valid.all()) and nu > 1 and nv > 1:
            eh_ = np.hypot(np.diff(xs, axis=1), np.diff(ys, axis=1))
            ev_ = np.hypot(np.diff(xs, axis=0), np.diff(ys, axis=0))
            edge_max.append(float(max(eh_.max(), ev_.max())))
        # 整片都在屏幕外就跳过
        if (float(xs[valid].max()) < 0.0 or float(xs[valid].min()) > w or
                float(ys[valid].max()) < 0.0 or float(ys[valid].min()) > h):
            continue
        A = np.stack([xs[:-1, :-1], ys[:-1, :-1], zs[:-1, :-1]], axis=-1)
        B = np.stack([xs[:-1, 1:], ys[:-1, 1:], zs[:-1, 1:]], axis=-1)
        C = np.stack([xs[1:, :-1], ys[1:, :-1], zs[1:, :-1]], axis=-1)
        D = np.stack([xs[1:, 1:], ys[1:, 1:], zs[1:, 1:]], axis=-1)
        okA = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1]
        okB = valid[:-1, 1:] & valid[1:, 1:] & valid[1:, :-1]
        U = np.broadcast_to(us[None, :], zs.shape)
        V = np.broadcast_to(vs[:, None], zs.shape)
        uA = np.stack([U[:-1, :-1], U[:-1, 1:], U[1:, :-1]], axis=-1)[okA]
        vA = np.stack([V[:-1, :-1], V[:-1, 1:], V[1:, :-1]], axis=-1)[okA]
        uB = np.stack([U[:-1, 1:], U[1:, 1:], U[1:, :-1]], axis=-1)[okB]
        vB = np.stack([V[:-1, 1:], V[1:, 1:], V[1:, :-1]], axis=-1)[okB]
        tris = np.concatenate([np.stack([A, B, C], axis=-2)[okA],
                               np.stack([B, D, C], axis=-2)[okB]], axis=0)
        if tris.shape[0] == 0:
            continue
        n_tris += int(tris.shape[0])
        us_t = np.concatenate([uA, uB], axis=0)
        vs_t = np.concatenate([vA, vB], axis=0)
        ti, px, py, w0, w1, w2 = tri_center_hits(tris, w, h)
        if ti.size == 0:
            continue
        dep = (w0 * tris[ti, 0, 2] + w1 * tris[ti, 1, 2] + w2 * tris[ti, 2, 2])
        uu = w0 * us_t[ti, 0] + w1 * us_t[ti, 1] + w2 * us_t[ti, 2]
        vv = w0 * vs_t[ti, 0] + w1 * vs_t[ti, 1] + w2 * vs_t[ti, 2]
        idx = py * w + px
        order = np.lexsort((uu, dep, idx))
        idx_s = idx[order]
        first = np.concatenate(([True], idx_s[1:] != idx_s[:-1]))
        sel = order[first]
        sel_i = idx[sel]
        better = dep[sel] < depth_flat[sel_i]
        if bool(better.any()):
            j = sel[better]
            t = idx[j]
            depth_flat[t] = dep[j]
            patch_flat[t] = n
            u_flat[t] = uu[j]
            v_flat[t] = vv[j]

    coverage = np.isfinite(depth_map)
    out = {
        "coverage": coverage,
        "depth": depth_map,
        "covered_count": int(coverage.sum()),
        "spacing": spacing,
        "triangles": int(n_tris),
        "samples": int(n_samples),
        "max_spacing_px": float(max_sp),
        "capped_patches": int(n_capped),
    }
    if edge_max:
        em = np.asarray(edge_max, dtype=np.float64)
        out["edge_px_max"] = float(em.max())
        out["edge_px_p999"] = float(np.percentile(em, 99.9))
        out["edge_px_median"] = float(np.median(em))
    else:
        out["edge_px_max"] = 0.0
        out["edge_px_p999"] = 0.0
        out["edge_px_median"] = 0.0
    if want_attributes:
        normal_img = np.zeros((h, w, 3), dtype=np.float64)
        normal_ok = np.zeros((h, w), dtype=bool)
        cys, cxs = np.nonzero(coverage)
        if cys.size:
            pat = patch_map[cys, cxs]
            uu = u_map[cys, cxs]
            vv = v_map[cys, cxs]
            order = np.argsort(pat, kind="stable")
            ps = pat[order]
            bounds = np.flatnonzero(np.diff(ps) != 0) + 1
            starts = np.concatenate(([0], bounds))
            ends = np.concatenate((bounds, [ps.size]))
            for a, b in zip(starts, ends):
                p = int(ps[a])
                idxs = order[a:b]
                nrm = analytic_normal(vc[p], uu[idxs], vv[idxs], basis=basis)
                py = cys[idxs]
                px = cxs[idxs]
                normal_img[py, px, :] = nrm
                mag = np.linalg.norm(nrm, axis=1)
                normal_ok[py, px] = mag > 0.5
        out["normal"] = normal_img
        out["normal_ok"] = normal_ok
        out["patch"] = patch_map
        out["u"] = u_map
        out["v"] = v_map
    return out
