#!/usr/bin/env python
"""M2.47-B：变形后不裂 + 两种口径的破洞率（离线浮点对照，只在 scripts/ 里用）。

两种破洞口径：
- **旧口径（M3.4）**：参考 = 同一批面片**不带位移**的像素中心覆盖
  （`sru.reference.render_reference_centers`）。位移本来就该离开这条曲面，
  所以这个口径对新模式天然不利（M2.46 第 5.2 节）。
- **新口径（M2.47）**：参考 = 同一批面片、**同一套位移后的曲面**。实现是把每片
  按屏幕尺寸自适应细分（相邻采样点 ≤ 1 px，比 64×64 更密），在每个采样点上
  做与渲染器相同的位移取样（片内双线性 / 公共边读边列 / 角点读顶点样本），
  沿解析法线偏移后再做像素中心覆盖判定。只用于度量，不进渲染器。

帧：表情 aa / happy / blink 各一帧 + `look_around` 片段里动作幅度最大的两帧（骨骼）。
镜头：胸像（upper）与脸部（face），800×600。

    .venv/Scripts/python.exe -X utf8 scripts/m2_47_deform.py \
        --asset tmp/m247_shared.sru --tag m247 --width 800 --height 600
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from sru import clips, fill, golden, motion, quantize, reference  # noqa: E402
from sru import control_update as C  # noqa: E402
from sru import spring as SP  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.render import render_kwargs  # noqa: E402
from sru.patch import eval_float  # noqa: E402
from sru.raster import Camera, look_at  # noqa: E402
import m2_5_eval as E  # noqa: E402
import m3_4_motion_holes as M34  # noqa: E402

SIDES = ((0, 1), (3, 2), (0, 3), (1, 2))   # u0, u1, v0, v1 的角点（与 dispedge 一致）
SIDE_EDGE = {0: "u0", 1: "u1", 2: "v0", 3: "v1"}


def make_camera(preset, w, h):
    eye, target, fov = E.PRESETS[preset]
    return Camera(width=w, height=h, fov_y_deg=fov, view=look_at(eye, target))


def view_ctrl(asset, cam):
    ti, tw, _ = golden.build_stencil_terms(
        asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
        asset.stencil_weights)
    Cq = golden.apply_stencils(np.asarray(asset.control_points, dtype=np.int64),
                               ti, tw, frac_bits=int(asset.stencil_frac_bits))
    vc = golden.view_transform(Cq, quantize.quantize_camera(cam, rate=1.0).view
                               ).astype(np.float64) / 4096.0
    return Cq, vc.reshape(-1, 4, 4, 3)


class DispSampler:
    """按渲染器的规则在浮点 (u,v) 上取位移（米）。"""

    def __init__(self, asset):
        self.P = int(asset.num_patches)
        # M2.58：位移取样器只读位移等级表
        from sru.asset.render import patch_levels
        self.L = np.maximum(1, patch_levels(asset)[1].reshape(-1))
        step = np.asarray(asset.bake_disp_step_q16, np.float64).reshape(-1) / 65536.0
        self.maps = [(np.asarray(asset.bake_disp[p], np.float64) - 128.0) * step[p]
                     for p in range(self.P)]
        de = asset.disp_edge
        self.de = de
        if de is not None:
            self.peid = np.asarray(de["patch_edge_id"], np.int64)
            self.pflip = np.asarray(de["patch_edge_flip"], bool)
            self.pcorner = np.asarray(de["patch_corner_vid"], np.int64)
            self.cols = np.asarray(de["edge_cols"], np.float64)
            self.lens = np.asarray(de["edge_len"], np.int64)
            self.estep = np.asarray(de["edge_step_q16"], np.float64) / 65536.0
            self.vdisp = np.asarray(de["vert_disp"], np.float64)
            self.vstep = np.asarray(de["vert_step_q16"], np.float64) / 65536.0

    def _col(self, eid, t):
        le = int(self.lens[eid])
        p = np.clip(t, 0.0, 1.0) * (le - 1)
        i0 = np.minimum(np.floor(p).astype(np.int64), max(le - 2, 0))
        i1 = np.minimum(i0 + 1, le - 1)
        f = p - i0
        c = self.cols[eid]
        return ((1 - f) * (c[i0] - 128.0) + f * (c[i1] - 128.0)) * self.estep[eid]

    def __call__(self, p, u, v):
        """u,v 为 (K,) 数组，返回 (K,) 位移（米）。"""
        u = np.asarray(u, np.float64)
        v = np.asarray(v, np.float64)
        L = int(self.L[p])
        d = np.zeros(u.shape)
        eps = 1e-9
        bu = (u <= eps) | (u >= 1.0 - eps)
        bv = (v <= eps) | (v >= 1.0 - eps)
        inner = ~(bu | bv)
        if inner.any() and L > 1:
            dm = self.maps[p]
            pu = np.clip(u[inner], 0, 1) * (L - 1)
            pv = np.clip(v[inner], 0, 1) * (L - 1)
            iu0 = np.minimum(np.floor(pu).astype(np.int64), L - 2)
            iv0 = np.minimum(np.floor(pv).astype(np.int64), L - 2)
            fu = pu - iu0
            fv = pv - iv0
            d[inner] = ((1 - fu) * (1 - fv) * dm[iv0, iu0]
                        + fu * (1 - fv) * dm[iv0, iu0 + 1]
                        + (1 - fu) * fv * dm[iv0 + 1, iu0]
                        + fu * fv * dm[iv0 + 1, iu0 + 1])
        if self.de is None:
            return d
        corner = bu & bv
        if corner.any():
            u1 = (u[corner] >= 1.0 - eps).astype(np.int64)
            v1 = (v[corner] >= 1.0 - eps).astype(np.int64)
            ci = np.array([[0, 3], [1, 2]], np.int64)[v1, u1]
            vid = self.pcorner[p, ci]
            d[corner] = (self.vdisp[vid] - 128.0) * self.vstep[vid]
        for side, ca_cb in enumerate(SIDES):
            ca, cb = ca_cb
            if side in (0, 1):
                m = bu & ~bv & ((u >= 1.0 - eps) if side == 1 else (u <= eps))
                t = v
            else:
                m = bv & ~bu & ((v >= 1.0 - eps) if side == 3 else (v <= eps))
                t = u
            if not m.any():
                continue
            eid = int(self.peid[p, side])
            if eid < 0:
                continue
            tt = np.clip(t[m], 0.0, 1.0)
            if bool(self.pflip[p, side]):
                tt = 1.0 - tt
            d[m] = self._col(eid, tt)
        return d


def centers_reference(vc, asset, cam, sampler, spacing=1.0, max_steps=128,
                      displaced=True):
    """像素中心口径的浮点参考（可带位移），coverage/patch/u/v 与 M3.4 兼容。"""
    h, w = int(cam.height), int(cam.width)
    focal, near = float(cam.focal), float(cam.near)
    depth_map = np.full((h, w), np.inf)
    patch_map = np.full((h, w), -1, np.int64)
    u_map = np.zeros((h, w))
    v_map = np.zeros((h, w))
    dflat = depth_map.reshape(-1)
    pflat = patch_map.reshape(-1)
    uflat = u_map.reshape(-1)
    vflat = v_map.reshape(-1)
    N = vc.shape[0]
    for n in range(N):
        ctrl = vc[n]
        if not reference._patch_may_be_visible(ctrl, cam):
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
        else:
            nu = nv = max_steps
        us = np.linspace(0.0, 1.0, nu + 1)
        vs = np.linspace(0.0, 1.0, nv + 1)
        pts = eval_float(ctrl, us[None, :], vs[:, None], basis="bezier")
        if displaced:
            UU, VV = np.meshgrid(us, vs)
            shp = UU.shape
            flat_u = UU.ravel()
            flat_v = VV.ravel()
            nrm = reference.analytic_normal(ctrl, flat_u, flat_v,
                                             basis="bezier").reshape(shp + (3,))
            d = sampler(n, flat_u, flat_v).reshape(shp)
            pts = pts + d[..., None] * nrm
        zs = -pts[..., 2]
        valid = zs > near
        if not bool(valid.any()):
            continue
        safe = np.where(valid, zs, 1.0)
        xs = w * 0.5 + focal * (pts[..., 0] / safe)
        ys = h * 0.5 - focal * (pts[..., 1] / safe)
        if (float(xs[valid].max()) < 0.0 or float(xs[valid].min()) > w or
                float(ys[valid].max()) < 0.0 or float(ys[valid].min()) > h):
            continue
        A = np.stack([xs[:-1, :-1], ys[:-1, :-1], zs[:-1, :-1]], -1)
        B = np.stack([xs[:-1, 1:], ys[:-1, 1:], zs[:-1, 1:]], -1)
        Cc = np.stack([xs[1:, :-1], ys[1:, :-1], zs[1:, :-1]], -1)
        D = np.stack([xs[1:, 1:], ys[1:, 1:], zs[1:, 1:]], -1)
        okA = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1]
        okB = valid[:-1, 1:] & valid[1:, 1:] & valid[1:, :-1]
        U = np.broadcast_to(us[None, :], zs.shape)
        V = np.broadcast_to(vs[:, None], zs.shape)
        uA = np.stack([U[:-1, :-1], U[:-1, 1:], U[1:, :-1]], -1)[okA]
        vA = np.stack([V[:-1, :-1], V[:-1, 1:], V[1:, :-1]], -1)[okA]
        uB = np.stack([U[:-1, 1:], U[1:, 1:], U[1:, :-1]], -1)[okB]
        vB = np.stack([V[:-1, 1:], V[1:, 1:], V[1:, :-1]], -1)[okB]
        tris = np.concatenate([np.stack([A, B, Cc], -2)[okA],
                               np.stack([B, D, Cc], -2)[okB]], 0)
        if tris.shape[0] == 0:
            continue
        us_t = np.concatenate([uA, uB], 0)
        vs_t = np.concatenate([vA, vB], 0)
        ti, px, py, w0, w1, w2 = reference.tri_center_hits(tris, w, h)
        if ti.size == 0:
            continue
        dep = w0 * tris[ti, 0, 2] + w1 * tris[ti, 1, 2] + w2 * tris[ti, 2, 2]
        uu = w0 * us_t[ti, 0] + w1 * us_t[ti, 1] + w2 * us_t[ti, 2]
        vv = w0 * vs_t[ti, 0] + w1 * vs_t[ti, 1] + w2 * vs_t[ti, 2]
        idx = py * w + px
        order = np.lexsort((uu, dep, idx))
        idx_s = idx[order]
        first = np.concatenate(([True], idx_s[1:] != idx_s[:-1]))
        sel = order[first]
        si = idx[sel]
        better = dep[sel] < dflat[si]
        if bool(better.any()):
            j = sel[better]
            t = idx[j]
            dflat[t] = dep[j]
            pflat[t] = n
            uflat[t] = uu[j]
            vflat[t] = vv[j]
    cov = np.isfinite(depth_map)
    return {"coverage": cov, "depth": depth_map, "patch": patch_map,
            "u": u_map, "v": v_map, "normal_ok": np.ones((h, w), bool),
            "covered_count": int(cov.sum())}


def seam_dev(asset, cam_q, dm):
    P = int(asset.num_patches)
    ti, tw, _ = golden.build_stencil_terms(
        asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
        asset.stencil_weights)
    Cq = golden.apply_stencils(np.asarray(asset.control_points, dtype=np.int64),
                               ti, tw, frac_bits=int(asset.stencil_frac_bits))
    prep = fill.prepare(Cq.reshape(-1, 3),
                        np.arange(P * 16, dtype=np.int64).reshape(P, 4, 4), "bezier",
                        cam_q, fill.density_from_g(4 * 16, 0),
                        **render_kwargs(asset, disp_map=dm))
    fill.stitch_prepared(prep)
    out = {"subpatches": int(prep.subpatches), "vertices": int(prep.n_vertices)}
    pairs = getattr(prep, "seam_pairs", None)
    if pairs is not None and len(pairs[0]):
        ii, jj = pairs
        dev = (np.abs(prep.vx[ii] - prep.vx[jj]) + np.abs(prep.vy[ii] - prep.vy[jj]))
        dd = np.abs(prep.vd[ii] - prep.vd[jj])
        cross = prep.vpatch[ii] != prep.vpatch[jj]
        out.update({
            "seam_pairs": int(ii.size),
            "cross_patch_pairs": int(cross.sum()),
            "cross_patch_xy_dev_nonzero": int((dev[cross] != 0).sum()),
            "cross_patch_xy_dev_max_q4": int(dev[cross].max()) if cross.any() else 0,
            "cross_patch_depth_dev_nonzero": int((dd[cross] != 0).sum()),
            "cross_patch_depth_dev_max_q16": int(dd[cross].max()) if cross.any() else 0,
            "same_patch_xy_dev_nonzero": int((dev[~cross] != 0).sum()),
            "same_patch_xy_dev_max_q4": int(dev[~cross].max()) if (~cross).any() else 0,
            "same_patch_depth_dev_max_q16": int(dd[~cross].max()) if (~cross).any() else 0,
        })
    st = dict(prep.stats)
    out["shared_edge_fixed"] = int(st.get("shared_edge_fixed", 0))
    out["pre_copy_dev_max_q4"] = int(st.get("shared_edge_dev_max_q4", 0))
    return out


def expression_weights_for(name, names):
    """资产自己的表情名（aa / happy / blink）取权重向量。"""
    w = np.zeros(len(names), np.float64)
    idx = list(names).index(name)
    w[idx] = 1.0
    return w


def motion_for(name):
    m = np.zeros(motion.NUM_DIMS, np.float32)
    dim = {"aa": "mouth_open", "happy": "mouth_smile", "blink": "eye_blink_l"}[name]
    m[motion.DIM_INDEX[dim]] = 1.0
    if name == "blink":
        m[motion.DIM_INDEX["eye_blink_r"]] = 1.0
    return m


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset", type=Path, default=REPO / "tmp" / "m247_shared.sru")
    ap.add_argument("--tag", default="m247")
    ap.add_argument("--width", type=int, default=800)
    ap.add_argument("--height", type=int, default=600)
    ap.add_argument("--spacing", type=float, default=1.0)
    ap.add_argument("--shots", nargs="+", default=["upper", "face"])
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    asset = read_sru(a.asset)
    dm, _cm, _am = E.dense_maps(asset)
    data = C.ControlUpdateData.from_asset(asset)
    pose = motion.PoseRig.from_asset(asset)
    rig = SP.SpringRig(pose, asset.spring_data, asset.bone_nodes)
    sampler = DispSampler(asset)

    # 骨骼姿态：look_around 里 |head_yaw| + |head_pitch| 最大的两帧
    clip, fps, _meta = clips.clip_argument("look_around")
    score = np.abs(clip[:, motion.DIM_INDEX["head_yaw"]]) + \
        np.abs(clip[:, motion.DIM_INDEX["head_pitch"]])
    order = np.argsort(-score)
    picks = []
    for i in order:
        if all(abs(int(i) - int(j)) > 8 for j in picks):
            picks.append(int(i))
        if len(picks) == 2:
            break
    picks.sort()
    sim = SP.SpringSimulator(rig)
    for _ in range(120):
        sim.advance(np.asarray(clip[0], np.float64), 1.0 / 60.0)
    pose_ctrl = {}
    for f in range(max(picks) + 1):
        m = np.asarray(clip[f], np.float64)
        skin = pose.skin_matrices_float(m, sim, 1.0 / float(fps))
        w = motion.quantize_expression_weights(
            motion.expression_weight_vector(m, asset.expression_names))
        rot, trans = motion.quantize_skin_matrices(skin)
        ctrl = C.update(data, w, rot, trans)
        if f in picks:
            pose_ctrl[f] = ctrl

    frames = [("expr_aa", "aa"), ("expr_happy", "happy"), ("expr_blink", "blink")]
    out = {"asset": str(a.asset), "tag": a.tag, "size": [a.width, a.height],
           "spacing": a.spacing, "pose_frames": picks, "shots": {}}
    # 静止帧也量一遍（作为对照）
    rest = {"kind": "rest", "ctrl": np.asarray(asset.control_points, np.int64)}
    todo = [("rest", rest)]
    for name, expr in frames:
        w = motion.quantize_expression_weights(
            expression_weights_for(expr, asset.expression_names))
        rot, trans = motion.quantize_skin_matrices(
            pose.skin_matrices_float(np.zeros(motion.NUM_DIMS), None, 1.0 / 60.0))
        todo.append((name, {"kind": "expr", "ctrl": C.update(data, w, rot, trans)}))
    for f, ctrl in pose_ctrl.items():
        todo.append((f"pose_f{f}", {"kind": "pose", "ctrl": ctrl}))

    for preset in a.shots:
        cam = make_camera(preset, a.width, a.height)
        cam_q = quantize.quantize_camera(cam, rate=1.0)
        out["shots"][preset] = {}
        for name, spec in todo:
            t0 = time.time()
            asset.control_points = np.asarray(spec["ctrl"], np.int64)
            fr = golden.render_stencil(
                np.asarray(asset.control_points, dtype=np.int64),
                asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
                asset.stencil_weights, cam_q,
                stencil_frac_bits=int(asset.stencil_frac_bits),
                double_sided=np.asarray(asset.patch_double_sided),
                flip=np.asarray(asset.patch_flip), visibility="microquad",
                **render_kwargs(asset, disp_map=dm))
            _Cq, vc = view_ctrl(asset, cam)
            ref_old = reference.render_reference_centers(
                vc, "bezier", cam, spacing=a.spacing, max_steps=128)
            m_old = M34.frame_metrics(asset, fr, ref_old, cam)
            ref_new = centers_reference(vc, asset, cam, sampler,
                                        spacing=a.spacing, displaced=True)
            m_new = M34.frame_metrics(asset, fr, ref_new, cam)
            seam = seam_dev(asset, cam_q, dm)
            out["shots"][preset][name] = {
                "kind": spec["kind"],
                "old": {k: m_old[k] for k in (
                    "ref_covered", "golden_covered", "internal_hole_pixels",
                    "internal_hole_rate", "seam_hole_pixels", "nonseam_hole_pixels",
                    "nonseam_hole_rate", "rim_hole_pixels", "total_hole_rate",
                    "contour_offset_mean_px")},
                "new": {k: m_new[k] for k in (
                    "ref_covered", "golden_covered", "internal_hole_pixels",
                    "internal_hole_rate", "seam_hole_pixels", "nonseam_hole_pixels",
                    "nonseam_hole_rate", "rim_hole_pixels", "total_hole_rate",
                    "contour_offset_mean_px")},
                "seam": seam,
                "seconds": round(time.time() - t0, 1),
            }
            print(f"[{a.tag}] {preset:5s} {name:11s} 旧口径内部孔 "
                  f"{m_old['internal_hole_rate']*100:.4f}% | 新口径内部孔 "
                  f"{m_new['internal_hole_rate']*100:.4f}% "
                  f"({m_new['internal_hole_pixels']} px / 参考 {m_new['ref_covered']}) | "
                  f"跨面片缝合 {seam.get('cross_patch_pairs', 0)} 对，不一致 "
                  f"{seam.get('cross_patch_xy_dev_nonzero', -1)}，最大 "
                  f"{seam.get('cross_patch_xy_dev_max_q4', -1)} Q4 | "
                  f"{round(time.time()-t0,1)}s", flush=True)
    outp = a.out or (REPO / "tmp" / f"m247_deform_{a.tag}.json")
    outp.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", outp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
