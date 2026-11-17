"""M2.44：(a) 表情姿态下面皮仍不裂；数据级 + M3.4 口径。

脸皮子资产（tmp/rd/脸皮/1.0）的控制点与正式资产 tmp/mingyue_5000.sru 的控制点
逐位相同（1796/1796），所以可以把正式资产里的 `aa` / `happy` 表情增量原样搬到
子资产上：变形路径与 M3.1 的定点公式一致（Q16 增量 + 四舍五入回 Q12）。
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sru import fill, golden, quantize, reference  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.raster import Camera  # noqa: E402

sys.path.insert(0, str(REPO / "scripts"))
import scripts.m2_42_rd as RD  # noqa: E402
import scripts.m3_4_motion_holes as M34  # noqa: E402


def expr_delta(full, name, face_cp):
    e = next((x for x in full.expression_increments if x.get("name") == name), None)
    if e is None:
        raise SystemExit("no expression " + name)
    F = np.asarray(full.control_points, np.int64)
    fc = np.asarray(face_cp, np.int64)
    fk = {}
    for j, p in enumerate(map(tuple, fc.tolist())):
        fk.setdefault(p, []).append(j)
    d = np.zeros_like(fc)
    for cp, dx, dy, dz in zip(e["cps"], e["dx"], e["dy"], e["dz"]):
        for j in fk.get(tuple(F[int(cp)].tolist()), ()):
            d[j] += np.array([dx, dy, dz], np.int64)
    return d


def deform(face_cp, delta_q16):
    s = 16  # expr_frac_bits 16 -> ctrl 12
    half = (1 << (s - 1))
    return np.asarray(face_cp, np.int64) + np.where(
        delta_q16 >= 0, (delta_q16 + half) >> s, -((-delta_q16 + half) >> s))


def main():
    full = read_sru(REPO / "tmp" / "mingyue_5000.sru")
    p = REPO / "tmp" / "rd44" / "脸皮" / "1.0" / "asset.sru"
    face = read_sru(p)
    de = None
    q = p.parent / "edge_disp.npz"
    if q.exists():
        z = np.load(q)
        de = {k: np.asarray(z[k]) for k in z.files}
    views = json.loads((REPO / "tmp/rd/脸皮/views.json").read_text(encoding="utf-8"))
    cam = RD.view_camera(views[0])
    cam = Camera(width=220, height=200, fov_y_deg=cam.fov_y_deg, view=cam.view)
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    P = int(face.num_patches)
    dm, cm, am = RD.E.dense_maps(face)
    out = {}
    ti, tw, _ = golden.build_stencil_terms(
        face.patch_neighbors, face.patch_row_template, face.patch_row_local,
        face.stencil_weights)
    for expr in ("rest", "aa", "happy"):
        cp = np.asarray(face.control_points, np.int64)
        if expr != "rest":
            cp = deform(cp, expr_delta(full, expr, cp))
        # 子资产的控制点是笼顶点，先过模板
        Cq = golden.apply_stencils(cp, ti, tw, frac_bits=int(face.stencil_frac_bits))
        Cq = Cq.reshape(-1, 3)
        prep = fill.prepare(Cq, np.arange(P * 16, dtype=np.int64).reshape(P, 4, 4),
                            "bezier", cam_q, fill.density_from_g(4 * 16, 0),
                            disp_map=dm, disp_step_q16=np.asarray(face.bake_disp_step_q16, np.int64),
                            disp_edge=de)
        fill.stitch_prepared(prep)
        ii, jj = prep.seam_pairs
        dev = (np.abs(prep.vx[ii] - prep.vx[jj])
               + np.abs(prep.vy[ii] - prep.vy[jj]))
        ddev = np.abs(prep.vd[ii] - prep.vd[jj])
        body = {"seam_points": int(ii.size),
                "seam_dev_max_q4": int(dev.max()) if dev.size else 0,
                "depth_dev_max": int(ddev.max()) if ddev.size else 0,
                "shared_edge_fixed": int(prep.stats.get("shared_edge_fixed", 0)),
                "pre_copy_dev_max_q4": int(prep.stats.get("shared_edge_dev_max_q4", 0))}
        # M3.4 口径：同一批变形面片的像素中心参考
        fr = golden.render_stencil(
            cp, face.patch_neighbors, face.patch_row_template, face.patch_row_local,
            face.stencil_weights, cam_q, stencil_frac_bits=int(face.stencil_frac_bits),
            double_sided=np.asarray(face.patch_double_sided),
            flip=np.asarray(face.patch_flip), visibility="microquad",
            disp_map=dm, disp_step_q16=np.asarray(face.bake_disp_step_q16, np.int64),
            disp_edge=de, alpha_map=am, alpha_threshold=128)
        vc = golden.view_transform(Cq.reshape(P, 16, 3), cam_q.view).astype(np.float64) / 4096.0
        vc = vc.reshape(-1, 4, 4, 3)
        ref = reference.render_reference_centers(vc, "bezier", cam, spacing=1.0,
                                                 max_steps=128)
        st = M34.frame_metrics(face, fr, ref, cam)
        body.update({k: st[k] for k in ("internal_hole_rate", "seam_hole_rate",
                                       "ref_covered", "nonseam_hole_rate")})
        out[expr] = body
        print(expr, json.dumps(body, ensure_ascii=False), flush=True)
    (REPO / "tmp/rd44/check/expr.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
