#!/usr/bin/env python
"""M2.54 A2：逐单元、逐连通分量的全身「体检」。

对一份编译好的资产，把**每个单元里的每个连通分量**单独取景（4 个水平方向 + 1 个
俯视，默认 320×320），参考图只画该分量的原三角网格、被测图只画该分量的面片
（用资产自己的烘焙颜色与位移贴图），给出：

  画面：IoU（平均 / 最差）、深度 p50 / p95（平均 / 最差）、颜色 MAE（原口径 / 1 像素口径）
  几何：位移后像素反投影到该分量原网格的距离 p50 / p95 / 最大（mm），
        以及 p95 / 最大除以该分量包围盒对角线；
        翻面比例（四边形法线与最近原三角形法线反向）、
        相邻四边形二面角 > 90° 的比例。

排一张按「最差」排序的表，并把最差的 N 个分量各出一张「原模型 | 资产」的拼图
（上排参考、下排资产并画笼线框），再把它们合成几张 2×2 的联表图。

工具里没有任何零件名、类别名或分量号：分量身份只来自笼的 `cage_comp`
（M2.4b 建笼时写下的「这个笼顶点属于哪个原网格连通分量」），取景只由该分量的
原网格包围盒决定。

    python -m tools.cage.audit --asset tmp/m247_shared.sru --out tmp/m254_audit \
        --backend cuda --size 320 --top 20

输出（`--out` 下）：
    <tag>/audit.json         每个分量的全部数字 + 按 severity 排序的表
    <tag>/audit.md           人读的表
    <tag>/strips/            每个分量一张「原模型 | 资产」拼图（1600×640）
    <tag>/worst20/           最差 N 个分量的拼图（带排名前缀）
    <tag>/sheets/            最差 N 个分量的 2×2 联表图（每张 4 个分量）
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO,):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sru.core import golden, quantize, xp  # noqa: E402

from sru.asset.bake import _closest_bary  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.parts import build_unit_set, load_model  # noqa: E402

from tools import evaluate_bake as E  # noqa: E402
from tools.cage import rd as RD  # noqa: E402
from tools import wireframe as W  # noqa: E402
from tools.cage import components as C  # noqa: E402

DEFAULT_MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"
BUDGET = 5000
VIEW_FOV = 30.0
TOP_ELEV = 60.0

# severity 的归一化尺度（每个量「越线多少倍」取最大）。全部是绝对量，与零件名无关。
SEV = {"iou_deficit": 0.02, "resid_p95_rel": 0.01, "depth_p95_rel": 0.02,
       "flip_frac": 0.05, "color_1px": 20.0}


# --------------------------------------------------------------------------- #
# 资产 -> 面片 -> (单元, 分量)
# --------------------------------------------------------------------------- #

def cage_patch_table(asset, cage_dir: Path):
    """按资产的面片顺序返回 (patch_unit, patch_comp, quads_global, offsets)。

    `cage_dir` 的清单顺序就是编译时的单元顺序（`m2_48_mix` 原地替换，不改顺序）。
    `quads_global` 是每个面片（= 笼四边形）在全局控制点编号下的四个角。
    """
    man = json.loads((cage_dir / "_manifest.json").read_text(encoding="utf-8"))
    pu, pc, qs = [], [], []
    v_off = 0
    for u in man["units"]:
        name = u["safe_name"]
        z = np.load(cage_dir / f"{name}.npz", allow_pickle=True)
        v = np.asarray(z["vertices"])
        q = np.asarray(z["quads"], np.int64).reshape(-1, 4)
        cc = (np.asarray(z["cage_comp"], np.int64) if "cage_comp" in z.files
              else np.zeros(len(v), np.int64))
        qc = cc[q[:, 0]] if len(q) else np.zeros(0, np.int64)
        pu.extend([name] * len(q))
        pc.extend(int(x) for x in qc)
        qs.append(q + v_off)
        v_off += len(v)
    quads = np.concatenate(qs, axis=0) if qs else np.zeros((0, 4), np.int64)
    if int(asset.num_control_points) != v_off or int(asset.num_patches) != len(quads):
        raise SystemExit(f"笼目录与资产不匹配：笼 {v_off} 点 / {len(quads)} 片，"
                         f"资产 {asset.num_control_points} / {asset.num_patches}")
    return pu, pc, quads


def subset_asset(asset, patch_ids, global_quads):
    """只保留 `patch_ids` 这些面片的资产视图（浅拷贝 + 数组切片，不重新烘焙）。

    控制点按「被这些面片用到」重新编号；`patch_neighbors` 里的全局顶点编号随之重映射。
    烘焙贴图 / 等级 / 材质 / 双面标记按面片切片。位移的共享边块（M2.46）不带过来：
    `m2_52_comp` 的度量通路本来就用逐片位移（`RD.render_subset` 读 `_disp_edge`，
    而 `read_sru` 不挂它），这样口径一致。
    """
    pids = np.asarray(patch_ids, np.int64)
    q = np.asarray(global_quads, np.int64)[pids]
    V = int(np.asarray(asset.control_points).shape[0])
    used = np.unique(q)
    remap = -np.ones(V, np.int64)
    remap[used] = np.arange(len(used))
    cp = np.asarray(asset.control_points)[used]
    cp = cp.reshape(-1, 3)
    nb = []
    for p in pids:
        nn = np.asarray(asset.patch_neighbors[int(p)], np.int64).reshape(-1)
        r = remap[nn]
        if (r < 0).any():
            raise SystemExit("面片邻域里出现了没有被这些面片用到的控制点")
        nb.append(r)
    sub = copy.copy(asset)
    sub.control_points = cp
    sub.patch_neighbors = nb
    sub.patch_row_template = np.asarray(asset.patch_row_template)[pids]
    sub.patch_row_local = [asset.patch_row_local[int(p)] for p in pids]
    sub.patch_double_sided = np.asarray(asset.patch_double_sided).reshape(-1)[pids]
    sub.patch_flip = np.asarray(asset.patch_flip).reshape(-1)[pids]
    sub.patch_material = np.asarray(asset.patch_material).reshape(-1)[pids]
    sub.patch_texture_slot = np.asarray(asset.patch_texture_slot).reshape(-1)[pids]
    sub.patch_max_displacement = np.asarray(asset.patch_max_displacement).reshape(-1)[pids]
    sub.bake_level_log2 = np.asarray(asset.level_log2_tables()[0]).reshape(-1)[pids]
    _ld = asset.level_log2_tables()[1]
    sub.bake_disp_level_log2 = (None if np.array_equal(
        np.asarray(asset.level_log2_tables()[0]), _ld) else np.asarray(_ld).reshape(-1)[pids])
    sub.bake_flags = np.asarray(asset.bake_flags).reshape(-1)[pids]
    sub.bake_disp_step_q16 = np.asarray(asset.bake_disp_step_q16).reshape(-1)[pids]
    sub.bake_disp = [asset.bake_disp[int(p)] for p in pids]
    sub.bake_color = [asset.bake_color[int(p)] for p in pids]
    sub.bake_alpha = [asset.bake_alpha[int(p)] for p in pids]
    sub.disp_edge = None
    sub.trim_all_keep = np.zeros(len(pids), np.uint8)
    sub.trim_data = np.zeros((0, 0, 0), np.uint8)
    sub.trim_N = 0
    # 局部笼四边形（指向 sub.control_points）
    qloc = remap[q]
    return sub, qloc, used


# --------------------------------------------------------------------------- #
# 几何检查
# --------------------------------------------------------------------------- #

def _newell_normals(p):
    """四边形法线（Newell，四点通用），返回 (Q,3) 单位向量和长度。"""
    n = np.zeros((p.shape[0], 3), np.float64)
    for k in range(4):
        a = p[:, k]
        b = p[:, (k + 1) % 4]
        n[:, 0] += (a[:, 1] - b[:, 1]) * (a[:, 2] + b[:, 2])
        n[:, 1] += (a[:, 2] - b[:, 2]) * (a[:, 0] + b[:, 0])
        n[:, 2] += (a[:, 0] - b[:, 0]) * (a[:, 1] + b[:, 1])
    ln = np.linalg.norm(n, axis=1)
    return n / np.maximum(ln, 1e-20)[:, None], ln


def cage_quality(vertices, quads, orig_pos, orig_tris):
    """翻面比例、|dot| 分位、相邻四边形二面角 >90° 的比例（只用几何量）。"""
    v = np.asarray(vertices, np.float64)
    q = np.asarray(quads, np.int64).reshape(-1, 4)
    if len(q) == 0:
        return {"quads": 0, "flip_frac": 0.0, "dot_p50": 1.0, "fold_frac": 0.0,
                "fold_edges": 0, "shared_edges": 0}
    p = v[q]
    qn, ln = _newell_normals(p)
    tri = np.asarray(orig_pos, np.float64)[np.asarray(orig_tris, np.int64)]
    tn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    tn /= np.maximum(np.linalg.norm(tn, axis=1, keepdims=True), 1e-20)
    from scipy.spatial import cKDTree
    tree = cKDTree(tri.mean(axis=1))
    cen = p.mean(axis=1)
    _d, idx = tree.query(cen, k=1)
    dot = np.sum(qn * tn[idx], axis=1)
    ok = ln > 1e-12
    flip = float(np.mean(dot[ok] < 0.0)) if ok.any() else 0.0
    # 相邻四边形：共享边的两侧法线夹角 > 90°
    e = np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]])
    e = np.sort(e, axis=1)
    f = np.tile(np.arange(len(q)), 4)
    key = e[:, 0].astype(np.int64) * (int(v.shape[0]) + 1) + e[:, 1]
    o = np.argsort(key, kind="stable")
    key, f = key[o], f[o]
    same = key[1:] == key[:-1]
    a, b = f[:-1][same], f[1:][same]
    shared = int(a.size)
    if shared:
        dd = np.sum(qn[a] * qn[b], axis=1)
        fold = int((dd < 0.0).sum())
    else:
        fold = 0
    return {"quads": int(len(q)), "flip_frac": flip,
            "dot_p50": float(np.median(dot[ok])) if ok.any() else 1.0,
            "fold_frac": float(fold) / max(shared, 1), "fold_edges": fold,
            "shared_edges": shared}


def frame_residual(fr, cam, tri, tree, k=8):
    """渲染帧的覆盖像素反投影回三维 -> 到该分量原三角形的最近距离（mm）。"""
    depth = np.asarray(fr.depth, np.int64)
    cov = depth != -1
    ys, xs = np.nonzero(cov)
    if ys.size == 0:
        return np.zeros(0)
    d = depth[ys, xs].astype(np.float64) / 65536.0
    xv = (xs + 0.5 - cam.width / 2.0) * d / float(cam.focal)
    yv = -(ys + 0.5 - cam.height / 2.0) * d / float(cam.focal)
    vv = np.stack([xv, yv, -d], 1)
    R = np.asarray(cam.view, np.float64)[:3, :3]
    t = np.asarray(cam.view, np.float64)[:3, 3]
    world = (vv - t) @ R
    kk = int(min(k, len(tri)))
    _dd, idx = tree.query(world, k=kk)
    if kk == 1:
        idx = idx[:, None]
    tp = tri[np.asarray(idx, np.int64)]
    bary = _closest_bary(world[:, None, :], tp[:, :, 0, :], tp[:, :, 1, :],
                         tp[:, :, 2, :])
    closest = (bary[..., 0:1] * tp[:, :, 0, :] + bary[..., 1:2] * tp[:, :, 1, :]
               + bary[..., 2:3] * tp[:, :, 2, :])
    return np.linalg.norm(world[:, None, :] - closest, axis=2).min(axis=1) * 1000.0


# --------------------------------------------------------------------------- #
# 取景
# --------------------------------------------------------------------------- #

def comp_views(pos, size=320, top_elev=TOP_ELEV, min_extent_mm=10.0):
    pos = np.asarray(pos, np.float64)
    bmin, bmax = pos.min(0), pos.max(0)
    # 极小分量（眼睛高光、睫毛尖）不能让相机贴到面上：把包围盒每轴撑到至少 min_extent
    half = np.maximum(0.5 * (bmax - bmin), 0.5 * min_extent_mm / 1000.0)
    c = 0.5 * (bmin + bmax)
    bmin, bmax = c - half, c + half
    return RD.make_views(c, bmin, bmax,
                         azimuths=(0.0, 90.0, 180.0, 270.0),
                         top_elev_deg=top_elev, fov=VIEW_FOV,
                         width=size, height=size)


# --------------------------------------------------------------------------- #
# 单个分量的度量
# --------------------------------------------------------------------------- #

def audit_component(asset, unit, comp, pids, global_quads, views, cats, model,
                    ref_dir: Path, want_images=True):
    pids = np.asarray(pids, np.int64)
    sub, qloc, used = subset_asset(asset, pids, global_quads)
    dm, cm, am = E.dense_maps(sub)
    maps = (dm, cm, am)
    view_obj = C.UnitView(unit, comp)
    uvtex = E._unit_uv_and_tex([view_obj], model)
    ov = np.asarray(comp.positions, np.float64)
    ot = np.asarray(comp.triangles, np.int64)
    tri = ov[ot]
    from scipy.spatial import cKDTree
    tree = cKDTree(tri.mean(axis=1))
    diag_mm = float(np.linalg.norm(ov.max(0) - ov.min(0)) * 1000.0)
    rows, resids, panels = [], [], []
    for view in views:
        cam = RD.view_camera(view)
        ref_mask, ref_depth, ref_rgb = RD.ref_for_view(
            ref_dir, view, [view_obj], model, cats, uvtex, cam)
        try:
            fr = RD.render_subset(sub, cam, disp=True, maps=maps)
        except TypeError:
            fr = None          # 这一档什么都没画出来（全部退化/在近平面后）
        if fr is None or fr.color is None:
            gmask = np.zeros((cam.height, cam.width), bool)
            gdepth = np.zeros_like(gmask, np.float64)
            both = gmask & ref_mask
            rgb = np.zeros((cam.height, cam.width, 3), np.uint8)
            keep = gmask.copy()
            bothc = keep & ref_mask
            d = np.zeros(0)
            pid = np.full(gmask.shape, -1, np.int64)
            fq = np.full(gmask.shape, -1, np.int64)
        else:
            gmask = np.asarray(fr.depth) != -1
            gdepth = np.asarray(fr.depth, np.float64) / 65536.0
            both = gmask & ref_mask
            rgb, keep = golden.deferred_color(fr, color_map=cm, ambient=255, diffuse=0)
            rgb = np.asarray(rgb, np.uint8)
            keep = np.asarray(keep, bool) & gmask
            bothc = keep & ref_mask
            d = np.abs(gdepth[both] - ref_depth[both]) * 1000.0
            pid = np.asarray(fr.patch_id, np.int64)
            fq = np.asarray(fr.depth, np.int64)
        col0 = float(np.abs(rgb[bothc].astype(np.float64)
                            - ref_rgb[bothc].astype(np.float64)).mean()) if bothc.any() else 0.0
        # 1 像素口径：四邻域平移取最小
        best = None
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            rg = np.roll(np.roll(rgb.astype(np.int16), dy, 0), dx, 1)
            kk = np.roll(np.roll(keep, dy, 0), dx, 1) & bothc
            if not kk.any():
                continue
            e = np.abs(rg[kk].astype(np.float64) - ref_rgb[kk].astype(np.float64)).mean()
            best = e if best is None else min(best, e)
        col1 = float(best) if best is not None else col0
        r = frame_residual(fr, cam, tri, tree) if fr is not None else np.zeros(0)
        resids.append(r)
        rows.append({"view": view["name"], "iou": float(both.sum() / max((gmask | ref_mask).sum(), 1)),
                     "depth_p50": float(np.median(d)) if d.size else 0.0,
                     "depth_p95": float(np.percentile(d, 95)) if d.size else 0.0,
                     "color_mae": col0, "color_mae_1px": col1,
                     "pixels": int(both.sum())})
        if want_images:
            # 上排参考、下排资产（画笼线框）
            up = np.asarray(ref_rgb, np.uint8).copy()
            up[~ref_mask] = (245, 245, 248)
            lo = rgb.copy()
            lo[~keep] = (245, 245, 248)
            lo, _n, _t = W.overlay_cage(lo, sub, cam, pid, qloc, fq)
            panels.append((up, lo))
    allr = np.concatenate(resids) if resids else np.zeros(1)
    if allr.size == 0:
        allr = np.zeros(1)
    agg = {
        "iou_mean": float(np.mean([r["iou"] for r in rows])),
        "iou_worst": float(np.min([r["iou"] for r in rows])),
        "depth_p50_mean": float(np.mean([r["depth_p50"] for r in rows])),
        "depth_p95_mean": float(np.mean([r["depth_p95"] for r in rows])),
        "depth_p95_worst": float(np.max([r["depth_p95"] for r in rows])),
        "color_mae": float(np.mean([r["color_mae"] for r in rows])),
        "color_mae_1px": float(np.mean([r["color_mae_1px"] for r in rows])),
        "resid_p50_mm": float(np.median(allr)), "resid_p95_mm": float(np.percentile(allr, 95)),
        "resid_max_mm": float(allr.max()),
    }
    q = cage_quality(np.asarray(sub.control_points, np.float64)
                     / float(1 << int(asset.ctrl_frac_bits)), qloc, ov, ot)
    diag = max(diag_mm, 1e-6)
    rec = {"unit": unit.safe_name, "comp": int(comp.index),
           "orig_verts": int(len(ov)), "orig_tris": int(len(ot)),
           "points": int(np.asarray(sub.control_points).shape[0]),
           "quads": int(len(qloc)), "bbox_diag_mm": diag_mm,
           "resid_p95_rel": agg["resid_p95_mm"] / diag,
           "resid_max_rel": agg["resid_max_mm"] / diag,
           "depth_p95_rel": agg["depth_p95_worst"] / diag,
           "cage": q, "views": rows, **agg}
    rec["severity"], rec["severity_terms"], rec["iou_px_mean"] = severity_of(rec)
    return rec, panels


# --------------------------------------------------------------------------- #
# 表 / 图
# --------------------------------------------------------------------------- #

def _font(size):
    return W.load_font(size)[0]


def strip_image(panels, title, size):
    pad, head = 6, 24
    n = len(panels)
    w = n * size + (n - 1) * pad + 2 * pad
    h = head + 2 * size + pad + 2 * pad
    img = Image.new("RGB", (w, h), (30, 30, 34))
    d = ImageDraw.Draw(img)
    d.text((pad, 5), title, font=_font(15), fill=(235, 235, 240))
    for i, (up, lo) in enumerate(panels):
        x = pad + i * (size + pad)
        img.paste(Image.fromarray(up), (x, head + pad))
        img.paste(Image.fromarray(lo), (x, head + 2 * pad + size))
    return img


def sheet_image(recs, strips, out_path, cols=2):
    if not strips:
        return
    tiles = [(recs[i], strips[i]) for i in range(len(strips))]
    w = max(t.width for _r, t in tiles)
    h = max(t.height for _r, t in tiles)
    rows = (len(tiles) + cols - 1) // cols
    img = Image.new("RGB", (w * cols, h * rows), (18, 18, 20))
    for i, (_r, t) in enumerate(tiles):
        img.paste(t, ((i % cols) * w, (i // cols) * h))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def severity_of(rec):
    """severity = max(各量「越线倍数」)。两个可靠性闸门：

    - 轮廓：参考/被测的重叠像素平均不到 300 时（细发丝、几像素的小件），IoU 由
      亚像素宽度主导，不能当严重度用，这一项记 0（数字照样写进表里）；
    - 翻面：分量不足 20 个四边形时，一两个退化四边形的法线方向没有统计意义，记 0。
    """
    px = float(np.mean([v.get("pixels", 0) for v in rec.get("views", [])]))         if rec.get("views") else 0.0
    diag = max(float(rec.get("bbox_diag_mm", 1.0)), 1e-6)
    terms = {
        "iou_deficit": (1.0 - float(rec["iou_mean"])) / SEV["iou_deficit"],
        "resid_p95_rel": (float(rec["resid_p95_mm"]) / diag) / SEV["resid_p95_rel"],
        "depth_p95_rel": (float(rec["depth_p95_worst"]) / diag) / SEV["depth_p95_rel"],
        "flip_frac": float(rec["cage"]["flip_frac"]) / SEV["flip_frac"],
        "color_1px": float(rec["color_mae_1px"]) / SEV["color_1px"],
    }
    if px < 300:
        terms["iou_deficit"] = 0.0
    if int(rec["cage"].get("quads", 0)) < 20:
        terms["flip_frac"] = 0.0
    return float(max(terms.values())), {k: float(v) for k, v in terms.items()}, px


def write_markdown(path: Path, tag: str, asset: str, recs, top=40):
    lines = [f"# M2.54 体检：{tag}", "",
             f"资产 `{asset}`；{len(recs)} 个分量；按 severity 降序。", "",
             "severity = max((1−IoU)/0.02, (残差p95/对角线)/0.01, "
             "(深度p95/对角线)/0.02, 翻面比例/0.05, 颜色1px/20)", "",
             "| # | 单元 | 分量 | 点/片 | 原顶点/三角 | 对角线mm | IoU均 | IoU最差 | 深度p50 | 深度p95(最差) "
             "| 颜色1px | 残差p50 | 残差p95 | 残差max | 翻面% | 二面角>90°% | severity |",
             "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for i, r in enumerate(recs[:top], 1):
        lines.append(
            f"| {i} | `{r['unit']}` | {r['comp']} | {r['points']}/{r['quads']} "
            f"| {r['orig_verts']}/{r['orig_tris']} | {r['bbox_diag_mm']:.1f} "
            f"| {r['iou_mean']:.4f} | {r['iou_worst']:.4f} "
            f"| {r['depth_p50_mean']:.2f} | {r['depth_p95_worst']:.2f} "
            f"| {r['color_mae_1px']:.2f} | {r['resid_p50_mm']:.2f} "
            f"| {r['resid_p95_mm']:.2f} | {r['resid_max_mm']:.2f} "
            f"| {100 * r['cage']['flip_frac']:.1f} | {100 * r['cage']['fold_frac']:.1f} "
            f"| {r['severity']:.2f} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #

def run(asset_path: Path, out_root: Path, size=320, top=20, backend="cuda",
        units_filter=None, comps_filter=None, model_path=DEFAULT_MODEL):
    if backend == "cuda":
        got = xp.set_backend("cuda")
        print(f"后端 {got}", flush=True)
    asset = read_sru(asset_path)
    cage_dir = Path((asset.metadata or {}).get("cage_dir")
                    or (REPO / "tmp" / "cage_grid" / str(BUDGET)))
    if not cage_dir.is_absolute():
        cage_dir = REPO / cage_dir
    pu, pc, quads = cage_patch_table(asset, cage_dir)
    model = load_model(model_path)
    units = {u.safe_name: u for u in build_unit_set(model).units}
    cats, _ = E.category_table()
    tag = asset_path.stem
    out = out_root / tag
    (out / "strips").mkdir(parents=True, exist_ok=True)
    ref_root = REPO / "tmp" / "cage" / "audit" / "_ref" / f"s{int(size)}"

    groups = {}
    for i, (u, c) in enumerate(zip(pu, pc)):
        groups.setdefault((u, int(c)), []).append(i)
    keys = sorted(groups)
    if units_filter:
        keys = [k for k in keys if k[0] in units_filter]
    if comps_filter:
        keys = [k for k in keys if k in comps_filter]
    print(f"[audit] {tag}: {len(keys)} 个分量 / {int(asset.num_patches)} 片", flush=True)

    recs, strips = [], {}
    t0 = time.time()
    for n, (un, ci) in enumerate(keys):
        u = units.get(un)
        if u is None:
            continue
        comp = next((c for c in u.components if int(c.index) == ci), None)
        if comp is None:
            continue
        views = comp_views(comp.positions, size=size)
        rec, panels = audit_component(
            asset, u, comp, groups[(un, ci)], quads, views, cats, model,
            ref_root / RD.part_key(C.make_key(un, ci)))
        name = f"{un}#{ci}"
        img = strip_image(panels, f"{tag}  {name}  {rec['points']}点/{rec['quads']}片  "
                                 f"IoU {rec['iou_mean']:.3f}  残差p95 {rec['resid_p95_mm']:.1f}mm",
                          size)
        img.save(out / "strips" / f"{un}__{ci}.png")
        strips[(un, ci)] = img
        recs.append(rec)
        print(f"  [{n + 1}/{len(keys)}] {name:42s} sev {rec['severity']:5.2f}  "
              f"IoU {rec['iou_mean']:.3f}  r95 {rec['resid_p95_mm']:6.1f}mm  "
              f"flip {100 * rec['cage']['flip_frac']:4.1f}%  {time.time() - t0:5.0f}s",
              flush=True)
        del panels
    recs.sort(key=lambda r: -r["severity"])
    (out / "audit.json").write_text(
        json.dumps({"asset": str(asset_path), "cage_dir": str(cage_dir),
                    "size": size, "severity_scale": SEV,
                    "components": RD.jsonable(recs)}, indent=1, ensure_ascii=False),
        encoding="utf-8")
    write_markdown(out / "audit.md", tag, str(asset_path), recs)
    # 最差 N 个：单独图 + 2×2 联表
    worst = recs[:top]
    (out / "worst20").mkdir(parents=True, exist_ok=True)
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(worst, 1):
        img = strips.get((r["unit"], r["comp"]))
        if img is not None:
            img.save(out / "worst20" / f"{i:02d}_{r['unit']}__{r['comp']}.png")
    for s in range(0, len(worst), 4):
        chunk = worst[s:s + 4]
        sheet_image(chunk, [strips[(r["unit"], r["comp"])] for r in chunk],
                    out / "sheets" / f"worst_{s // 4 + 1:02d}.png")
    print(f"[audit] {tag}: 写 {out / 'audit.json'}", flush=True)
    return recs


def rescore(out_dir: Path, top=20):
    """不重新渲染，只按当前严重度公式重排一张表并重建 worst20 / sheets。"""
    for tag_dir in sorted(p for p in Path(out_dir).iterdir() if p.is_dir()
                          and (p / "audit.json").exists()):
        d = json.loads((tag_dir / "audit.json").read_text(encoding="utf-8"))
        recs = d["components"]
        for r in recs:
            r["severity"], r["severity_terms"], r["iou_px_mean"] = severity_of(r)
        recs.sort(key=lambda r: -r["severity"])
        (tag_dir / "audit.json").write_text(
            json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
        write_markdown(tag_dir / "audit.md", tag_dir.name, d.get("asset", ""), recs)
        worst = recs[:top]
        for sub in ("worst20", "sheets"):
            (tag_dir / sub).mkdir(parents=True, exist_ok=True)
        for i, r in enumerate(worst, 1):
            p = tag_dir / "strips" / f"{r['unit']}__{r['comp']}.png"
            if p.exists():
                Image.open(p).save(tag_dir / "worst20" /
                                   f"{i:02d}_{r['unit']}__{r['comp']}.png")
        for s in range(0, len(worst), 4):
            chunk = worst[s:s + 4]
            tiles = [Image.open(tag_dir / "strips" / f"{r['unit']}__{r['comp']}.png")
                     for r in chunk]
            sheet_image([{}] * len(tiles), tiles,
                        tag_dir / "sheets" / f"worst_{s // 4 + 1:02d}.png")
        print(f"[rescore] {tag_dir.name}: {len(recs)} 个分量，最差 "
              f"{worst[0]['unit']}#{worst[0]['comp']} {worst[0]['severity']:.2f}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="M2.54 逐单元逐分量体检")
    ap.add_argument("--asset", nargs="+", default=None)
    ap.add_argument("--out", type=Path, default=REPO / "tmp" / "cage" / "audit")
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--backend", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument("--units", nargs="*", default=None)
    ap.add_argument("--comps", nargs="*", default=None,
                    help="只测这些分量：<单元safe_name>#<分量号>")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--rescore", action="store_true",
                    help="不重新渲染，只按当前严重度公式重排")
    a = ap.parse_args(argv)
    if a.rescore:
        rescore(a.out, a.top)
        return 0
    if not a.asset:
        raise SystemExit("需要 --asset（或 --rescore）")
    cf = None
    if a.comps:
        cf = {C.parse_key(k) for k in a.comps}
    for p in a.asset:
        run(Path(p), a.out, size=a.size, top=a.top, backend=a.backend,
            units_filter=set(a.units) if a.units else None, comps_filter=cf,
            model_path=a.model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
