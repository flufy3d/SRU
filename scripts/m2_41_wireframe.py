#!/usr/bin/env python
"""M2.4.1 线框对照：原网格三角线框 | 各资产的面片（或控制笼）线框。

用法：
  python scripts/m2_41_wireframe.py --assets tmp/mingyue_5000.sru --shot face \
      --backend cuda --out tmp/wire_face.png
  python scripts/m2_41_wireframe.py --assets a.sru b.sru --shot upper \
      --out tmp/wire_upper_cmp.png

面板从左到右：原模型（可用 --no-original 去掉）| 每个资产一张。
  - 原模型：同一相机下的三角形编号光栅（离线对照工具，浮点 + numpy，
    不属于渲染器），相邻像素编号不同即画 1 像素细线；被遮挡的三角形
    自然被 z-buffer 淘汰，所以只画可见的线。
  - 资产：金模型 render_stencil 的 patch_id 图，同样「右边/下边编号不同即
    边界」，因此被遮挡的面片不会画出来。底色由 --fill 选：
      flat     每个零件类别一个固定的柔和色（patch_material -> materials 的 category）
      textured 烘焙颜色贴图的正常画面再叠线
      white    纯白底
  - --mode cage 画控制笼四边形网。笼拓扑从 tmp/cage_grid/<budget>/ 的
    <单元>.npz（vertices/quads）来，顶点顺序与资产 control_points 一致，
    四边形顺序与资产面片顺序一致（本工具启动时校验顶点数）。
    可见性口径：一条笼边属于若干四边形（面片），只要其中有面片在本帧的
    patch_id 图里出现过就画。--mode both 在面片线框上再叠一层笼线。

另打印每个资产按零件类别的面片统计（面片数、占比、可见像素、每片平均像素），
并存成与 --out 同名的 .json。
"""

from __future__ import annotations

import argparse
import colorsys
import hashlib
import json
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sru import xp  # noqa: E402
from sru import golden, quantize  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.parts import build_unit_set, load_model  # noqa: E402
from sru.raster import Camera, look_at  # noqa: E402

sys.path.insert(0, str(REPO / "scripts"))
import m2_5_eval as E  # noqa: E402

DEFAULT_MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"
PANEL_BG = np.array([235, 235, 238], dtype=np.uint8)
WHITE_BG = np.array([255, 255, 255], dtype=np.uint8)
LINE_INTERIOR = (58, 58, 76)
LINE_SILHOUETTE = (12, 12, 20)
LINE_CAGE = (22, 62, 150)
# 带贴图时线要压在明暗变化很大的贴图上，中灰比深色更清楚。
WIRE_TEXTURED = ((112, 112, 136), (24, 24, 34))
CAGE_DEPTH_TOL_M = 0.030
# 默认尺寸：face/upper 用正方形（原验收镜头是 800x600，脸部特写方形更合适）；
# 全身镜头按计划允许提高到 1200 高，否则 15903 片在 800x600 里线会连成一片。
DEFAULT_SIZE = {"upper": (800, 800), "face": (800, 800),
                "full": (800, 1200), "custom": (800, 800), "back": (800, 1200)}


# ---------------------------------------------------------------- 契约函数（测试用）

def boundary_masks(pid):
    """由面片/三角形编号图取边界像素。

    规则（与工具说明一致）：一个像素与它右边或下边的像素编号不同，就是边界。
    pid < 0 表示背景；只有两侧都被覆盖且编号不同才算「内部边界」。
    「轮廓」是被覆盖、但上/下/左/右某一边在画面内且是背景的像素。

    返回 (interior, silhouette) 两个 bool 数组。画面边缘不算轮廓（对象被
    画框裁掉时不沿画框画一圈线）。
    """
    pid = np.asarray(pid, dtype=np.int64)
    if pid.ndim != 2:
        raise ValueError("pid 必须是二维数组")
    h, w = pid.shape
    covered = pid >= 0
    interior = np.zeros((h, w), dtype=bool)
    silhouette = np.zeros((h, w), dtype=bool)
    if h == 0 or w == 0:
        return interior, silhouette
    if w >= 2:
        right_diff = (pid[:, :-1] != pid[:, 1:])
        both = covered[:, :-1] & covered[:, 1:]
        interior[:, :-1] |= right_diff & both
        silhouette[:, :-1] |= covered[:, :-1] & ~covered[:, 1:]
        silhouette[:, 1:] |= covered[:, 1:] & ~covered[:, :-1]
    if h >= 2:
        down_diff = (pid[:-1, :] != pid[1:, :])
        both = covered[:-1, :] & covered[1:, :]
        interior[:-1, :] |= down_diff & both
        silhouette[:-1, :] |= covered[:-1, :] & ~covered[1:, :]
        silhouette[1:, :] |= covered[1:, :] & ~covered[:-1, :]
    return interior & ~silhouette, silhouette


def category_stats(patch_material, materials, pid):
    """按零件类别统计面片。

    patch_material[p] 是 materials 的下标；类别名取 materials[i]['category']。
    pid 是本帧的面片编号图（<0 = 背景）。
    返回按面片数从大到小排序的 dict 列表，字段：
      category / patches / share / visible_px / visible_patches / px_per_patch
    """
    pm = np.asarray(patch_material, dtype=np.int64).reshape(-1)
    P = int(pm.size)
    mat_cat = [str(m.get("category", "其它")) if isinstance(m, dict) else "其它"
               for m in materials]
    if P == 0:
        return []
    safe = np.clip(pm, 0, max(len(mat_cat) - 1, 0)) if mat_cat else np.zeros(P, np.int64)
    patch_cat = np.array([mat_cat[i] if mat_cat else "其它" for i in safe], dtype=object)

    flat = np.asarray(pid, dtype=np.int64).reshape(-1)
    vis = np.zeros(P, dtype=np.int64)
    cov = flat >= 0
    if cov.any():
        hit = flat[cov]
        hit = hit[hit < P]
        vis = np.bincount(hit, minlength=P)[:P]

    names = sorted(set(patch_cat.tolist()))
    name_idx = {n: i for i, n in enumerate(names)}
    inv = np.array([name_idx[n] for n in patch_cat], dtype=np.int64)
    shots = np.bincount(inv, minlength=len(names))
    px = np.bincount(inv, weights=vis, minlength=len(names))
    vp = np.bincount(inv, weights=(vis > 0).astype(np.float64), minlength=len(names))
    rows = []
    for i, name in enumerate(names):
        n = int(shots[i])
        rows.append({
            "category": name,
            "patches": n,
            "share": float(n) / P,
            "visible_px": int(px[i]),
            "visible_patches": int(vp[i]),
            "px_per_patch": float(px[i]) / max(n, 1),
        })
    rows.sort(key=lambda r: (-r["patches"], r["category"]))
    return rows


def quad_edges(quads):
    """四边形列表 -> 去重后的无向边（按 (min,max) 排序，E×2）。"""
    q = np.asarray(quads, dtype=np.int64).reshape(-1, 4)
    if q.size == 0:
        return np.zeros((0, 2), dtype=np.int64)
    e = np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]], axis=0)
    e = np.sort(e, axis=1)
    key = np.unique(e[:, 0] * (int(e.max()) + 1) + e[:, 1])
    base = int(e.max()) + 1
    return np.stack([key // base, key % base], axis=1)


# ---------------------------------------------------------------- 原模型三角编号光栅

def rasterize_ref_tri(units, cam, cats, uvtex=None):
    """原三角网格 -> (tri_id, cat, rgb)，同一 z-buffer 口径。

    照搬 scripts/m2_5_eval.py 的 rasterize_ref，额外写一个全局三角形编号图。
    tri_id = 单元内三角形序号 + 前面单元的三角形总数；rgb 只在给了 uvtex 时贴图。
    """
    h, w = int(cam.height), int(cam.width)
    invd = np.zeros((h, w), dtype=np.float64)
    tri_id = np.full((h, w), -1, dtype=np.int64)
    cat = np.full((h, w), -1, dtype=np.int32)
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    cat_id = {c: i for i, c in enumerate(cats)}
    _, cat_colors = E.category_table()
    tri_base = 0
    for ui, u in enumerate(units):
        verts = np.asarray(u.positions, dtype=np.float64)
        tris = np.asarray(u.triangles, dtype=np.int64)
        if tris.size == 0:
            continue
        cid = cat_id.get(u.category, len(cats) - 1)
        x, y, depth = E.project(cam, verts)
        ok = depth[tris].min(axis=1) > cam.near
        sel = np.nonzero(ok)[0]
        if sel.size == 0:
            tri_base += tris.shape[0]
            continue
        base_col = cat_colors[cid].astype(np.int64)
        vuv = tex = tuv = None
        if uvtex is not None:
            vuv, tex = uvtex[ui][0], uvtex[ui][1]
            tuv = uvtex[ui][2] if len(uvtex[ui]) > 2 else None
            if tex is None or tex[0] is None:
                tex = None
        for ti in sel:
            t = tris[ti]
            xs = int(np.clip(np.floor(x[t].min()), 0, w - 1))
            xe = int(np.clip(np.ceil(x[t].max()), 0, w - 1))
            ys = int(np.clip(np.floor(y[t].min()), 0, h - 1))
            ye = int(np.clip(np.ceil(y[t].max()), 0, h - 1))
            if xe <= xs or ye <= ys:
                continue
            p0 = np.array([x[t[0]], y[t[0]]])
            p1 = np.array([x[t[1]], y[t[1]]])
            p2 = np.array([x[t[2]], y[t[2]]])
            X, Y = np.meshgrid(np.arange(xs, xe + 1) + 0.5, np.arange(ys, ye + 1) + 0.5)
            det = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
            if abs(det) < 1e-12:
                continue
            uu = ((p1[1] - p2[1]) * (X - p2[0]) + (p2[0] - p1[0]) * (Y - p2[1])) / det
            vv = ((p2[1] - p0[1]) * (X - p2[0]) + (p0[0] - p2[0]) * (Y - p2[1])) / det
            ww = 1.0 - uu - vv
            inside = (uu >= -1e-9) & (vv >= -1e-9) & (ww >= -1e-9)
            if not inside.any():
                continue
            inv = (uu / depth[t[0]] + vv / depth[t[1]] + ww / depth[t[2]])
            sub = invd[ys:ye + 1, xs:xe + 1]
            take = inside & (inv > sub)
            if not take.any():
                continue
            sub[take] = inv[take]
            tri_id[ys:ye + 1, xs:xe + 1][take] = tri_base + ti
            cat[ys:ye + 1, xs:xe + 1][take] = cid
            if tex is not None and vuv is not None:
                c0, c1, c2 = ((tuv[ti, 0], tuv[ti, 1], tuv[ti, 2]) if tuv is not None
                              else (vuv[t[0]], vuv[t[1]], vuv[t[2]]))
                uvs = uu[..., None] * c0 + vv[..., None] * c1 + ww[..., None] * c2
                th, tw = tex[0].shape[:2]
                px = np.mod((uvs[..., 0] % 1.0) * tw, tw).astype(np.int64)
                py = np.mod((uvs[..., 1] % 1.0) * th, th).astype(np.int64)
                col = tex[0][py, px].astype(np.int64)
                rgb[ys:ye + 1, xs:xe + 1][take] = col[take]
            else:
                rgb[ys:ye + 1, xs:xe + 1][take] = base_col
        tri_base += tris.shape[0]
    return tri_id, cat, rgb


# ---------------------------------------------------------------- 颜色

def category_palette(names):
    """类别名 -> 柔和色。同一个名字永远同一色（跨面板一致）。

    计划书里的 20 个类别按固定顺序用黄金分割角分散色相，其余类别用名字哈希。
    """
    preset = {c: i for i, c in enumerate(E.CAT_GROUPS)}
    out = {}
    for n in names:
        if n in preset:
            hue = (preset[n] * 0.6180339887498949) % 1.0
        else:
            hue = int(hashlib.md5(n.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
        r, g, b = colorsys.hsv_to_rgb(hue, 0.28, 0.97)
        out[n] = (int(r * 255), int(g * 255), int(b * 255))
    return out


def cat_name_array(materials):
    return [str(m.get("category", "其它")) if isinstance(m, dict) else "其它"
            for m in materials]


def fill_flat(shape, pid, patch_cat, palette):
    img = np.empty((*shape, 3), dtype=np.uint8)
    img[...] = PANEL_BG
    cov = pid >= 0
    if cov.any():
        cat_of_patch = np.array([palette[n] for n in patch_cat], dtype=np.uint8) \
            if len(patch_cat) else np.zeros((1, 3), np.uint8)
        img[cov] = cat_of_patch[np.clip(pid[cov], 0, len(cat_of_patch) - 1)]
    return img


def draw_wire(img, pid, interior_color=LINE_INTERIOR, silhouette_color=LINE_SILHOUETTE):
    """把编号图的边界画到 img 上（原地）。"""
    interior, silhouette = boundary_masks(pid)
    img[interior] = interior_color
    img[silhouette] = silhouette_color
    return img


# ---------------------------------------------------------------- 资产渲染

def render_asset(asset, cam, want_color):
    from sru.asset.render import render_kwargs
    dm, cm, _am = E.dense_maps(asset)
    fr = golden.render_stencil(
        np.asarray(asset.control_points, dtype=np.int64),
        asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
        asset.stencil_weights, quantize.quantize_camera(cam, rate=1.0),
        stencil_frac_bits=int(asset.stencil_frac_bits),
        double_sided=np.asarray(asset.patch_double_sided),
        flip=np.asarray(asset.patch_flip), visibility="microquad",
        **render_kwargs(asset, disp_map=dm),
    )
    pid = np.asarray(fr.patch_id, dtype=np.int64)
    depth_q16 = np.asarray(fr.depth, dtype=np.int64)
    rgb = None
    if want_color:
        rgb, keep = golden.deferred_color(fr, color_map=cm, ambient=255, diffuse=0)
        rgb = np.asarray(rgb, dtype=np.uint8)
        pid = np.where(np.asarray(keep), pid, -1)
    return pid, rgb, depth_q16


# ---------------------------------------------------------------- 控制笼

def load_cage(asset, cage_dir=None):
    """读 tmp/cage_grid/<budget>/ 的四边形网。

    返回 (quads_global (Q,4) int64, info dict) 或 (None, 原因)。
    校验：manifest 各单元顶点数之和 == 资产控制点数；四边形数之和 == 面片数。
    """
    if cage_dir is None:
        budget = (asset.metadata or {}).get("budget")
        if budget is None:
            return None, "资产 metadata 没有 budget，找不到笼目录"
        cage_dir = REPO / "tmp" / "cage_grid" / str(budget)
    cage_dir = Path(cage_dir)
    man_path = cage_dir / "_manifest.json"
    if not man_path.exists():
        return None, f"缺 {man_path}"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    v_off = q_off = 0
    quads = []
    for u in man.get("units", []):
        p = cage_dir / f"{u['safe_name']}.npz"
        if not p.exists():
            return None, f"缺 {p.name}"
        z = np.load(p, allow_pickle=True)
        v = np.asarray(z["vertices"])
        q = np.asarray(z["quads"], dtype=np.int64)
        quads.append(q.reshape(-1, 4) + v_off)
        v_off += int(v.shape[0])
        q_off += int(q.shape[0])
    if not quads:
        return None, "manifest 里没有单元"
    V = int(np.asarray(asset.control_points).shape[0])
    P = int(asset.num_patches)
    if v_off != V or q_off != P:
        return None, (f"笼与资产不匹配：笼 {v_off} 顶点 / {q_off} 四边形，"
                      f"资产 {V} 控制点 / {P} 面片")
    return np.concatenate(quads, axis=0), {"dir": str(cage_dir), "quads": q_off}


def overlay_cage(img, asset, cam, pid, quads, frame_depth_q16):
    """把可见的笼边画到 img 上（真正画线）。

    可见性：一条边所属的四边形（面片）中至少有一个在本帧出现过；再要求
    边中点的表面深度与帧缓冲深度差 <= CAGE_DEPTH_TOL_M（中点落在背景上
    时保留，那是轮廓）。返回 (img, 画出的边数, 总边数)。
    """
    V = int(np.asarray(asset.control_points).shape[0])
    q = np.asarray(quads, dtype=np.int64).reshape(-1, 4)
    if q.size == 0:
        return img, 0, 0
    a = np.concatenate([q[:, 0], q[:, 1], q[:, 2], q[:, 3]])
    b = np.concatenate([q[:, 1], q[:, 2], q[:, 3], q[:, 0]])
    lo = np.minimum(a, b)
    hi = np.maximum(a, b)
    key = lo * V + hi
    patch_of = np.tile(np.arange(q.shape[0], dtype=np.int64), 4)
    uniq, inv = np.unique(key, return_inverse=True)
    edges = np.stack([uniq // V, uniq % V], axis=1)

    covered = pid >= 0
    vis_patch = np.zeros(q.shape[0], dtype=bool)
    if covered.any():
        ids = np.unique(pid[covered])
        ids = ids[(ids >= 0) & (ids < q.shape[0])]
        vis_patch[ids] = True
    edge_vis = np.zeros(uniq.size, dtype=bool)
    np.logical_or.at(edge_vis, inv, vis_patch[patch_of])

    cp = np.asarray(asset.control_points, dtype=np.float64) / float(1 << int(asset.ctrl_frac_bits))
    x, y, depth = E.project(cam, cp)
    h, w = int(cam.height), int(cam.width)
    e = edges[edge_vis]
    if e.size == 0:
        return img, 0, int(edges.shape[0])
    ok = (depth[e[:, 0]] > cam.near) & (depth[e[:, 1]] > cam.near)
    e = e[ok]
    x0, y0, x1, y1 = x[e[:, 0]], y[e[:, 0]], x[e[:, 1]], y[e[:, 1]]
    keep = ~((x0 < 0) & (x1 < 0)) & ~((x0 > w) & (x1 > w)) & \
           ~((y0 < 0) & (y1 < 0)) & ~((y0 > h) & (y1 > h))
    e, x0, y0, x1, y1 = e[keep], x0[keep], y0[keep], x1[keep], y1[keep]
    if e.size == 0:
        return img, 0, int(edges.shape[0])

    # 深度比较：笼面与烘焙后的表面差在 CAGE_DEPTH_TOL_M 内（或采样点落在
    # 背景上，即轮廓处）才画。沿边取 3 个点，至少 2 个通过才保留——只看
    # 中点会让「背后绕过来的长边」从中点附近穿出时蒙混过去。
    passes = np.zeros(e.shape[0], dtype=np.int64)
    for t in (0.25, 0.5, 0.75):
        mx = x0 + (x1 - x0) * t
        my = y0 + (y1 - y0) * t
        md = depth[e[:, 0]] + (depth[e[:, 1]] - depth[e[:, 0]]) * t
        ix = np.clip(np.floor(mx).astype(np.int64), 0, w - 1)
        iy = np.clip(np.floor(my).astype(np.int64), 0, h - 1)
        fd = np.asarray(frame_depth_q16, dtype=np.int64)[iy, ix]
        fd_m = np.where(fd >= 0, fd / 65536.0, -1.0)
        occ = fd_m > 0
        passes += (~occ | (np.abs(fd_m - md) <= CAGE_DEPTH_TOL_M)).astype(np.int64)
    keep = passes >= 2
    e, x0, y0, x1, y1 = e[keep], x0[keep], y0[keep], x1[keep], y1[keep]

    pil = Image.fromarray(img)
    d = ImageDraw.Draw(pil)
    for i in range(e.shape[0]):
        d.line([(float(x0[i]), float(y0[i])), (float(x1[i]), float(y1[i]))],
               fill=LINE_CAGE, width=1)
    return np.asarray(pil), int(e.shape[0]), int(edges.shape[0])


# ---------------------------------------------------------------- 文字 / 排版

_FONT_CANDIDATES = [
    "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyhl.ttc",
    "C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/simsun.ttc",
]


def load_font(size):
    """返回 (font, 是否支持中文)。"""
    for p in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(p, size), True
        except OSError:
            continue
    for p in ("DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(p, size), False
        except OSError:
            continue
    return ImageFont.load_default(), False


def text(label_cn, label_en, cjk):
    return label_cn if cjk else label_en


def disp_width(s):
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in s)


def pad_disp(s, width):
    return s + " " * max(0, width - disp_width(s))


def compose_strip(panels, out_path, header, cjk, caption_h=46, head_h=30,
                  pad=8, bg=(28, 28, 32)):
    """横向拼接。panels 每项是 (uint8 图, 标题, 细节)。标题/细节超宽时省略。"""
    title_font, _ = load_font(16)
    detail_font, _ = load_font(15)
    head_font, _ = load_font(15)
    H = panels[0][0].shape[0]
    Ws = [p[0].shape[1] for p in panels]
    total_w = sum(Ws) + pad * (len(Ws) + 1)
    total_h = head_h + H + caption_h + pad
    canvas = Image.new("RGB", (total_w, total_h), bg)
    dr = ImageDraw.Draw(canvas)
    dr.text((pad, (head_h - 15) // 2 + 2), header, font=head_font, fill=(200, 200, 210))
    x = pad
    y = head_h
    for arr, title, detail in panels:
        canvas.paste(Image.fromarray(arr), (x, y))
        dr.rectangle([x - 1, y - 1, x + arr.shape[1], y + arr.shape[0]],
                     outline=(90, 90, 100))
        maxw = arr.shape[1] - 4
        dr.text((x + 2, y + H + 5), elide(dr, title, title_font, maxw),
                font=title_font, fill=(240, 240, 245))
        dr.text((x + 2, y + H + 24), elide(dr, detail, detail_font, maxw),
                font=detail_font, fill=(196, 196, 208))
        x += arr.shape[1] + pad
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return canvas


def elide(dr, s, font, max_width):
    """按像素宽度截断（末尾加省略号）。"""
    if max_width <= 0:
        return ""
    if dr.textlength(s, font=font) <= max_width:
        return s
    s = s.rstrip()
    while s and dr.textlength(s + "…", font=font) > max_width:
        s = s[:-1]
    return (s.rstrip() + "…") if s else "…"


# ---------------------------------------------------------------- 统计打印

def print_stats(name, rows, total_patches, total_px):
    hdr = ["类别", "面片数", "占比", "可见像素", "可见片数", "每片均像素"]
    en = ["category", "patches", "share", "vis_px", "vis_patches", "px/patch"]
    cjk = sys.stdout.encoding and "utf" in sys.stdout.encoding.lower()
    labels = hdr if cjk else en
    data = []
    for r in rows:
        data.append([r["category"], str(r["patches"]), f"{r['share'] * 100:.1f}%",
                     str(r["visible_px"]), str(r["visible_patches"]),
                     f"{r['px_per_patch']:.1f}"])
    widths = [max(disp_width(labels[i]), *(disp_width(d[i]) for d in data)) if data
              else disp_width(labels[i]) for i in range(len(labels))]
    line = "  ".join(pad_disp(labels[i], widths[i]) for i in range(len(labels)))
    print(f"== {name}  {total_patches} 面片 / 本镜头可见 {total_px} 像素 ==")
    print(line)
    for d in data:
        print("  ".join(pad_disp(d[i], widths[i]) for i in range(len(d))))


# ---------------------------------------------------------------- 主流程

def main(argv=None):
    ap = argparse.ArgumentParser(description="M2.4.1 线框对照")
    ap.add_argument("--assets", nargs="+", required=True)
    ap.add_argument("--shot", choices=["upper", "face", "full", "custom", "back"],
                    default="face")
    ap.add_argument("--fov", type=float, default=25.0)
    ap.add_argument("--cy", type=float, default=1.5)
    ap.add_argument("--cx", type=float, default=0.0)
    ap.add_argument("--size", nargs=2, type=int, default=None, metavar=("W", "H"))
    ap.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--out", default="tmp/wire.png")
    ap.add_argument("--no-original", action="store_true")
    ap.add_argument("--mode", choices=["patch", "cage", "both"], default="patch")
    ap.add_argument("--fill", choices=["flat", "textured", "white"], default="flat")
    ap.add_argument("--cage-dir", default=None, help="默认 tmp/cage_grid/<budget>")
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    args = ap.parse_args(argv)

    if args.backend == "cuda":
        got = xp.set_backend("cuda")
        print(f"后端 {got}")
    else:
        print("后端 cpu")

    t0 = time.time()
    w, h = args.size if args.size else DEFAULT_SIZE[args.shot]
    if args.shot == "custom":
        cam = Camera(width=w, height=h, fov_y_deg=args.fov,
                     view=look_at((args.cx, args.cy, 1.45), (args.cx, args.cy, 0.0)))
        shot_desc = f"custom fov={args.fov:g} cx={args.cx:g} cy={args.cy:g}"
    elif args.shot == "back":
        # 背面全身：验收「全身」镜头绕角色中轴转 180°（与 m2_52_cmp.py 的 back_full 同向）
        eye, target, fov = E.PRESETS["full"]
        eye = np.asarray(eye, np.float64)
        target = np.asarray(target, np.float64)
        d = eye - target
        d[2] = -d[2]
        cam = Camera(width=w, height=h, fov_y_deg=float(fov),
                     view=look_at(tuple(target + d), tuple(target)))
        shot_desc = "back（全身镜头转 180°）"
    else:
        cam = E.make_camera(args.shot, w, h)
        shot_desc = args.shot
    print(f"镜头 {shot_desc} {w}x{h}  模式 {args.mode}  底色 {args.fill}")

    assets = []
    for p in args.assets:
        a = read_sru(p)
        cp = int(np.asarray(a.control_points).shape[0])
        npch = int(len(a.patch_neighbors))
        print(f"读入 {p}: {cp} 控制点 / {npch} 面片")
        if cp == 0:
            raise SystemExit(f"{p}: 没有控制点")
        assets.append((p, a))

    panels = []

    # ---- 原模型面板
    cjk = load_font(17)[1]
    wire_colors = WIRE_TEXTURED if args.fill == "textured" else (LINE_INTERIOR, LINE_SILHOUETTE)
    if not args.no_original:
        t = time.time()
        model = load_model(args.model)
        units = list(build_unit_set(model).units)
        n_vert = sum(int(np.asarray(u.positions).shape[0]) for u in units)
        n_tri = sum(int(np.asarray(u.triangles).shape[0]) for u in units)
        cats, _ = E.category_table()
        uvtex = E._unit_uv_and_tex(units, model) if args.fill == "textured" else None
        tris, tri_cat, tri_rgb = rasterize_ref_tri(units, cam, cats, uvtex)
        if args.fill == "textured":
            img = np.full((h, w, 3), PANEL_BG, np.uint8)
            cov = tris >= 0
            img[cov] = tri_rgb[cov]
        elif args.fill == "white":
            img = np.full((h, w, 3), WHITE_BG, np.uint8)
        else:
            names = [cats[i] for i in np.unique(tri_cat[tri_cat >= 0])] if (tri_cat >= 0).any() else []
            pal = category_palette(list(cats) + names)
            img = np.full((h, w, 3), PANEL_BG, np.uint8)
            cov = tri_cat >= 0
            if cov.any():
                pal_arr = np.array([pal[cats[i]] for i in range(len(cats))], np.uint8)
                img[cov] = pal_arr[tri_cat[cov]]
        draw_wire(img, tris, *wire_colors)
        panels.append((img,
                       text("原模型", "reference", cjk),
                       text(f"{n_vert} 顶点 / {n_tri} 三角形",
                            f"{n_vert} verts / {n_tri} tris", cjk)))
        print(f"原模型三角线框 {time.time() - t:.1f}s  "
              f"线像素 {int(boundary_masks(tris)[0].sum() + boundary_masks(tris)[1].sum())}")
        del model, units

    # ---- 资产面板
    stats_json = {"shot": args.shot, "size": [w, h], "mode": args.mode,
                  "fill": args.fill, "assets": []}
    for p, a in assets:
        t = time.time()
        want_color = args.fill == "textured"
        pid, rgb, depth_q16 = render_asset(a, cam, want_color)
        cat_names = cat_name_array(a.materials)
        pal = category_palette(cat_names)
        patch_cat = [cat_names[i] for i in np.clip(np.asarray(a.patch_material, np.int64),
                                                  0, max(len(cat_names) - 1, 0))] \
            if cat_names else ["其它"] * len(a.patch_material)
        if args.fill == "textured":
            img = np.full((h, w, 3), PANEL_BG, np.uint8)
            cov = pid >= 0
            if rgb is not None and cov.any():
                img[cov] = rgb[cov]
        elif args.fill == "white":
            img = np.full((h, w, 3), WHITE_BG, np.uint8)
        else:
            img = fill_flat((h, w), pid, patch_cat, pal)

        cage_note = ""
        quads = None
        cage_info = None
        if args.mode in ("cage", "both"):
            quads, cage_info = load_cage(a, args.cage_dir)
            if quads is None:
                cage_note = f"（笼不可用：{cage_info}）"
                print(f"  警告：{p} 的控制笼不可用：{cage_info}，退回面片线框")
                quads = None
        if args.mode in ("patch", "both") or (args.mode == "cage" and quads is None):
            draw_wire(img, pid, *wire_colors)
        if args.mode in ("cage", "both") and quads is not None:
            img, n_draw, n_tot = overlay_cage(img, a, cam, pid, quads, depth_q16)
            cage_note = f"  笼 {n_tot} 边/画 {n_draw}"

        cap = (Path(p).name,
               text(f"{int(np.asarray(a.control_points).shape[0])} 控制点 / "
                    f"{int(len(a.patch_neighbors))} 面片{cage_note}",
                    f"{int(np.asarray(a.control_points).shape[0])} ctrl / "
                    f"{int(len(a.patch_neighbors))} patches{cage_note}", cjk))
        panels.append((img, cap[0], cap[1]))

        rows = category_stats(a.patch_material, a.materials, pid)
        total_px = int((pid >= 0).sum())
        print_stats(Path(p).name, rows, int(len(a.patch_neighbors)), total_px)
        stats_json["assets"].append({
            "path": str(p),
            "control_points": int(np.asarray(a.control_points).shape[0]),
            "patches": int(len(a.patch_neighbors)),
            "visible_px_total": total_px,
            "categories": rows,
        })
        print(f"  渲染+线框 {time.time() - t:.1f}s")

    header = f"shot {shot_desc} | mode {args.mode} | fill {args.fill} | {w}x{h} | {args.backend}"
    compose_strip(panels, args.out, header, cjk)
    out = Path(args.out)
    json_path = out.with_suffix(".json")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(stats_json, ensure_ascii=False, indent=1),
                         encoding="utf-8")
    print(f"写出 {out} 和 {json_path}  用时 {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
