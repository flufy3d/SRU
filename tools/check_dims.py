#!/usr/bin/env python
"""M3.1 验收：18 维 Motion State -> 定点控制点更新 -> 金模型画面。

  python -m tools.check_dims                  # 全部统计 + 联系表 + 组合姿态图
  python -m tools.check_dims --no-images      # 只出数字
  python -m tools.check_dims --asset tmp/m3_1_mingyue.sru

输出：
  tmp/m3_1_dims.json             逐维统计
  tmp/check_dims/images/m3_1_dim_sheet_*.png  18 维联系表（每行：金模型中性 | 原网格参考 | 金模型该参数）
  tmp/check_dims/images/m3_1_combo_*.png   3 个组合姿态左右并排

参考画面来自原 VRM 网格：同一套 vrmBridge 规则的表情权重 + 同一组浮点蒙皮矩阵，
再用浮点 z-buffer 逐像素中心光栅化。不是查看器截图（见结果文档「与查看器对比」）。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sru.rig import control_update as C  # noqa: E402

from sru.core import golden, quantize  # noqa: E402

from sru.rig import motion as M  # noqa: E402

from sru.asset.compile import CATEGORY_COLOR  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.parts import build_unit_set  # noqa: E402
from sru.asset.vrm import load_vrm  # noqa: E402
from sru.scene.raster import Camera, look_at  # noqa: E402


DEFAULT_ASSET = REPO / "tmp" / "mingyue_5000.sru"
DEFAULT_MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"

# 16:9? 不。竖幅头肩，够看到脸、眼、嘴和一部分头发/衣服。
FACE_CAM = ((0.0, 1.47, 0.95), (0.0, 1.47, 0.0), 32.0)
SHEET_CAM = (300, 338)
COMBO_CAM = (480, 540)
BACKGROUND = 235

# 每维取端点和有意义的中间值。相机三维不改变控制点，由相机环绕体现响应。
DIM_VALUES: dict[str, list[float]] = {
    "head_yaw": [-1.0, 0.5, 1.0],
    "head_pitch": [-1.0, 0.5, 1.0],
    "head_roll": [-1.0, 0.5, 1.0],
    "eye_blink_l": [0.5, 1.0],
    "eye_blink_r": [0.5, 1.0],
    "eye_gaze_x": [-1.0, 0.5, 1.0],
    "eye_gaze_y": [-1.0, 0.5, 1.0],
    "brow_raise": [0.5, 1.0],
    "brow_furrow": [0.5, 1.0],
    "mouth_open": [0.5, 1.0],
    "mouth_smile": [0.5, 1.0],
    "mouth_frown": [0.5, 1.0],
    "mouth_o": [0.5, 1.0],
    "mouth_u": [0.5, 1.0],
    "mouth_close": [0.5, 1.0],
    "cam_orbit_x": [-1.0, 0.5, 1.0],
    "cam_orbit_y": [-1.0, 0.5, 1.0],
    "cam_distance": [-1.0, 0.5, 1.0],
}

# 组合姿态：眨眼 + 张嘴 + 转头 20°；惊讶；微笑看左。
COMBOS = {
    "blink_mouth_turn": {"eye_blink_l": 1.0, "eye_blink_r": 1.0,
                         "mouth_open": 0.8, "head_yaw": 20.0 / 30.0},
    "surprised": {"brow_raise": 1.0, "brow_furrow": 0.0,
                  "mouth_open": 0.6, "eye_gaze_y": 0.5, "head_pitch": 0.3,
                  "eye_blink_l": 0.0, "eye_blink_r": 0.0},
    "smile_look_left": {"mouth_smile": 1.0, "eye_gaze_x": -0.8,
                        "head_roll": 0.5, "head_yaw": -10.0 / 30.0},
}

ULP_MM = 1000.0 / float(1 << 12)   # Q12 = 0.244140625 mm


# --------------------------------------------------------------------------- #
# 原 VRM 网格参考：浮点表情 + 浮点蒙皮 + 逐像素中心 z-buffer
# --------------------------------------------------------------------------- #


class ReferenceMesh:
    """把原 VRM 网格整理成「顶点 + 三角形 + 逐表情位移 + 逐顶点色」。"""

    def __init__(self, model):
        t0 = time.perf_counter()
        self.model = model
        units = build_unit_set(model)
        key_to_cat: dict[tuple, str] = {}
        for u in units.units:
            keys = np.round(np.asarray(u.positions) / 1e-6).astype(np.int64)
            for key in map(tuple, keys):
                key_to_cat[key] = u.category

        positions, tris, joints, weights, colors = [], [], [], [], []
        self.primitives = []  # (node_index, primitive, offset, count)
        off = 0
        for mesh in model.meshes:
            node = next((n for n in model.nodes if n.mesh == mesh.index), None)
            node_index = int(node.index) if node is not None else -1
            for prim in mesh.primitives:
                p = np.asarray(prim.positions, dtype=np.float64)
                t = np.asarray(prim.indices, dtype=np.int64).reshape(-1, 3) + off
                keys = np.round(p / 1e-6).astype(np.int64)
                cols = np.array([CATEGORY_COLOR.get(key_to_cat.get(tuple(k), "其它"),
                                                    (120, 120, 120))
                                 for k in keys], dtype=np.float64)
                positions.append(p)
                tris.append(t)
                joints.append(np.asarray(prim.joints, dtype=np.int64))
                weights.append(np.asarray(prim.weights, dtype=np.float64))
                colors.append(cols)
                self.primitives.append((node_index, prim, off, p.shape[0]))
                off += p.shape[0]

        self.positions = np.concatenate(positions, axis=0)
        self.triangles = np.concatenate(tris, axis=0)
        self.joints = np.concatenate(joints, axis=0)
        self.weights = np.concatenate(weights, axis=0)
        self.colors = np.concatenate(colors, axis=0)

        # 18 维会驱动的 14 个表情的逐顶点世界位移。
        names = set()
        for binds in M.EXPRESSION_BINDINGS.values():
            names.update(n for n, _ in binds)
        names.update(("lookLeft", "lookRight", "lookUp", "lookDown"))
        self.expr_names = sorted(names)
        self.expr_delta = {name: np.zeros_like(self.positions) for name in self.expr_names}
        for name in self.expr_names:
            info = model.expressions_preset.get(name) or model.expressions_custom.get(name)
            for bind in (info.morph_target_binds if info is not None else []):
                for node_index, prim, start, count in self.primitives:
                    if int(bind["node"]) != node_index:
                        continue
                    mt = prim.morph_targets[int(bind["index"])]
                    if mt.position is None:
                        continue
                    self.expr_delta[name][start:start + count] += \
                        float(bind["weight"]) * np.asarray(mt.position, dtype=np.float64)
        self.build_seconds = time.perf_counter() - t0

    def skinned_vertices(self, motion, skin_matrices) -> np.ndarray:
        verts = self.positions.copy()
        for name, value in M.expression_weights(motion).items():
            if value != 0.0 and name in self.expr_delta:
                verts += value * self.expr_delta[name]
        mats = np.asarray(skin_matrices, dtype=np.float64)
        out = np.zeros_like(verts)
        for k in range(4):
            wk = self.weights[:, k]
            nz = wk > 0.0
            if not nz.any():
                continue
            s = mats[self.joints[nz, k]]
            out[nz] += wk[nz, None] * (np.einsum("nij,nj->ni", s[:, :3, :3], verts[nz])
                                       + s[:, :3, 3])
        return out


def _tri_hits_indexed(tris_xyz, width: int, height: int):
    """像素中心在三角形内的命中；返回输入数组里的三角形号与重心权重。

    与 sru.scene.reference.tri_center_hits 的判定相同，但那一个返回的是内部过滤后的
    局部三角形号，不能用于逐三角形取深度/颜色。
    """
    tris = np.asarray(tris_xyz, dtype=np.float64)
    empty_i = np.zeros(0, dtype=np.int64)
    empty_f = np.zeros(0, dtype=np.float64)
    if tris.size == 0:
        return empty_i, empty_i, empty_i, empty_f, empty_f, empty_f
    x = tris[:, :, 0]
    y = tris[:, :, 1]
    px0 = np.maximum(np.floor(x.min(axis=1) - 0.5).astype(np.int64), 0)
    px1 = np.minimum(np.floor(x.max(axis=1) - 0.5).astype(np.int64), width - 1)
    py0 = np.maximum(np.floor(y.min(axis=1) - 0.5).astype(np.int64), 0)
    py1 = np.minimum(np.floor(y.max(axis=1) - 0.5).astype(np.int64), height - 1)
    bw = px1 - px0 + 1
    bh = py1 - py0 + 1
    keep = (bw > 0) & (bh > 0)
    if not bool(keep.any()):
        return empty_i, empty_i, empty_i, empty_f, empty_f, empty_f
    keep_idx = np.nonzero(keep)[0]
    tris = tris[keep]
    px0, py0, bw, bh = px0[keep], py0[keep], bw[keep], bh[keep]
    cnt = np.minimum(bw * bh, 8192)
    total = int(cnt.sum())
    rep = np.repeat(np.arange(cnt.size), cnt)
    start = np.concatenate(([0], np.cumsum(cnt)[:-1]))
    local = np.arange(total) - start[rep]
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
    inside = ((e0 >= 0) & (e1 >= 0) & (e2 >= 0)) | ((e0 <= 0) & (e1 <= 0) & (e2 <= 0))
    area = e0 + e1 + e2
    inside &= np.abs(area) > 1e-12
    if not bool(inside.any()):
        return empty_i, empty_i, empty_i, empty_f, empty_f, empty_f
    sel = np.nonzero(inside)[0]
    ar = area[sel]
    return (keep_idx[rep[sel]], pxc[sel], pyc[sel],
            e0[sel] / ar, e1[sel] / ar, e2[sel] / ar)


def rasterize(vertices, triangles, vertex_colors, cam) -> np.ndarray:
    """浮点 z-buffer：像素中心覆盖、透视正确深度、双面 Lambert 明暗。"""
    width, height = int(cam.width), int(cam.height)
    view = np.asarray(cam.view, dtype=np.float64)
    vh = vertices @ view[:3, :3].T + view[:3, 3]
    depth = -vh[:, 2]
    valid = depth > cam.near
    focal = float(cam.focal)
    zs = np.where(valid, depth, 1.0)
    sx = width * 0.5 + focal * vh[:, 0] / zs
    sy = height * 0.5 - focal * vh[:, 1] / zs

    tri_z = depth[triangles]
    keep = (tri_z > cam.near).all(axis=1)
    tk = triangles[keep]
    tris_xy = np.stack([sx[tk], sy[tk], np.zeros_like(tri_z[keep])], axis=2)
    ti, px, py, w0, w1, w2 = _tri_hits_indexed(tris_xy, width, height)

    image = np.full((height, width, 3), float(BACKGROUND))
    if ti.size == 0:
        return image.astype(np.uint8)
    z0 = depth[tk[ti, 0]]
    z1 = depth[tk[ti, 1]]
    z2 = depth[tk[ti, 2]]
    inv_z = w0 / z0 + w1 / z1 + w2 / z2
    pixel = py * width + px
    order = np.lexsort((-inv_z, pixel))
    ps = pixel[order]
    first = np.ones(ps.size, dtype=bool)
    first[1:] = ps[1:] != ps[:-1]
    win = order[first]

    a = vertices[tk[:, 0]]
    b = vertices[tk[:, 1]]
    c = vertices[tk[:, 2]]
    n = np.cross(b - a, c - a)
    ln = np.linalg.norm(n, axis=1)
    ln[ln < 1e-30] = 1.0
    n = n / ln[:, None]
    light = np.array([0.35, 0.45, 0.82], dtype=np.float64)
    light /= np.linalg.norm(light)
    luminance = 0.38 + 0.62 * np.abs(n @ light)
    tri_color = (vertex_colors[tk[:, 0]] * luminance[:, None]).clip(0, 255)
    image[py[win], px[win]] = tri_color[ti[win]]
    return image.astype(np.uint8)


def render_reference(ref: ReferenceMesh, motion, pose_rig, cam) -> np.ndarray:
    skin = pose_rig.skin_matrices_float(motion)
    verts = ref.skinned_vertices(motion, skin)
    return rasterize(verts, ref.triangles, ref.colors, cam)


# --------------------------------------------------------------------------- #
# 金模型：定点控制点更新 + 现有面片渲染
# --------------------------------------------------------------------------- #


def recolor(frame, asset) -> np.ndarray:
    if not asset.materials or frame.patch_id.size == 0:
        return np.asarray(frame.color, dtype=np.uint8)
    base = np.zeros((len(asset.materials), 3), dtype=np.int64)
    for i, m in enumerate(asset.materials):
        base[i] = m.get("color", [180, 180, 180])
    pid = np.asarray(frame.patch_id, dtype=np.int64)
    covered = pid >= 0
    out = np.zeros_like(np.asarray(frame.color, dtype=np.int64))
    if covered.any():
        pmat = np.asarray(asset.patch_material, dtype=np.int64)
        cols = base[pmat[pid[covered]]]
        out[covered] = (np.asarray(frame.color, dtype=np.int64)[covered] * cols) // 255
    out[~covered] = BACKGROUND
    return out.astype(np.uint8)


def render_gold(asset, control_points_q12, cam) -> np.ndarray:
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    frame = golden.render_stencil(
        np.asarray(control_points_q12, dtype=np.int64),
        asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
        asset.stencil_weights, cam_q,
        stencil_frac_bits=int(asset.stencil_frac_bits),
        double_sided=np.asarray(asset.patch_double_sided),
        flip=np.asarray(asset.patch_flip),
    )
    return recolor(frame, asset)


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #


def make_motion(overrides: dict[str, float]) -> np.ndarray:
    motion = np.zeros(M.NUM_DIMS)
    for name, value in overrides.items():
        motion[M.DIM_INDEX[name]] = value
    return M.clamp_motion(motion)


def camera_for(motion) -> Camera:
    eye, target = M.camera_from_motion(motion, FACE_CAM[0], FACE_CAM[1])
    return Camera(width=SHEET_CAM[0], height=SHEET_CAM[1], fov_y_deg=FACE_CAM[2],
                  view=look_at(eye, target))


def camera_key(cam: Camera) -> tuple:
    return tuple(np.round(np.asarray(cam.view, dtype=np.float64), 6).ravel().tolist())


def update_frame(asset, data, pose, motion):
    weights = M.expression_weight_vector(motion, asset.expression_names)
    weights_q = M.quantize_expression_weights(weights)
    skin = pose.skin_matrices_float(motion)
    rot, trans = M.quantize_skin_matrices(skin)
    ctrl_q, saturated = C.update(data, weights_q, rot, trans, return_saturated=True)
    reference = M.float_control_points(data, weights, skin)
    return {
        "weights": weights,
        "weights_q": weights_q,
        "skin": skin,
        "ctrl": ctrl_q,
        "float": reference,
        "saturated": int(saturated),
    }


def frame_stats(ctrl_q, ref_ctrl, base):
    moved = np.any(ctrl_q != base, axis=1)
    disp_mm = np.linalg.norm((ctrl_q - base).astype(np.float64) / float(1 << 12), axis=1) * 1000.0
    err_q12 = np.abs(ctrl_q - ref_ctrl * float(1 << 12))
    err_mm = err_q12 / float(1 << 12) * 1000.0
    return {
        "moved_control_points": int(moved.sum()),
        "max_displacement_mm": float(disp_mm.max()) if disp_mm.size else 0.0,
        "fixed_vs_float_max_mm": float(err_mm.max()) if err_mm.size else 0.0,
        "fixed_vs_float_rms_mm": float(np.sqrt(np.mean(err_mm ** 2))) if err_mm.size else 0.0,
        "fixed_vs_float_max_ulp": float(err_q12.max()) if err_q12.size else 0.0,
    }


def image_difference(a: np.ndarray, b: np.ndarray) -> dict:
    da = np.asarray(a, dtype=np.int16)
    db = np.asarray(b, dtype=np.int16)
    diff = np.abs(da - db)
    return {
        "mean_abs_rgb": float(diff.mean()),
        "changed_fraction_percent": float(100.0 * np.any(diff > 0, axis=2).mean()),
        "changed_pixels": int(np.any(diff > 0, axis=2).sum()),
    }


def side_by_side(ref_img, gold_img, labels, title=None, scale=1):
    h, w = ref_img.shape[:2]
    pad = 34 if title else 18
    canvas = Image.new("RGB", (w * 2, h + pad), (250, 250, 250))
    canvas.paste(Image.fromarray(ref_img), (0, pad))
    canvas.paste(Image.fromarray(gold_img), (w, pad))
    draw = ImageDraw.Draw(canvas)
    if title:
        draw.text((6, 5), title, fill=(20, 20, 20))
    label_y = 20 if title else 4
    draw.text((6, label_y), labels[0], fill=(20, 20, 20))
    draw.text((w + 6, label_y), labels[1], fill=(20, 20, 20))
    if scale != 1:
        canvas = canvas.resize((int(canvas.width * scale), int(canvas.height * scale)),
                               Image.LANCZOS)
    return canvas


def contact_sheet(rows, path: Path, panel_w=150):
    """rows: [(label, neutral_img, ref_img, gold_img)]。"""
    h, w = rows[0][1].shape[:2]
    scale = panel_w / float(w)
    ph = int(round(h * scale))
    header = 20
    row_h = ph + header
    canvas = Image.new("RGB", (panel_w * 3, header + row_h * len(rows)), (250, 250, 250))
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 4), "gold neutral", fill=(20, 20, 20))
    draw.text((panel_w + 4, 4), "original VRM mesh reference", fill=(20, 20, 20))
    draw.text((panel_w * 2 + 4, 4), "gold model @ parameter", fill=(20, 20, 20))
    for i, (label, neutral, ref_img, gold_img) in enumerate(rows):
        y = header + i * row_h
        draw.text((4, y + 3), label, fill=(20, 20, 20))
        for j, img in enumerate((neutral, ref_img, gold_img)):
            tile = Image.fromarray(img).resize((panel_w, ph), Image.LANCZOS)
            canvas.paste(tile, (j * panel_w, y + header))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    return path


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #


def main(argv=None):
    ap = argparse.ArgumentParser(description="M3.1 控制点更新验收")
    ap.add_argument("--asset", type=Path, default=DEFAULT_ASSET)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--no-images", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=REPO / "tmp" / "check_dims")
    ap.add_argument("--image-dir", type=Path, default=REPO / "tmp" / "check_dims" / "images")
    args = ap.parse_args(argv)

    if not args.asset.exists():
        raise SystemExit(f"缺少资产 {args.asset}")
    t0 = time.perf_counter()
    asset = read_sru(args.asset)
    data = C.ControlUpdateData.from_asset(asset)
    pose = M.PoseRig.from_asset(asset)
    base = data.control_points_q12
    import struct
    header = Path(args.asset).read_bytes()[:20]
    format_version = struct.unpack("<I", header[4:8])[0]
    print(f"asset {args.asset} format={format_version:#x} cps={asset.num_control_points} "
          f"patches={asset.num_patches} bones={len(asset.bone_names)} "
          f"expressions={len(asset.expression_names)}", flush=True)

    ref = None
    if not args.no_images:
        if not args.model.exists():
            print(f"missing {args.model}: 只做数字，不出图", flush=True)
        else:
            ref = ReferenceMesh(load_vrm(args.model))
            print(f"reference mesh {ref.positions.shape[0]} verts "
                  f"{ref.triangles.shape[0]} tris ({ref.build_seconds:.1f}s)", flush=True)

    stats = {
        "asset": str(args.asset),
        "format_version": f"0x{format_version:08x}",
        "control_points": int(asset.num_control_points),
        "patches": int(asset.num_patches),
        "bones": int(len(asset.bone_names)),
        "expressions": int(len(asset.expression_names)),
        "expr_frac_bits": int(asset.expr_frac_bits),
        "dims": {},
        "mapping": {
            "expression_bindings": {k: [list(x) for x in v]
                                    for k, v in M.EXPRESSION_BINDINGS.items()},
            "head_limits_deg": dict(M.HEAD_LIMITS_DEG),
            "gaze_input_deg": M.GAZE_INPUT_DEG,
            "look_range_maps": {"input_max_deg": M.LOOK_RANGE_INPUT_DEG,
                                "output_scale": M.LOOK_RANGE_OUTPUT_SCALE},
        },
    }

    neutral_cache: dict[tuple, tuple] = {}

    def neutral_of(cam):
        """默认相机的金模型中性和该相机下的中性帧。

        查看器的逐维口径是「同一参数、相机不变时与中性帧比较」；相机三维改变的是
        相机本身，所以比较基准仍是默认构图的中性帧。
        """
        key = camera_key(cam)
        if key not in neutral_cache:
            frame = update_frame(asset, data, pose, np.zeros(M.NUM_DIMS))
            neutral_cache[key] = (frame["ctrl"], render_gold(asset, frame["ctrl"], cam))
        return neutral_cache[key]

    default_cam = camera_for(np.zeros(M.NUM_DIMS))
    neutral_ctrl, neutral_img = neutral_of(default_cam)

    t_start = time.perf_counter()
    sheet_rows = []
    for dim_index, name in enumerate(M.DIM_NAMES):
        dim_rows = []
        for value in DIM_VALUES[name]:
            motion = np.zeros(M.NUM_DIMS)
            motion[dim_index] = value
            cam = camera_for(motion)
            frame = update_frame(asset, data, pose, motion)
            stats_v = frame_stats(frame["ctrl"], frame["float"], base)
            img = render_gold(asset, frame["ctrl"], cam)
            stats_v.update(image_difference(img, neutral_img))
            stats_v["value"] = float(value)
            stats_v["camera_orbit"] = bool(name.startswith("cam_"))
            stats_v["active_expressions"] = [
                [asset.expression_names[i], int(w)]
                for i, w in enumerate(frame["weights_q"]) if w]
            dim_rows.append({"stats": stats_v, "motion": motion, "cam": cam,
                             "image": img, "neutral_image": neutral_img})
            print(f"[{dim_index + 1:2d}/18] {name:13s} {value:5.2f} "
                  f"moved {stats_v['moved_control_points']:5d} "
                  f"max {stats_v['max_displacement_mm']:8.3f} mm "
                  f"err {stats_v['fixed_vs_float_max_mm']:6.3f} mm "
                  f"render mean {stats_v['mean_abs_rgb']:7.3f} "
                  f"changed {stats_v['changed_fraction_percent']:6.2f}%", flush=True)

        # 该维的代表值：控制点位移最大；相机维用画面变化最大。
        has_cage = any(r["stats"]["max_displacement_mm"] > 0 for r in dim_rows)
        key = "changed_pixels" if not has_cage else "max_displacement_mm"
        best = max(dim_rows, key=lambda r: r["stats"][key])
        stats["dims"][name] = {
            "values": [dict(r["stats"]) for r in dim_rows],
            "representative": float(best["stats"]["value"]),
            "cage_response": bool(has_cage),
            "render_response": bool(any(r["stats"]["mean_abs_rgb"] > 0.02 or
                                        r["stats"]["changed_fraction_percent"] > 0.05
                                        for r in dim_rows)),
        }
        best["best_value"] = best["stats"]["value"]
        sheet_rows.append((f"{name} = {best['stats']['value']:+.2f}",
                           best["neutral_image"], best["image"], best["motion"]))

    # 联系表：每行一个维，用代表值
    if ref is not None:
        rows = []
        for label, neutral_img, gold_img, motion in sheet_rows:
            cam = camera_for(motion)
            ref_img = render_reference(ref, motion, pose, cam)
            rows.append((label, neutral_img, ref_img, gold_img))
        for sheet in range(3):
            path = args.image_dir / f"m3_1_dim_sheet_{sheet + 1}.png"
            contact_sheet(rows[sheet * 6:(sheet + 1) * 6], path)
            print("wrote", path, flush=True)

    # 组合姿态
    if ref is not None:
        for name, overrides in COMBOS.items():
            motion = make_motion(overrides)
            eye, target = M.camera_from_motion(motion, COMBO_CAM_EYE, COMBO_CAM_TARGET)
            cam = Camera(width=COMBO_CAM[0], height=COMBO_CAM[1], fov_y_deg=FACE_CAM[2],
                         view=look_at(eye, target))
            frame = update_frame(asset, data, pose, motion)
            gold_img = render_gold(asset, frame["ctrl"], cam)
            ref_img = render_reference(ref, motion, pose, cam)
            neutral_ctrl, neutral_img = neutral_of(cam)
            image = side_by_side(
                ref_img, gold_img,
                ("original VRM mesh (same motion)", "SRU golden (fixed-point control update)"),
                title=name, scale=1)
            path = args.image_dir / f"m3_1_combo_{name}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            image.save(path)
            stats.setdefault("combos", {})[name] = {
                "motion": [float(x) for x in motion],
                "frame_stats": frame_stats(frame["ctrl"], frame["float"], base),
                "image_difference": image_difference(gold_img, neutral_img),
            }
            print("wrote", path, flush=True)

    stats["seconds"] = time.perf_counter() - t_start
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / "m3_1_dims.json"
    out.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out} ({stats['seconds']:.1f}s)", flush=True)

    responded = [n for n, s in stats["dims"].items() if s["render_response"]]
    cage = [n for n, s in stats["dims"].items() if s["cage_response"]]
    print(f"response: render {len(responded)}/18, cage {len(cage)}/18 "
          f"(camera dims have no cage response by design)", flush=True)


COMBO_CAM_EYE = (0.0, 1.40, 1.55)
COMBO_CAM_TARGET = (0.0, 1.40, 0.0)


if __name__ == "__main__":
    main()
