"""命令行：用软件金模型渲染一个测试场景。

    python -m sru.cli.render --scene torus --out tmp/torus.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..scene.raster import Camera, look_at, render
from ..scene.scenes import SCENES


def _parse_motion_arg(values) -> np.ndarray | None:
    """--motion 接受 18 个数或一个 JSON 文件。"""
    if values is None:
        return None
    if len(values) == 1:
        path = Path(values[0])
        if path.exists():
            obj = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(obj, dict):
                obj = obj.get("motion", obj.get("params"))
            arr = np.asarray(obj, dtype=np.float64)
            if arr.ndim == 2:
                arr = arr[0]
            motion = arr.reshape(-1)
            if motion.size == 18:
                return motion
            # 字典形式的命名参数
            if isinstance(obj, dict):
                from ..rig.motion import DIM_INDEX, DIM_NAMES
                return np.array([float(obj.get(n, 0.0)) for n in DIM_NAMES], dtype=np.float64)
            raise SystemExit(f"{path}: 需要 18 维 motion")
        if len(values[0].split(",")) == 18:
            values = values[0].split(",")
    motion = np.asarray([float(x) for x in values], dtype=np.float64)
    if motion.size != 18:
        raise SystemExit("--motion 需要 18 个数或一个 JSON 文件")
    return motion


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="SRU 软件金模型渲染")
    ap.add_argument("--scene", choices=sorted(SCENES), default="torus")
    ap.add_argument("--asset", type=Path, default=None, help="从 .sru 资产渲染")
    ap.add_argument("--size", type=int, nargs=2, default=(800, 600), metavar=("W", "H"))
    ap.add_argument("--rate", type=float, default=1.0, help="每个方向每像素的采样数")
    ap.add_argument("--eye", type=float, nargs=3, default=None)
    ap.add_argument("--target", type=float, nargs=3, default=None)
    ap.add_argument("--preset", choices=["full", "upper", "face"], default=None)
    ap.add_argument("--fov", type=float, default=None, help="垂直视场角（度）")
    ap.add_argument("--out", type=Path, default=Path("tmp/sru_render.png"))
    ap.add_argument("--golden", action="store_true", help="走全定点 golden 通路")
    ap.add_argument("--view", choices=["depth", "normal", "shade"], default="shade",
                    help="输出视图")
    ap.add_argument("--motion", nargs="+", default=None, metavar="V",
                    help="18 维 Motion State：18 个数，或一个 JSON 文件（list / {motion:[...]} / 片段取第一帧）")
    args = ap.parse_args(argv)

    presets = {
        "full": ((0.0, 0.90, 3.40), (0.0, 0.90, 0.0), 30.0),
        # M2.4b：upper 改为「胸像」取景，包含整个头部与头饰、下到腰部。
        "upper": ((0.0, 1.40, 1.75), (0.0, 1.40, 0.0), 30.0),
        "face": ((0.0, 1.50, 0.55), (0.0, 1.50, 0.0), 25.0),
    }
    preset = args.preset
    if preset is None:
        # 旧场景保持原来的默认相机；.sru 资产默认全身预设。
        preset = "full" if args.asset is not None else None
    if preset is not None:
        eye, target, fov = presets[preset]
    else:
        eye, target, fov = (0.0, 2.2, 4.0), (0.0, 0.0, 0.0), 30.0
    if args.eye is not None:
        eye = tuple(args.eye)
    if args.target is not None:
        target = tuple(args.target)
    if args.fov is not None:
        fov = float(args.fov)
    motion_vec = _parse_motion_arg(args.motion)
    if (motion_vec is not None and args.eye is None and args.target is None
            and eye is not None and target is not None):
        from ..rig.motion import camera_from_motion
        eye, target = camera_from_motion(motion_vec, eye, target)
    cam = Camera(width=args.size[0], height=args.size[1], fov_y_deg=fov,
                 view=look_at(eye, target))
    if args.asset is not None:
        from ..core import quantize
        from ..core import golden
        from ..asset.format import read_sru
        asset = read_sru(args.asset)
        cam_q = quantize.quantize_camera(cam, rate=args.rate)
        ctrl_q = np.asarray(asset.control_points, dtype=np.int64)
        update_stats = {}
        if motion_vec is not None:
            # Motion State -> 表情权重 / 蒙皮矩阵 -> 定点控制点更新
            from ..rig import control_update
            from ..rig import motion as motion_mod
            data = control_update.ControlUpdateData.from_asset(asset)
            pose = motion_mod.PoseRig.from_asset(asset)
            weights = motion_mod.expression_weight_vector(motion_vec, asset.expression_names)
            weights_q = motion_mod.quantize_expression_weights(weights)
            skin = pose.skin_matrices_float(motion_vec)
            rot_q, trans_q = motion_mod.quantize_skin_matrices(skin)
            ctrl_q, saturated = control_update.update(
                data, weights_q, rot_q, trans_q, return_saturated=True)
            update_stats = control_update.frame_macs(data, weights_q)
            update_stats["saturated_control_points"] = int(saturated)
        if getattr(asset, "stencil_mode", False):
            frame = golden.render_stencil(
                ctrl_q,
                asset.patch_neighbors, asset.patch_row_template,
                asset.patch_row_local, asset.stencil_weights, cam_q,
                stencil_frac_bits=int(asset.stencil_frac_bits),
                double_sided=np.asarray(asset.patch_double_sided),
                flip=np.asarray(asset.patch_flip),
            )
            # 按材质类别给固定底色（整数乘，仅用于看图）
            if asset.materials and frame.patch_id.size:
                base = np.zeros((len(asset.materials), 3), dtype=np.int64)
                for i, m in enumerate(asset.materials):
                    base[i] = m.get("color", [180, 180, 180])
                pid = np.asarray(frame.patch_id, dtype=np.int64)
                covered = pid >= 0
                lum = np.asarray(frame.color, dtype=np.int64)
                pmat = np.asarray(asset.patch_material, dtype=np.int64)
                out = np.zeros_like(lum)
                if covered.any():
                    cols = base[pmat[pid[covered]]]
                    out[covered] = (lum[covered] * cols) // 255
                frame.color = out.astype(np.uint8)
        else:
            codes = np.asarray(asset.patch_basis).reshape(-1)
            if codes.size and np.all(codes == 1):
                basis_str = "bezier"
            else:
                basis_str = "bspline"
            ctrl_q = np.asarray(asset.control_points, dtype=np.int64)
            index = np.asarray(asset.patch_indices, dtype=np.int64).reshape(-1, 4, 4)
            frame = golden.render(ctrl_q, index, basis_str, cam_q)
        if args.view == "depth":
            ds = frame.depth.astype(np.int64)
            color = np.zeros((args.size[1], args.size[0], 3), dtype=np.uint8)
            cov = ds != -1
            if cov.any():
                nz = cov.ravel()
                vals = 255 - ((ds.ravel()[nz] - ds[cov].min()) * 255) // max(1, (ds[cov].max() - ds[cov].min()))
                color.reshape(-1, 3)[nz, :] = vals[:, None]
            color = color
        elif args.view == "normal":
            n = frame.normal.astype(np.int64)
            color = ((n + (1 << 14)) * 255 // (2 << 14)).clip(0, 255).astype(np.uint8)
            color[frame.depth == -1] = 0
        else:
            color = frame.color
        args.out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.asarray(color, dtype=np.uint8)).save(args.out)
        payload = {"out": str(args.out)}
        if update_stats:
            payload["control_update"] = update_stats
        print(json.dumps({**payload, **getattr(frame, "stats", {})}, ensure_ascii=False))
        return 0

    if args.scene not in SCENES:
        raise SystemExit(f"unknown scene {args.scene}")
    scene = SCENES[args.scene]()
    if args.golden:
        from ..core import quantize

        frame = quantize.render_scene(scene, cam, rate=args.rate)
        if args.view == "depth":
            ds = frame.depth.astype(np.int64)
            cov = ds != -1
            color = np.zeros((args.size[1], args.size[0], 3), dtype=np.uint8)
            if cov.any():
                nz = cov.ravel()
                vals = 255 - ((ds.ravel()[nz] - ds[cov].min()) * 255) // max(1, (ds[cov].max() - ds[cov].min()))
                color.reshape(-1, 3)[nz, :] = vals[:, None]
            color = color
        elif args.view == "normal":
            n = frame.normal.astype(np.int64)
            color = ((n + (1 << 14)) * 255 // (2 << 14)).clip(0, 255).astype(np.uint8)
            # empty pixels black
            color[frame.depth == -1] = 0
        else:
            color = frame.color
    else:
        frame = render(scene, cam, rate=args.rate)
        color = frame.color
    args.out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(color, dtype=np.uint8)).save(args.out)
    print(json.dumps({"out": str(args.out), **getattr(frame, "stats", {})}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
