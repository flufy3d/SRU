#!/usr/bin/env python
"""M3.3 金模型离线渲染 Motion State 片段。

  python -m tools.render_clip                       # look_around 90 帧
  python -m tools.render_clip --clip blink_talk --frames 60
  python -m tools.render_clip --no-video
  python -m tools.render_clip --textured --workers 6

输出：
  tmp/m3_3_clip_frames/frame_XXXX.png   帧序列（不入仓库）
  tmp/m3_3_clip.gif                     GIF（没有 ffmpeg）
  tmp/render_clip/images/m3_3_clip_sheet.png  8 帧联系表
  tmp/m3_3_clip.json                    每帧耗时与统计

并行（--workers N > 1）：
  弹簧模拟和控制点更新有帧间状态，仍在父进程按帧序串行跑；每帧得到的 ctrl 交给
  spawn 出来的进程池做「ctrl -> 图像 -> 写 PNG」。每个子进程在 initializer 里各读
  一次资产、各算一次 dense_maps，贴图不逐帧过 pickle，只有每帧 ctrl（约 0.4 MB）
  和 PNG 路径进入任务队列。子进程的数值库线程数由父进程在 spawn 之前用环境变量压到 1
  （spawn 的子进程继承环境，且它在自己导入 numpy 之前就读到）。图像是整数金模型输出，
  所以并行与串行逐像素相同。
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sru.rig import clips  # noqa: E402

from sru.rig import control_update as C  # noqa: E402

from sru.rig import motion as M  # noqa: E402

from sru.rig import spring as SP  # noqa: E402

from sru.core import xp  # noqa: E402

from sru.asset.format import read_sru  # noqa: E402
from sru.scene.raster import Camera, look_at  # noqa: E402

from tools import check_dims as S  # noqa: E402

DEFAULT_ASSET = REPO / "tmp" / "mingyue_5000.sru"
BUST_CAM = ((0.0, 1.35, 1.45), (0.0, 1.30, 0.0), 30.0)
SIZE = (400, 300)
WARMUP = 120

# 子进程的数值库线程数。渲染是整数 elementwise 运算，不开 BLAS 多线程也够快；
# 多进程本身已经用满核，再让每个进程开多线程只会互相抢核。
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")
WORKER_THREADS = 1

# 子进程启动时放进去的共享物：资产、烘焙贴图、相机。每帧任务只带 ctrl 和输出路径。
_WORKER: dict = {}


def default_workers() -> int:
    """默认进程数：一半逻辑核，最多 4（实测 4 之后受内存带宽限制，几乎不再加速）。"""
    return max(1, min(4, (os.cpu_count() or 2) // 2))


def limit_numeric_threads(threads: int = WORKER_THREADS) -> None:
    """把数值库线程数写进环境变量，必须在创建进程池（spawn）之前调用。

    spawn 的子进程继承父进程环境，而子进程的 numpy 是在它导入本模块时才被导入的，
    所以在这里设置就能保证「在子进程导入 numpy 之前」生效。父进程自己的 numpy 早已
    初始化，改环境变量不会收回它已有的线程。
    """
    for name in THREAD_ENV:
        os.environ[name] = str(int(threads))


def bust_camera(size) -> Camera:
    """片段相机。串行和子进程都调它，保证两边构型完全一样。"""
    cam = Camera(width=int(size[0]), height=int(size[1]), fov_y_deg=BUST_CAM[2],
                 view=look_at(BUST_CAM[0], BUST_CAM[1]))
    cam.base_eye = np.asarray(BUST_CAM[0], dtype=np.float64)
    cam.base_target = np.asarray(BUST_CAM[1], dtype=np.float64)
    return cam


def make_camera(size, camera_spec=None) -> Camera:
    """固定相机；camera_spec = (ex,ey,ez,tx,ty,tz,fov)。"""
    if camera_spec is None:
        return bust_camera(size)
    ex, ey, ez, tx, ty, tz, fov = [float(x) for x in camera_spec]
    cam = Camera(width=int(size[0]), height=int(size[1]), fov_y_deg=fov,
                 view=look_at((ex, ey, ez), (tx, ty, tz)))
    cam.base_eye = np.array([ex, ey, ez], dtype=np.float64)
    cam.base_target = np.array([tx, ty, tz], dtype=np.float64)
    return cam


def frame_camera(motion, frame, meta, size, base_cam, use_motion_camera=False):
    """片段的逐帧相机（与查看器 capture 模式同一套语义）。"""
    cam = base_cam
    eye0 = np.asarray(getattr(base_cam, "base_eye", base_cam_eye_target(base_cam)[0]),
                      dtype=np.float64)
    target0 = np.asarray(getattr(base_cam, "base_target", base_cam_eye_target(base_cam)[1]),
                         dtype=np.float64)
    camera_frames = meta.get("camera") if meta else None
    if camera_frames:
        entry = camera_frames[int(frame) % len(camera_frames)]
        eye, target, fov = M.camera_from_v1(entry, eye0, target0)
        if not fov:
            fov = base_cam.fov_y_deg
        cam = Camera(width=int(size[0]), height=int(size[1]), fov_y_deg=float(fov),
                     view=look_at(eye, target))
    elif use_motion_camera:
        eye, target = M.camera_from_motion(motion, eye0, target0)
        cam = Camera(width=int(size[0]), height=int(size[1]), fov_y_deg=base_cam.fov_y_deg,
                     view=look_at(eye, target))
    cam.base_eye = eye0
    cam.base_target = target0
    return cam


def base_cam_eye_target(cam: Camera):
    """从视图矩阵还原 (eye, target)；相机总是以 +Y 为上、看向 -Z 前方。"""
    view = np.asarray(cam.view, dtype=np.float64)
    rot = view[:3, :3]
    eye = -rot.T @ view[:3, 3]
    target = eye - rot[2, :3]  # 视图 -Z 方向 = 第三行取反
    return np.asarray(eye, dtype=np.float64), np.asarray(target, dtype=np.float64)


def render_textured(asset, ctrl, cam, maps) -> np.ndarray:
    """带位移与烘焙颜色的一帧（纯底色，不加光照），背景浅灰。"""
    from sru.core import golden, quantize
    from sru.asset.textures import render_kwargs
    dm, cm = maps
    frame = golden.render_stencil(
        np.asarray(ctrl, dtype=np.int64),
        asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
        asset.stencil_weights, quantize.quantize_camera(cam, rate=1.0),
        stencil_frac_bits=int(asset.stencil_frac_bits),
        double_sided=np.asarray(asset.patch_double_sided),
        flip=np.asarray(asset.patch_flip), visibility="microquad",
        **render_kwargs(asset, disp_map=dm),
    )
    rgb, keep = golden.deferred_color(frame, color_map=cm, ambient=255, diffuse=0)
    img = np.full(rgb.shape, 235, np.uint8)
    img[keep] = np.asarray(rgb, np.uint8)[keep]
    return img


def render_frame_image(asset, ctrl, cam, maps, *, lit=False, table=None,
                       alpha_map=None) -> np.ndarray:
    """一帧：有贴图就用烘焙位移+颜色，否则按类别着色。串行与子进程共用。

    `lit=True` 时改走 `sru.shading.lighting.render_lit`（MToon 着色 + 默认深度阴影，
    N=8、1024²、偏移 4 LSB、2×2 双线性）；`maps` 是 (disp, color)。
    不带 `lit` 时仍走原来的纯底色路径，输出与之前逐位相同。
    """
    if lit:
        from sru.shading import lighting
        dm, cm = maps
        return lighting.render_lit(asset, ctrl, cam, disp_map=dm, color_map=cm,
                                   alpha_map=alpha_map, table=table).rgb
    return (render_textured(asset, ctrl, cam, maps) if maps is not None
            else S.render_gold(asset, ctrl, cam))


def total_frames(motion, limit=None) -> int:
    return int(motion.shape[0]) if limit is None else min(int(limit), int(motion.shape[0]))


def native_skel(asset_path):
    """浮点段金模型（C，`sru.rig.native.NativeSkel`）；DLL 不在时报明确的错。"""
    from sru.rig.native import NativeSkel

    try:
        return NativeSkel(asset_path)
    except FileNotFoundError as exc:
        raise SystemExit(f"浮点段金模型需要运行时库 DLL：{exc}；"
                         f"或用 --python-spring 走 Python 参考实现") from None


def control_frames(asset, data, pose, rig, motion, fps, limit=None, meta=None,
                   size=SIZE, base_cam=None, use_motion_camera=False, picks=None,
                   use_spring=True, native=None, python_spring=False):
    """父进程串行跑弹簧模拟和控制点更新（有帧间状态，不能并行）。

    yield (frame, ctrl, spring_s, control_update_s, camera)，按原帧序。串行和并行
    两条路都用它，模拟部分只有一份实现。`picks` 只影响出图，不影响弹簧状态；
    `use_spring=False` 时用 mesh rest（不做摇摆骨骼），用来单独量身体形变。

    浮点段（表情权重、骨骼姿态、摇摆骨骼、蒙皮矩阵与量化）默认走 C 金模型 `native`
    （`sru.rig.native.NativeSkel`，计划书已定事项第 58 条）；`python_spring=True` 时走原来的
    Python 参考实现（`pose` / `rig`），两者按容差一致（tests/test_host_skel.py）。
    `spring_s` 是浮点段的耗时（C 路径含权重与量化）。
    """
    if not python_spring:
        if native is None:
            raise ValueError("control_frames 默认走 C 金模型：传 native=NativeSkel(资产路径)，"
                             "或 python_spring=True 走 Python 参考")
        native.reset()
    sim = SP.SpringSimulator(rig) if python_spring else None
    body_frames = meta.get("body") if meta else None
    root_frames = meta.get("root") if meta else None
    # 用片段第一帧做预热，避免开场从 mesh rest 跳到碰撞平衡。
    first = np.asarray(motion[0], dtype=np.float64)
    first_body = body_frames[0] if body_frames is not None else None
    first_root = root_frames[0] if root_frames is not None else None
    if use_spring:
        for _ in range(WARMUP):
            if python_spring:
                sim.advance(first, 1.0 / 60.0, body=first_body, root=first_root)
            else:
                native.advance(first, 1.0 / 60.0, body=first_body, root=first_root)

    dt = 1.0 / float(fps)
    if base_cam is None:
        base_cam = make_camera(size)
    picks = None if picks is None else set(int(x) for x in picks)
    for frame in range(total_frames(motion, limit)):
        m = np.asarray(motion[frame], dtype=np.float64)
        body = body_frames[frame] if body_frames is not None else None
        root = root_frames[frame] if root_frames is not None else None
        t0 = time.perf_counter()
        if not python_spring:
            weights_q, rot, trans = native.advance(m, dt, body=body, root=root,
                                                   use_spring=use_spring)
            t1 = time.perf_counter()
        else:
            if use_spring:
                skin = pose.skin_matrices_float(m, sim, dt, body=body, root=root)
            else:
                skin = pose.pose_world(m, body=body, root=root) @ pose.ibm
            t1 = time.perf_counter()
            weights = M.expression_weight_vector(m, asset.expression_names)
            weights_q = M.quantize_expression_weights(weights)
            rot, trans = M.quantize_skin_matrices(skin)
        ctrl = C.update(data, weights_q, rot, trans)
        t2 = time.perf_counter()
        if picks is not None and frame not in picks:
            continue
        cam = frame_camera(m, frame, meta, size, base_cam, use_motion_camera)
        yield frame, ctrl, t1 - t0, t2 - t1, cam


def render_sequence(asset, data, pose, rig, motion, fps, size, out_dir,
                    limit=None, maps=None, meta=None, base_cam=None,
                    use_motion_camera=False, picks=None,
                    save_masks=False, use_spring=True, lit=False, table=None,
                    alpha_map=None, native=None,
                    python_spring=False) -> tuple[list[dict], float]:
    """串行渲染（--workers 1 走这里，输出与并行化之前逐像素一致）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    t_wall = time.perf_counter()
    rows = []
    total = total_frames(motion, limit)
    for frame, ctrl, spring_s, control_s, cam in control_frames(
            asset, data, pose, rig, motion, fps, limit, meta=meta, size=size,
            base_cam=base_cam, use_motion_camera=use_motion_camera, picks=picks,
            use_spring=use_spring, native=native, python_spring=python_spring):
        t_render = time.perf_counter()
        if lit:
            from sru.shading import lighting
            dm, cm = maps
            res = lighting.render_lit(asset, ctrl, cam, disp_map=dm, color_map=cm,
                                      alpha_map=alpha_map, table=table)
            image = res.rgb
            timings = res.timings
        else:
            image = render_frame_image(asset, ctrl, cam, maps)
            timings = None
        render_s = time.perf_counter() - t_render
        path = out_dir / f"frame_{frame:04d}.png"
        Image.fromarray(image).save(path)
        if save_masks:
            mask = (np.any(image != 235, axis=2).astype(np.uint8) * 255)
            Image.fromarray(mask).save(out_dir / f"frame_{frame:04d}_mask.png")
        row = {"frame": frame, "image": str(path),
               "spring_s": round(spring_s, 5),
               "control_update_s": round(control_s, 5),
               "render_s": round(render_s, 5),
               "total_s": round(spring_s + control_s + render_s, 5)}
        if timings is not None:
            row["timings"] = {k: round(float(v), 5) for k, v in timings.items()}
        rows.append(row)
        if frame % 10 == 0 or frame >= total - 1:
            print(f"  frame {frame + 1}/{total} "
                  f"update {control_s * 1000:.2f} ms render {render_s:.2f} s", flush=True)
    return rows, time.perf_counter() - t_wall


# --------------------------------------------------------------------------- #
# 并行：每个子进程各读一次资产，任务只有 ctrl 和输出路径
# --------------------------------------------------------------------------- #


def _camera_eye_target(cam: Camera):
    eye, target = base_cam_eye_target(cam)
    return (float(eye[0]), float(eye[1]), float(eye[2]),
            float(target[0]), float(target[1]), float(target[2]))


def _worker_init(asset_path: str, size, textured: bool, lit: bool = False) -> None:
    """子进程启动时跑一次：读资产、算 dense_maps、造相机。

    贴图（每片 64×64，约 0.9 GB）留在子进程里，不逐帧过 pickle。线程数已经由父进程
    在 spawn 之前写进环境变量（子进程导入 numpy 时就生效），这里就不再改。
    """
    asset = read_sru(Path(asset_path))
    maps = None
    table = None
    alpha_map = None
    if textured or lit:
        from tools import evaluate_bake as E
        dm, cm, am = E.dense_maps(asset)
        maps = (dm, cm)
        alpha_map = am
    if lit:
        from sru.shading import shade
        table = shade.table_from_asset(asset)
    _WORKER.clear()
    _WORKER.update(asset=asset, maps=maps, cam=make_camera(size),
                   size=tuple(int(x) for x in size), lit=bool(lit), table=table,
                   alpha_map=alpha_map)


def _render_frame_task(job):
    """子进程任务：(frame, ctrl, png 路径, 相机参数) -> (frame, render_s)。"""
    frame, ctrl, path, cam_spec = job
    t0 = time.perf_counter()
    cam = _WORKER["cam"] if cam_spec is None else make_camera(_WORKER["size"], cam_spec)
    image = render_frame_image(_WORKER["asset"], ctrl, cam, _WORKER["maps"],
                               lit=_WORKER.get("lit", False),
                               table=_WORKER.get("table"),
                               alpha_map=_WORKER.get("alpha_map"))
    render_s = time.perf_counter() - t0
    Image.fromarray(image).save(path)
    return frame, render_s


def render_sequence_parallel(asset_path, asset, data, pose, rig, motion, fps, size,
                             out_dir, limit=None, textured=False, workers=1,
                             meta=None, base_cam=None, use_motion_camera=False,
                             picks=None, use_spring=True, lit=False, native=None,
                             python_spring=False) -> tuple[list[dict], float]:
    """父进程串行模拟，子进程池出图。返回 (rows, wall_seconds)。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    total = total_frames(motion, limit)
    stamps: dict[int, tuple[float, float]] = {}

    def jobs():
        # 生成器按帧序生产任务，imap 的喂料线程边生产边派发：
        # 父进程跑模拟的同时子进程在载入资产/出图。
        for frame, ctrl, spring_s, control_s, cam in control_frames(
                asset, data, pose, rig, motion, fps, limit, meta=meta, size=size,
                base_cam=base_cam, use_motion_camera=use_motion_camera, picks=picks,
                use_spring=use_spring, native=native, python_spring=python_spring):
            stamps[frame] = (spring_s, control_s)
            cam_spec = None if cam is None else (
                *_camera_eye_target(cam), float(cam.fov_y_deg))
            yield frame, ctrl, str(out_dir / f"frame_{frame:04d}.png"), cam_spec

    limit_numeric_threads(WORKER_THREADS)
    ctx = mp.get_context("spawn")
    t_wall = time.perf_counter()
    pool = ctx.Pool(processes=int(workers), initializer=_worker_init,
                    initargs=(str(asset_path), tuple(int(x) for x in size),
                              bool(textured), bool(lit)))
    rows = []
    try:
        for frame, render_s in pool.imap(_render_frame_task, jobs(), chunksize=1):
            spring_s, control_s = stamps[frame]
            path = out_dir / f"frame_{frame:04d}.png"
            rows.append({"frame": frame, "image": str(path),
                         "spring_s": round(spring_s, 5),
                         "control_update_s": round(control_s, 5),
                         "render_s": round(render_s, 5),
                         "total_s": round(spring_s + control_s + render_s, 5)})
            if frame % 10 == 0 or frame == total - 1:
                print(f"  frame {frame + 1}/{total} "
                      f"update {control_s * 1000:.2f} ms render {render_s:.2f} s",
                      flush=True)
        pool.close()
        pool.join()
    except BaseException:
        pool.terminate()
        pool.join()
        raise
    return rows, time.perf_counter() - t_wall


def make_sheet(rows, fps, path: Path, columns: int = 4):
    picks = np.linspace(0, len(rows) - 1, 8).round().astype(int).tolist()
    picks = list(dict.fromkeys(picks))
    first = Image.open(rows[0]["image"])
    w, h = first.size
    pad = 18
    cols = min(columns, len(picks))
    rws = int(np.ceil(len(picks) / cols))
    canvas = Image.new("RGB", (cols * w, pad + rws * (h + pad)), (250, 250, 250))
    draw = ImageDraw.Draw(canvas)
    for i, idx in enumerate(picks):
        row = rows[idx]
        image = Image.open(row["image"]).convert("RGB")
        x = (i % cols) * w
        y = pad + (i // cols) * (h + pad)
        draw.text((x + 4, y + 2), f"frame {row['frame']}  ({row['frame'] / fps:.2f} s)",
                  fill=(20, 20, 20))
        canvas.paste(image, (x, y + pad))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    return path, picks


def make_gif(rows, fps, path: Path, scale_w: int = 200):
    frames = []
    for row in rows:
        image = Image.open(row["image"]).convert("RGB")
        h = int(round(image.height * scale_w / image.width))
        frames.append(image.resize((scale_w, h), Image.LANCZOS))
    duration = max(20, int(round(1000.0 / max(1e-6, fps))))
    frames[0].save(path, save_all=True, append_images=frames[1:],
                   duration=duration, loop=0, optimize=True)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="M3.3 金模型片段渲染")
    ap.add_argument("--asset", type=Path, default=DEFAULT_ASSET)
    ap.add_argument("--clip", default="look_around",
                    help="内置片段名（blink_talk / look_around / expression_combo）或 JSON")
    ap.add_argument("--frames", type=int, default=90, help="最多渲染帧数")
    ap.add_argument("--picks", default=None,
                    help="只渲染这些帧号（逗号分隔）；弹簧仍逐帧推进")
    ap.add_argument("--camera", type=float, nargs=7, default=None,
                    metavar=("EX", "EY", "EZ", "TX", "TY", "TZ", "FOV"),
                    help="固定相机；缺省用片段相机 BUST_CAM")
    ap.add_argument("--motion-camera", action="store_true",
                    help="18 维的 cam_orbit_* / cam_distance 也进渲染相机（与查看器同式）")
    ap.add_argument("--size", type=int, nargs=2, default=SIZE, metavar=("W", "H"))
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--save-masks", action="store_true",
                    help="同时写 frame_XXXX_mask.png（非背景掩码，给并排对比用）")
    ap.add_argument("--no-spring", action="store_true",
                    help="不跑摇摆骨骼（mesh rest），用来单独量身体形变")
    ap.add_argument("--python-spring", action="store_true",
                    help="浮点段（姿态、摇摆骨骼、表情权重、量化）走 Python 参考实现"
                         "（sru/rig/motion.py、spring.py），默认走 C 金模型（运行时库 DLL）")
    ap.add_argument("--gif-width", type=int, default=200)
    ap.add_argument("--textured", action="store_true",
                    help="用烘焙的位移和颜色贴图出图（默认按类别着色）")
    ap.add_argument("--lit", action="store_true",
                    help="MToon 着色 + 默认深度阴影（sru.shading.lighting.render_lit，"
                         "DSM N=8、1024²）；隐含需要烘焙贴图")
    ap.add_argument("--sheet", type=Path, default=None,
                    help="联系表输出路径（默认 tmp/render_clip/images/m3_3_clip_sheet[_lit].png）")
    ap.add_argument("--sheet-columns", type=int, default=4,
                    help="联系表列数（800 宽时 3 列正好 2400）")
    ap.add_argument("--gif", type=Path, default=None,
                    help="GIF 输出路径（默认 tmp/m3_3_clip[_lit].gif）")
    ap.add_argument("--out-dir", type=Path, default=REPO / "tmp" / "render_clip")
    ap.add_argument("--image-dir", type=Path, default=REPO / "tmp" / "render_clip" / "images")
    ap.add_argument("--workers", type=int, default=default_workers(),
                    help="出图进程数（1 = 串行；默认 min(4, 核数//2)）")
    ap.add_argument("--backend", choices=("cpu", "cuda"), default="cpu",
                    help="数组后端（默认 cpu；cuda 需要装 cupy-cuda13x[ctk]）。"
                         "cuda 强制单进程：多个进程各自上传约 1 GB 贴图会抢显存。")
    args = ap.parse_args(argv)
    if not args.asset.exists():
        raise SystemExit(f"缺少资产 {args.asset}")
    if args.workers < 1:
        raise SystemExit(f"--workers 至少为 1（收到 {args.workers}）")
    try:
        used = xp.set_backend(args.backend)
    except RuntimeError as exc:
        raise SystemExit(f"--backend {args.backend} 不可用：{exc}")
    if used != args.backend:
        raise SystemExit(f"--backend {args.backend} 没有生效（得到 {used}）")
    if args.backend == "cuda" and args.workers > 1:
        print(f"cuda 后端强制单进程（--workers {args.workers} -> 1）", flush=True)
        args.workers = 1

    motion, fps, meta = clips.clip_argument(args.clip)
    if meta.get("body") is not None:
        meta["body"] = np.asarray(meta["body"], dtype=np.float64)
    picks = None
    if args.picks:
        picks = [int(x) for x in args.picks.split(",") if x.strip() != ""]
    base_cam = make_camera(tuple(args.size), args.camera)
    print(f"clip {args.clip}: {motion.shape[0]} frames @ {fps:g} fps, "
          f"body={meta.get('body') is not None}, root={'root' in meta}, "
          f"camera={'camera' in meta}, picks={picks}", flush=True)
    asset = read_sru(args.asset)
    data = C.ControlUpdateData.from_asset(asset)
    pose = M.PoseRig.from_asset(asset)
    rig = SP.SpringRig(pose, asset.spring_data, asset.bone_nodes)
    native = None if args.python_spring else native_skel(args.asset)
    print(f"浮点段：{'Python 参考' if args.python_spring else 'C 金模型（运行时库）'}", flush=True)

    t0 = time.perf_counter()
    frame_dir = args.out_dir / "m3_3_clip_frames"
    if frame_dir.exists():
        shutil.rmtree(frame_dir)
    if args.workers > 1:
        print(f"workers {args.workers}: 父进程串行跑模拟和控制点更新，"
              f"子进程各读一次资产出图", flush=True)
        rows, wall = render_sequence_parallel(
            args.asset, asset, data, pose, rig, motion, fps, tuple(args.size),
            frame_dir, limit=args.frames,
            textured=(args.textured or args.lit), workers=args.workers,
            meta=meta, base_cam=base_cam, use_motion_camera=args.motion_camera, picks=picks,
            use_spring=not args.no_spring, lit=args.lit, native=native,
            python_spring=args.python_spring)
    else:
        maps = None
        alpha_map = None
        table = None
        if args.textured or args.lit:
            from tools import evaluate_bake as E
            dm, cm, alpha_map = E.dense_maps(asset)
            maps = (dm, cm)
        if args.lit:
            from sru.shading import shade
            table = shade.table_from_asset(asset)
        rows, wall = render_sequence(asset, data, pose, rig, motion, fps, tuple(args.size),
                                     frame_dir, limit=args.frames, maps=maps, meta=meta,
                                     base_cam=base_cam,
                                     use_motion_camera=args.motion_camera, picks=picks,
                                     save_masks=args.save_masks,
                                     use_spring=not args.no_spring, lit=args.lit,
                                     table=table, alpha_map=alpha_map, native=native,
                                     python_spring=args.python_spring)
    total = time.perf_counter() - t0

    default_stem = "m3_3_clip_lit" if args.lit else "m3_3_clip"
    gif = None
    if not args.no_video:
        gif_path = args.gif or (args.out_dir / f"{default_stem}.gif")
        gif = make_gif(rows, fps, gif_path, scale_w=args.gif_width)
        print("wrote", gif, flush=True)
    sheet_path = args.sheet or (args.image_dir / f"{default_stem}_sheet.png")
    sheet, picks = make_sheet(rows, fps, sheet_path, columns=int(args.sheet_columns))
    print("wrote", sheet, flush=True)

    # 若系统里有 ffmpeg，再出一份 mp4；没有就只用 GIF/PNG 序列。
    ffmpeg = shutil.which("ffmpeg")
    mp4 = None
    if ffmpeg and not args.no_video:
        mp4 = args.out_dir / f"{default_stem}.mp4"
        subprocess.run([ffmpeg, "-y", "-framerate", str(fps), "-i",
                        str(frame_dir / "frame_%04d.png"), "-pix_fmt", "yuv420p",
                        str(mp4)], check=False, capture_output=True)
        if mp4.exists():
            print("wrote", mp4, flush=True)
        else:
            mp4 = None

    stats = {
        "clip": str(args.clip),
        "frames": len(rows),
        "fps": float(fps),
        "size": list(args.size),
        "workers": int(args.workers),
        "backend": str(args.backend),
        "float_stage": "python" if args.python_spring else "native",
        "total_seconds": round(total, 2),
        # 序列渲染墙钟（并行时含子进程启动；模拟与出图有重叠，所以会小于三者之和）
        "wall_seconds": round(wall, 2),
        "mean_render_s": float(np.mean([r["render_s"] for r in rows])),
        "mean_control_update_s": float(np.mean([r["control_update_s"] for r in rows])),
        "mean_spring_s": float(np.mean([r["spring_s"] for r in rows])),
        "max_render_s": float(np.max([r["render_s"] for r in rows])),
        "gif": str(gif) if gif else None,
        "mp4": str(mp4) if mp4 else None,
        "sheet": str(sheet),
        "sheet_frames": picks,
        "per_frame": rows,
    }
    tk = [r["timings"] for r in rows if r.get("timings")]
    if tk:
        stats["mean_timings"] = {k: float(np.mean([t[k] for t in tk]))
                                 for k in tk[0]}
    out = args.out_dir / f"{default_stem}.json"
    out.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out} ({total:.1f} s total, {wall:.1f} s sequence, "
          f"{stats['mean_render_s']:.2f} s/frame, workers {args.workers})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
