"""Motion State v0 片段：读写与内置片段（M3.3）。

格式沿用 vrm-viewer 已经在用的 JSON（`vrm-viewer/src/motion.js` 的
`parseMotionPayload` 和 `vrm-viewer/public/samples/*.motion.json`）：

    {
      "version": "0.1.0",
      "type": "motion-state-v0",
      "fps": 24,
      "num_frames": 120,
      "dims": ["head_yaw", ..., "cam_distance"],
      "motion": [[18 个数], ...]
    }

18 维名称/顺序/范围来自 `docs/spec/motion-state-v0.md`（冻结）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np

from .motion import DIM_NAMES, MOTION_VERSION, NUM_DIMS, clamp_motion

CLIP_DIR = Path(__file__).resolve().parents[1] / "data" / "clips"
CLIP_TYPE = "motion-state-v0"
DEFAULT_FPS = 24


def read_clip(path) -> tuple[np.ndarray, float, dict]:
    """读片段，返回 (motion (T,18) float32, fps, meta)。"""
    path = Path(path)
    obj = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(obj, list):
        motion = np.asarray(obj, dtype=np.float64)
        fps = float(DEFAULT_FPS)
        meta = {}
    else:
        motion = obj.get("motion", obj.get("frames"))
        fps = float(obj.get("fps", DEFAULT_FPS) or DEFAULT_FPS)
        meta = dict(obj)
    motion = np.asarray(motion, dtype=np.float64)
    if motion.ndim != 2 or motion.shape[1] != NUM_DIMS:
        raise ValueError(f"{path}: motion 必须是 (T,{NUM_DIMS})")
    if not np.isfinite(motion).all():
        raise ValueError(f"{path}: motion 含 NaN/Inf")
    motion = clamp_motion(motion.astype(np.float32))
    return motion, fps, meta


def write_clip(path, motion, fps: float = DEFAULT_FPS, name: str = "") -> Path:
    path = Path(path)
    motion = np.asarray(motion, dtype=np.float64).reshape(-1, NUM_DIMS)
    obj = {
        "version": MOTION_VERSION,
        "type": CLIP_TYPE,
        "name": name or path.stem,
        "fps": float(fps),
        "num_frames": int(motion.shape[0]),
        "duration_s": round(float(motion.shape[0]) / float(fps), 4),
        "dims": list(DIM_NAMES),
        "motion": [[round(float(x), 6) for x in row] for row in motion],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    return path


def _dim(name: str) -> int:
    return DIM_NAMES.index(name)


def builtin_clip(name: str, fps: float = DEFAULT_FPS) -> tuple[np.ndarray, float]:
    """三个内置片段：眨眼说话、转头看左右、表情组合。"""
    if name == "blink_talk":
        frames = 120
        t = np.arange(frames, dtype=np.float64) / fps
        motion = np.zeros((frames, NUM_DIMS), dtype=np.float64)
        motion[:, _dim("mouth_open")] = 0.25 + 0.45 * (0.5 + 0.5 * np.sin(2 * np.pi * 1.6 * t))
        motion[:, _dim("mouth_o")] = 0.35 * (0.5 + 0.5 * np.sin(2 * np.pi * 1.1 * t + 1.2))
        motion[:, _dim("mouth_u")] = 0.20 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.9 * t + 2.4))
        motion[:, _dim("mouth_smile")] = 0.25 + 0.20 * np.sin(2 * np.pi * 0.4 * t)
        blink = (np.sin(2 * np.pi * 0.45 * t) > 0.92).astype(np.float64)
        motion[:, _dim("eye_blink_l")] = blink
        motion[:, _dim("eye_blink_r")] = blink
        motion[:, _dim("brow_raise")] = 0.25 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.7 * t))
        motion[:, _dim("head_pitch")] = 0.10 * np.sin(2 * np.pi * 0.5 * t)
    elif name == "look_around":
        frames = 120
        t = np.arange(frames, dtype=np.float64) / fps
        motion = np.zeros((frames, NUM_DIMS), dtype=np.float64)
        motion[:, _dim("head_yaw")] = 0.85 * np.sin(2 * np.pi * t / 4.0)
        motion[:, _dim("head_pitch")] = 0.35 * np.sin(2 * np.pi * t / 6.0 + 0.6)
        motion[:, _dim("head_roll")] = 0.20 * np.sin(2 * np.pi * t / 5.0 + 1.0)
        motion[:, _dim("eye_gaze_x")] = 0.75 * np.sin(2 * np.pi * t / 4.0 + 0.3)
        motion[:, _dim("eye_gaze_y")] = 0.35 * np.sin(2 * np.pi * t / 3.2)
        motion[:, _dim("eye_blink_l")] = (np.sin(2 * np.pi * 0.4 * t) > 0.97).astype(float)
        motion[:, _dim("eye_blink_r")] = motion[:, _dim("eye_blink_l")]
        motion[:, _dim("cam_orbit_x")] = 0.25 * np.sin(2 * np.pi * t / 6.0)
    elif name == "expression_combo":
        frames = 120
        t = np.arange(frames, dtype=np.float64) / fps
        motion = np.zeros((frames, NUM_DIMS), dtype=np.float64)
        phase = np.sin(2 * np.pi * t / 3.0)
        motion[:, _dim("mouth_smile")] = np.clip(phase, 0, 1)
        motion[:, _dim("mouth_frown")] = np.clip(-phase, 0, 1)
        motion[:, _dim("brow_raise")] = 0.5 + 0.5 * np.sin(2 * np.pi * t / 2.0)
        motion[:, _dim("brow_furrow")] = 0.5 - 0.5 * np.sin(2 * np.pi * t / 2.0)
        motion[:, _dim("mouth_open")] = 0.5 + 0.5 * np.sin(2 * np.pi * t / 2.5 + 1.5)
        motion[:, _dim("mouth_o")] = np.clip(np.sin(2 * np.pi * t / 4.0), 0, 1)
        motion[:, _dim("eye_gaze_x")] = np.sin(2 * np.pi * t / 3.0)
        motion[:, _dim("eye_gaze_y")] = np.cos(2 * np.pi * t / 4.0)
    elif name == "body_wave":
        frames = 120
        t = np.arange(frames, dtype=np.float64) / fps
        motion = np.zeros((frames, NUM_DIMS), dtype=np.float64)
        motion[:, _dim("head_yaw")] = 0.45 * np.sin(2 * np.pi * t / 4.0)
        motion[:, _dim("head_pitch")] = 0.20 * np.sin(2 * np.pi * t / 3.0)
        motion[:, _dim("mouth_smile")] = 0.6 + 0.3 * np.sin(2 * np.pi * t / 2.0)
        motion[:, _dim("eye_blink_l")] = (np.sin(2 * np.pi * 0.5 * t) > 0.97).astype(float)
        motion[:, _dim("eye_blink_r")] = motion[:, _dim("eye_blink_l")]
        return clamp_motion(motion.astype(np.float32)), float(fps)
    elif name == "body_twist":
        # M3.5 收尾：3 s 躯干扭转 + 点头 + 抬臂 + 屈肘（24 fps，72 帧）。
        frames = int(round(3.0 * fps))
        t = np.arange(frames, dtype=np.float64) / fps
        phase = 2 * np.pi * t / 3.0
        motion = np.zeros((frames, NUM_DIMS), dtype=np.float64)
        motion[:, _dim("head_yaw")] = 0.35 * np.sin(phase)
        motion[:, _dim("head_pitch")] = 0.30 * np.sin(2 * phase)
        motion[:, _dim("eye_blink_l")] = (np.sin(2 * np.pi * 0.8 * t) > 0.96).astype(float)
        motion[:, _dim("eye_blink_r")] = motion[:, _dim("eye_blink_l")]
        motion[:, _dim("mouth_smile")] = 0.35 + 0.25 * np.sin(phase)
        return clamp_motion(motion.astype(np.float32)), float(fps)
    elif name == "body_orbit":
        # M3.5 收尾：3 s 相机绕行 + 根节点平移/旋转，身体轻微扭转。
        frames = int(round(3.0 * fps))
        t = np.arange(frames, dtype=np.float64) / fps
        phase = 2 * np.pi * t / 3.0
        motion = np.zeros((frames, NUM_DIMS), dtype=np.float64)
        motion[:, _dim("head_yaw")] = 0.25 * np.sin(phase)
        motion[:, _dim("head_pitch")] = 0.10 * np.sin(2 * phase)
        motion[:, _dim("mouth_smile")] = 0.45 + 0.2 * np.sin(phase)
        return clamp_motion(motion.astype(np.float32)), float(fps)
    else:
        raise KeyError(f"未知内置片段 {name}")
    return clamp_motion(motion.astype(np.float32)), float(fps)


def _body_twist(fps: float):
    frames = int(round(3.0 * fps))
    t = np.arange(frames, dtype=np.float64) / fps
    phase = 2 * np.pi * t / 3.0
    body = np.zeros((frames, 6, 6), dtype=np.float64)
    body[:, 0, 1] = 28.0 * np.sin(phase)          # spine yaw: 躯干扭转
    body[:, 0, 0] = 8.0 * np.sin(2 * phase)       # spine pitch: 点头时前倾
    body[:, 1, 0] = 6.0 * np.sin(2 * phase)       # neck pitch
    body[:, 2, 0] = 20.0 + 25.0 * (0.5 + 0.5 * np.sin(phase))  # left upper arm raise 20..45
    body[:, 3, 0] = 55.0 + 20.0 * (0.5 + 0.5 * np.sin(phase + 0.6))  # right arm raise
    body[:, 3, 3] = 25.0 + 55.0 * (0.5 + 0.5 * np.sin(2 * phase))    # right elbow bend
    body[:, 2, 3] = 10.0 + 25.0 * (0.5 + 0.5 * np.sin(2 * phase + 1.0))  # left elbow bend
    return body


def _body_orbit(fps: float):
    frames = int(round(3.0 * fps))
    t = np.arange(frames, dtype=np.float64) / fps
    phase = 2 * np.pi * t / 3.0
    body = np.zeros((frames, 6, 6), dtype=np.float64)
    body[:, 0, 1] = 15.0 * np.sin(phase)
    body[:, 3, 0] = 35.0
    body[:, 3, 3] = 35.0 + 25.0 * np.sin(phase)
    root = []
    camera = []
    for i in range(frames):
        p = phase[i]
        root.append({
            "position": [0.10 * np.sin(p), 0.02 * np.sin(2 * p), 0.06 * np.cos(p)],
            "rotation_euler": [0.0, 10.0 * np.sin(p), 0.0],
        })
        camera.append({
            "position": [0.0, 0.0, 0.0],
            "rotation_euler": [0.0, 12.0 * np.sin(p), 0.0],
            "fov_deg": 30.0 + 2.5 * np.sin(2 * p),
        })
    return body, root, camera


def builtin_body_clip(name: str = "body_wave"):
    """返回 (motion, fps, body[, root, camera])；body 为 (T,6,6) 度。"""
    motion, fps = builtin_clip(name)
    if name == "body_wave":
        frames = int(motion.shape[0])
        t = np.arange(frames, dtype=np.float64) / fps
        body = np.zeros((frames, 6, 6), dtype=np.float64)
        body[:, 0, 1] = 20.0 * np.sin(2 * np.pi * t / 4.0)
        body[:, 0, 0] = 4.0 * np.sin(2 * np.pi * t / 6.0)
        body[:, 3, 0] = 70.0
        body[:, 3, 1] = 15.0 * np.sin(2 * np.pi * t / 2.0)
        body[:, 3, 3] = 55.0 + 40.0 * np.sin(2 * np.pi * t / 1.5)
        body[:, 2, 0] = 8.0
        return motion, fps, body
    if name == "body_twist":
        return motion, fps, _body_twist(fps)
    if name == "body_orbit":
        body, root, camera = _body_orbit(fps)
        return motion, fps, body, root, camera
    raise KeyError(name)


def builtin_clip_full(name: str):
    """返回 (motion, fps, meta)；meta 含可选 body/root/camera（v1 片段）。"""
    motion, fps = builtin_clip(name)
    meta = {"name": name, "builtin": True}
    if name in ("body_wave", "body_twist"):
        meta["body"] = np.round(builtin_body_clip(name)[2], 6).tolist()
        meta["version"] = "1.1.0"
        meta["type"] = "motion-state-v1"
        if name == "body_twist":
            # 躯干扭转片段再加一点整体 root 偏航，让挂在 hips 下的裙链也受力；
            # 这是 C.1 的驱动源（v1 第一代 body 通道没有 hips）。
            frames = int(motion.shape[0])
            t = np.arange(frames, dtype=np.float64) / fps
            phase = 2 * np.pi * t / 3.0
            meta["root"] = [
                {"position": [0.0, 0.0, 0.0],
                 "rotation_euler": [0.0, float(12.0 * np.sin(phase[i])), 0.0]}
                for i in range(frames)
            ]
    elif name == "body_orbit":
        _m, _f, body, root, camera = builtin_body_clip(name)
        meta["body"] = np.round(body, 6).tolist()
        meta["root"] = root
        meta["camera"] = camera
        meta["version"] = "1.1.0"
        meta["type"] = "motion-state-v1"
    return motion, fps, meta


BUILTIN_CLIPS = ("blink_talk", "look_around", "expression_combo",
                 "body_wave", "body_twist", "body_orbit")


def ensure_builtin_clips(directory: Path = CLIP_DIR) -> list[Path]:
    out = []
    for name in BUILTIN_CLIPS:
        motion, fps, meta = builtin_clip_full(name)
        path = write_clip(directory / f"{name}.motion.json", motion, fps, name)
        if meta.get("version") == "1.1.0":
            obj = json.loads(path.read_text(encoding="utf-8"))
            obj["version"] = meta["version"]
            obj["type"] = meta["type"]
            if "body" in meta:
                obj["body"] = meta["body"]
            if "root" in meta:
                obj["root"] = meta["root"]
            if "camera" in meta:
                obj["camera"] = meta["camera"]
            path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
        out.append(path)
    return out


def clip_argument(value: str):
    """命令行参数：内置名、.json 路径，或脚本目录下的名字。"""
    if value in BUILTIN_CLIPS:
        return builtin_clip_full(value)
    path = Path(value)
    if not path.exists():
        path2 = CLIP_DIR / value
        if path2.exists():
            path = path2
    return read_clip(path)


def motions_from(iterable: Iterable) -> np.ndarray:
    arr = np.asarray(list(iterable), dtype=np.float32)
    return arr.reshape(-1, NUM_DIMS)
