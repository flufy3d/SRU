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

CLIP_DIR = Path(__file__).resolve().parent / "data" / "clips"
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
        body = np.zeros((frames, 6, 6), dtype=np.float64)
        body[:, 0, 1] = 20.0 * np.sin(2 * np.pi * t / 4.0)   # spine yaw
        body[:, 0, 0] = 4.0 * np.sin(2 * np.pi * t / 6.0)    # spine pitch
        body[:, 3, 0] = 70.0                                  # right arm raise
        body[:, 3, 1] = 15.0 * np.sin(2 * np.pi * t / 2.0)   # right arm forward
        body[:, 3, 3] = 55.0 + 40.0 * np.sin(2 * np.pi * t / 1.5)  # right elbow wave
        body[:, 2, 0] = 8.0                                   # left arm slight raise
        return clamp_motion(motion.astype(np.float32)), float(fps)
    else:
        raise KeyError(f"未知内置片段 {name}")
    return clamp_motion(motion.astype(np.float32)), float(fps)


def builtin_body_clip(name: str = "body_wave"):
    """返回 (motion, fps, body)；body 为 (T,6,6) 度。"""
    motion, fps = builtin_clip(name)
    if name != "body_wave":
        raise KeyError(name)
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


BUILTIN_CLIPS = ("blink_talk", "look_around", "expression_combo", "body_wave")


def ensure_builtin_clips(directory: Path = CLIP_DIR) -> list[Path]:
    out = []
    for name in BUILTIN_CLIPS:
        motion, fps = builtin_clip(name)
        path = write_clip(directory / f"{name}.motion.json", motion, fps, name)
        if name == "body_wave":
            obj = json.loads(path.read_text(encoding="utf-8"))
            obj["version"] = "1.0.0"
            obj["type"] = "motion-state-v1"
            obj["body"] = np.round(builtin_body_clip(name)[2], 6).tolist()
            path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
        out.append(path)
    return out


def clip_argument(value: str):
    """命令行参数：内置名、.json 路径，或脚本目录下的名字。"""
    if value in BUILTIN_CLIPS:
        motion, fps = builtin_clip(value)
        return motion, fps, {"name": value, "builtin": True}
    path = Path(value)
    if not path.exists():
        path2 = CLIP_DIR / value
        if path2.exists():
            path = path2
    return read_clip(path)


def motions_from(iterable: Iterable) -> np.ndarray:
    arr = np.asarray(list(iterable), dtype=np.float32)
    return arr.reshape(-1, NUM_DIMS)
