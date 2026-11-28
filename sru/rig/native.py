"""动画浮点段的金模型：经 ctypes 调运行时库的 C 实现（`board/host/rt_skel.c`）。

计划书已定事项第 58 条：Motion State → 表情权重 → 骨骼姿态 → 摇摆骨骼 → 蒙皮矩阵 → 量化
（权重 Q16、旋转 Q14、平移 Q20）以 C 实现为准。原 Python 实现（`sru/rig/motion.py`、
`sru/rig/spring.py`）留作参考，按容差对拍（`tests/test_host_skel.py`）。

DLL 由 `board/host/build.ps1 -Lib` 编出（`board/host/build/sru_rt_mock.dll`；环境变量
`SRU_RT_DLL_DIR` 可改目录）。浮点段不碰设备，用模拟后端那份 DLL 即可。

    skel = NativeSkel("tmp/m41_shade.sru")
    w, rot, trans = skel.advance(motion18, 1 / 24)          # 摇摆骨骼按 1/60 s 子步推进
    w, rot, trans = skel.advance(motion18, 0.0)             # 只算姿态
    w, rot, trans = skel.advance(motion18, 1 / 24, use_spring=False)   # pose_world · ibm
"""

from __future__ import annotations

import ctypes as C
import numpy as np

NUM_DIMS = 18


class Motion(C.Structure):
    """`sru_motion_t`。"""

    _fields_ = [("dims", C.c_double * NUM_DIMS), ("has_body", C.c_uint32),
                ("body", (C.c_double * 6) * 6), ("has_root", C.c_uint32),
                ("root_position", C.c_double * 3), ("root_euler", C.c_double * 3)]


class SkelInfo(C.Structure):
    _fields_ = [(n, C.c_uint32) for n in ("num_bones", "num_expr", "num_joints", "num_colliders")]


_DECLARED: set[int] = set()


def _lib(mock: bool = True) -> C.CDLL:
    """装运行时库并声明 `sru_skel_*` / `sru_clip_*` 的签名。"""
    from sru.board import rt

    try:
        lib = rt.load(mock)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"{exc}（动画浮点段的金模型在运行时库里）") from None
    if id(lib) in _DECLARED:
        return lib
    P, VP = C.POINTER, C.c_void_p
    sig = {
        "sru_skel_create": (C.c_int, [VP, P(VP)]),
        "sru_skel_free": (None, [VP]),
        "sru_skel_get_info": (C.c_int, [VP, P(SkelInfo)]),
        "sru_skel_reset": (C.c_int, [VP]),
        "sru_skel_advance": (C.c_int, [VP, P(Motion), C.c_double, C.c_int,
                                       P(C.c_uint32), P(C.c_int32), P(C.c_int32)]),
        "sru_skel_tails": (C.c_int, [VP, P(C.c_double), C.c_uint32]),
        "sru_skel_skin_float": (C.c_int, [VP, P(C.c_double), C.c_uint32]),
        "sru_clip_load": (C.c_int, [C.c_char_p, P(VP)]),
        "sru_clip_free": (None, [VP]),
        "sru_clip_frames": (C.c_uint32, [VP]),
        "sru_clip_fps": (C.c_double, [VP]),
        "sru_clip_frame": (C.c_int, [VP, C.c_uint32, P(Motion)]),
    }
    for name, (res, args) in sig.items():
        f = getattr(lib, name)
        f.restype = res
        f.argtypes = args
    _DECLARED.add(id(lib))
    return lib


def _check(lib, rc: int, what: str) -> None:
    if rc != 0:
        from sru.board.rt import RtError

        raise RtError(f"{what}：{lib.sru_rt_last_error().decode('utf-8', 'replace')}")


def make_motion(motion18, body=None, root=None) -> Motion:
    """18 维 + 可选 v1 body (6,6) / root {position, rotation_euler} → `sru_motion_t`。"""
    m = Motion()
    dims = np.asarray(motion18, dtype=np.float64).reshape(-1)
    if dims.size != NUM_DIMS:
        raise ValueError(f"Motion State 必须是 {NUM_DIMS} 维，收到 {dims.size}")
    for i in range(NUM_DIMS):
        m.dims[i] = float(dims[i])
    if body is not None:
        b = np.asarray(body, dtype=np.float64).reshape(6, 6)
        m.has_body = 1
        for i in range(6):
            for k in range(6):
                m.body[i][k] = float(b[i, k])
    if root is not None:
        pos = np.asarray(root.get("position", [0, 0, 0]), dtype=np.float64).reshape(3)
        rot = np.asarray(root.get("rotation_euler", [0, 0, 0]), dtype=np.float64).reshape(3)
        m.has_root = 1
        for i in range(3):
            m.root_position[i] = float(pos[i])
            m.root_euler[i] = float(rot[i])
    return m


def _dptr(a: np.ndarray):
    return a.ctypes.data_as(C.POINTER(C.c_double))


class NativeSkel:
    """一份资产的浮点段（C 金模型）：姿态常数在构造时算好，摇摆状态在对象里。"""

    def __init__(self, asset_path, mock: bool = True) -> None:
        from sru.board import rt

        self.lib = _lib(mock)
        self.asset = rt.Asset(asset_path, mock=mock)
        self._h = C.c_void_p()
        _check(self.lib, self.lib.sru_skel_create(self.asset.handle, C.byref(self._h)),
               f"建骨架 {asset_path}")
        info = SkelInfo()
        _check(self.lib, self.lib.sru_skel_get_info(self._h, C.byref(info)), "骨架信息")
        self.num_bones = int(info.num_bones)
        self.num_expr = int(info.num_expr)
        self.num_joints = int(info.num_joints)
        self.num_colliders = int(info.num_colliders)

    def close(self) -> None:
        if self._h:
            self.lib.sru_skel_free(self._h)
            self._h = C.c_void_p()
        if getattr(self, "asset", None) is not None:
            self.asset.close()

    def __del__(self) -> None:          # pragma: no cover - 析构时机由解释器决定
        try:
            self.close()
        except Exception:
            pass

    def reset(self) -> None:
        """摇摆状态回到静止（SpringSimulator.reset）。"""
        _check(self.lib, self.lib.sru_skel_reset(self._h), "复位")

    def advance(self, motion18, dt: float, body=None, root=None, use_spring: bool = True):
        """推进 dt 秒，返回 `(weights_q16 (E,), rot_q14 (B,3,3), trans_q20 (B,3))`（int64）。"""
        m = make_motion(motion18, body, root)
        w = np.zeros(self.num_expr, dtype=np.uint32)
        rot = np.zeros((self.num_bones, 3, 3), dtype=np.int32)
        trans = np.zeros((self.num_bones, 3), dtype=np.int32)
        _check(self.lib, self.lib.sru_skel_advance(
            self._h, C.byref(m), float(dt), int(bool(use_spring)),
            w.ctypes.data_as(C.POINTER(C.c_uint32)),
            rot.ctypes.data_as(C.POINTER(C.c_int32)),
            trans.ctypes.data_as(C.POINTER(C.c_int32))), "推进")
        return w.astype(np.int64), rot.astype(np.int64), trans.astype(np.int64)

    def tails(self) -> np.ndarray:
        """摇摆关节末端位置 (J,3)，关节按骨骼拓扑序（PoseRig.order 里属于关节的那些）。"""
        out = np.zeros((self.num_joints, 3), dtype=np.float64)
        _check(self.lib, self.lib.sru_skel_tails(self._h, _dptr(out), self.num_joints), "末端位置")
        return out

    def skin_float(self) -> np.ndarray:
        """最近一次 advance 的浮点蒙皮矩阵 (B,4,4)。"""
        out = np.zeros((self.num_bones, 4, 4), dtype=np.float64)
        _check(self.lib, self.lib.sru_skel_skin_float(self._h, _dptr(out), self.num_bones),
               "蒙皮矩阵")
        return out


class NativeClip:
    """C 解析的片段（`sru_clip_*`）：`motion (T,18)`、`fps`、可选 `body (T,6,6)` / `root`。"""

    def __init__(self, path, mock: bool = True) -> None:
        lib = _lib(mock)
        h = C.c_void_p()
        _check(lib, lib.sru_clip_load(str(path).encode("utf-8"), C.byref(h)), f"读片段 {path}")
        try:
            self.fps = float(lib.sru_clip_fps(h))
            n = int(lib.sru_clip_frames(h))
            self.motion = np.zeros((n, NUM_DIMS), dtype=np.float64)
            body, root = [], []
            for i in range(n):
                m = Motion()
                _check(lib, lib.sru_clip_frame(h, i, C.byref(m)), "取帧")
                self.motion[i] = np.ctypeslib.as_array(m.dims)
                if m.has_body:
                    body.append(np.ctypeslib.as_array(m.body).copy())
                if m.has_root:
                    root.append({"position": list(m.root_position),
                                 "rotation_euler": list(m.root_euler)})
            self.body = np.asarray(body) if body else None
            self.root = root or None
        finally:
            lib.sru_clip_free(h)


__all__ = ["Motion", "NativeSkel", "NativeClip", "make_motion"]
