"""面捕收包的 ctypes 绑定（运行时库 `board/host/rt_face.c`，M6.3）。

只给测试与对拍用：核对 C 的解析、ARKit → Motion State 转换与 `sru/rig/ipad.py`、
`sru/rig/motion.py::arkit_to_motion` 逐位一致，以及收包线程的丢包 / 乱序计数。
DLL 由 `board/host/build.ps1 -Lib` 编出；不碰设备，用模拟后端那份即可。
"""

from __future__ import annotations

import ctypes as C

import numpy as np

from sru.rig.native import Motion

ARKIT_COUNT = 52
AUTO, LIVELINK, IFACIALMOCAP, LIVELINK_MH = 0, 1, 2, 3
PROTOCOLS = {"auto": AUTO, "livelink": LIVELINK, "ifacialmocap": IFACIALMOCAP,
             "livelink-mh": LIVELINK_MH}


class FacePacket(C.Structure):
    """`sru_face_packet_t`。"""

    _fields_ = [("arkit", C.c_double * ARKIT_COUNT), ("head_deg", C.c_double * 3),
                ("protocol", C.c_uint32), ("has_seq", C.c_uint32), ("seq", C.c_int64),
                ("has_sent", C.c_uint32), ("sent_ms", C.c_double), ("recv_ms", C.c_double)]


class FaceStats(C.Structure):
    _fields_ = [(n, C.c_uint64) for n in ("packets", "bad", "seq_gaps", "reordered")]


_DECLARED: set[int] = set()


def _lib(mock: bool = True) -> C.CDLL:
    from sru.board import rt

    lib = rt.load(mock)
    if id(lib) in _DECLARED:
        return lib
    P, VP = C.POINTER, C.c_void_p
    sig = {
        "sru_arkit_name": (C.c_char_p, [C.c_uint32]),
        "sru_face_parse": (C.c_int, [C.c_char_p, C.c_size_t, C.c_int, P(FacePacket)]),
        "sru_face_to_motion": (C.c_int, [P(FacePacket), P(C.c_double), P(Motion)]),
        "sru_wall_ms": (C.c_double, []),
        "sru_face_rx_open": (C.c_int, [C.c_char_p, C.c_uint16, C.c_int, P(VP)]),
        "sru_face_rx_port": (C.c_uint16, [VP]),
        "sru_face_rx_latest": (C.c_int, [VP, P(FacePacket), P(FaceStats)]),
        "sru_face_rx_close": (None, [VP]),
    }
    for name, (res, args) in sig.items():
        f = getattr(lib, name)
        f.restype = res
        f.argtypes = args
    _DECLARED.add(id(lib))
    return lib


def _err(lib) -> str:
    return lib.sru_rt_last_error().decode("utf-8", "replace")


def arkit_names(mock: bool = True) -> list[str]:
    lib = _lib(mock)
    return [lib.sru_arkit_name(i).decode() for i in range(ARKIT_COUNT)]


def parse(data: bytes, protocol: str = "auto", mock: bool = True) -> FacePacket:
    """解析一个包；失败抛 ValueError（原因来自 C）。"""
    lib = _lib(mock)
    out = FacePacket()
    if lib.sru_face_parse(data, len(data), PROTOCOLS[protocol], C.byref(out)) != 0:
        raise ValueError(_err(lib))
    return out


def to_motion(pkt: FacePacket, camera=(0.0, 0.0, 0.0), mock: bool = True) -> np.ndarray:
    """C 的 ARKit → Motion State，返回 float32（与 Python 金模型同类型）。"""
    lib = _lib(mock)
    cam = (C.c_double * 3)(*camera)
    m = Motion()
    if lib.sru_face_to_motion(C.byref(pkt), cam, C.byref(m)) != 0:
        raise ValueError(_err(lib))
    return np.array(m.dims[:], dtype=np.float64).astype(np.float32)


def wall_ms(mock: bool = True) -> float:
    return float(_lib(mock).sru_wall_ms())


class Receiver:
    """C 收包线程（`sru_face_rx_*`）。"""

    def __init__(self, port: int = 0, protocol: str = "auto", bind: str = "127.0.0.1",
                 mock: bool = True) -> None:
        self._lib = _lib(mock)
        self._h = C.c_void_p()
        if self._lib.sru_face_rx_open(bind.encode(), port, PROTOCOLS[protocol],
                                      C.byref(self._h)) != 0:
            raise OSError(_err(self._lib))
        self.port = int(self._lib.sru_face_rx_port(self._h))

    def latest(self) -> tuple[FacePacket | None, dict]:
        pkt, st = FacePacket(), FaceStats()
        have = self._lib.sru_face_rx_latest(self._h, C.byref(pkt), C.byref(st))
        stats = {n: int(getattr(st, n)) for n, _ in FaceStats._fields_}
        return (pkt if have > 0 else None), stats

    def close(self) -> None:
        if self._h:
            self._lib.sru_face_rx_close(self._h)
            self._h = C.c_void_p()

    def __enter__(self) -> "Receiver":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
