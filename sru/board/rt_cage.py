"""运行时库整数段（`board/host/rt_cage.c`，`sru_cage_*`）的 ctypes 绑定。

只给测试与对拍用：实时程序直接链接 C 库。函数签名在这里声明（不动 `sru/board/rt.py`
的 `sig` 表），DLL 经 `sru.board.rt.load()` 取得。

    from sru.board import rt, rt_cage
    asset = rt.Asset("tmp/m41_shade.sru")
    with rt_cage.Cage(asset, threads=0) as cage:
        q = cage.update(weights_q16, rot_q14, trans_q20)
        recs = cage.patches(q, view_q)          # bytes，每片 256 字节
"""

from __future__ import annotations

import ctypes as C

import numpy as np

from sru.board import rt as _rt


class CageInfo(C.Structure):
    _fields_ = [(n, C.c_uint32) for n in (
        "num_ctrl", "num_expr", "num_bones", "num_patches", "max_terms", "threads")]


class PatchTiming(C.Structure):
    _fields_ = [(n, C.c_double) for n in (
        "stencils_s", "view_s", "order_s", "edges_s", "pack_s")]


_DONE: set[int] = set()


def _bind(lib: C.CDLL) -> C.CDLL:
    if id(lib) in _DONE:
        return lib
    P, VP = C.POINTER, C.c_void_p
    sig = {
        "sru_cage_create": (C.c_int, [VP, C.c_int, P(VP)]),
        "sru_cage_free": (None, [VP]),
        "sru_cage_get_info": (C.c_int, [VP, P(CageInfo)]),
        "sru_cage_update": (C.c_int, [VP, P(C.c_uint32), C.c_uint32, P(C.c_int32),
                                      P(C.c_int32), C.c_uint32, P(C.c_int16),
                                      P(C.c_uint32)]),
        "sru_cage_stencils": (C.c_int, [VP, P(C.c_int16), P(C.c_int32)]),
        "sru_cage_view": (C.c_int, [VP, P(C.c_int32), C.c_uint32, P(C.c_int64),
                                    P(C.c_int32)]),
        "sru_cage_order": (C.c_int, [VP, P(C.c_int32), C.c_uint32, P(C.c_uint32)]),
        "sru_cage_edges": (C.c_int, [VP, P(C.c_int32), P(C.c_uint32), P(C.c_uint8),
                                     P(C.c_uint32), P(C.c_uint32)]),
        "sru_cage_patches": (C.c_int, [VP, P(C.c_int16), P(C.c_int64), C.c_uint32,
                                       P(C.c_uint8), P(C.c_uint32), P(PatchTiming)]),
    }
    for name, (res, args) in sig.items():
        f = getattr(lib, name)
        f.restype = res
        f.argtypes = args
    _DONE.add(id(lib))
    return lib


def _ptr(arr: np.ndarray, ctype):
    return arr.ctypes.data_as(C.POINTER(ctype))


def _arr(x, dtype, shape=None) -> np.ndarray:
    a = np.ascontiguousarray(np.asarray(x), dtype=dtype)
    if shape is not None:
        a = a.reshape(shape)
    return a


class Cage:
    """`sru_cage_t` 的包装；用完调 `close()`（或用 with），回收线程池。"""

    def __init__(self, asset: "_rt.Asset", threads: int = 0) -> None:
        self.lib = _bind(asset.lib)
        self._asset = asset                 # 持有资产，保证它比句柄活得久
        self._h = C.c_void_p()
        _rt._check(self.lib, self.lib.sru_cage_create(asset.handle, int(threads),
                                                      C.byref(self._h)), "建 sru_cage")
        i = CageInfo()
        _rt._check(self.lib, self.lib.sru_cage_get_info(self._h, C.byref(i)), "sru_cage 信息")
        self.info = {n: int(getattr(i, n)) for n, _ in CageInfo._fields_}
        self.last_timing: dict = {}

    def close(self) -> None:
        if self._h:
            self.lib.sru_cage_free(self._h)
            self._h = C.c_void_p()

    def __enter__(self) -> "Cage":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:          # pragma: no cover - 析构时机由解释器决定
        try:
            self.close()
        except Exception:
            pass

    @property
    def V(self) -> int:
        return self.info["num_ctrl"]

    @property
    def P(self) -> int:
        return self.info["num_patches"]

    def update(self, weights_q16, rot_q14, trans_q20, return_saturated: bool = False):
        """控制点更新 -> (V,3) int16（可选同时返回饱和计数）。"""
        w = _arr(weights_q16, np.uint32).reshape(-1)
        r = _arr(rot_q14, np.int32).reshape(-1)
        t = _arr(trans_q20, np.int32).reshape(-1)
        nb = t.size // 3
        if r.size != nb * 9:
            raise ValueError("rot_q14 与 trans_q20 的骨骼数不一致")
        out = np.zeros((self.V, 3), dtype=np.int16)
        sat = C.c_uint32()
        _rt._check(self.lib, self.lib.sru_cage_update(
            self._h, _ptr(w, C.c_uint32), w.size, _ptr(r, C.c_int32), _ptr(t, C.c_int32), nb,
            _ptr(out, C.c_int16), C.byref(sat)), "控制点更新")
        return (out, int(sat.value)) if return_saturated else out

    def stencils(self, cage_q12) -> np.ndarray:
        """模板展开 -> (P,16,3) int32。"""
        c = _arr(cage_q12, np.int16, (self.V, 3))
        out = np.zeros((self.P, 16, 3), dtype=np.int32)
        _rt._check(self.lib, self.lib.sru_cage_stencils(
            self._h, _ptr(c, C.c_int16), _ptr(out, C.c_int32)), "模板展开")
        return out

    def view(self, ctrl, view_q) -> np.ndarray:
        """视图变换：(n,3) int32 -> (n,3) int32。"""
        x = _arr(ctrl, np.int32).reshape(-1, 3)
        v = _arr(view_q, np.int64, (16,))
        out = np.zeros_like(x)
        _rt._check(self.lib, self.lib.sru_cage_view(
            self._h, _ptr(x, C.c_int32), x.shape[0], _ptr(v, C.c_int64),
            _ptr(out, C.c_int32)), "视图变换")
        return out

    def order(self, ctrl_view, buckets: int = 64) -> np.ndarray:
        x = _arr(ctrl_view, np.int32, (self.P, 16, 3))
        out = np.zeros(self.P, dtype=np.uint32)
        _rt._check(self.lib, self.lib.sru_cage_order(
            self._h, _ptr(x, C.c_int32), int(buckets), _ptr(out, C.c_uint32)), "提交顺序")
        return out.astype(np.int64)

    def edges(self, ctrl_view) -> dict:
        """邻接表，键与 `stitch_stream.edge_table` 相同。"""
        x = _arr(ctrl_view, np.int32, (self.P, 16, 3))
        eid = np.zeros((self.P, 4), dtype=np.uint32)
        flip = np.zeros(self.P, dtype=np.uint8)
        cnt = np.zeros(max(self.P * 4, 1), dtype=np.uint32)
        n = C.c_uint32()
        _rt._check(self.lib, self.lib.sru_cage_edges(
            self._h, _ptr(x, C.c_int32), _ptr(eid, C.c_uint32), _ptr(flip, C.c_uint8),
            _ptr(cnt, C.c_uint32), C.byref(n)), "邻接表")
        bits = ((flip[:, None] >> np.arange(4, dtype=np.uint8)) & 1).astype(bool)
        return {"edge_id": eid.astype(np.int64), "edge_flip": bits,
                "edge_count": cnt[:int(n.value)].astype(np.int64)}

    def patches(self, cage_q12, view_q, buckets: int = 64, out=None):
        """整条整数段 -> 根面片表字节（P × 256）；`last_timing` 记各段秒数。

        给了 `out`（uint8 数组，至少 P × 256）就直接写进去并返回片数，不复制。
        """
        c = _arr(cage_q12, np.int16, (self.V, 3))
        v = _arr(view_q, np.int64, (16,))
        buf = out if out is not None else np.zeros(self.P * 256, dtype=np.uint8)
        n = C.c_uint32()
        tm = PatchTiming()
        _rt._check(self.lib, self.lib.sru_cage_patches(
            self._h, _ptr(c, C.c_int16), _ptr(v, C.c_int64), int(buckets),
            _ptr(buf, C.c_uint8), C.byref(n), C.byref(tm)), "根面片表")
        self.last_timing = {k: float(getattr(tm, k)) for k, _ in PatchTiming._fields_}
        if out is not None:
            return int(n.value)
        return buf[:int(n.value) * 256].tobytes()
