"""数组后端选择：默认 numpy；`SRU_BACKEND=cuda`（或 `cupy`）时把大数组运算放到显卡。

约定（重要）：

- **整数语义完全不变。** 本模块只决定「哪个数组库来算」，不改变任何位宽、舍入、
  裁决顺序。搬到 GPU 的运算只用 int64/uint64 的加减乘、按位、比较、
  `floor_divide` 和算术右移——CuPy 与 NumPy 对 int64 的这些语义逐位相同
  （负数整除向下取整、右移是算术右移、int64 溢出同样回绕）。
- **语义不确定的步骤留在 CPU，或逐个验证过再用。** `np.unique`、
  `np.lexsort`、`np.add.at` / `np.minimum.at` 这类的结果取决于实现细节；
  本后端只在 `tests/test_backend_cuda.py` 里做了与 numpy 的逐位对照，
  并且全帧逐位对照覆盖了实际用到的路径（`_resolve` 的 lexsort 与
  `minimum.at` 的最小值散射）。
- **小数组留在 CPU。** GPU 每次内核启动有固定开销，`prepare` 里对每片
  1~4 行的小数组调用有上千次，搬到显卡反而更慢。热点函数用 `pick(n)`
  按元素数挑后端：`n >= SRU_GPU_MIN_ELEMS` 才用 GPU。
- **不随帧变化的大数组只上传一次。** 贴图（`dense_maps` 的位移/颜色）与
  模板表用 `device_const()` 按对象身份缓存，第二帧起不再传输。
- **数据尽量在显卡上连续流过多个阶段。** `fill.render_prepared` 的
  填充 -> 裁决 -> Hi-Z 剔除 -> 打包整条链路只在最后取回一次结果。
- CPU 路径不额外付出代价：默认 `xp is numpy`；热点函数里 CPU 分支
  与不使用本模块时逐条相同。

公共接口：

- `set_backend(which=None)` / `SRU_BACKEND`：切换后端，返回实际生效的名字。
- `is_gpu()`：当前是否是显卡后端。
- `pick(n)` / `pick_arrs(*arrs)`：按元素数挑后端（小数组仍是 numpy）。
- `module_of(a)`：按数组类型挑后端（已有数组在卡上就是 cupy）。
- `device_const(obj, tag, arr)`：不随帧变化的大数组上传一次。
- `asnumpy(a)` / `asarray(a)`：阶段边界搬数据。
- `sync()`：等待显卡完成（计时用）。
"""

from __future__ import annotations

import os

import numpy as np

_BACKENDS = ("cpu", "numpy", "cuda", "cupy", "gpu")

# 活动后端：numpy，或 CuPy 模块。`cp_available()` 为 False 时永远是 numpy。
xp = np
name = "cpu"
cp = None

# 少于这么多元素的数组留在 CPU 算（GPU 启动开销 > 计算收益）。
MIN_ELEMS = int(os.environ.get("SRU_GPU_MIN_ELEMS", "20000"))
# 少于这么多微四边形的填充留在 CPU 算（填充在 GPU 上按 chunk 提交内核，
# 小帧的启动开销远大于计算）。
MIN_QUADS = int(os.environ.get("SRU_GPU_MIN_QUADS", "20000"))

_uploads: dict = {}


def cp_available() -> bool:
    """CuPy 是否可用（装了包 + 有能用的显卡/CUDA 运行时）。"""
    try:
        import cupy  # noqa: F401
    except Exception:
        return False
    try:
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def set_backend(which: str | None = None) -> str:
    """切换后端，返回实际生效的名字（"cpu" 或 "cuda"）。

    which 为 None 时读环境变量 `SRU_BACKEND`（默认 cpu）。要 cuda 但 CuPy 不可用
    时抛 RuntimeError，不静默降级——否则「GPU 结果」会悄悄变成 CPU 结果。
    """
    global xp, name, cp
    want = (which if which is not None else os.environ.get("SRU_BACKEND", "cpu")).lower()
    if want not in _BACKENDS:
        raise ValueError("未知后端 %r（可选 cpu / cuda）" % (which,))
    if want in ("cpu", "numpy"):
        xp = np
        cp = None
        name = "cpu"
        _uploads.clear()
        return name
    if not cp_available():
        raise RuntimeError("请求 cuda 后端，但 CuPy 不可用（未安装或无显卡）")
    import cupy as _cupy
    cp = _cupy
    xp = _cupy
    name = "cuda"
    _uploads.clear()
    return name


def is_gpu() -> bool:
    return cp is not None


def module_of(a) -> object:
    """数组所在的后端模块：cupy 数组 -> cupy，其余 -> numpy。"""
    if cp is not None and isinstance(a, cp.ndarray):
        return cp
    return np


def pick(n) -> object:
    """按元素数挑后端模块：小数组用 numpy，大数组（GPU 时）用 cupy。"""
    if cp is None:
        return np
    try:
        size = int(n)
    except Exception:
        size = 0
    return cp if size >= MIN_ELEMS else np


def pick_arrs(*arrs):
    """按参与运算的数组挑后端；已有数组在显卡上时一律用 cupy。"""
    if cp is None:
        return np
    for a in arrs:
        if isinstance(a, cp.ndarray):
            return cp
    n = 0
    for a in arrs:
        try:
            n = max(n, int(np.size(a)))
        except Exception:
            pass
    return pick(n)


def asnumpy(a):
    """把后端数组取回 numpy（numpy 输入原样返回，不复制）。"""
    if cp is not None and isinstance(a, cp.ndarray):
        return cp.asnumpy(a)
    return a


def asarray(a, dtype=None):
    """当前后端的 asarray（numpy 输入在 GPU 后台上传）。"""
    if cp is None:
        return np.asarray(a, dtype=dtype)
    return cp.asarray(a, dtype=dtype)


def device_const(obj, tag: str, arr):
    """把不随帧变化的大数组上传显卡一次，按 (tag, 对象身份) 缓存。

    缓存持有原数组的强引用，所以 id 不会被复用；对象一换就是新条目。
    返回 GPU 数组（GPU 未启用时原样返回）。
    """
    if cp is None:
        return arr
    key = (tag, id(arr))
    ent = _uploads.get(key)
    if ent is not None and ent[0] is arr:
        return ent[1]
    dev = cp.asarray(arr)
    _uploads[key] = (arr, dev)
    return dev


def clear_cache() -> None:
    _uploads.clear()


def sync() -> None:
    """等待 GPU 完成（计时用）。"""
    if cp is not None:
        cp.cuda.get_current_stream().synchronize()
