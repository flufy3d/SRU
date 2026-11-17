"""读资产 -> 金模型渲染参数的统一入口（M2.46）。

资产 0.4.1 起可以带一个可选的共享边位移块（`CHUNK_DISP_EDGE`，见
`docs/spec/draft-shared-edge-displacement.md`）。带这个块时，边界顶点的位移不再恒为 0，
而是读每条笼边共用的一列样本；不带时报文里 `disp_edge=None`，渲染走 0.4.0 的旧模式
（与之前逐位相同）。

所有「读 .sru 再渲染」的入口都用 `render_kwargs(asset, ...)` 组装参数，避免每个脚本
各写一遍 `disp_edge=...`（漏写就会悄悄退回旧模式）。
"""

from __future__ import annotations

from typing import Optional

import numpy as np


def disp_edge_of(asset) -> Optional[dict]:
    """资产里的共享边块；没有（0.4.0 资产）返回 None。"""
    de = getattr(asset, "disp_edge", None)
    return de if de is not None else None


def render_kwargs(asset, disp_map=None, alpha_map=None,
                  normal_after_disp: str = "keep",
                  alpha_threshold: int = 128) -> dict:
    """组装 `golden.render_stencil` 的位移/alpha 参数。

    - 只有给了 `disp_map`（即真的做位移）时才带共享边块：没有位移就没有边界位移，
      `disp_edge` 不起作用，但带着它会多做一遍属主复制（纯开销）；
    - `disp_step_q16` 从资产的 BAKE 块取，调用方不用重复取；
    - 资产没有共享边块时返回的字典里没有 `disp_edge`，行为与 0.4.0 相同。
    """
    kw: dict = {"normal_after_disp": normal_after_disp}
    if disp_map is not None:
        kw["disp_map"] = disp_map
        kw["disp_step_q16"] = np.asarray(asset.bake_disp_step_q16, dtype=np.int64)
        de = disp_edge_of(asset)
        if de is not None:
            kw["disp_edge"] = de
    if alpha_map is not None:
        kw["alpha_map"] = alpha_map
        kw["alpha_threshold"] = int(alpha_threshold)
    return kw
