"""M1.7 微面元实验的历史入口（M1.8 起实现并入 `sru.fill` / `sru.stitch`）。

保留这个模块只是为了让 M1.7 的脚本与测试继续可跑；**新代码请直接用
`sru.fill`（填充）与 `sru.stitch`（缝合）**，这里不再有独立实现，避免两份实现漂移。
`seam_stats()` 是第一次实验里判据有 bug 的历史函数（见 m1_7 结果文档 9.2），
保留原样供复现旧数字，M1.8 的三分口径在脚本里实现。
"""

from __future__ import annotations

from ..fill import (  # noqa: F401
    G_VALUES,
    RULES,
    MicroQuadFrame,
    Prepared,
    _fill_quads,
    _fill_points,
    _ks_from_lengths,
    _resolve,
    density_from_g,
    density_safety,
    prepare,
    render,
    render_prepared,
    seam_stats,
)
from .. import stitch as _stitch


def stitch_prepared(prep: Prepared) -> dict:
    """在 prepare() 的结果上追加接缝缝合三角形（转调 `sru.stitch.build`）。"""
    return _stitch.build(prep)
