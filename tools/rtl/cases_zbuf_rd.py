#!/usr/bin/env python
"""z-buffer 随机读口（`sru_zbuf` 的 `rd_*`）的仿真用例。

写入向量完全复用 `tools/rtl/cases_zbuf.py` 的 `zbuf_small` 生成函数
（`_small_samples`、`_in_stream`、`_out_stream`）：NPIX = 64、AW = 6，深度 5 档、
载荷 16 值池、同像素连续段，8 个像素永远不写。期望仍是
`sru.core.zbuffer.run_zbuffer` 的结果（同样先断言它等于每地址 (depth, payload)
字典序最小），只是读出方式换成随机读口：按打乱的顺序把 0..63 全部读一遍，
所以比较用 `mode="sorted"`、键为 `addr`。

跑法：

    python -m tools.rtl_sim zbuf_rd
    python -m tools.rtl_sim zbuf_rd --bp 0
    python -m tools.rtl_sim zbuf_rd --bp 80 --seed 3
"""

from __future__ import annotations

import numpy as np

from tools.rtl.cases import CASES, Case
from tools.rtl.cases_zbuf import (
    NPIX_SMALL,
    _check_order_free,
    _in_stream,
    _out_stream,
    _small_samples,
)

_SOURCE_IN = ("tools.rtl.cases_zbuf._small_samples（与 zbuf_small 相同的随机写入）")
_SOURCE_OUT = ("sru.core.zbuffer.run_zbuffer（全部 64 个地址；随机读口按打乱的顺序"
               "读出，比较时按 addr 排序）")

_SOURCES = [
    "rtl/tb/common/vec_source.sv",
    "rtl/tb/common/vec_sink.sv",
    "rtl/src/fill/sru_zbuf.sv",
    "rtl/tb/fill/tb_zbuf_rd.sv",
]


def _zbuf_rd_export(params: dict):
    from sru.core.zbuffer import run_zbuffer

    n = int(params["n"])
    seed = int(params["seed"])
    addr, depth, payload = _small_samples(n, seed)
    samples = list(zip(addr.tolist(), depth.tolist(),
                       [int(x) for x in payload.tolist()]))
    mem_depth, mem_payload = run_zbuffer(
        samples, NPIX_SMALL, read_latency=2, pipeline_stages=2, forward_depth=4)
    _check_order_free(addr, depth, payload, mem_depth, mem_payload)
    mem_payload_num = np.array([0 if x is None else int(x) for x in mem_payload],
                               dtype=np.uint64)

    empty = sum(1 for d in mem_depth if d == -1)
    print(f"zbuf_rd 向量：{n} 条写入（seed={seed}）；空像素 {empty} 个；"
          f"随机读出全部 {NPIX_SMALL} 个地址", flush=True)

    in_stream = _in_stream(addr, depth, payload, _SOURCE_IN)
    out_stream = _out_stream(mem_depth, mem_payload_num, NPIX_SMALL, _SOURCE_OUT)
    out_stream.mode = "sorted"
    out_stream.key = ["addr"]
    return [in_stream], [out_stream]


CASES["zbuf_rd"] = Case(
    name="zbuf_rd",
    top="tb_zbuf_rd",
    sources=list(_SOURCES),
    export=_zbuf_rd_export,
    default_n=20000,
)
