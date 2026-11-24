#!/usr/bin/env python
"""外壳 PCIe 端口单元 `sru_shell_port` 的仿真用例登记。

测试平台 `rtl/tb/shell/tb_shell_port.sv` 是自检式的：它不读向量文件，自己
产生主机内存图案、比较 DDR / 主机内存 / 图案校验器的结果，全部通过才打印
`TB_DONE`。所以这里的 `export` 不导出任何流，仿真入口只负责编译、运行、看
`TB_DONE` 和退出码。

10 个测试各登记一个顶层（`shell_port_<名字>`），`shell_port_all` 一次跑全部
10 项。跑法：

    python -m tools.rtl_sim shell_port_all       --seed 1 --bp 50
    python -m tools.rtl_sim shell_port_contract  --seed 1 --bp 50
    python -m tools.rtl_sim shell_port_h2d_a     --seed 1 --bp 50

完整的 10 项 × 种子 1 / 7 / 23 矩阵是手工跑的，数字见 docs/board.md 3.4 节。
"""

from __future__ import annotations

from tools.rtl.cases import CASES, Case

SOURCES = [
    "rtl/src/shell/sru_dma_pkg.sv",
    "rtl/src/shell/sru_dma_engine.sv",
    "rtl/src/shell/sru_dma_pattern.sv",
    "rtl/src/shell/sru_dma_ddr.sv",
    "rtl/src/shell/sru_shell_port.sv",
    "rtl/tb/shell/tb_shell_port.sv",
]


def _no_vectors(params: dict):
    """自检式测试平台：没有输入 / 期望流。"""
    return [], []


_TOPS = {
    "shell_port_all": "tb_shell_port_all",
    "shell_port_contract": "tb_shell_port_contract",
    "shell_port_h2d_a": "tb_shell_port_h2d_a",
    "shell_port_ddr_loop": "tb_shell_port_ddr_loop",
    "shell_port_chunk_wrap": "tb_shell_port_chunk_wrap",
    "shell_port_unaligned": "tb_shell_port_unaligned",
    "shell_port_pattern": "tb_shell_port_pattern",
    "shell_port_alt_read": "tb_shell_port_alt_read",
    "shell_port_simult": "tb_shell_port_simult",
    "shell_port_status": "tb_shell_port_status",
    "shell_port_abort": "tb_shell_port_abort",
}

for _name, _top in _TOPS.items():
    CASES[_name] = Case(
        name=_name,
        top=_top,
        sources=list(SOURCES),
        export=_no_vectors,
        default_n=1,
    )
