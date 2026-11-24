# 板级工程

现状、接口与实测数字见 [`docs/board.md`](../docs/board.md)。

| 目录 | 内容 |
|---|---|
| `shell/` | 外壳（静态区）的 Quartus 工程：Platform Designer 脚本 `make_qsys.tcl`、顶层 `sru_shell.sv`；可综合单元在 `rtl/src/shell/` |
| `host/` | 主机工具（还没有） |

`shell/` 里从硬件实验室仓库（`../MS-FPGA1768-Hardware-Lab`）复制改写的文件都在文件头注明了来源。

**2026-11-24：`make_qsys.tcl` 与 `sru_shell.sv` 刚写完，还没有运行过 Platform Designer，也没有编译过；它们引用的
`sru_ddr_chan`、`sru_shell_port`、`sru_core_test` 还在做。**
