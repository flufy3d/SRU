# 板级工程

现状、接口与实测数字见 [`docs/board.md`](../docs/board.md)。

| 目录 | 内容 |
|---|---|
| `shell/` | 外壳（静态区）的 Quartus 工程：Platform Designer 脚本 `make_qsys.tcl`、顶层 `sru_shell.sv`；可综合单元在 `rtl/src/shell/` |
| `host/` | 主机工具 `sru_host`：从实验室 `host/` 复制的 C 源码 + SRU 命令 + 模拟后端（2026-11-24 离线测试通过，未上板；见 [`host/README.md`](host/README.md)） |

`shell/` 里从硬件实验室仓库（`../MS-FPGA1768-Hardware-Lab`）复制改写的文件都在文件头注明了来源。

**2026-11-24：`make_qsys.tcl` 与 `sru_shell.sv` 刚写完，还没有运行过 Platform Designer，也没有编译过；它们引用的
`sru_ddr_chan`、`sru_shell_port`、`sru_core_test` 还在做。**

**2026-11-24：主机工具 `board/host/` 已从硬件实验室复制并加上 SRU 命令；模拟后端离线测试通过，没有上板。**
