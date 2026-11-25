# 板级工程

现状、接口与实测数字见 [`docs/board.md`](../docs/board.md)。

| 目录 | 内容 |
|---|---|
| `shell/` | 外壳（静态区）的 Quartus 工程：Platform Designer 脚本 `make_qsys.tcl`、顶层 `sru_shell.sv`；可综合单元在 `rtl/src/shell/` |
| `host/` | 主机工具 `sru_host`：从实验室 `host/` 复制的 C 源码 + SRU 命令 + 模拟后端（2026-11-24 离线测试通过，未上板；见 [`host/README.md`](host/README.md)） |

`shell/` 里从硬件实验室仓库（`../MS-FPGA1768-Hardware-Lab`）复制改写的文件都在文件头注明了来源。

**2026-11-24：`shell/gen_qsys.ps1` 已跑通**（`make_qsys.tcl` → `shell_sys.qsys`、`ip/shell_sys/*.ip`，再生成综合用 HDL，约 1 分钟，0 个错误）；
生成的系统端口名与 `sru_shell.sv` 里的例化逐个一致。**2026-11-25：外壳 + 测试核心平铺编译过六次**（`board\shelluild.ps1 -Stage compile`，约 35 分钟）：
28 988 ALM（7%）、58 块 M20K；EMIF 两个域与 `clk_sru` 域时序通过，PCIe 域还差 0.08 ns（硬核内部路径），
这份 `.sof` 不能上板；PR 区未划。记录见 [`docs/board.md`](../docs/board.md) 3.7 节。

**2026-11-24：主机工具 `board/host/` 已从硬件实验室复制并加上 SRU 命令；模拟后端离线测试通过，没有上板。**
