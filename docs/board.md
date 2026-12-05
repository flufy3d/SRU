# 板级工程（外壳、主机工具、上板）

一句话：**M6 全部完成（2026-11-28）。** 外壳 + 2 路渲染核心的比特流 `581e6af` 在板上渲染溟月，整帧与金模型逐位一致
（胸像 40.8 / 全身 35.6 / 脸部 21.1 帧 / 秒，3.10 节）；主机 C 运行时实时跑动画链（3.11–3.12 节）；
面捕 → 板卡 → GDI 窗口端到端连跑 30 分钟（3.13 节）；茶壶与溟月同一份比特流切换（3.14 节）；
真机 iPad 直接驱动（3.15 节）。比特流、主机工具、驱动与资产打包在 GitHub Release（3.16 节）。
下面 3.1–3.9 节是按时间写的过程记录，其中「没有上板」的字样指当时。

相关文档：里程碑见 [计划书](SRU-总体计划书.md)「M6 上板」与已定事项第 36、38、47–50 条；板卡事实见
[hardware-budget](hardware-budget.md) 第 1 节，来源是硬件实验室仓库 `../MS-FPGA1768-Hardware-Lab`（只读参考，
复制的文件在文件头注明来源，不跨仓库引用）；渲染核心的 RTL 见 [rtl](rtl.md)。

## 1. 总体结构

```
主机 ── PCIe #1 Gen3 x8 ── 硬核（Avalon-MM + DMA，256 位，核心时钟 250 MHz）
                              │ BAR0（64 KB）                    │ DMA 读 / 写主端口
              ┌───────────────┴────────────────┐                 │
              │ 身份块、温度、PR 控制器、      │        sru_dma_ddr（256 位突发 ↔ 512 位字）
              │ 外壳寄存器、DMA 引擎寄存器     │                 │ H 口（250 MHz）
              └───────────────┬────────────────┘                 │
                              │ 核心寄存器窗口（clk_sru）   ┌─────┴──────┐  ┌────────────┐
   静态区（外壳）             │                             │sru_ddr_chan│  │sru_ddr_chan│── 两路 EMIF
 ─────────────────────────────┼──────────────────────────── │  上路 A    │  │  下路 B    │   DDR4-2133
   PR 区（persona）           │                             └─────┬──────┘  └─────┬──────┘   266.667 MHz
                        ┌─────┴──────────────────────────────────┴───────────────┴─────┐
                        │ sru_core：寄存器块、根面片送入、sru_gbuf_lanes、sru_shade、  │
                        │ sru_frame_writer、DDR 口适配；只有 clk_sru（150 MHz）一个时钟 │
                        └───────────────────────────────────────────────────────────────┘
```

- **外壳（静态区）**：PCIe 硬核与 DMA 引擎、两路 DDR4 控制器（EMIF）、每路一个 `sru_ddr_chan`（两个主端口跨时钟域后
  仲裁到 EMIF）、PR 控制器、锁相环（100 MHz → `clk_sru` 150 MHz，另出 PR 用的 50 MHz）、身份块与温度。
  每换一次外壳要 JTAG 加载 `.sof`（约 9 分钟）再热重启主机（64 位 BAR 只在开机时分配），所以外壳尽量一次做对。
- **核心（PR 区）**：整个渲染通路。经 PCIe 加载 persona 的 `.rbf`，不用重启。PR 区里没有存储器初值，
  寄存器都靠复位（[rtl](rtl.md) 第 3 节第 2 条）。
- **跨时钟域全部在外壳里**：核心只看到 `clk_sru` 一个时钟，PR 边界上的路径都是 150 MHz 的。
- **主机直接读写 DDR**：装资产映像、送每帧的根面片记录、回读帧缓冲都是主机经 DMA 读写 DDR，不经过核心；
  核心只从 DDR 读输入、往 DDR 写帧。帧回传（M6.0 没做的大块回传）就是这条通路。
- 板卡 flash 里现在是实验室的 05 外壳，本工程不写 flash。

目录：

| 路径 | 内容 |
|---|---|
| `rtl/src/shell/`、`rtl/tb/shell/` | 外壳里自己写的可综合单元与测试平台（走 `python -m tools.rtl_sim`） |
| `rtl/src/top/sru_core.sv` 等 | 核心顶层（PR 区的内容） |
| `board/shell/` | Quartus 工程：`make_qsys.tcl`、顶层、`.qsf`（引脚、PR 区）、`.sdc`、构建脚本 |
| `board/host/` | 主机工具（从实验室 `host/` 复制的 C 源码加 SRU 命令） |

## 2. 外壳 ↔ 核心接口（版本 1）

定了就尽量不改：改接口要重编外壳并走 JTAG 加重启。

### 2.1 时钟与复位

| 信号 | 说明 |
|---|---|
| `clk_sru` | 150 MHz，外壳锁相环由板载 100 MHz（`AP20`）生成 |
| `rst_sru` | 同步高有效；配置后、PR 期间及其后若干微秒、锁相环未锁定、主机写核心复位位时为高 |

### 2.2 寄存器口（BAR0 的核心窗口 `0x1000`–`0x1FFF`，`clk_sru` 域）

| 信号 | 方向（对核心） | 说明 |
|---|---|---|
| `csr_addr[9:0]` | 入 | 字地址（32 位字） |
| `csr_write`、`csr_wdata[31:0]` | 入 | 单拍写 |
| `csr_read` | 入 | 单拍读请求 |
| `csr_rdata[31:0]` | 出 | 读请求的下一拍有效 |
| `core_id[15:0]` | 出 | 核心标识，外壳的 `PERSONA` 寄存器原样给主机 |
| `led[4:0]` | 出 | 板上 LED `[8:4]` |

查找表、材质表这类成块的数据用「地址寄存器 + 数据寄存器」写入，不占大段地址。寄存器表在核心顶层做完后列在本文第 3 节。

### 2.3 DDR 口（每路一个，上路 A、下路 B，都在 `clk_sru` 域）

一个字 512 位（64 字节）。EMIF 的用户字是 576 位（72 位 × 8 拍，ECC 关），只用低 512 位，高 64 位写 0、掩码为 0。
字地址 25 位，每路 2 GiB。

| 信号 | 方向（对核心） | 说明 |
|---|---|---|
| `c_valid`、`c_ready` | 出 / 入 | 命令握手，一条命令一个字（没有突发） |
| `c_write` | 出 | 1 = 写 |
| `c_addr[24:0]` | 出 | 字地址 |
| `c_wdata[511:0]`、`c_be[63:0]` | 出 | 写数据与字节掩码（读命令时忽略） |
| `r_valid`、`r_ready` | 入 / 出 | 读数据握手，**可以反压** |
| `r_data[511:0]` | 入 | 读数据，按读命令被收下的顺序返回 |

约定：

- 同一个口上，先被收下的命令先生效（写后读能读到新值）；两路之间、与主机 DMA 口之间没有顺序保证。
- 读数据可以反压：`sru_ddr_chan` 在发读命令前先给返回 FIFO 留位置，不会丢数据；核心长时间不收会挡住自己后面的读，不影响主机口。
- 主机的 DMA 口与核心口轮转仲裁。主机在核心渲染时读写同一路是允许的，画面是否完整由主机保证（帧缓冲两个槽轮换）。
- 字节掩码依赖 DDR4 的写掩码（实验室的 EMIF 配置 `MEM_DDR4_DM_EN = true`、写 DBI 关）。**实验室只测过全掩码写，部分掩码没上板测过**，
  第一次上板的测试核心要专门测；G-buffer 载荷按像素写（一个字 8 个像素，每次只写 8 个字节）依赖它。

### 2.4 两路 DDR 的用途

| 路 | 内容 | 谁写 | 谁读 |
|---|---|---|---|
| A（上） | 资产映像（面片目录、位移 / 颜色贴图块、边界记录）、每帧的根面片记录、帧缓冲（两个槽） | 主机（映像、面片记录）；核心（帧缓冲） | 核心（映像、面片记录）；主机（帧缓冲） |
| B（下） | G-buffer 载荷（每像素 64 位，各路填充各占一段） | 核心 | 核心 |

各区的基址都是核心寄存器，由主机设置。

## 3. 各部分现状

| 部分 | 状态 |
|---|---|
| `sru_ddr_chan`（外壳，每路 DDR 的两口跨时钟域 + 仲裁） | ✅ 2026-11-24：三个 RTL 单元与四个仿真用例完成，4 用例 × 3 种子 × 3 反压全部通过（仿真，不是板卡）；见 3.2 节 |
| `sru_dma_ddr`（外壳，PCIe 硬核两个 DMA 主端口 ↔ 两路 DDR 的 H 口） | 2026-11-24：桥已完成并对拍（4 用例 × 3 种子 × 3 反压全部通过，仿真，不是板卡）；已接进 `sru_shell_port`；见 3.3 节 |
| `sru_shell_port`（外壳，PCIe 硬核 BAR0 + 两个描述符引擎 + 两路 DDR 端口） | ✅ 2026-11-24：BAR0 寄存器、H2D / D2H 描述符引擎、状态记录写回、图案窗口与两路 DDR 接通；10 项测试 × 3 种子通过（仿真，不是板卡）；见 3.4 节 |
| 外壳 Quartus 工程（Platform Designer 脚本、引脚、PR 区、时序约束） | 2026-11-27：**外壳 + 2 路渲染核心整片平铺编译时序全部通过**（58% ALM、92% RAM 块，3.9 节），PR 区放不下、改平铺；之前：2026-11-25 外壳 + 测试核心平铺编译（不划 PR 区）六次，28 988 ALM（7%）、58 块 M20K；EMIF 两个域与 `clk_sru` 域时序通过，PCIe 域还差 0.08 ns（2 个端点，硬核内部路径）；PR 区未划；见 3.7 节。2026-11-27 起整片比特流已上板（3.10 节） |
| 测试核心（测试图案、DDR 部分掩码、DDR 读延迟直方图） | ✅ 2026-11-24：`sru_core_test` 与突发写适配 `sru_wr_adapt` 完成，7 用例 × 3 种子 × 3 反压共 63 次仿真通过（**仿真，不是板卡实测**）；见 3.5 节 |
| `sru_core`（寄存器块、根面片送入、DDR 口适配、整帧调度、填充 / 着色 / 帧写出） | ✅ 2026-11-25：整帧通路接完，5 个用例 × 3 种子 / 反压组合的帧缓冲 30000 个字逐位一致（**仿真，不是板卡**）；寄存器表见 3.8 节 |
| 主机工具 `board/host/` | ✅ 2026-11-27 起上板实测（3.10 节）；2026-11-28 加运行时库 `sru_rt`、片段回放 `sru_clip`、实时程序 `sru_live`（3.11–3.15 节）；最早的复制与命令见 3.1 节 |
| 4 路顶层布局布线 | 2026-11-26：**2 路 `sru_core` 单独布局时序通过：157.8 MHz、50% ALM、RAM 块 90%**（不含外壳、不划 PR 区，3.9 节）；2026-11-25：`sru_core` 4 路单独布局放得下（70% ALM），但 RAM 块 99.5%、时序约 45 MHz；4 路只比 2 路快 5–16%，改用 2 路（已定事项第 51 条）；见 3.9 节 |

### 3.1 主机工具（2026-11-24）

一句话：`sru_host` 能按 SRU 外壳的寄存器表读写两路 DDR、运行测试核心并检查 800×600 测试帧；
窗口、日志和错误路径都在模拟后端上跑过，**没有在板卡上运行过**。

来源与范围：从硬件实验室 `MS-FPGA1768-Hardware-Lab` 的 `host/`（提交 `3c131eb`）复制
`fpga1768.c`、`core.c`、`profile.c/.h`、`bar_access.h`、`bar_windows.c`、`bar_linux.c`、`tool.h`、
`sha256.c/.h`、`cap_temp.c`、`cap_pr.c`、`cap_dma.c`、`build.ps1`、`Makefile`，以及
`projects/02_pcie_pio/driver/pcie_bar.h`。每个文件头注明了来源和改动。没有复制
`cap_persona.c`、`cap_ddr.c`、`cap_flash.c`、`cap_i2c.c`、`cap_retimer.c`，对应命令已从命令表删除。
新写 `cap_sru.c`、`bar_mock.c`、`profiles/sru_shell.ini`、`README.md` 和 `tests/test_board_host.py`。

可执行文件名 `sru_host.exe`，避免和实验室的 `fpga1768.exe` 混淆。配置 `sru_shell.ini` 的关键点：

- PR 控制器在 `0x2000`（`cap_pr.c` 通过 `regs.pr_*` 查配置，没有写死 `0x0100`）；
- 主机内存块表在 `0x800`（`cap_dma.c` 通过 `regs.dma_chunk_table` 查配置，没有写死 `0x1000`）；
- PR 之后的检查从实验室的 persona 寄存器（`0x0060`）改成 SRU 的 `CORE_STATUS`（`0x304`）；
- CAPS `0x15` 的 DDR4 能力不再对应实验室的 `cap_ddr.c`，而是 `sru status` 和 DDR DMA 命令。

命令：`sru status`、`sru core-reset on|off`、`sru ddr-write`、`sru ddr-read`、`sru ddr-fill`、
`sru ddr-verify`、`sru coretest rw|be|lat|frame`、`sru core-ops`、`sru frame-check`；
`dma info|run|bench` 和 `load-pr` 保留。DDR 传输一次最多 63 × 4 MB（块 0 放状态记录），更大的文件自动分多次。每条命令先检查
`SHELL_ID`、CAPS 与 ID；DDR 命令先看这一路校准成功。

构建与测试（建模机，2026-11-24）：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File board/host/build.ps1          # build\sru_host.exe
powershell -NoProfile -ExecutionPolicy Bypass -File board/host/build.ps1 -Mock    # build\sru_host_mock.exe
.venv/Scripts/python.exe -m pytest tests/test_board_host.py -q                   # 16 passed, 5.30 s
```

`-Wall -Wextra` 下 `cap_sru.c` 没有警告。全量 `python -m pytest -q`（2026-11-24）：746 passed、
58 skipped、113.08 s（180 秒线内）。离线测试用
`bar_mock.c` 模拟 BAR0、两路稀疏 DDR、DMA、PR 控制器和四个核心测试；模拟 DDR 落在
`$SRU_MOCK_DDR`（默认 `tmp/sru_mock_ddr.bin`），因此跨进程的 `ddr-write` → `ddr-read` 能比对。
测试还用 Python `sru/core/framebuf.py::pack_frame` 独立算了一份期望帧，证明 C 的图案与打包和 Python 一致。
注入 `coretest-error` / `coretest-hang` / `d2h-corrupt` 可测返回码非 0 的路径。

没做到 / 风险：没有上板；Linux 后端没有编译、没有测试（且 Linux 没有 DMA 内存分配）；模拟后端的
`STATUS`、直方图和拍数是按规格造的，不是实测。上板第一次最可能出问题的是 PR 控制器 `0x2000` 的地址译码、
PR 后 `CORE_STATUS[15:0]` 是否变成 `0x5401`、DDR 64 字节字与 DMA 32 字节对齐的配合，以及块表对 64
取模的回绕。
### 3.2 `sru_ddr_chan`：两口跨时钟域 + 仲裁（2026-11-24）

一句话：P 口（150 MHz）和 H 口（250 MHz）各经一对异步 FIFO 进 EMIF 域（266.667 MHz），轮转仲裁成一路
EMIF 用户口；读数据不能反压，靠每个口在发读命令前预留返回 FIFO 位置做到不丢；复位按口排空、两口互不影响。
四个仿真用例与全部 36 种种子 / 反压组合通过，**数字来自测试平台的 EMIF 模型，不是板卡实测**。

新增文件：

| 文件 | 内容 |
|---|---|
| `rtl/src/shell/sru_sync_bits.sv` | 两级同步器（格雷码指针、复位、安静状态） |
| `rtl/src/shell/sru_afifo.sv` | 格雷码指针异步 FIFO，寄存器阵列存储（`ramstyle = "logic"`），读侧一级输出寄存器 |
| `rtl/src/shell/sru_ddr_chan.sv` | 本单元：两个命令 FIFO（深 16）、两个返回 FIFO（深 32）、轮转仲裁、顺序 FIFO、读预留、复位排空 |
| `rtl/tb/shell/tb_ddr_chan.sv` | 三个异步时钟、EMIF 模型、命令源、读数据接收端、复位控制；四个顶层 |
| `tools/rtl/cases_ddr_chan.py` | 四个用例的向量与 Python 存储模型（按字节掩码合并、未写字的地址图案） |
| `tests/test_ddr_chan.py` | 存储模型自测、用例登记、向量自洽；仿真测试在 `SRU_RTL_SIM=all` 时跑 |

主持代理验收时的一处修改（2026-11-24）：读预留原来只算「已发给 EMIF 的读 + 返回 FIFO 占用」，没算已装进输出寄存器、
还没被 EMIF 收下的那条；连续两拍各装入一条读时第二条看不到第一条，会比返回 FIFO 的深度多放一条。
这是读代码发现的，现有用例没有走到这个时序（加了「预留不超过深度」的仿真断言后，改之前的 36 次仿真也没有触发）。
已把这一条算进预留并保留断言；改后 36 次仿真全部通过，`ddr_chan_rate` 的拍数不变。
另做破坏实验：主机口的字节掩码高低两半对调，`ddr_chan_random --seed 5 --bp 50` 报不一致、返回 1。

做法（与第 2.3 节接口约定对应）：

- 命令字 `{write, addr[24:0], wdata[511:0], be[63:0]}` 经深度 16 的 `sru_afifo` 进口时钟域；
  两个口的读侧轮转仲裁（2026-11-27 起选口信号 `sel` 是寄存器，见下面「仲裁改成寄存的选口」），被选中的命令先进一级输出寄存器，再由寄存器直接驱动 `e_read / e_write / e_addr /
  e_wdata / e_be`（`e_wdata[575:512] = 0`、`e_be[71:64] = 0`、`e_burst = 1`）。`e_ready` 只进输出寄存器的
  换条使能和 FIFO 读指针的使能。
- 读数据不丢：每个口在 EMIF 域记 `inflight`（已发 EMIF、还没写进返回 FIFO 的读）和返回 FIFO 写侧占用
  `ret_level`（`sru_afifo` 的 `w_level`，含读侧输出寄存器里的字，只会偏大），两者之和小于 RDEPTH 才允许
  再发这个口的读命令；写命令不受限制。一个口的读被挡住只挡它自己的后续命令，不挡另一个口。
- 每条发出的读把口号压进一个深 64 的顺序 FIFO；读数据回来先打一拍，再按队头写进对应口的返回 FIFO。
  读发出 / 返回各打一拍后才进 `inflight` 计数（照硬件实验室 `ddr_port.sv` 的教训）。
- 复位：`p_rst` 同步进 EMIF 域后停止接收新命令（`p_c_ready` 低），命令 FIFO 里已收下的命令照常执行；
  返回 FIFO 在 `p_clk` 域被读空，在途的读数据在 EMIF 域被丢弃；全部排空后 `p_quiet = 1`，`p_rst` 落下且
  quiet 之后才恢复接收，所以不会吐出旧数据。H 口对 `h_rst` 同理。命令 FIFO 写侧的冷复位用 `e_rst`
  同步到口时钟域后的信号，所以端口复位不会丢已收下的命令。

运行命令：

```bash
python -m tools.rtl_sim ddr_chan_random --seed 1 --bp 50
python -m tools.rtl_sim ddr_chan_cross  --seed 1 --bp 50
python -m tools.rtl_sim ddr_chan_rate   --seed 1 --bp 50
python -m tools.rtl_sim ddr_chan_reset  --seed 1 --bp 50
python -m pytest tests/test_ddr_chan.py -q          # 纯 Python；仿真要 SRU_RTL_SIM=all
```

实测（2026-11-24，Questa 2024.1，测试平台的 EMIF 模型）：

- 四个用例 × 种子 1 / 7 / 23 × 反压 0 / 50 / 80，共 36 次，全部退出码 0，期望读数据逐条一致。
  `ddr_chan_random` 每口 4000 条命令（约一半读）、`ddr_chan_cross` 两阶段互读、`ddr_chan_reset` 两个口
  各复位一次（含 33 条被压住不消费的读，返回 FIFO 先填满再复位）。
- `ddr_chan_rate`：EMIF 一直 ready、读数据一直收、命令源一直 valid。P、H 各自 2000 条写再 2000 条读，
  两个口的写、读阶段都是 **1999 拍**（从第一条命令握手到最后一条命令握手；验收线 2100）。三种种子相同，
  因为该用例按要求忽略 `--bp`。

| 种子 | `p_wr_cycles` | `p_rd_cycles` | `h_wr_cycles` | `h_rd_cycles` | `p_rd_lat_min` | `avg` | `max` |
|---|---|---|---|---|---|---|---|
| 1 | 1999 | 1999 | 1999 | 1999 | 16 | 19.98 | 20 |
| 7 | 1999 | 1999 | 1999 | 1999 | 18 | 20.00 | 20 |
| 23 | 1999 | 1999 | 1999 | 1999 | 13 | 19.99 | 20 |

  2026-11-27 仲裁改成寄存的选口之后，`h_rd_cycles` 变为 2026 / 2026 / 2022（种子 1 / 7 / 23），其余各栏不变，见 3.10 节。

  读延迟的单位是 `p_clk` 拍（6.667 ns），从读命令在 P 口握手到对应数据在 `p_r_valid` 上握手；最小值随
  三个时钟的起始相位变。模型的读延迟本身是 8–24 个 `e_clk` 拍（3.75 ns），按序、不重叠；上面的拍数还包含
  两级同步器和返回 FIFO 的几拍。

破坏实验（做完已恢复；都在 `m5/ddr-chan` 分支上跑过）：

| 改动 | 用例 | 结果 |
|---|---|---|
| 读预留判断 `< RDEPTH` 改成 `<= RDEPTH` | `ddr_chan_reset --seed 1 --bp 50` | 抓到：`DDR_CHAN_RET_FULL port=0`，`$fatal`，退出码 2 |
| 顺序 FIFO 两口对调（`ord_mem <= ~o_port`） | `ddr_chan_random --seed 1 --bp 50` | 抓到：`TB_RATE_TS_EMPTY`（数据送到没有在途读的口），退出码 2 |
| `e_be` 高 8 位接错（`{8'd1, o_be}`） | `ddr_chan_random --seed 1 --bp 50` | 抓到：第一拍命令 `TB_EMIF_BE_HIGH addr=0000000`，退出码 2 |
| `p_rst` 时不排空、不过滤返回数据 | `ddr_chan_reset --seed 1 --bp 50` | 抓到：返回 FIFO 停在 32 条、`p_quiet` 不为 1，`TB_RST_TIMEOUT`，退出码 2 |
| 同步器少一级（`q = sync_s0`） | `ddr_chan_random`、`ddr_chan_reset` | **没抓到**，都 PASS：行为级仿真不建模亚稳态，单级和两级采样结果一样 |

第一条一开始没被抓到：随机用例的 `--bp` 同时压低了命令源和读数据接收端，平均速率相同，返回 FIFO 填不满；
后来把复位用例的预复位读加到 33 条（32 条压住不消费、第 33 条触发复位，复位延迟 256 拍再拉高）才把返回
FIFO 填满。这个改动留在用例里，作为读预留的定向压力。

没做到 / 存疑：

- **没有上板，也没有 Quartus 综合、布局布线和时序**（按任务约定不在本分支跑）。EMIF 口由寄存器直驱是照
  硬件实验室的教训写的，266.667 MHz 下实际能不能收敛要等综合报告；`sru_afifo` 读侧 16:1 组合读 + 2:1
  地址选择在 266.667 MHz 下的时序也没有实测。
- 字节掩码只在测试平台的 EMIF 模型里验证。实验室只测过全掩码写，部分掩码（G-buffer 按像素写依赖它）
  仍要第一次上板专门测（第 2.3 节）。
- 返回 FIFO 是 512 位 × 32 × 2、命令 FIFO 是 602 位 × 16 × 2 的寄存器阵列，资源占用没有综合数字。
- `e_rst` 应在配置时和 `p_rst` / `h_rst` 一起拉高：命令 FIFO 写侧的冷复位来自同步后的 `e_rst`；运行中
  单独拉 `e_rst` 会作废复位窗口里刚收下的命令（它本来就清空 EMIF 域）。
- `ddr_chan_rate` 的三组 `--bp` 数字相同，因为它按要求忽略反压；其余三个用例的 `--bp` 生效。

### 3.3 `sru_dma_ddr`：PCIe 硬核 DMA 主端口 ↔ 两路 DDR（2026-11-24）

一句话：把硬核的两个 256 位 DMA 数据主端口（每拍 32 字节）接到两路 DDR 的 H 口（一个字 64 字节）：
写方向把同一突发的低半 / 高半合成全字写、落单的半拍单独写；读方向按覆盖到的字流水发读、
读回后拆成两拍按顺序送给硬核；四个用例 × 三个种子 × 三种反压全部通过，速率用例 4096 拍写用
4095 拍、4096 拍读用 4110 拍（验收线 4200 / 4600）。**数字来自测试平台的硬核与 H 口模型，
不是板卡实测。**

新增文件：

| 文件 | 内容 |
|---|---|
| `rtl/src/shell/sru_dma_ddr.sv` | 本单元：写拍跟踪与半拍合并、写命令缓冲（4 项）、读突发分解、在途读记账 FIFO（16 条）、返回拍缓冲（4 拍）、每路轮转仲裁与输出寄存 |
| `rtl/tb/shell/tb_dma_ddr.sv` | 硬核两个主端口的行为模型（写突发随机空拍、读突发连续发起）、两路 H 口存储模型（掩码写、随机 `c_ready`、4–40 拍随机读延迟）、同步屏障、存储导出、跨路标志检查；四个顶层 |
| `tools/rtl/cases_dma_ddr.py` | 四个用例的突发向量、按字节的存储模型、同步记录的累计期望值 |
| `tests/test_dma_ddr.py` | 存储模型自测、用例登记、向量自洽；仿真测试在 `SRU_RTL_SIM=all` 时跑 |

做法（对应第 2.3 节的端口约定）：

- **写方向**（`rdm_*` → DDR 写）：按 `burstcount` 跟踪突发；每一拍看 `addr[5]`。低半、且不是
  本突发最后一拍就先挂起（`pend`），等同一突发的下一拍（一定是同一个字的高半）合成全字写，
  `c_wdata = {高半, 低半}`、`c_be = {高半 be, 低半 be}`。其余半拍立刻发一条只带半边掩码的写
  （另一半 be 为 0）：从高半开始的第一拍、在低半结束的最后一拍、长度 1 的突发。落单低半拍
  只在「它自己是突发最后一拍」时立刻发，否则等下一拍——不会无限期地等。
- 写命令先进 4 项命令缓冲；`rdm_waitrequest` 是寄存器，规则是「下一拍缓冲占用 >= 3 就挡住」。
  因此被接收的一拍看到占用 <= 2，一定还有位置放它的命令（不丢）；下游一直 ready 时占用在
  0/1 之间，`rdm_waitrequest` 恒低，每拍收一拍、每两拍一条全字写。
- **读方向**（`wrm_*` → DDR → 硬核）：一条读突发最多覆盖 9 个字（16 拍、从高半开始）。分解器
  记住突发起始地址、拍数、起始半；每个覆盖到的字发一条 DDR 读，并压一项记账
  `{路, 先出哪半, 是否两拍}` 进深度 16 的 FIFO。首拍是高半时第一个字只输出高半；末拍落在低半
  时最后一个字只输出低半。读命令流水发出，不等数据回来；`c_*` 的写、读在每路轮转仲裁，输出
  寄存，`c_valid` 不组合依赖 `c_ready`。
- 读数据回来时只看记账 FIFO 的头：头的路是 A 就只在 `a_r_valid` 时拉高 `a_r_ready`，是 B 同理，
  所以 A、B 交替也不会乱序；数据按记账项拆成 1/2 拍推进 4 拍缓冲，`wrm_readdatavalid` 每拍一个、
  严格按硬核命令顺序。硬核一侧不会被下游反压：我们只在缓冲里有数据时给 `readdatavalid`，
  缓冲放不下时压住 H 口的 `r_ready`（H 口本身可以反压）。
- 在途读数 = 记账 FIFO 占用 + 返回拍缓冲里没送完的字；记账满（16 条）或者有一条读突发
  还在分解时拉高 `wrm_waitrequest`。新突发只要求至少一个空位，它的字随空位逐个发出，
  FIFO 不会溢出；这样 16 拍、从高半开始的最坏情况（9 个字）也不会在突发边界上停住。
- 跨路：突发内 `addr[31]` 变了置粘滞的 `err_cross`；这种突发的行为不保证（写按各拍自己的
  地址落盘，读只读首拍所在的路）。随机用例和速率用例都远离 2 GiB 边界，测试平台在最后单独
  发一条 A→B 的 2 拍写突发检查标志置位。

运行命令：

```bash
python -m tools.rtl_sim dma_ddr_write --seed 1 --bp 50
python -m tools.rtl_sim dma_ddr_read  --seed 1 --bp 50
python -m tools.rtl_sim dma_ddr_mixed --seed 1 --bp 50
python -m tools.rtl_sim dma_ddr_rate  --seed 1 --bp 0
python -m pytest tests/test_dma_ddr.py -q          # 纯 Python；仿真要 SRU_RTL_SIM=all
```

实测（2026-11-24，Questa 2024.1，测试平台的硬核与 DDR 模型）：四个用例 × 种子 1 / 7 / 23 ×
反压 0 / 50 / 80，共 36 次，全部退出码 0，期望读数据逐条一致、两路存储导出与模型一致。每个
用例的突发条数和每种的拍数：

| 用例 | 每个种子/反压的内容（seed 1） | 检查 |
|---|---|---|
| `dma_ddr_write` | 3549 个写拍、1940 条写命令；32 条固定边界突发 + 400 条随机突发（含整拍 0 掩码、乱序到达） | 两路被写过的 126 / 136 个字整字比较 |
| `dma_ddr_read` | 先写 2350 个写拍，sync 后 160 条读突发、1280 个读拍（A/B 交替，约 1/8 读未写区域） | 期望读拍逐条比较 + 两路 256 个字 |
| `dma_ddr_mixed` | 先写满读区域，sync 后 120 组写 / 读交错，读 1030 拍；读写地址段不相交 | 期望读拍逐条 + 两路 329 / 339 个字 |
| `dma_ddr_rate` | 256 条 16 拍写突发（4096 拍）+ 256 条 16 拍读突发（4096 拍），下游不反压、读延迟固定 12 拍 | 拍数与拍数上限 |

| 用例 | 种子 | 反压 | `cycles`（整场） | 备注 |
|---|---|---|---|---|
| `dma_ddr_write` | 1 / 7 / 23 | 0 | 4186 / 4268 / 4293 | 写拍数 3549 / 3631 / 3656 |
| `dma_ddr_write` | 1 / 7 / 23 | 50 | 7335 / 7491 / 7490 | 拍间空拍生效 |
| `dma_ddr_write` | 1 / 7 / 23 | 80 | 10433 / 10793 / 10802 | |
| `dma_ddr_read` | 1 / 7 / 23 | 0 | 4583 / 4658 / 4628 | 读拍 1280 / 1396 / 1312 |
| `dma_ddr_read` | 1 / 7 / 23 | 50 | 6822 / 6860 / 6802 | |
| `dma_ddr_read` | 1 / 7 / 23 | 80 | 10270 / 10464 / 10486 | |
| `dma_ddr_mixed` | 1 / 7 / 23 | 0 | 2464 / 2480 / 2374 | 读拍 1030 / 1046 / 962 |
| `dma_ddr_mixed` | 1 / 7 / 23 | 50 | 3753 / 3909 / 3879 | |
| `dma_ddr_mixed` | 1 / 7 / 23 | 80 | 5970 / 6532 / 6449 | |

`dma_ddr_rate` 三个种子、三种 `--bp`（该用例按要求忽略反压）都是：

| 种子 | `wr_beats` | `wr_cycles` | `rd_beats` | `rd_cycles` |
|---|---|---|---|---|
| 1 | 4096 | 4095 | 4096 | 4110 |
| 7 | 4096 | 4095 | 4096 | 4110 |
| 23 | 4096 | 4095 | 4096 | 4110 |

另外单独把读突发改成从高半开始的 16 拍（覆盖 9 个字，单突发最坏情况）跑过，同样是 4096 拍 /
4110 拍；正式用例用低半起（8 个字）。

`wr_cycles` 是从第一个写拍握手到最后一个写拍握手，`rd_cycles` 是从第一个读命令握手到最后一个
`readdatavalid`；验收线 4200 / 4600。读方向稳态是每拍一个 `readdatavalid`（4110 拍里含约
12 拍的第一次读延迟和最后几拍的排空）；写方向 4095 拍说明 `rdm_waitrequest` 在全速时一直为低
（测试平台另有断言：速率用例里一旦 `rdm_write` 和 `rdm_waitrequest` 同时为高就 `$fatal`）。

破坏实验（做完已恢复；都在本分支上跑过）：

| 改动 | 用例 | 结果 |
|---|---|---|
| 落单高半写把 `be` 接到低半（`{32'd0, rdm_byteenable}`） | `dma_ddr_write --n 200 --seed 1 --bp 50` | 抓到：`[mem_a]` / `[mem_b]` 的 `data` 不一致（写到了字的另一半），退出码 1 |
| 低半最后一拍也挂起（`pend` 不清），并去掉同一突发的 `!in_first` 保护 | `dma_ddr_write --n 200 --seed 1 --bp 50` | 抓到：仿真断言 `DMA_DDR_PEND_AT_BURST_END`，`$fatal`，退出码 2 |
| 落单低半拍不发（`merge_push = 0`） | `dma_ddr_write --n 100 --seed 1 --bp 50` | 抓到：`TB_TIMEOUT cycle=5000000 wr_words=504 ... wr_sync=1 rd_sync=1`，退出码 2（写命令数到不了 sync 的期望值） |
| 读返回不按记账 FIFO 的路选择（`rd_port = ~rq_head[2]`） | `dma_ddr_read --n 40 --seed 1 --bp 50` | 抓到：`TB_TIMEOUT cycle=5000000 ... rd_words=84 rdq=16`，退出码 2（两路数据与记账项对不上，最后卡死） |
| 同一个字读两次（`rc_two` 时不前进字地址） | `dma_ddr_read --n 40 --seed 1 --bp 50` | 抓到：`[rd] 不一致 306 条`，退出码 1 |
| 读方向 `addr[5]` 取反（`rc_first_hi` 加非） | `dma_ddr_read --n 40 --seed 1 --bp 50` | 抓到：`[rd] 不一致 400 条`，退出码 1 |

没做到 / 存疑：

- **没有上板，也没有 Quartus 综合、布局布线和时序**（按任务约定不在本分支跑）。写命令缓冲
  （4 × 602 位）、两路仲裁输出寄存（2 × 602 位）、读返回拍缓冲（4 × 257 位）和两路各 16 条
  记账的寄存器阵列在 250 MHz 下能否收敛没有实测。
- 字节掩码只在测试平台的 H 口模型里验证。实验室的 EMIF 只测过全掩码写；本单元会大量使用
  部分掩码（半字写），上板第一次要专门测（与第 2.3 节同一条）。
- 读数据的 `readdatavalid` 允许有空拍（返回拍缓冲暂时空了就停），测试平台的硬核模型接受这种
  流水；真实硬核的写 DMA 数据 FIFO 对这种间隔的容忍度没有在板上确认。返回拍缓冲深 4、记账
  深 16 是为了让连续 16 拍突发稳态达到每拍一个，留的余量没有做参数扫描。
- 跨路突发只置 `err_cross`，数据行为不保证；测试只验证标志置位，没有验证这种突发的存储结果
  （按约定不保证）。
- 本单元的复位必须与 `sru_ddr_chan` 的 `h_rst` 同一个外壳复位：在途读时单独复位本单元，H 口
  返回 FIFO 里还有旧数据，恢复后会按新记账取到旧数据。外壳顶层接线时要保证这一点（3.2 节
  的 `h_rst` 本来就是整个 H 口的复位，`sru_dma_ddr` 和它同源即可）。
- `dma_ddr_read` 的 1/8 未写区域读是故意覆盖「地址图案」路径；随机用例没有覆盖 2 GiB 边界附近
  的正常突发（只有最后那条跨路检查碰边界）。

### 3.4 外壳寄存器（BAR0 `0x0000`–`0x0FFF`）与 `sru_shell_port`（2026-11-24）

一句话：把硬件实验室 `07_dma` 的 DMA 引擎（描述符切分、状态记录、图案发生 / 校验、BAR0 寄存器）搬进 SRU，
数据端从片上 4 MB RAM 换成 `sru_dma_ddr` 的两路 DDR H 口，FPGA 地址 `addr[32] = 1` 仍是图案窗口、
`addr[32] = 0` 进 DDR（`addr[31]` 选路）；10 个自检测试 × 种子 1 / 7 / 23 全部通过。
**数字来自 Questa 2024.1 的行为级仿真，不是板卡实测；也没有跑 Quartus 综合、布局布线和时序。**

新增 / 复制的文件（复制文件头都写了来源仓库、路径、日期 2026-11-24、对方提交 `3c131eb` 和
「硬件实验室 2026-11-20 板卡实测通过」）：

| 文件 | 内容 | 相对实验室原文的改动 |
|---|---|---|
| `rtl/src/shell/sru_dma_pkg.sv` | 常量与图案函数 `pat_dw` / `pat_beat` | 包名 `dma_pkg` → `sru_dma_pkg`；加文件头。其余逐行相同 |
| `rtl/src/shell/sru_dma_engine.sv` | `sru_dma_dir`（描述符引擎）、`sru_dma_txs_writer`（状态记录） | 模块名加 `sru_` 前缀、包名改 `sru_dma_pkg`；加文件头。其余逐行相同（只差原文 `default_nettype none` 后的一行空行） |
| `rtl/src/shell/sru_dma_pattern.sv` | `sru_dma_checker`（图案校验器）+ `sru_dma_pattern`（图案读突发源） | 校验器从 `dma_beats.sv` 复制，模块名、包名改；图案发生部分原来内嵌在 `dma_port.sv` 里与 RAM 读延迟对齐，这里去掉 RAM 延迟和 RAM / 图案二选一，包成 `start` / `burstcount` 驱动的突发源。加文件头 |
| `rtl/src/shell/sru_shell_port.sv` | BAR0 寄存器、两个引擎、TXS 写回、写方向分路、读方向按命令顺序合并、`sru_dma_ddr` 例化 | 以 `dma_port.sv` 为底改写（去 RAM、地址表、寄存器表、状态输入 / 输出、块表挪到 0x800），见文件头 |
| `rtl/tb/shell/tb_shell_port.sv` | 硬核模型（readyLatency 3 描述符口、6 深 FIFO、乱序读 DMA、流水写 DMA、随机 TX 从端口、稀疏主机内存 + 64 个分散 4 MB 块）+ 两路 H 口存储模型 + 10 个自检测试 | 以实验室 `sim/tb_dma.sv` 为底改写，见文件头；随机数改成按 `+seed` 播种的 xorshift，三个种子可复现 |
| `tools/rtl/cases_shell_port.py` | 11 个仿真用例（`shell_port_all` + 10 个单项） | 新写；自检式平台不导出向量，入口只看 `TB_DONE` 与退出码 |
| `tests/test_shell_port.py` | 用例登记、复制文件头、顶层存在性；`SRU_RTL_SIM=all` 时跑一次 `shell_port_all` | 新写 |

BAR0 寄存器表（字节偏移；32 位；未列出的地址读 0、写忽略）：

| 偏移 | 名称 | 读写 | 说明 |
|---|---|---|---|
| `0x000` | `SHELL_ID` | RO | `0x53525501`（参数，默认此值） |
| `0x004` | `CAPS` | RO | `0x00000015`（位 0 DDR4、位 2 PR、位 4 DMA；参数，默认此值） |
| `0x008` | `CAPS2` | RO | `0` |
| `0x00C` | `PORT_INDEX` | RO | `0`（参数，默认 0） |
| `0x010` | `SCRATCH` | RW | 复位 0 |
| `0x030` | `COUNTER` | RO | 核心时钟周期计数 `[31:0]` |
| `0x040` | `ID` | RO | `0x50434945`（Windows 驱动检查） |
| `0x050` | `TEMP` | RO | 输入 `temp_word` |
| `0x060` | `VERSION` | RO | `0x53520001` |
| `0x064` | `CLK_HZ` | RO | `250000000` |
| `0x068` | `RAM_BYTES` | RO | `0`（片上 4 MB RAM 已去掉） |
| `0x06C` | `CHUNK_SHIFT` | RO | `22`（4 MB 块） |
| `0x070` | `CHUNK_COUNT` | RO | `64` |
| `0x074` | `TIME_LO` | RO | 周期计数 `[31:0]`；读它同时锁存 `TIME_HI` |
| `0x078` | `TIME_HI` | RO | `[63:32]`，由 `TIME_LO` 读锁存 |
| `0x080` | `CTRL` | WO | `[0]` 启动 H2D、`[1]` 启动 D2H（同一次写 = 同时启动）、`[4]` 中止两个方向、`[8]` 清校验器（H2D 启动也清） |
| `0x084` | `STATUS` | RO | `[0]` H2D busy、`[1]` D2H busy、`[2]`/`[3]` done、`[4]`/`[5]` aborted |
| `0x088` | `PAT_SEED` | RW | 图案种子，复位 0 |
| `0x08C` | `PAT_BASE_HI` | RO | `1`（图案窗口 `0x1_0000_0000`） |
| `0x100` | H2D 块 | | 偏移见下面的方向块表 |
| `0x180` | D2H 块 | | 同上 |
| `0x200` | 校验器 `ERR_COUNT` | RO | 坏 dword 数（饱和） |
| `0x204` / `0x208` | `ERR_ADDR` LO / HI | RO | 第一个坏 dword 的字节地址 |
| `0x20C` | `ERR_EXP` | RO | 期望值 |
| `0x210` | `ERR_GOT` | RO | 实际值 |
| `0x214` / `0x218` | `BEATS` LO / HI | RO | 校验过的 256 位拍数 |
| `0x300` | `DDR_STATUS` | RO | 输入 `ddr_status` |
| `0x304` | `CORE_STATUS` | RO | 输入 `core_status` |
| `0x308` | `CORE_CTRL` | RW | 输出 `core_ctrl`，复位 0 |
| `0x310` | `DMA_WR_WORDS` | RO | `sru_dma_ddr` 的 `st_wr_words`（发给 DDR 的写命令数） |
| `0x314` | `DMA_RD_WORDS` | RO | `st_rd_words`（发给 DDR 的读命令数） |
| `0x318` | `DMA_ERR` | RO | 位 0 = `err_cross`（粘滞，复位清零） |
| `0x800 + 8*i` | 主机内存块表第 i 项（0–63） | WO | 先写低 32 位（`+0`），写高 32 位（`+4`）时提交；原来在 `0x1000` |

方向块（H2D `0x100`、D2H `0x180`，块内偏移）：

| 偏移 | 名称 | 读写 | 说明 |
|---|---|---|---|
| `+0x00` / `+0x04` | `FPGA_LO` / `FPGA_HI` | RW | FPGA（Avalon）起始地址 |
| `+0x08` | `LENGTH` | RW | 每遍字节数，32 的倍数 |
| `+0x0C` | `CHUNK0` | RW | `[5:0]` 第一个块表项；第 `off` 字节在块 `(CHUNK0 + off / 4 MB) mod 64` |
| `+0x10` | `DESC_SHIFT` | RW | log2 描述符字节数，8–19（复位 19 = 512 KB） |
| `+0x14` | `LOOPS` | RW | `[15:0]` 遍数（复位 1） |
| `+0x18` | `MAX_OUT` | RW | `[7:0]` 在途描述符 1–64（复位 64） |
| `+0x1C` | `SEQ` | RW | 写进状态记录 DW0 |
| `+0x20` / `+0x24` | `STAT_LO` / `STAT_HI` | RW | 16 字节状态记录的主机总线地址（0 = 不写） |
| `+0x40` / `+0x44` / `+0x48` | `DESC_ISSUED` / `DESC_DONE` / `DESC_ERR` | RO | 描述符计数 |
| `+0x4C` | `STATE` | RO | `[0]` busy、`[1]` done、`[2]` aborted |
| `+0x50` … `+0x7C` | `T_FIRST`、`T_LAST`、`D_FIRST`、`D_LAST`、`BEATS`、`CYCLES` | RO | 各 64 位（LO、HI） |

做法：

- **写方向**（`rdm_*` → DDR 或图案）：硬核只在突发的第一拍给地址与 `burstcount`，本单元自己记住
  起始地址和拍数，逐拍按 `addr[32]` 分路。`addr[32] = 1` 的拍送 `sru_dma_checker`，永不落 DDR；
  `addr[32] = 0` 的拍送 `sru_dma_ddr`，并且每个连续段按 sru_dma_ddr 的一个独立突发发
  （`burstcount` = 这一段剩下的拍数）。同一个硬核突发跨 `addr[32]` 时会被拆开，当前主机工具不会产生
  这种突发，也没有专项用例。
- **读方向**（`wrm_*` → 图案或 DDR → 硬核）：一个读突发整个落在一侧（主机工具保证），两个来源
  按突发串行：上一串的 `readdatavalid` 全部送完才接受下一串，所以图案与 DDR 交替时也不会串数据。
  图案串由 `sru_dma_pattern` 按地址即时产生；DDR 串交给 `sru_dma_ddr`，它按记账 FIFO 保证 A/B
  两路以及多条读命令的返回顺序。
- **块表**：`0x800`–`0x9FF`，写低 32 位暂存、写高 32 位提交并同时打进两个引擎的 64 项表。
- **去掉的部分**：`dma_ram`、RAM 读延迟对齐、`dma_wr_beats` / `dma_rd_beats` 的 RAM 数据通路；
  `RAM_BYTES` 读 0。描述符引擎、TXS 状态写回、图案校验器的逻辑没有改。

运行命令：

```bash
python -m tools.rtl_sim shell_port_all        --seed 1 --bp 50
python -m tools.rtl_sim shell_port_h2d_a      --seed 1 --bp 50
python -m tools.rtl_sim shell_port_contract   --seed 1 --bp 50
python -m pytest tests/test_shell_port.py -q                    # 纯 Python；仿真要 SRU_RTL_SIM=all
SRU_RTL_SIM=all python -m pytest tests/test_shell_port.py -q    # 额外跑一次 shell_port_all
```

`shell_port_<名字>` 只跑一项：`contract`、`h2d_a`、`ddr_loop`、`chunk_wrap`、`unaligned`、
`pattern`、`alt_read`、`simult`、`status`、`abort`；`shell_port_all` 跑全部 10 项。

实测（2026-11-24，Questa 2024.1，行为级模型；**仿真，不是板卡实测**）：

10 项 × 种子 1 / 7 / 23（`shell_port_all` 各跑一次，bp = 50）全部通过，退出码 0。表里是该测试
自己的核心时钟拍数（`total_cycle` 在每项开始前取差，不含项间复位 / 块表重写）：

| 测试 | 内容 | 种子 1 | 种子 7 | 种子 23 |
|---|---|---|---|---|
| `contract` | 契约寄存器、`CORE_CTRL` 读写、块表写入生效、`DMA_ERR` 复位 0 | 121 | 121 | 121 |
| `h2d_ddr_a` | H2D 到 A 路 64 KB，4 KB 描述符、3 个在途；A 存储逐字节一致、范围外未写 | 2796 | 2796 | 2796 |
| `ddr_loopback_b` | H2D 到 B 路 64 KB，再 D2H 回主机另一段；逐字节相同 | 14330 | 14330 | 14330 |
| `chunk_wrap` | 4 MB + 64 KB，从块 63 开始回绕到块 0，目标是 DDR | 166543 | 166793 | 166543 |
| `unaligned` | 起始地址与长度都是 32 的奇数倍（96 字节），首尾半字只改该改的 32 字节 | 293 | 293 | 293 |
| `pattern` | 图案 H2D 校验、改一个 dword 后的计数 / 地址 / 期望 / 实际、D2H 图案 | 7893 | 7893 | 7893 |
| `alt_read` | 图案 D2H 与 DDR D2H 前后紧接；再直接发 4 条图案 / DDR 交替读突发 | 1451 | 1481 | 1489 |
| `simultaneous` | 一次 `CTRL = 0x3` 同时启动 H2D（A）与 D2H（B） | 13868 | 14368 | 13868 |
| `status_record` | 状态记录 DW0–DW3；`STAT = 0` 时不写记录、TXS 不动 | 1009 | 997 | 1000 |
| `abort` | `CTRL[4]` 中止后状态正确、排空后新传输完成、`DMA_ERR` 跨路置位并粘滞 | 83294 | 83815 | 83391 |

整场拍数（含项间复位 / 块表重写）：种子 1 = 297 335，种子 7 = 298 624，种子 23 = 297 461。
单项用例在种子 1 下也各跑过一次，10 次全部退出码 0。另外 `shell_port_all --seed 1 --bp 80`
（更强的随机反压）也通过，10 项整场 620 971 拍。

破坏实验（做完已恢复；都在本分支上跑过）：

| 改动 | 用例 | 结果 |
|---|---|---|
| 写方向窗口判断取反（`iw_pattern = ~iw_cur33[32]`） | `shell_port_h2d_a --seed 1 --bp 50` | 抓到：`[h2d_ddr_a] H2D DDR A: 1024 / 1024 words differ`、`written words 0`、`DMA_WR_WORDS 0`，退出码 2 |
| 块表偏移仍按 `0x1000`（译码改到 0x400，测试仍写 0x800） | `shell_port_h2d_a --seed 1 --bp 50` | 抓到：`1024 / 1024 words differ`（块表没写进去），退出码 2 |
| A / B 两路在 `sru_dma_ddr` 例化处对调 | `shell_port_ddr_loop --seed 1 --bp 50` | 抓到：`[ddr_loopback_b] H2D DDR B: 1024 / 1024 words differ`，退出码 2 |
| 图案 / DDR 读数据二选一弄反 | `shell_port_alt_read --seed 1 --bp 50` | 抓到：DDR D2H 1024 / 1024 dword 不一致、图案 D2H 64 个字不一致、手动交替读 16 拍全错，退出码 2 |
| `DMA_ERR` 不粘滞（`err_cross <= accept_beat && in_cross`） | `shell_port_abort --seed 1 --bp 50` | 抓到：三条 `DMA_ERR` 检查全失败（跨路后读 0、再读仍 0），退出码 2 |

没做到 / 存疑：

- **没有上板，也没有 Quartus 综合、布局布线和时序**（按任务约定不在本分支跑）。250 MHz 下最可疑的
  路径是写方向连续段扫描（15 次 33 位加法）、读方向图案 / DDR 二选一和 BAR0 的读多路选择；
  两个引擎各带 64 × 64 位的块表寄存器，资源占用没有数字。
- **读方向按突发串行**：图案与 DDR 交替的突发顺序正确，但一条传输里每隔一个突发就换来源时，
  `sru_dma_ddr` 的读命令流水会被上一串的返回数据挡住，吞吐会下降；当前主机工具不产生这种传输，
  也没有吞吐用例。
- **写突发跨 `addr[32]`** 会被拆成两段，没有专项用例覆盖；正常主机工具不会产生。
- **部分字节掩码**只在 `sru_dma_ddr` 的 H 口模型里验证过（另有它的用例）；外壳这层只测了
  高半 / 低半 / 全字三种掩码，随机逐字节掩码没有专项用例。
- **`DMA_ERR` 只测了写方向的跨路突发**；读方向的 `rb_cross` 只由 `sru_dma_ddr` 自己的用例覆盖，
  本外壳的 10 项测试没有单独制造读跨路。
- 图案窗口的读数据由 `sru_dma_pattern` 直接产生，没有 RAM 延迟对齐；上板后它与 `sru_dma_ddr`
  读返回的实际延迟差多少没有测，串行化保证顺序但不保证两个来源的吞吐相同。
- 实验室的主机工具（`board/host/`）还没有按这张表改动块表偏移（配置里已是 `0x800`）并上板跑；
  本单元的测试平台是自检式的，不经过主机工具。

### 3.5 测试核心 `sru_core_test` 与突发写适配 `sru_wr_adapt`（2026-11-24）

一句话：第一次上板用的测试核心在仿真里完成——两路 DDR 的顺序写读、部分字节掩码、读延迟直方图和
800×600 测试图案帧四个测试，加一个把 `sru_frame_writer` 的突发写口变成「一条命令一个字」的适配
单元；7 个用例 × 种子 1 / 7 / 23 × 反压 0 / 50 / 80 共 63 次仿真全部通过。**数字来自 Questa 2024.1
的行为级模型，不是板卡实测；也没有跑 Quartus 综合、布局布线和时序。**

新增文件：

| 文件 | 内容 |
|---|---|
| `rtl/src/shell/sru_wr_adapt.sv` | 突发写适配：上游「命令（起始字地址 + 字数减 1）+ 数据流（512 位、带 `last`）」→ DDR 口一条命令一个字；输出寄存，稳态每拍一个字，`err_len` 粘滞 |
| `rtl/src/top/sru_core_test.sv` | 测试核心（PR 区，单时钟 `clk_sru`）：寄存器块、四个测试、读延迟统计、图案发生、`sru_frame_writer` + `sru_wr_adapt` |
| `sru/board/pattern.py` | 512 位字图案与 800×600 测试图案帧的 Python 版（全整数；主机工具与期望帧共用） |
| `rtl/tb/shell/tb_wr_adapt.sv` | 适配单元的测试平台：两侧随机反压、坏 `last`，下游命令流（地址、数据、掩码）与期望逐条比较 |
| `rtl/tb/top/tb_core_test.sv` | 测试核心的测试平台：两路 DDR 存储模型（按字节掩码写、随机 `c_ready`、5–40 拍按序读返回）、两种故障注入（`+fault_be`、`+fault_bit`）、寄存器口向量驱动、帧缓冲导出 |
| `tools/rtl/cases_core_test.py` | 7 个用例的向量与期望值 |
| `tests/test_board_pattern.py` | 图案自测（手算对照）、12 种掩码与按字节合并、用例登记、向量自洽 |
| `tests/test_core_test.py` | 两个新模块的「没有 `initial` / 没有声明处初值」自查与 7 个仿真用例 |

寄存器表（BAR0 `0x1000` 起，字节偏移；`csr_rdata` 在读请求的下一拍有效；未列出的地址读 0、写忽略）。
主机工具 `board/host/profiles/sru_shell.ini` 的 `[coretest]` 段与这张表一致：

| 偏移 | 名称 | 读写 | 说明 |
|---|---|---|---|
| `0x000` | `ID` | RO | `0x00015401`（高 16 位接口版本 1，低 16 位核心标识 `0x5401`） |
| `0x004` | `CTRL` | WO | [0] 启动（`TEST` 选的测试），[1] 中止（同一次写里中止优先） |
| `0x008` | `TEST` | RW | [2:0] 测试号 1–4，[4] 路（0 = A，1 = B；测试 4 固定 A） |
| `0x00C` | `STATUS` | RO | [0] 忙 [1] 完成 [2] 有错误 [3] 被中止 [4] `err_len`（帧测试） |
| `0x010` | `ADDR` | RW | 起始字地址（25 位） |
| `0x014` | `COUNT` | RW | 字数（测试 1–3；测试 4 忽略） |
| `0x018` | `SEED` | RW | 图案种子 |
| `0x01C` | `GAP` | RW | 测试 3：两次读之间的空拍数（0 = 连续发） |
| `0x020` | `ERR_WORDS` | RO | 出错的字数 |
| `0x024` | `ERR_ADDR` | RO | 第一个出错的字地址 |
| `0x028` | `ERR_INFO` | RO | 测试 2：第一个出错的字用的掩码序号；其余 0 |
| `0x02C` | `WR_CYCLES` | RO | 写阶段拍数（第一条写命令握手到最后一条写命令握手；测试 4 是帧的拍数） |
| `0x030` | `RD_CYCLES` | RO | 读阶段拍数（第一条读命令握手到最后一个数据握手） |
| `0x034` | `WR_WORDS` | RO | 已写的字数 |
| `0x038` | `RD_WORDS` | RO | 已读的字数 |
| `0x03C` | `LAT_MIN` | RO | 测试 3：延迟最小值（拍，复位值 `0xFFFFFFFF`） |
| `0x040` | `LAT_MAX` | RO | 最大值 |
| `0x044` / `0x048` | `LAT_SUM_LO` / `LAT_SUM_HI` | RO | 延迟之和（64 位） |
| `0x04C` | `CLK_HZ` | RO | `150000000` |
| `0x080`–`0x0BC` | `ERR_EXP[0..15]` | RO | 第一个出错的字的期望值（低位在前） |
| `0x0C0`–`0x0FC` | `ERR_GOT[0..15]` | RO | 实际读到的值 |
| `0x100`–`0x1FC` | `LAT_HIST[0..63]` | RO | 测试 3：第 i 项 = 延迟为 i 拍的次数，第 63 项 = 延迟 ≥ 63 拍的次数 |

做法：

- **图案**（`sru/board/pattern.py` 与 RTL 的 `xs32` / `word_pattern` / `pixel_rgb` 逐位对应）：
  字地址 a、种子 s 的第 k 个 32 位字（k = 0 是最低 32 位）是
  `xorshift32(({a[24:0], 4'(k)} ^ s))`，一步 xorshift 的移位 13 / 17 / 5，输入为 0 先换成
  `32'h9E3779B9`。测试图案帧的像素 (x, y)：`R = x[7:0] ^ s[7:0]`、`G = y[7:0] ^ s[15:8]`、
  `B = (x[9:8] << 6) | (y[9:8] << 4) | ((x[4] ^ y[4]) ? 4'hF : 4'h0)`。
- **测试 1（顺序写 + 读回）**：`[ADDR, ADDR+COUNT)` 每个字一条全掩码写命令，数据是
  `pattern.word(a, SEED)`；全部写命令被 DDR 口收下后发读命令，在途的读不超过 16 条，数据按发出
  顺序回来，逐字与同一图案比较。DDR 口保证同一个口上先收下的命令先生效，所以读之前写的字一定
  已经在存储里。写阶段 bp=0 时一拍一条命令（2000 字 1999 拍）。
- **测试 2（部分掩码）**：每个字三步串行——全掩码写图案、用掩码 M 写取反图案、读回；期望按 M
  逐字节合并（M 为 1 的字节取反，其余保留）。M 按字循环取 12 种：8 种单个 8 字节（第 j 个
  8 字节，j = 0..7）、低 32 字节、高 32 字节、全 0、`64'hAAAA_AAAA_AAAA_AAAA`。串行做保证读之前
  同一个口上的两条写都已被收下；第一个错字的掩码序号进 `ERR_INFO`。
- **测试 3（读延迟）**：每个字发一次读（内容不比对）。`GAP > 0` 时上一条数据握手后空 GAP 拍再发
  下一条（同时只有一个在途，测单次往返）；`GAP = 0` 时连续发，在途不超过 16 条（测吞吐）。
  延迟 = 命令握手那一拍到对应数据握手那一拍的拍数；记最小 / 最大 / 64 位和 / 64 项直方图
  （第 i 项是延迟 i 的次数，第 63 项是 ≥63 的次数）。
- **测试 4（测试图案帧）**：核心按行优先一拍一个像素产生 800×600 个像素，最后一个带 `s_last`；
  `sru_frame_writer` 拼成每行 50 个 512 位字，`sru_wr_adapt` 变成 A 路的一条命令一个字。
  `WR_WORDS` = 30000；`WR_CYCLES` = 帧的拍数（第一个像素握手到最后第 30000 个字被 DDR 收下），
  所以它同时是「帧的拍数」和「写阶段的拍数」。
- **中止**：测试 1 中途中止时停止发新命令，已发出的读数据照常收下并丢掉（不记 `RD_WORDS`、
  不置错误），在途读完才回空闲；帧测试中止时内部复位 `sru_frame_writer` / `sru_wr_adapt`，没送出
  的字丢弃。`STATUS[3]` 粘滞到下一次启动；忙的时候写启动位被忽略。
- **`sru_wr_adapt`**：命令收下后从 `wr_cmd_addr` 起逐字加 1，`c_be` 恒全 1；数据只在输出寄存器
  空或这一拍被下游收下时接收（`wr_dat_ready = 寄存器空 || c_ready`），所以稳态每拍一个字。上一串
  的最后一个字还压在输出寄存器里、这一拍正好被收下时就可以收下一条命令，省掉一拍换串。
  `err_len` 在 `wr_dat_last` 早到或缺失时置位并粘滞；串的长度以 `wr_cmd_len` 为准，早到的 `last`
  不提前结束这一串（发出去的字数仍是 `len + 1`）。

运行命令：

```bash
python -m tools.rtl_sim core_test_rw     --seed 1 --bp 50
python -m tools.rtl_sim core_test_be     --seed 1 --bp 50
python -m tools.rtl_sim core_test_lat    --seed 1 --bp 50
python -m tools.rtl_sim core_test_frame  --seed 1 --bp 50
python -m tools.rtl_sim core_test_fault  --seed 1 --bp 50
python -m tools.rtl_sim core_test_abort  --seed 1 --bp 50
python -m tools.rtl_sim wr_adapt_random  --seed 1 --bp 50
python -m pytest tests/test_board_pattern.py -q                 # 纯 Python
SRU_RTL_SIM=all python -m pytest tests/test_core_test.py -q     # 7 个仿真各一次
```

实测（2026-11-24，Questa 2024.1，行为级模型；**仿真，不是板卡实测**）：

63 次仿真全部退出码 0（7 个用例 × 种子 1 / 7 / 23 × 反压 0 / 50 / 80）。下表是整场拍数
（`TB_STAT cycles`，三个种子依次列出）：

| 用例 | bp=0 | bp=50 | bp=80 |
|---|---|---|---|
| `core_test_rw` | 13018 / 13039 / 13054 | 18112 / 18097 / 18250 | 40156 / 40282 / 40846 |
| `core_test_be` | 33991 / 34798 / 34159 | 37513 / 37867 / 37720 | 48529 / 48544 / 49303 |
| `core_test_lat` | 18679 / 18328 / 18571 | 19336 / 19765 / 19174 | 22786 / 22501 / 22786 |
| `core_test_frame` | 1081372 / 1081372 / 1081372 | 1142428 / 1142049 / 1142260 | 1335153 / 1333725 / 1334066 |
| `core_test_fault` | 6887 / 7184 / 7331 | 7931 / 8264 / 8153 | 11474 / 11984 / 11501 |
| `core_test_abort` | 5384 / 5405 / 5420 | 6752 / 6695 / 6731 | 12035 / 12365 / 12464 |
| `wr_adapt_random` | 514 / 506 / 500 | 1079 / 1123 / 1049 | 2770 / 2899 / 2727 |

种子 1 的读写字数与拍数（`TB_WORDS` / `TB_CYC`；测试 4 的两行是两帧，不是两路）：

| 用例（路 / 配置） | bp | `WR_WORDS` | `WR_CYCLES` | `RD_WORDS` | `RD_CYCLES` |
|---|---|---|---|---|---|
| `core_test_rw`（A） | 0 | 2000 | 1999 | 2000 | 4418 |
| `core_test_rw`（B） | 0 | 2000 | 1999 | 2000 | 4426 |
| `core_test_rw`（A） | 50 | 2000 | 4102 | 2000 | 5005 |
| `core_test_rw`（B） | 50 | 2000 | 3920 | 2000 | 4905 |
| `core_test_rw`（A） | 80 | 2000 | 9923 | 2000 | 10344 |
| `core_test_rw`（B） | 80 | 2000 | 9738 | 2000 | 9970 |
| `core_test_be`（A） | 0 | 1200 | 16520 | 600 | 16525 |
| `core_test_be`（B） | 0 | 1200 | 17278 | 600 | 17289 |
| `core_test_be`（A） | 50 | 1200 | 18664 | 600 | 18695 |
| `core_test_be`（B） | 50 | 1200 | 18627 | 600 | 18638 |
| `core_test_lat`（A，GAP=4） | 0 | 0 | 0 | 600 | 16649 |
| `core_test_lat`（B，GAP=0） | 0 | 0 | 0 | 600 | 1317 |
| `core_test_lat`（A，GAP=4） | 50 | 0 | 0 | 600 | 17095 |
| `core_test_lat`（B，GAP=0） | 50 | 0 | 0 | 600 | 1526 |
| `core_test_lat`（A，GAP=4） | 80 | 0 | 0 | 600 | 19203 |
| `core_test_lat`（B，GAP=0） | 80 | 0 | 0 | 600 | 2853 |
| `core_test_frame`（第 1 帧） | 0 | 30000 | 510601 | 0 | 0 |
| `core_test_frame`（第 2 帧） | 0 | 30000 | 510601 | 0 | 0 |
| `core_test_frame`（第 1 帧） | 50 | 30000 | 511267 | 0 | 0 |
| `core_test_frame`（第 2 帧） | 50 | 30000 | 511131 | 0 | 0 |
| `core_test_frame`（第 1 帧） | 80 | 30000 | 516515 | 0 | 0 |
| `core_test_frame`（第 2 帧） | 80 | 30000 | 516478 | 0 | 0 |

读延迟（测试 3，600 次读，种子 1）：

| 配置 | bp | `LAT_MIN` | `LAT_MAX` | 和 | 平均 |
|---|---|---|---|---|---|
| GAP=4（A 路） | 0 | 5 | 40 | 13654 | 22.76 |
| GAP=0（B 路） | 0 | 17 | 40 | 20191 | 33.65 |
| GAP=4（A 路） | 50 | 5 | 40 | 13464 | 22.44 |
| GAP=0（B 路） | 50 | 5 | 40 | 20229 | 33.72 |
| GAP=4（A 路） | 80 | 5 | 40 | 13904 | 23.17 |
| GAP=0（B 路） | 80 | 5 | 40 | 17693 | 29.49 |

- **测试 1**：写 2000 字在 bp=0 时 1999 拍（每拍一条命令）；读 2000 字 4418–4426 拍，
  约 0.45 字 / 拍——瓶颈是模型的 5–40 拍随机延迟与在途 16 条，不是命令通道（bp=0 时
  `c_ready` 恒高）。bp=50 / 80 下写阶段的拍数随 `c_ready` 反压变长，正常。
- **测试 2**：`WR_WORDS` = 1200（每字两条写）、`RD_WORDS` = 600；600 字约 1.65–1.73 万拍
  （bp=0，串行三步），上板跑主机工具默认的 4096 字约 11 万拍。
- **测试 3**：GAP=4 时单次往返 **5–40 拍**，正好是模型给的 5–40 拍，说明测量口径（握手到握手）
  没算错；GAP=0 时 600 次读 1317 拍（bp=0，约 0.46 字 / 拍），单次延迟因为 16 条在途排队变大
  （平均 33.6 拍、最小 17 拍），这就是吞吐与单次延迟的区别。
- **测试 4**：每帧 `WR_WORDS` = 30000、`WR_CYCLES` = 510601 拍（bp=0）。480000 个像素之外多
  30601 拍：`sru_frame_writer` 每凑满 16 个像素要等一个字被收下（30000 拍）+ 600 条行命令。
  这不是适配单元的限制（适配单元稳态每拍收一个字）。
- **`wr_adapt_random`**：种子 1 / 7 / 23 分别 424 / 416 / 410 个字，bp=0 时 514 / 506 / 500 拍。


破坏实验（做完已恢复）：

| 改动 | 用例 | 结果 |
|---|---|---|
| 测试 2 写掩码序号错一位（写入 `mask_of(t2_mi + 1)`，读回期望仍按 `t2_mi`） | `core_test_be --seed 1 --bp 50` | 抓到：`STATUS` 读到 0x6（错误位），`TB_CSR_MISMATCH`，退出码 2 |
| `merge_be` 的掩码判断取反 | `core_test_be --seed 1 --bp 50` | 抓到：同上，退出码 2 |
| 读延迟从 `tc_valid` 拉高时起算（不是命令握手） | `core_test_lat --seed 1 --bp 80` | 抓到：`TB_CHK_LAT_MAX max=66 limit=40`，退出码 2 |
| 直方图饱和项 63 → 62 | `core_test_lat --seed 1 --bp 50` | **没抓到**（延迟最大 40 拍，≥62 的合并项根本没用到），退出码 0 |
| 直方图分箱阈值 63 → 8（第 8 项吸收 ≥8 的全部） | `core_test_lat --seed 1 --bp 50` | 抓到：`TB_CHK_HIST_SUM wsum=4725 sum=13464`，退出码 2 |
| 图案 `y ^ (y >> 17)` → `y ^ (y >> 16)` | `core_test_rw --seed 1 --bp 50` | **没抓到**：写数据与读回期望用 RTL 的同一个函数，改了仍然写读一致；测试 4 用像素式子，不经这个函数。退出码 0 |
| 帧基址 `cfg_base` 接 0 | `core_test_frame --seed 1 --bp 0` | 抓到：`frame` 流逐位不一致，退出码 1 |
| 帧像素 G 的种子字节 `s[15:8]` → `s[23:16]` | `core_test_frame --seed 1 --bp 0` | 抓到：`frame` 流逐位不一致，退出码 1 |
| `sru_wr_adapt` 的 `c_be` 接 0 | `wr_adapt_random --seed 1 --bp 50` | 抓到：`wr` 流 424 条的 `be` 全 0（期望全 1），退出码 1 |


没做到 / 存疑：

- **没有上板，也没有 Quartus 综合、布局布线和时序。** 最可疑的路径是 512 位图案函数（16 路
  xorshift 组合）和寄存器读多路选择（64 项直方图 + 32 个 512 位字）；`lat_hist` 是 64 × 32 位
  寄存器、`ERR_EXP`/`ERR_GOT` 各 512 位，资源占用没有数字。
- **测试平台的读延迟是 5–40 拍的模型**，真实 DDR4 + 两次跨时钟域 + EMIF 的延迟要用这次上板的
  测试核心实测；直方图第 63 项是「≥63 拍」的合并项，如果板上延迟普遍超过 63 拍，只能看到总量、
  看不到具体分布（这是按任务规定的 64 项表）。
- **部分字节掩码只在测试平台的存储模型里验证**（`+fault_be` 模拟板卡不支持掩码时测试 2 会报错）。
  实验室的 EMIF 只测过全掩码写，DDR4 的写掩码是否真的生效要第一次上板回答；G-buffer 按像素写
  依赖它。
- **测试 1/2 的 512 位字图案没有和 Python 版对照**：写数据与读回期望都来自 RTL 的同一个
  `word_pattern`，公式改错时两边一起错、写读仍然一致（破坏实验第 6 条没抓到）。测试 4 的像素
  式子有 Python 对照，所以帧比对能抓到像素式子的改动。要补的话，最省事的是测试 1 结束后把
  A 路存储模型的一段导出、与 `sru/board/pattern.py::word` 逐字比较（这次没做）。
- **测试 4 的期望帧由同一份图案式子的 Python 版生成**，RTL 与 Python 不是独立来源（主机工具
  `board/host/cap_sru.c` 里还有一份独立的 C 实现，但这次仿真没有用它）；三者一致只说明式子抄对了，
  不说明图案本身有物理意义。
- **测试 1 的读吞吐受在途 16 条限制**，在 5–40 拍随机延迟的模型上约 0.45 字 / 拍（2000 字
  `RD_CYCLES` 约 4400 拍）；上板后的真实吞吐取决于 DDR 的实际读延迟和 `sru_ddr_chan` 的返回
  FIFO，核心侧把在途上限做成常数 16，没有按延迟自适应。
- **没有和 `sru_shell_port` 的 BAR0 窗口做整链仿真**：测试核心的寄存器口由测试平台按接口时序
  驱动，主机工具（`sru coretest ...`）只做过模拟后端的离线测试，两者没有在同一次仿真里对接。
- 测试 2 每个字三步串行，600 字约 1.6 万拍（bp=0）；上板跑 4096 字（主机工具默认）大约
  10 万拍，可以接受，但不是吞吐测试。

### 3.6 渲染核心的两个 DDR 输入单元（2026-11-24）

一句话：渲染核心读 DDR 的两块输入在仿真里完成——把突发读口变成「一条命令一个字」的
`sru_rd_adapt`，以及把主机写在 A 路 DDR 的根面片表读出来送进 `s_*` 的 `sru_patch_feed`
（记录格式在 `sru/board/patchrec.py`）。3 个用例 × 种子 1 / 7 / 23 × 反压 0 / 50 / 80
共 27 次仿真全部通过，期望数据与 `last` 逐条一致；**数字来自 Questa 2024.1 的行为级
模型，是仿真，不是板卡实测；也没有跑 Quartus 综合、布局布线和时序。**

新增文件：

| 文件 | 内容 |
|---|---|
| `rtl/src/shell/sru_rd_adapt.sv` | 突发读 → 单字读：一条突发展开成 `len + 1` 条单字读，地址递增；命令不等数据、稳态每拍一条；在途 last FIFO 深 `OUTSTANDING`（默认 32） |
| `rtl/src/top/sru_patch_feed.sv` | 根面片送入：按突发读根面片表，每 4 个字拼一条记录，送 `s_pid / s_eid / s_flip / s_count / s_p`；`busy / done / err` |
| `sru/board/patchrec.py` | 根面片记录的打包 / 解包（整数、numpy 向量化），字节序与 `framebuf` / `ddrimage` 一致 |
| `rtl/tb/shell/tb_ddr_rd_model.sv` | 单字读 DDR 存储模型（512 位、`c_ready` 随机、队列空后 5–40 拍随机延迟、按序、遵守 `r_ready`），两个测试平台共用 |
| `rtl/tb/shell/tb_rd_adapt.sv` | `rd_adapt_random` 的测试平台：命令源、存储模型、随机反压的上游接收端 |
| `rtl/tb/top/tb_patch_feed.sv` | 两个 patch_feed 用例的测试平台：`sru_patch_feed` + `sru_rd_adapt` 串起来，逐帧检查 `done` / `busy` / `err` |
| `tools/rtl/cases_core_io.py` | 3 个用例的向量与期望流 |
| `tests/test_patchrec.py` | 记录格式手算对照、`pack / unpack` 往返、用例登记与向量自洽 |
| `tests/test_core_io.py` | 两个 RTL 文件的「没有 `initial` / 没有声明处赋初值」自查与 3 个仿真用例 |

#### 根面片记录

一帧的根面片表放在 A 路 DDR 的 `base` 字地址起，每片 4 个 512 位字（256 字节），
按提交顺序排：

| 字 | 内容 |
|---|---|
| 0 | `[13:0]` 面片号 pid；`[79:16]` 四条边的边号 eid（槽位 s 在 `[16+16s +: 16]`）；`[83:80]` flip；`[95:84]` 四条边的 count（槽位 s 在 `[84+3s +: 3]`）；其余为 0 |
| 1 | `s_p[511:0]` |
| 2 | `s_p[1023:512]` |
| 3 | `s_p[1535:1024]` |

`s_p` 里控制点的排法与 `sru_gbuf_lanes` 的端口 / `tb_gbuf_pipe` 的 `GP_CTRL` 宏相同：
`p[a][b][c]` 在 `s_p[((a*4+b)*3+c)*32 +: 32]`，是 32 位有符号整数。eid 槽位 0 = u0、
1 = u1、2 = v0、3 = v1，与 `s_eid` 的端口顺序一致。

字节序：一个 512 位字的 bit 0 在第一个字节的最低位（小端），与
`sru/core/framebuf.py::pack_frame` 和 `sru/asset/ddrimage.py` 的映像一致——一个字的
8 个 64 位通道按低到高写出，每个通道 8 字节小端。`patchrec.pack` 直接产出这 256 字节，
主机可以整块 DMA 到 `base << 6`。

#### 两个单元做了什么

- **`sru_rd_adapt`**：上游命令进一个深度 2 的小队列；当前突发的剩余字数单独计数，发完
  就地换下一条，所以突发边界不留空拍，连续的单字突发也能每拍一条。每条单字读压一位
  「是不是这条突发的最后一个字」进 `OUTSTANDING` 深的 FIFO，数据回来按序弹；FIFO 满时
  停发读命令（`c_valid` 为 0），上游的 `rd_cmd_ready` 只受这个 2 深命令队列限制，不等
  数据回完。命令输出与数据输出各一级寄存器，`c_valid` 不组合依赖 `c_ready`，
  `r_ready = 输出寄存器空 || rd_dat_ready`，没有从 `r_valid` 到 `c_valid` 的路径。
- **`sru_patch_feed`**：`start` 时采样 `cfg_base / cfg_count`。一条命令最多 32 个面片
  = 128 个字（`rd_cmd_len = 127`），最后一条读剩下的；一条命令一定覆盖整数个面片，
  所以突发边界也是面片边界。最多提前 2 条命令（上一条的数据还在送就可以发下一条），
  相邻突发之间不用等读延迟。每 4 个字拼一条记录：字 0 拆 pid / eid / flip / count，
  字 1–3 依次进 `s_p` 的低 / 中 / 高 512 位。输出只有一级寄存器，下游不收就压住
  `rd_dat_ready` 反压 DDR 读数据；`s_valid` 是寄存器输出，不组合依赖 `s_ready`。
  稳态下游一直收时每 4 拍一个面片。`done` 单拍：最后一个面片被下游收下之后；`cfg_count = 0`
  时在 `start` 的下一拍给出。`err` 在 `rd_dat_last` 早到或缺失时置位并粘滞。
- **`patchrec`**：`pack(pids, eids, flips, counts, ctrl) -> bytes` 与
  `unpack(bytes) -> (pids, eids, flips, counts, ctrl)`；入参就是
  `cases_gbuf_pipe` / `cases_gbuf_stitch` 那套数组：`eids / counts` 是 `(N, 4)`，
  `ctrl` 是 `(N, 4, 4, 3)`。`unpack` 把 32 位控制点符号扩展到 int64。

运行命令：

```bash
python -m tools.rtl_sim rd_adapt_random   --seed 1 --bp 50
python -m tools.rtl_sim patch_feed_teapot --seed 1 --bp 50
python -m tools.rtl_sim patch_feed_random --seed 1 --bp 50
python -m pytest tests/test_patchrec.py tests/test_core_io.py -q
SRU_RTL_SIM=all python -m pytest tests/test_core_io.py -q     # 3 个仿真各一次
```

实测（2026-11-24，Questa 2024.1，测试平台的存储模型；**仿真，不是板卡实测**）：

3 个用例 × 种子 1 / 7 / 23 × 反压 0 / 50 / 80 共 27 次，全部退出码 0，
期望数据 / `last` / `s_*` 字段逐条一致。

`rd_adapt_random` 的 `TB_STAT`（每个种子 4567 / 4180 / 3822 个字；`cycles` 从第一条读
命令握手到最后一个数据握手）：

| 种子 | `words` | bp=0 | bp=50 | bp=80 |
|---|---|---|---|---|
| 1 | 4567 | **4601** | 9410 | 23672 |
| 7 | 4180 | **4196** | 8668 | 21607 |
| 23 | 3822 | **3831** | 7853 | 19398 |

bp=0 时三组都满足验收线 `cycles ≤ words + 100`（4601 ≤ 4667、4196 ≤ 4280、
3831 ≤ 3922）。命令数 = 字数（`c_cmds`），没有多发或少发。

`patch_feed_*` 的 `TB_STAT cycles` 是整场拍数，含把存储映像装进测试平台的时间
（茶壶 8320 字、随机 7032 字），所以下表另列每帧自己的拍数（`TB_FRAME cycles`，
从 `start` 到 `done`）：

| 用例（种子 1） | 面片数 | 每帧拍数（bp=0 / bp=80） | 整场 `cycles`（bp=0 / bp=50 / bp=80） |
|---|---|---|---|---|
| `patch_feed_teapot`（第 1 帧 / 第 2 帧倒序） | 32 / 32 | 158 / 166 与 678 / 672 | 8659 / 8863 / 9685 |
| `patch_feed_random`（0 / 1 / 31 / 32 / 33 / 100 / 513） | 0 / 1 / 31 / 32 / 33 / 100 / 513 | 2 / 36 / 139 / 172 / 159 / 439 / 2076；bp=80 为 2 / 36 / 759 / 612 / 639 / 2055 / 10319 | 10095 / 12909 / 21494 |

每 4 拍一个面片：513 个面片 2076 拍（4 × 513 = 2052，多出的 24 拍是命令启动、最后
一个面片的输出寄存器和读延迟）；32 个面片 158–172 拍也是同样的常数开销。bp=80 时
读数据被反压，拍数随下游 `s_ready` 变长，正常。

种子 7 / 23 的整场拍数与种子 1 同量级（`rd_adapt_random` 见表；`patch_feed_teapot`
8645–9716、`patch_feed_random` 10054–21494），全部通过。

破坏实验（做完已恢复；都在本分支上跑过）：

| 改动 | 用例 | 结果 |
|---|---|---|
| `sru_rd_adapt` 的 last 记到下一个字（`cur_left == 2`） | `rd_adapt_random --seed 1 --bp 50` | 抓到：`rd` 流大量 `last` 不一致，退出码 1 |
| `sru_rd_adapt` 突发地址不递增（`cur_addr <= cur_addr`） | `rd_adapt_random --seed 1 --bp 50` | 抓到：`rd` 流 `data` 不一致，退出码 1 |
| `sru_patch_feed` 字 1 与字 3 对调 | `patch_feed_teapot --seed 1 --bp 50` | 抓到：`p_a_b_c` 大量不一致，退出码 1 |
| `sru_patch_feed` 的 eid 槽位顺序反了 | `patch_feed_teapot --seed 1 --bp 50` | 抓到：`eid0..3` 不一致，退出码 1 |
| 最后一条突发多 4 个字（`issue_cp = issue_rem + 1`） | `patch_feed_random --seed 1 --bp 0` | 抓到：`TB_ERR frame=1`（`rd_dat_last` 位置不符），退出码 2 |
| `cfg_count = 0` 时不出 `done` | `patch_feed_random --seed 1 --bp 0` | 抓到：`TB_FRAME_TIMEOUT frame=0 count=0 busy=0 done=0`，退出码 2 |

**已知差距：面片的视图变换与深度分桶排序现在由主机做**（主机按排好的顺序写表），
计划书已定事项第 35 条要求这些在 FPGA 上；RTL 的 `sru_depth_sort`、`sru_view_xform`
还没接进整帧通路。`sru_patch_feed` 只按表里的提交顺序送，不重排。

没做到 / 存疑：

- **没有上板，也没有 Quartus 综合、布局布线和时序**（按任务约定不在本分支跑）。
  最可疑的路径是 `sru_patch_feed` 的 1536 位 `s_p` 组装 / 输出寄存器与 512 位读数据
  多路选择、`sru_rd_adapt` 的 32 项 last FIFO 与命令队列；资源占用没有数字。
- **两个单元还没接进 `sru_core`**：`sru_core` 的寄存器块、整帧任务调度还没做，本节的
  测试平台是 `sru_patch_feed` 直接串 `sru_rd_adapt`；`cfg_base / cfg_count` 以后由核心
  寄存器块从主机写进来。
- **主机工具还没有写根面片表的命令**：`board/host/` 现在会把资产映像和帧缓冲 DMA 到
  DDR，但没有 `patchrec.pack` 的 C 版或调用；表格式只在 Python 与 RTL 仿真里验证。
- 测试平台的读延迟模型是「队列空后 5–40 拍随机延迟、之后每拍一个字」，不是每条单字读
  各自独立随机延迟；真实 DDR4 的逐命令延迟分布要用上板的测试核心测（3.5 节）。
- `sru_patch_feed` 的 `start` 在 `busy` 为 1 时被忽略，没有「重启一帧」的语义；`cfg_base`
  与 `cfg_count` 不做范围检查，主机要给合法的表地址与面片数。
- `PATCHES_PER_CMD = 32`、`CMD_AHEAD = 2`、`OUTSTANDING = 32` 只跑过默认值，没有做参数
  扫描；`sru_rd_adapt` 的在途窗口是固定的，读延迟很大时命令流会停、不会自适应。
- 513 个面片的随机用例覆盖了最后一条不满 32 个面片的命令，但没覆盖 `cfg_count` 接近
  16 位上限（65535）的情况。

### 3.7 外壳工程的编译记录（2026-11-24 至 25）

一句话结论：外壳加测试核心的平铺工程（不划 PR 区）能编过，资源 7%，自己写的逻辑在三个时钟域里都收敛；
还剩 PCIe 硬核到 IP 自带输入寄存器的 2 个端点差 0.08 ns，**这份 `.sof` 不能上板**。

运行命令（FPGA 机，一次约 35 分钟）：

```
board\shell\gen_qsys.ps1                  # 由 make_qsys.tcl 生成 Platform Designer 系统，约 1 分钟
board\shell\build.ps1 -Stage compile      # 综合、布局布线、时序分析、生成 .sof
```

报告在 `board/shell/output_files/`（不进仓库）。下表每一行是一次整体编译，时序是各域最差的建立时间裕量（ns，四个工艺角里最差的）。

| 次 | 日期 | 种子 | ALM | M20K | PCIe 域（250 MHz） | EMIF 上 / 下（266.667 MHz） | `clk_sru`（150 MHz） | 这次之前改了什么 |
|---|---|---|---|---|---|---|---|---|
| 1 | 11-24 | 1 | 90 388 | 77 | −3.64 | −1.11 / −1.13 | −1.31 | 第一次编译 |
| 2 | 11-24 | 1 | 28 536 | — | −0.86 | −0.82 / −0.97 | −0.49 | 异步 FIFO 存储体由寄存器改 MLAB；通道单元宽寄存器不接复位；端口单元写分路按突发；测试核心延迟统计分两级 |
| 3 | 11-25 | 1 | 27 849 | 76 | −0.56 | −0.31 / −0.04 | +0.68 | 通道单元读许可寄存；DMA 桥记账队列用寄存器；测试核心读回比对三级流水 |
| 4 | 11-25 | 1 | 28 873 | 60 | −0.12（4 个端点） | +0.19 / +0.19 | +0.74 | 通道单元输出级加暂存级；DMA 桥写命令缓冲用寄存器 |
| 5 | 11-25 | 1 | 28 851 | 60 | −0.45（41 个端点） | +0.19 / −0.07 | +0.71 | DMA 桥记账队头寄存、读空位寄存；端口单元图案起始地址不等 waitrequest |
| 6 | 11-25 | 2 | 28 988 | 58 | −0.08（2 个端点） | +0.18 / +0.14 | +0.70 | 布局种子 2；统计计数增量寄存一拍；通道单元读归属队列用 MLAB |

保持时间、恢复、撤除、最小脉宽在第 3 次起都通过（第 6 次：保持 +0.017，恢复 +0.916，撤除 +0.159 ns）。

说明：

- 第 1 次的 9 万 ALM 是任务书的错：我要求异步 FIFO 的存储体用寄存器阵列，两路通道就占了 6.6 万 ALM。改成 MLAB 之后整个外壳加测试核心不到 3 万。
- 第 5 次比第 4 次差不是改坏了：第 4 次失败的两条自有路径在第 5 次已不在失败列表里，变差的是 PCIe 硬核输出到
  IP 自带输入寄存器（`hip_inf|rx_input_data_reg`）的路径，RTL 改不了，随布局波动。实验室的 05、07 工程都设了
  `SEED 2`（05 的 README 写了原因：默认种子下最紧的路径差零点几纳秒），本工程原先漏了这一行，第 6 次补上。
- 第 6 次剩下的失败端点：`rx_input_data_reg[25]`（−0.081）、`[26]`（−0.056），都在 0 ℃ 慢角；100 ℃ 慢角还有
  描述符引擎里 `dsz → off` 的加法差 0.011 ns（引擎是从实验室 07 工程复制的，那边在同一时钟下通过）。
- 平铺工程不是最终形态。已定事项第 49 条要划大 PR 区，划区之后布局要重来，所以没有继续在平铺工程上扫种子；
  这三处留到划了 PR 区的工程上一起收。
- 没有验证的：PR 区的位置与大小、区里能圈进多少 M20K、核心换成渲染核心之后静态区的时序。

### 3.8 渲染核心 `sru_core`（2026-11-25）

一句话：整帧的渲染核心接完了——寄存器块 + 根面片送入 + `sru_gbuf_lanes` + `sru_shade` +
`sru_frame_writer` + 两个 DDR 口，一帧由「清空 → 从 DDR 读根面片送进前端 → 填充 →
读出 G-buffer → 着色 → 帧写出」自己走完；5 个用例（正式资产胸像前 600 片 1 路 / 4 路、
茶壶整帧 1 路 / 4 路、茶壶前 8 片连续两帧）在三种种子 / 反压组合下帧缓冲 30000 个字
逐位一致，粘滞错误位全 0。**数字来自 Questa 2024.1 的行为级模型，是仿真，不是板卡实测；
也没有跑 Quartus 综合、布局布线和时序。**

新增文件：

| 文件 | 内容 |
|---|---|
| `rtl/src/top/sru_core.sv` | 核心顶层：寄存器块、整帧调度状态机、A 路读写命令合并、根面片读数据的弹性缓冲、各子单元的例化 |
| `rtl/tb/top/tb_core.sv` | 测试平台：两路 512 位存储模型（A 路按 `mem` 流预装）、寄存器口向量驱动、帧缓冲导出、看门狗与「无进展」检查、调试用的 `+dbg` / `+pdbg` / `+wdbg` / `+fdbg` / `+rdbg` / `+acmd` 探针 |
| `tools/rtl/cases_core.py` | 5 个用例的向量（寄存器操作序列、A 路预装内容、期望帧） |
| `sru/board/coreregs.py` | 寄存器表（名字 → 字节偏移、位域）：RTL 的 `R_*`、测试平台与以后的主机工具都从它取 |
| `tests/test_core_regs.py` | 寄存器表自洽、RTL / 测试平台常数与表一致、用例登记、RTL 里没有 `initial` / 声明处初值 |

结构（详见 `sru_core.sv` 文件头）：

```
                      ┌─ sru_patch_feed（根面片表 → s_*）─┐
 A 路：sru_rd_arb(2) ──┤                                   ├─ 弹性 FIFO(32 字) → sru_patch_feed 的读数据
        （轮转）       └─ sru_gbuf_lanes 的贴图读口 ───────┘
         ↓ sru_rd_adapt（突发 → 一条命令一个字）┐
         sru_frame_writer → sru_wr_adapt ──────┴→ 轮转合并（输出寄存）→ a_c_* ；a_r_* 只回 rd_adapt
 B 路：sru_gbuf_lanes 的 gd_* 直连 b_c_*（b_r_ready 恒 1；gd_addr[25] = 1 置粘滞错误位）
 G-buffer 读出 m_*（行优先，m_addr = py*800 + px）→ sru_shade（px/py 由地址除常数 800）
   → sru_frame_writer（cfg_base = FB_BASE）→ sru_wr_adapt → A 路
```

**根面片读数据的弹性缓冲（为什么不是把 `sru_patch_feed` 直接接到仲裁器）。** `sru_rd_arb` 的读数据按命令顺序返回，一个主端口不收数据就会挡住另一个。根面片的消费端是 `sru_gbuf_lanes` 的 `s_ready`，前端在装位移贴图时会关门；如果这时根面片的数据压在队头，前端那次贴图读就拿不到数据，两边互等。第一次跑 `core_upper_n600` 就撞上了：前端吃过 14 个面片后卡死，`sru_rd_arb` 队头是根面片的数据、前端的读命令排在它后面。修法是给根面片一路加一个 32 字的弹性 FIFO，并把 `sru_patch_feed` 的 `PATCHES_PER_CMD` 由 32 改成 2：任何时刻压在一次贴图读前面的根面片数据不超过 `CMD_AHEAD × PATCHES_PER_CMD × 4 + 4` = 2×2×4+4 = 20 字，FIFO 永远能吸收，这个上界只与两个参数有关、与帧长无关。没有改读出、也没有改现有单元。

**帧边界复位。** 启动那一拍把流水线软复位一次（与 `sru_core_test` 的做法相同），`start_clear` 在下一拍，所以清空不会被复位吃掉。只靠 `start_clear` 时第二帧会卡住：缝合单元的边截取记着上一帧已经收到 flush（`flush_seen` 只在复位时清），第二帧不再收顶点。表存储（两组查找表、着色器五张表）不带复位，写完的内容跨帧保留。

一帧的流程（与 `tb_frame_e2e` 相同）：写 `CTRL[0]` 启动 → `start_clear` → 等 `zbuf_busy`
落下 → 启动 `sru_patch_feed` → 它 `done` 后给一拍 `frame_flush` → 等 `idle`（整条通路排空，
含缝合单元的 flush）→ `start_dump` → 读出 + 着色 + 写出 → `frame_done` 且 A 路的写命令
都已被外壳收下 → 置 `STATUS[1]`。帧与帧之间不拉 `rst_sru`、也不重写寄存器与表：流水线在
启动那一拍软复位一次（见上），四个拍数与 A / B 命令计数在启动那一拍重新计，
`sru_gbuf_lanes` 的统计由 `start_clear` 清零。

`core_id = 16'h5301`，`ID = 0x0001_5301`（高 16 位接口版本 1）。

#### 寄存器表

由 `sru/board/coreregs.py::markdown_table()` 生成（字地址 = 字节偏移 / 4；`csr_rdata`
在读请求的下一拍有效；未列出的地址读 0、写忽略）。

| 偏移 | 名称 | 读写 | 说明 |
|---|---|---|---|
| `0x000` | `ID` | RO | 0x0001_5301（高 16 位接口版本 1，低 16 位核心标识） |
| `0x004` | `CTRL` | WO | start[0]；clear_errors[1]；只写；[0] 启动一帧，[1] 清粘滞错误（空闲时把流水线软复位） |
| `0x008` | `STATUS` | RO | busy[0]；done[1]；err_overflow[8]；err_range[9]；err_stitch[10]；err_disp[11]；err_owner[12]；err_count[13]；err_patch_feed[14]；err_gd_range[15]；[0] 忙 [1] 完成（启动时清）[15:8] 粘滞错误位 |
| `0x00C` | `CLK_HZ` | RO | 150000000 |
| `0x010` | `LANES` | RO | 本核心的填充路数（1 / 2 / 4） |
| `0x020` | `CAM_FOCAL` | RW | focal[15:0]；焦距（16 位） |
| `0x024` | `CAM_NEAR16_CTRL` | RW | near16_ctrl[31:0]；near * scale * 16 |
| `0x028` | `CAM_NEAR16` | RW | near16[31:0]；near * 16 |
| `0x02C` | `CAM_WIDTH` | RW | width[11:0]；画面宽 |
| `0x030` | `CAM_HEIGHT` | RW | height[11:0]；画面高 |
| `0x034` | `CFG_G_Q4` | RW | g_q4[7:0]；切分密度参数 |
| `0x038` | `CFG_SWITCH` | RW | bspline[0]；hiz_en[1]；stitch_en[2]；disp_en[3]；owner_en[4]；color_en[5]；开关位 |
| `0x03C` | `CFG_TEX_BASE` | RW | base[24:0]；资产映像的起始字地址 |
| `0x040` | `CFG_DIR_WORDS` | RW | words[24:0]；面片目录表的字数 |
| `0x044` | `CFG_BND_BASE` | RW | base[24:0]；边界记录表的起始字地址 |
| `0x048` | `CFG_GBUF_BASE` | RW | base[24:0]；G-buffer 载荷区（B 路）的起始字地址 |
| `0x04C` | `PATCH_BASE` | RW | base[24:0]；根面片表的起始字地址（A 路） |
| `0x050` | `PATCH_COUNT` | RW | count[15:0]；这一帧的根面片数 |
| `0x054` | `FB_BASE` | RW | base[24:0]；帧缓冲的起始字地址（A 路） |
| `0x060` | `LIGHT_DIR0` | RW | data[31:0]；cfg_light_dir[31:0]：l0x / l0y，各 16 位 Q1.14 |
| `0x064` | `LIGHT_DIR1` | RW | data[31:0]；cfg_light_dir[63:32]：l0z / l1x |
| `0x068` | `LIGHT_DIR2` | RW | data[31:0]；cfg_light_dir[95:64]：l1y / l1z |
| `0x06C` | `LIGHT_DIR3` | RW | data[31:0]；cfg_light_dir[127:96]：l2x / l2y |
| `0x070` | `LIGHT_DIR4` | RW | data[31:0]；cfg_light_dir[143:128]：l2z（只用 [15:0]） |
| `0x074` | `LIGHT_W0` | RW | data[31:0]；cfg_light_w[31:0]：l0r / l0g，各 21 位 Q12 |
| `0x078` | `LIGHT_W1` | RW | data[31:0]；cfg_light_w[63:32]：l0b / l1r（[20:0] / [41:21]） |
| `0x07C` | `LIGHT_W2` | RW | data[31:0]；cfg_light_w[95:64]：l1g / l1b |
| `0x080` | `LIGHT_W3` | RW | data[31:0]；cfg_light_w[127:96]：l2r / l2g |
| `0x084` | `LIGHT_W4` | RW | data[31:0]；cfg_light_w[159:128]：l2b / 空 |
| `0x088` | `LIGHT_W5` | RW | data[31:0]；cfg_light_w[188:160]：[28:0] 有效 |
| `0x08C` | `HEMI_DIR0` | RW | data[31:0]；cfg_hemi_dir[31:0]：hx / hy |
| `0x090` | `HEMI_DIR1` | RW | data[31:0]；cfg_hemi_dir[47:32]：hz（[15:0]） |
| `0x094` | `HEMI_SKY0` | RW | data[31:0]；cfg_hemi_sky[31:0]：r / g |
| `0x098` | `HEMI_SKY1` | RW | data[31:0]；cfg_hemi_sky[62:32]：b（[30:0]） |
| `0x09C` | `HEMI_GROUND0` | RW | data[31:0]；cfg_hemi_ground[31:0]：r / g |
| `0x0A0` | `HEMI_GROUND1` | RW | data[31:0]；cfg_hemi_ground[62:32]：b（[30:0]） |
| `0x0A4` | `SHADE_INV2F` | RW | data[31:0]；round(2^16 / (2*focal))，<= 256 |
| `0x0A8` | `SHADE_W` | RW | data[31:0]；画面宽（像素），800 |
| `0x0AC` | `SHADE_H` | RW | data[31:0]；画面高（像素），600 |
| `0x0B0` | `SHADE_BG` | RW | data[31:0]；背景灰（8 位） |
| `0x0B4` | `SHADE_UNLIT_EYES` | RW | data[31:0]；[0] 眼睛不受光照 |
| `0x0C0` | `TBL_SEL` | RW | sel[2:0]；0 lut / 1 rlut / 2 pm / 3 mat / 4 s2l / 5 l2s / 6 rsq |
| `0x0C4` | `TBL_ADDR` | RW | addr[13:0]；表内下标 |
| `0x0C8` | `TBL_WE` | WO | we[0]；写 1 给 `TBL_SEL` 选的表一个单拍写使能 |
| `0x0CC` | `TBL_WDATA0` | RW | data[31:0]；第 0 个 32 位数据字（`mat` 需要 8 个） |
| `0x0D0` | `TBL_WDATA1` | RW | data[31:0]；第 1 个 32 位数据字（`mat` 需要 8 个） |
| `0x0D4` | `TBL_WDATA2` | RW | data[31:0]；第 2 个 32 位数据字（`mat` 需要 8 个） |
| `0x0D8` | `TBL_WDATA3` | RW | data[31:0]；第 3 个 32 位数据字（`mat` 需要 8 个） |
| `0x0DC` | `TBL_WDATA4` | RW | data[31:0]；第 4 个 32 位数据字（`mat` 需要 8 个） |
| `0x0E0` | `TBL_WDATA5` | RW | data[31:0]；第 5 个 32 位数据字（`mat` 需要 8 个） |
| `0x0E4` | `TBL_WDATA6` | RW | data[31:0]；第 6 个 32 位数据字（`mat` 需要 8 个） |
| `0x0E8` | `TBL_WDATA7` | RW | data[31:0]；第 7 个 32 位数据字（`mat` 需要 8 个） |
| `0x100` | `CLEAR_CYCLES` | RO | 启动到 zbuf_busy 落下的拍数 |
| `0x104` | `RENDER_CYCLES` | RO | 启动 sru_patch_feed 到 idle 的拍数 |
| `0x108` | `SHADE_CYCLES` | RO | start_dump 到帧写完的拍数 |
| `0x10C` | `FRAME_CYCLES` | RO | 启动到置完成位的拍数 |
| `0x110` | `STAT_QUADS` | RO | 进到 Hi-Z 这一级的四边形数 |
| `0x114` | `STAT_HIZ_CULLED` | RO | 被 Hi-Z 剔掉的四边形数 |
| `0x118` | `STAT_SEAM_QUADS` | RO | 送进填充的缝合三角形数 |
| `0x11C` | `STAT_UPD_DROPPED` | RO | Hi-Z 更新事件丢弃数 |
| `0x120` | `ST_TIE_READS` | RO | 各路并列回读次数之和 |
| `0x124` | `ST_COLOR_LOADS` | RO | 各路颜色块装载次数之和 |
| `0x128` | `ST_COLOR_WAIT` | RO | 各路因装载挡住片段的拍数之和 |
| `0x12C` | `ST_OWNER_QUERIES` | RO | 属主复制的查询次数 |
| `0x130` | `ST_OWNER_EDGE` | RO | 属主复制：边命中次数 |
| `0x134` | `ST_OWNER_CORNER` | RO | 属主复制：角点改动次数 |
| `0x138` | `ST_OWNER_WAIT` | RO | 属主复制等待拍数 |
| `0x140` | `STAT_LANE0_QUADS` | RO | 第 0 路收到的四边形数（LANES 以外读 0） |
| `0x144` | `STAT_LANE1_QUADS` | RO | 第 1 路收到的四边形数（LANES 以外读 0） |
| `0x148` | `STAT_LANE2_QUADS` | RO | 第 2 路收到的四边形数（LANES 以外读 0） |
| `0x14C` | `STAT_LANE3_QUADS` | RO | 第 3 路收到的四边形数（LANES 以外读 0） |
| `0x150` | `STAT_LANE0_FRAGS` | RO | 第 0 路送进 z-buffer 的片段数（LANES 以外读 0） |
| `0x154` | `STAT_LANE1_FRAGS` | RO | 第 1 路送进 z-buffer 的片段数（LANES 以外读 0） |
| `0x158` | `STAT_LANE2_FRAGS` | RO | 第 2 路送进 z-buffer 的片段数（LANES 以外读 0） |
| `0x15C` | `STAT_LANE3_FRAGS` | RO | 第 3 路送进 z-buffer 的片段数（LANES 以外读 0） |
| `0x160` | `A_RD_CMDS` | RO | A 路读命令数 |
| `0x164` | `A_WR_CMDS` | RO | A 路写命令数 |
| `0x168` | `B_RD_CMDS` | RO | B 路读命令数 |
| `0x16C` | `B_WR_CMDS` | RO | B 路写命令数 |
| `0x170` | `PF_DIAG0` | RO | 诊断（2026-11-27 加，查 `err_patch_feed` 用）：`sru_patch_feed` 第一次置 err 那个字的现场，[31] 有效、[30] `rd_dat_last`、[29:22] `rx_left_r`、[21:20] `word_idx_r`、[15:0] `rec_idx_r`；本帧没出错时为 0 |
| `0x174` | `PF_DIAG1` | RO | 诊断：`sru_patch_feed` 收下的读数据字数 [15:0] / 其中 last = 1 的字数 [31:16]（低 16 位回绕，启动时清零） |
| `0x178` | `PF_DIAG2` | RO | 诊断：写进根面片弹性 FIFO 的字数 [15:0] / 其中 last = 1 的字数 [31:16] |
| `0x17C` | `PF_DIAG3` | RO | 诊断：`sru_rd_adapt` 从外壳 A 路收下的读数据字数 [15:0] / 送出且 last = 1 的字数 [31:16] |

#### 运行命令

```bash
python -m tools.rtl_sim core_upper_n600    --seed 1  --bp 50
python -m tools.rtl_sim core_upper_n600_l4 --seed 7  --bp 0
python -m tools.rtl_sim core_teapot        --seed 1  --bp 50
python -m tools.rtl_sim core_teapot_l4     --seed 23 --bp 80
python -m tools.rtl_sim core_teapot_l4_slow --seed 7 --bp 0   # B 路读延迟固定 80 拍（+rlat=80）
python -m tools.rtl_sim core_two_frames    --seed 1  --bp 50
python -m pytest tests/test_core_regs.py -q            # 纯 Python（寄存器表 / 用例登记）
```

测试平台只通过核心的端口说话：寄存器口由 `op` 向量驱动（写 / 读并比较 / 等 `STATUS`
完成 / 延时 / 导出帧缓冲 / 打印统计），A / B 两路各一个 512 位存储模型（`c_ready` 随机、
读数据按命令顺序、5–40 拍随机延迟后返回、遵守 `r_ready`、写后读保序；`+rlat=<n>` 把 B 路
读延迟固定成 n 拍，不给时是 5–40 随机）。A 路在仿真开始时
按 `mem` 流预装「主机写好的内容」：资产映像（`sru.asset.ddrimage.build_image`）与根面片
表（`sru.board.patchrec.pack`），装载完成前 `rst` 保持为高。一帧结束后把 A 路模型里帧缓冲
的 30000 个字导出成 `frame` 流，与期望逐位比较（地址 + 512 位数据）。

#### 期望帧的来源

- `core_upper_n600` / `_l4`：直接调用 `tools/rtl/cases_frame_e2e.py::_frame_e2e_export`
  （`frame_e2e_upper --n 600`），取它的 `in` 流打根面片表、`img` 流打资产映像、`fb` 流
  做期望帧——与端到端用例是同一份金模型（金模型渲染 + `shade.shade` + `framebuf.pack_frame`，
  关阴影、提交顺序 `depth_bucket_order`）。`fb` 的地址从 0 平移到核心的 `FB_BASE`
  （`0x40_0000`），数据一个字节都不动。正式资产不在（`tmp/m41_shade.sru`）时导出报明确的
  错误，与 `gbuf_color_*` / `frame_e2e_*` 的跳过方式相同。
- `core_teapot` / `_l4`：茶壶没有资产贴图与材质，期望帧这样得到：
  1. 与 `gbuf_stitch_teapot_hiz` 同一份金模型：`fill.prepare`（按 `depth_bucket_order` 提交）
     + `fill.stitch_prepared` + `render_prepared("exact_interp", "interp")` 得到 G-buffer；
  2. 材质用**一行中性 MToon**（`TEAPOT_MATERIAL`：toony = 0.9、shadingShift = 0、
     shade/base = 0.5、无 rim / 自发光 / 描边，所有面片指向材质 0），由
     `shade.runtime_params` 算出 `mat` 表的一行 256 位；这就是 frame_e2e 用的同一套
     材质参数与同一张表布局；
  3. 灯光用 `shade.viewer_lights(camq.view)`，世界空间的三盏方向光 + 半球光常数与
     frame_e2e 相同；
  4. 对这个 G-buffer 调 `shade.shade(shadow=None、不描边、背景 235、颜色模式)`。
     茶壶用例 `cfg_color_en = 0`，填充写进 G-buffer 低 16 位的是 u8 / v8；`sru_shade`
     没有颜色 / 参数模式开关，固定把低 16 位当 RGB565 解，所以期望帧也按颜色模式算
     （`cases_core._ColorBoundFrame` 只给 `shade` 一个 `color_bound=True` 的视图，
     G-buffer 字本身不动）。**这是 M6.1 上板第一次要对的画面**，画面上的颜色来自
     (u8, v8) 被当成 RGB565 的花纹，不是贴图颜色。
- `core_two_frames`：茶壶前 8 个面片，两个机位（`(0,2.2,4)` 与 `(0,1.2,2)`）各渲一帧；
  两个机位的视图空间控制点不同，所以两张根面片表、两个帧缓冲基址（`0x40_0000` /
  `0x80_0000`）。期望帧是两帧各 30000 个字拼起来。第二帧换了机位，所以「第二帧不清空」
  会让残留的深度真的改变画面（同一帧渲两次就抓不到，见破坏实验 7）。

#### 拍数

下表是 2026-11-25 Questa 2024.1 的实测（`TB_STAT`，单位 `clk_sru` 拍 = 6.667 ns）。
**仿真，DDR 的延迟是测试平台模型（5–40 拍随机、按序），不是板卡实测。** `shade_cycles`
是 `start_dump` 到帧写完的拍数。2026-11-25 起 G-buffer 读出改成流式（同一个 512 位字里
的 8 个像素只发一条 DDR 读、多个字在途），这一段从 533 / 361 万拍降到约 51.1 万拍，
主体是着色（每拍一个像素）与 30 000 字帧写出，不再随 DDR 读延迟变化。不要和填充拍数
（`render_cycles`）混在一起看。
（表里是流式读出之后、时序整理之前的数字；时序整理只让 `clear_cycles` 多 1 拍，其余差在 1% 以内，
见 3.9 节末尾的对照表——那张表是在流式读出之前的分支上量的。）

种子 7 / 反压 0（`--seed 7 --bp 0`，无反压，最快的一组）：

| 用例 | 路数 | `clear_cycles` | `render_cycles` | `shade_cycles` | `frame_cycles` | quads | a_rd / a_wr | b_rd / b_wr |
|---|---|---|---|---|---|---|---|---|
| `core_upper_n600` | 1 | 480 003 | 225 214 | 510 692 | 1 215 909 | 3 912 | 19 467 / 30 000 | 60 003 / 51 949 |
| `core_upper_n600_l4` | 4 | 126 467 | 150 779 | 510 691 | 787 937 | 3 912 | 39 293 / 30 000 | 60 003 / 51 950 |
| `core_teapot` | 1 | 480 003 | 585 934 | 510 692 | 1 576 629 | 8 720 | 128 / 30 000 | 60 003 / 131 267 |
| `core_teapot_l4` | 4 | 126 467 | 480 640 | 510 693 | 1 117 800 | 8 720 | 128 / 30 000 | 60 003 / 131 267 |
| `core_teapot_l4_slow`（`rlat = 80`） | 4 | 126 467 | 480 640 | 510 736 | 1 117 843 | 8 720 | 128 / 30 000 | 60 003 / 131 267 |
| `core_two_frames` 第 1 帧 | 1 | 480 003 | 230 483 | 510 691 | 1 221 177 | 2 560 | 32 / 30 000 | 60 000 / 98 405 |
| `core_two_frames` 第 2 帧 | 1 | 480 003 | 875 486 | 510 693 | 1 866 182 | 9 096 | 32 / 30 000 | 60 007 / 355 965 |

种子 1 / 反压 50（`--seed 1 --bp 50`）：

| 用例 | 路数 | `clear_cycles` | `render_cycles` | `shade_cycles` | `frame_cycles` | quads | a_rd / a_wr | b_rd / b_wr |
|---|---|---|---|---|---|---|---|---|
| `core_upper_n600` | 1 | 480 003 | 242 266 | 510 696 | 1 232 965 | 3 912 | 19 533 / 30 000 | 60 003 / 51 949 |
| `core_upper_n600_l4` | 4 | 126 467 | 171 287 | 510 697 | 808 451 | 3 912 | 39 302 / 30 000 | 60 003 / 51 950 |
| `core_teapot` | 1 | 480 003 | 609 408 | 510 694 | 1 600 105 | 8 720 | 128 / 30 000 | 60 003 / 131 267 |
| `core_teapot_l4` | 4 | 126 467 | 517 409 | 510 695 | 1 154 571 | 8 720 | 128 / 30 000 | 60 003 / 131 267 |
| `core_two_frames` 第 1 帧 | 1 | 480 003 | 257 797 | 510 696 | 1 248 496 | 2 560 | 32 / 30 000 | 60 000 / 98 405 |
| `core_two_frames` 第 2 帧 | 1 | 480 003 | 957 827 | 510 696 | 1 948 526 | 9 096 | 32 / 30 000 | 60 007 / 355 965 |

种子 23 / 反压 80（`--seed 23 --bp 80`，更强的随机反压；填充与读出都被 DDR 口拖慢）：

| 用例 | 路数 | `clear_cycles` | `render_cycles` | `shade_cycles` | `frame_cycles` | quads | a_rd / a_wr | b_rd / b_wr |
|---|---|---|---|---|---|---|---|---|
| `core_upper_n600` | 1 | 480 003 | 366 597 | 511 056 | 1 357 656 | 3 912 | 19 407 / 30 000 | 60 003 / 51 948 |
| `core_upper_n600_l4` | 4 | 126 467 | 317 979 | 510 860 | 955 306 | 3 912 | 39 189 / 30 000 | 60 003 / 51 949 |
| `core_teapot` | 1 | 480 003 | 914 538 | 510 982 | 1 905 523 | 8 720 | 128 / 30 000 | 60 003 / 131 267 |
| `core_teapot_l4` | 4 | 126 467 | 851 825 | 510 877 | 1 489 169 | 8 720 | 128 / 30 000 | 60 003 / 131 267 |
| `core_two_frames` 第 1 帧 | 1 | 480 003 | 523 498 | 511 027 | 1 514 528 | 2 560 | 32 / 30 000 | 60 000 / 98 405 |
| `core_two_frames` 第 2 帧 | 1 | 480 003 | 1 913 283 | 510 998 | 2 904 284 | 9 096 | 32 / 30 000 | 60 007 / 355 965 |

说明：

- `clear_cycles` 是清空 z-buffer / Hi-Z 块表的拍数：1 路 480 000 个像素、4 路每路 126 464 个
  （`lane_npix`），加 3 拍启动开销。它与画面内容无关，三个组合相同。
- `render_cycles` 是填充（含前端、位移贴图装载、属主复制、缝合）。4 路比 1 路少 7%–33%，
  但这次的场景很小（胸像 600 片 3 912 个四边形、茶壶 8 720 个），前端与每片一次的贴图装载
  占大头，与 [rtl](rtl.md) 4.6 节「多路几乎没有带来加速」的结论一致。反压 80 比反压 0
  的填充长 1.6–2.2 倍（写命令要等 `c_ready`）。
- `shade_cycles` **单独列出**：流式读出后它主要是着色（每拍一个像素，48 万拍）与帧写出
  （30 000 字），实测 510 691–511 056 拍（4 路 `rlat = 80` 时 510 736），基本不随 DDR 读
  延迟变化（`rlat = 80` 对 5–40 拍随机只多 43 拍）。它不是填充的性能，不要混在一起报。
- `core_teapot_l4_slow` 是读出延迟验收用例：`tb_core` 的 B 路读延迟由 `+rlat=80` 固定成 80 拍，
  其余与 `core_teapot_l4` 相同；`shade_cycles` 510 736，验收线 600 000。
- `a_rd` 在 4 路时约为 1 路的 2 倍（胸像 39 302 对 19 533）：每一路各自装载同一片的颜色块，
  与 [rtl](rtl.md) 4.6 节记录的已知行为相同。`a_wr` 都是 30 000（帧缓冲 600 行 × 50 字）。
- `b_rd` / `b_wr` 是 G-buffer 载荷（B 路）的读 / 写命令数。流式读出后 `b_rd` 基本等于
  60 000（48 万像素 / 8）加并列回读（`tie_reads`），`b_wr` 是接受的片段写入数。
- 三个种子 / 反压组合下帧缓冲都逐位一致、`STATUS[15:8]` 全 0（5 个用例 × 3 个组合 = 15 次仿真，
  另加 `core_teapot_l4_slow` 和 8 次旧破坏实验 + 5 次流式读出破坏实验）。


#### 破坏实验（做完已恢复）

每一行都是改一处、跑一个用例、恢复，日志在 `tmp/break_*.log`（脚本 `tmp/run_breaks.py`，
不进仓库的 `tools/`）。

| 改动 | 用例 | 结果 |
|---|---|---|
| A `frame_flush` 提前到 `sru_patch_feed` 送完之前（清空结束那一拍就给） | `core_teapot --seed 1 --bp 0` | 抓到：缝合单元先收到 flush，前端第 4 个面片之后不再收顶点，`TB_STALL`（a_rd=40、quads=0、`rq_cnt=3`），退出码 2 |
| B 不等 `idle` 就 `start_dump` | `core_teapot --seed 1 --bp 0` | 抓到：`frame` 流第 8725 个字起不一致（读出时填充还没落完，G-buffer 字不同），退出码 1 |
| C 帧缓冲基址没接（`sru_frame_writer` 的 `cfg_base` 接 0） | `core_teapot --seed 1 --bp 0` | 抓到：`frame` 流从第 9 个字起不一致（写到了 0 起的地址，帧缓冲读到的是地址图案），退出码 1 |
| D `px` / `py` 对调 | `core_teapot --seed 1 --bp 0` | **没抓到**，逐位一致（退出码 0）：这份材质没有边缘光，`sru_shade` 里 `px/py` 只进边缘光那一项，所以对这套数据是等价改动 |
| E 表写入口的 `mat` 少写一段（只写 `TBL_WDATA0/1`，即材质的 64 位以上不写） | `core_teapot --seed 1 --bp 0` | 抓到：`frame` 流第 7973 个字起不一致（`a_q16` / `inv` 的高位变成 0，toon 阶跃不同），退出码 1 |
| F A 路读写合并时写命令可以覆盖还没被收下的读（`take_*` 不带 `aw_free`） | `core_upper_n600 --seed 1 --bp 50` | 抓到：`TB_STALL`（a_rd=14 后没有进展，根面片读的地址被跳过 / 重复，`rx_left=2 widx=2`），退出码 2。这就是集成时真的踩到的 bug，见上面的「弹性缓冲」一段 |
| G 第二帧不清空（`start_clear` 只在第一帧给） | `core_two_frames --seed 1 --bp 50` | 抓到：`frame` 流第 42476 个字起不一致（第二帧残留第一帧的深度；两帧机位不同，残留真的改变画面），退出码 1 |
| H `cfg_gbuf_base` 没接（接 0） | `core_teapot --seed 1 --bp 0` | **没抓到**，逐位一致（退出码 0）：填充和读出用的是同一个基址寄存器，接成 0 只是把 B 路的 G-buffer 区挪到 0 起，两边一致、结果不变（是等价改动）。要抓它得同时检查 B 路的地址或让两块区重叠 |

流式读出改造的 5 个破坏实验（字地址 +1、空像素不屏蔽、槽 FIFO 满还收、多路输出用错 lane、输出 FIFO 满还收）见 [rtl](rtl.md) 4.12.1。

#### 合并前的独立验收（2026-11-25）

- 换种子重跑四个整帧用例，帧缓冲逐位一致：`core_teapot_l4 --seed 3 --bp 30`、`core_two_frames --seed 5 --bp 20`、
  `core_upper_n600_l4 --seed 12 --bp 65`、`core_teapot --seed 4 --bp 10`。
- 另做一个破坏实验：把根面片送入的突发从 2 个面片改回 32 个（`PF_BURST = 32`），`core_upper_n600_l4 --seed 12 --bp 65`
  报 `TB_STALL`（根面片读了 128 个字之后两边互等），即本节说的死锁能复现，缩短突发加弹性缓冲的修法是必要的。
- 读代码留下的那处待改（每帧启动那一拍的流水线软复位 `pipe_rst` 是寄存器写译码组合出来的、扇到整条流水线）
  已做（2026-11-25）：改成每个大子模块一份的复位寄存器，`start_clear` 再推后一拍。见 3.9 节末尾。

#### 没做到 / 存疑

- **没有上板，也没有 Quartus 综合、布局布线和时序**（按任务约定不在本分支跑）。最可疑的路径：
  `sru_shade`（已有单独综合数字：7 540 ALM / 92 DSP）、4 路 `sru_gbuf_lanes`（估 76% ALM）、
  以及本文件新加的 A 路命令合并（读 / 写两条命令流 + 输出寄存）与寄存器读多路选择
  （79 个寄存器里含 512 位的表数据影子）。PR 区能不能圈进这些资源没有实测。
- **G-buffer 读出已改成流式（2026-11-25）。** 每路一个流式读口，同一个 512 位字的 8 个像素
  只发一条 DDR 读，多个字在途；48 万像素 6 万条读。`shade_cycles` 从 533 / 361 万拍降到
  约 51.1 万拍，`rlat = 80` 时 51.07 万拍。剩下的下限是着色每拍一个像素（约 48 万拍）与
  帧写出（3 万字），以及读出与填充还不重叠（一帧仍是「清空 → 填充 → 读出+着色+写出」四段之和）。
- **读出 + 着色 + 写出没有和填充重叠**：核心是一段一段走的（先等 `idle` 再 `start_dump`），
  所以一帧的总拍数是四段之和；要不要做重叠（或着色并行）等上板校准之后定。
- **`lanes = 2` 的用例** 2026-11-25 补上：`core_teapot_l2`、`core_upper_n600_l2`（`tb_core_l2`），
  在三种种子 / 反压组合下帧缓冲逐位一致；`gbuf_lanes*` 的 2 路用例本来就有。
- **DDR 延迟是测试平台模型**（`c_ready` 随机、读数据 5–40 拍、按序返回），不是板卡实测；
  上板的真实延迟、EMIF 的返回 FIFO 深度对 `sru_rd_adapt` 的在途窗口（32）够不够要看实测。
- **`core_two_frames` 只覆盖两帧**；更多帧、以及两帧之间改表（不重新装载）没有专门用例。
- **茶壶用例的颜色不是「贴图颜色」**：G-buffer 低 16 位是 u8 / v8，`sru_shade` 固定按 RGB565
  解，所以画面是 (u8, v8) 被当成颜色的花纹（见「期望帧的来源」）。这是 M6.1 要对的画面，
  不是最终外观；正式外观要开颜色模式（`cfg_color_en = 1`）并装载颜色贴图，而茶壶没有资产。
- **测试平台的 `+dbg` / `+pdbg` / `+wdbg` / `+fdbg` / `+rdbg` / `+acmd` 是调试探针**，
  默认不开；它们用层次化引用读核心内部的信号，改了模块内部信号名就要同步改测试平台。
- **`STATUS` 的 `err_count` 位同时汇总 `sru_frame_writer` 的 `err_count` 与 `sru_wr_adapt` 的
  `err_len`**（两者都是「帧写出的数据流位置不对」）；没有分开的位。


### 3.9 4 路渲染核心单独布局布线（2026-11-25）

**结论：4 路 `sru_core` 放得下（ALM 70%），但 RAM 块 99.5% 满、时序约 45 MHz，离 150 MHz 很远；周期模型里 4 路只比 2 路快 5–16%，
所以改用 2 路（已定事项第 51 条）。**

运行：`rtl\syn\syn.ps1 sru_core fit 6.667 LANES=4`（器件 `10AXF40AA`，约束 6.667 ns，不含外壳，不划 PR 区）。
第一次跑超过了后台 2 小时上限被杀；第二次（带下面的 MLAB 属性）3 小时 27 分钟。

| 项 | 第二次布局 |
|---|---|
| ALM | 297 339（70%） |
| 寄存器 | 556 858 |
| RAM 块（M20K） | 2 700 / 2 713（99.5%） |
| DSP | 597（39%） |
| 布线拥塞峰值 | 73% |
| 最差建立裕量 | **−15.700 ns**（44.7 万个终点不达标，TNS −1 101 145 ns），Fmax 44.7 MHz；保持 +0.006 ns |

MLAB 属性（本次一起提交，只改存储器的实现方式，单元用例重跑通过）：`sru_tex_sample` 的两个 512 位小表、
`sru_tex_loader` 的读归属队列、`sru_patch_split` 的拆分栈。

**不达标路径按模块分（最差 4 万条，`tmp/` 下的分析脚本，不进仓库）：**

1. **顶层新写的逻辑没打拍（最差的一类，好改）**
   - `sru_core` 里 `m_addr / 800` 的组合除法器（给着色算 px / py）直接进 `u_shade` 的乘法器：24 级，−15.7 ns。
   - 配置位 `sw_hiz_en` → `sru_gbuf_lanes` 的分派逻辑（`disp_mask`、`dm_xmax` 一串比较）→ Hi-Z 的 `s_ready` → 前端输出寄存器 /
     缝合截取的使能：22 级，−12.9 ns；同类的 `hz_sel_stitch` → Hi-Z 查询的比较链 14 级，−9.0 ns。
   - 组合软复位 `pipe_rst`（寄存器写译码组合出来）扇到全片：到插值单元的除法存储器 −6.3 ns（3.8 节已记的待办）。
2. **RAM 块满了，大存储器摊满整片，走线拉长**
   - 每路 z-buffer 读地址寄存器 `ra_q` 到最远的 M20K 只有走线就 15.5 ns（0 级逻辑，−9.2 ns）。
   - Hi-Z 的写使能（`inflight` → `clr_we` → 存储器写口，两段走线 7.7 + 5.9 ns，−8.8 ns）、插值单元的冻结使能
     （`en` → `r6_den` 使能，5.7 + 6.2 ns，−5.9 ns）同类。
3. **块内部路径**（单独布局时都过了 150 MHz，4 路整体里被摊开后走线变长）：前端拆分 `u_split` 的比较链 18 级 −7.1 ns、
   颜色级 `gate_same` → `s_ready` 链 −7.7 ns、缝合截取 `g_piece` → `gq_vtx` −7.5 ns。

**为什么改 2 路：** 周期模型（`python -m tools.cycle_report --lanes 2|4`）里 4 路只比 2 路少 7%（胸像 315.0 → 292.4 万拍）、
5%（全身 378.4 → 357.8 万拍）、16%（脸部 664.3 → 约 556 万拍）。瓶颈在前端调度，不在填充路数；脸部在 2 路和 4 路下都不到 30 帧，
要靠前端和流式读出解决。4 路多出的约 9 万 ALM 和每路约 300 块的 z-buffer 换来的速度很少，却让 RAM 满到时序收不了。

**没做到 / 存疑**

- 2 路没有布局过。按必需的大存储器估（z-buffer 每路 296 块、缝合属性 381、坐标 168、边表 140、属主计数 140 等），
  2 路约需 1 500 块；Quartus 会把小存储器顺手放进空着的 M20K，所以报告里的数会更高（单路顶层报 2 490 块）。
- 第 1 类与 `pipe_rst` 已由时序任务改（2026-11-25，见下）；第 2、3 类等 2 路布局后看还剩多少再定。


#### 时序整理（2026-11-25）

**一句话：3.9 节第 1 类（顶层新写的、没按「两个寄存器之间最多一层宽运算」打拍的逻辑）与 3.8 节留的 `pipe_rst`
待办都改掉了，帧缓冲逐位不变。这次按要求没有跑 Quartus，布局后的时序由用户确认。**

四条最差路径的改法与现在中间有几级寄存器：

| 路径（3.9 节的编号） | 改法 | 中间现在有几级寄存器 |
|---|---|---|
| 1. `u_gbuf\|out_dout_r` → `div_0`（`m_addr / 800`）→ `u_shade` 的乘法器（24 级，−15.7 ns） | `sru_core` 里换成随 `m_valid && m_ready` 递增的 px / py 计数器（`start_dump` 清零；仿真断言 `py * 800 + px == m_addr`），组合除法器整个消失 | 0 级组合除法；计数器本身就是寄存器，送 `sru_shade` 的 px / py 与原来逐位相同、延迟也没变 |
| 2. `sw_hiz_en` → `u_hiz\|m_tag` → 分发掩码 → `hz_m_ready` → `u_hiz\|s_ready` → 前端 / 缝合的使能（22 级，−12.9 ns） | Hi-Z 输出后加两项寄存片（`dsp_*`，`hz_m_ready` 只由寄存器 `dsp_v1` 与 keep / cull 决定），再两级掩码：`dpx_*` 算包围盒（四角 min / max、`>> 4`、外扩 2、夹取），`dmsk_*` 算块坐标与 `lane_mask`；掩码寄存好之后才与 `lq_full` 比较 | 3 级（dsp / dpx / dmsk）；`lq_full` 到 `hz_m_ready` 0 级，到每路 FIFO 写使能 1 级比较 |
| 3. `u_front\|u_assemble\|m_valid` → `hz_sel_stitch` → `hz_cur_*` 的选择 → Hi-Z 输入的 min / max → `u_hiz\|a_dmin`（14 级，−9.0 ns） | 两路轮流的选择结果先打进 `HZ_IN` 寄存器，包围盒从寄存器算；`min4` / `max4` 改成平衡的两层比较树（结果与原来的比较链相同） | 1 级（HZ_IN）+ `sru_hiz` 自己的 A 级；选择逻辑到寄存器最多 1 级 mux |
| 4. `busy_r` → 组合的 `pipe_rst` → 全片（到插值单元除法存储器 −6.3 ns） | `pipe_rst` 改成每个大子模块（`u_gbuf`、`u_shade`、`u_frame_writer`、`u_wr_adapt`、`u_rd_arb`、`u_rd_adapt`、`u_patch_feed`、本地）各一份复位寄存器（`(* preserve *)`，防止被并成一个），`rst_sru` 同步 OR 进去；`start_clear` 相应再推后一拍（`fstate` 新增 `S_BEGIN`） | 1 级（每个子模块自己的复位寄存器）；不再有 1 个寄存器扇到全片 |

说明：

- 第 2 条里每路 FIFO 的满判断仍然是「占用 == QDEPTH」：级 2 在掩码寄存好、真正压之前才比较 `lq_full`，
  压不进去就保持（弹性 valid/ready），**不需要**「提前一格满」的预留计数。级间吞吐仍是每拍一条；
  多出来的只是三拍延迟（帧尾多几拍排空）。
- `dpx` 这一级的组合深度不是严格的一层宽运算：四角 min / max 是两层 20 位比较，之后是 `>> 4`、
  22 位外扩加法、夹取的比较与选择（约 5 层）。这是按任务给的「第一级算 min / max、外扩、夹取」拆的，
  比原来的 22 级整链短得多；如果 2 路布局后这里仍紧，把 min / max 树再拆一级（多一个 764 位寄存器）即可，
  不需要动别的。
- `sru_core` 的 `px` / `py` 计数器依赖读出的 `m_addr` 从 0 连续递增（行扫描）。这一点由读出状态机保证，
  本任务不改读出；如果以后流式读出改了顺序，仿真里的 `CORE_PIX_ADDR` 断言会直接报错。
- `clear_cycles` 比改前多 1 拍（软复位晚一拍、`start_clear` 又晚一拍）。`render_cycles` / `shade_cycles`
  的差在下面，主要是 DDR 模型随机延迟的相位变化，不是新增逻辑的吞吐代价。

拍数（`TB_STAT`，`--seed 7 --bp 0`，改前 → 改后；单位 `clk_sru` 拍）：

| 用例 | `clear_cycles` | `render_cycles` | `shade_cycles` | `frame_cycles` |
|---|---|---|---|---|
| `core_teapot_l4` | 126 467 → 126 468 | 480 640 → 480 609（−0.006%） | 5 454 549 → 5 454 579 | 6 061 656 → 6 061 656 |
| `core_upper_n600_l4` | 126 467 → 126 468 | 150 779 → 150 141（−0.42%） | 3 666 823 → 3 667 460 | 3 944 069 → 3 944 069 |
| `core_upper_n600_l2` | 243 203 → 243 204 | 195 856 → 196 078（+0.1%） | 3 668 904 → 3 668 681 | 4 107 963 → 4 107 963 |

其它用例（同一组合）：`core_teapot` 渲染 585 934 → 585 976、着色 5 330 825 → 5 330 782、整帧 6 396 762 → 6 396 762；
`core_upper_n600` 225 214 → 225 580、3 613 464 → 3 613 097、4 318 681 → 4 318 681；
`core_teapot_l2`（新增）渲染 575 575、着色 5 449 258；`core_upper_n600_l2`（新增）见上表；
`core_two_frames` 两帧渲染 230 483 → 230 487 / 875 495 → 875 491。

全部变化在 −0.42% 到 +0.16% 之间（远小于 2%）：`render_cycles` 的几十到几百拍来自 DDR 模型随机延迟的相位
（软复位与 `start_clear` 各晚一拍，后续所有命令的时间点跟着平移）以及分发流水线在帧尾多排空三拍；
`shade_cycles` 的变化同源（模型每次读的随机延迟跟着命令序号走）。`clear_cycles` 是确定性的 +1 拍。

**破坏实验**（做完已恢复；每条只改一处、跑一个用例）：

| 改动 | 用例 | 结果 |
|---|---|---|
| `pipe_rst` 寄存后 `start_clear` 不推后（把 `S_BEGIN` 去掉，`start_clear` 仍在 `S_IDLE` 给） | `core_teapot --seed 7 --bp 0` | 抓到：软复位把清空吃掉，填充通路在第 2016 万拍时 `TB_STALL`（`lq_full=1`、`front_busy=1`、`hz_mr=0`），退出码 2 |
| 掩码寄存后少一路（`lq_push` 把 bit 0 清掉） | `gbuf_lanes2_teapot_on --seed 7 --bp 0` | 抓到：`frame` 流 480 000 条里 61 966 条不一致，退出码 1 |
| skid buffer 在反压时丢一条（`dsp` 第二格收到时不置 `dsp_v1`） | `gbuf_lanes2_teapot_on --seed 23 --bp 80` | 抓到：`render_cycles` 只有 37 836（正常约 56 万），`frame` 流不一致，退出码 1 |
| Hi-Z 输入的 `HZ_IN` 寄存器接错（写 `hz_q_tag`，丢掉缝合三角形） | `core_teapot_l2 --seed 7 --bp 0` | 抓到：`frame` 流不一致（`b_rd` 124 705 → 129 640、渲染 575 575 → 659 525），退出码 1。**`gbuf_lanes*` 用例抓不到**：那 24 个用例不打开缝合（`seam_quads=0`），`st_m_valid` 恒 0 |


#### 合并时的复核（2026-11-25，主持代理）

流式读出（`m5/dump-stream`）与时序整理（`m5/lanes-timing`）两个分支并行做、一起合并（`sru_gbuf_lanes` 自动合并，文档与用例表手工合并）。

- **2 路的字缓冲不够，已改。** 合并后加了 `core_teapot_l2_slow`（2 路、B 路读延迟固定 80 拍）：每路 4 项字缓冲时读出 + 着色
  683 206 拍（默认延迟 510 690），2 路每一路每 32 个像素就要两个字，4 项只盖到约 56 拍延迟。`sru_fill_lane` 改成 1 / 2 路 8 项、4 路 4 项
  （2 × 8 = 4 × 4 = 16 = `sru_ddr_arb` 的顺序 FIFO 深度，在途上界不变），改后 510 736 拍。每路多 4 × 512 位，2 路共多 4 kb。
- 合并后重跑（种子 7 / 反压 0，单位拍）：

  | 用例 | 清空 | 填充 | 读出 + 着色 | 整帧 |
  |---|---:|---:|---:|---:|
  | `core_teapot_l2` | 243 204 | 575 575 | 510 690 | 1 329 469 |
  | `core_teapot_l2_slow`（`rlat = 80`） | 243 204 | 575 583 | 510 736 | 1 329 523 |
  | `core_upper_n600_l2` | 243 204 | 196 078 | 510 694 | 949 976 |
  | `core_teapot_l4` | 126 468 | 480 609 | 510 693 | 1 117 770 |
  | `core_teapot_l4_slow`（`rlat = 80`） | 126 468 | 480 609 | 510 736 | 1 117 813 |
  | `core_upper_n600` | 480 004 | 225 580 | 510 689 | 1 216 273 |

  另在种子 1 / 反压 50、种子 23 / 反压 80 下跑了 2 路茶壶与胸像、1 路茶壶、两帧用例、2 路多路顶层（茶壶近景、圆环内部）、单路顶层、
  流式读口单元用例，全部逐位一致；全量 pytest 816 项通过（121 秒）。
- 我的破坏实验：`start_clear` 时不让字缓存失效（`sw_rdy` 不清零），`core_two_frames` 两组种子都**抓不到**——上一帧留在字缓存里的是画面
  最后几个字，下一帧从地址 0 开始读，这几项很快被重新分配，过期内容实际不会被命中。失效逻辑本身是对的，这是用例覆盖不到的地方。
- 茶壶整帧（仿真）：2 路 132.9 万拍（150 MHz 下约 113 帧 / 秒），4 路 111.8 万拍。


#### 2 路单独布局（2026-11-26）

运行：`rtl\syn\syn.ps1 sru_core fit 6.667 LANES=2`（主线 `bb5e59f`，即流式读出 + 时序整理之后；2 小时 40 分钟）。

| 项 | 4 路（第二次，整理前） | **2 路（整理后）** |
|---|---|---|
| ALM | 297 339（70%） | **212 543（50%）** |
| 寄存器 | 556 858 | 402 590 |
| RAM 块（M20K） | 2 700（99.5%） | **2 445（90%）**，存储位 33.95 Mb（61%） |
| DSP | 597 | 378（25%） |
| 最差建立裕量 | −15.700 ns，44.7 万个终点 | **−0.456 ns，4 个终点**；Fmax 140.39 MHz |

布局阶段估计的长走线需求有几个区域超过 100%（最高 156%），但布通了。剩下的 4 个终点全在着色单元：帧配置 `cfg_hemi_sky` /
`cfg_hemi_ground` → `sky − ground` 的减法 → DSP 乘法，同一拍做完。改法：`sru_shade` 里把 `sky − ground` 提前算好存寄存器
（每拍刷新；配置在帧开始前写好、帧内不变，所以逐位不变）。`shade_random` 两个种子、`shade_asset_upper` / `_face`、
`core_teapot_l2`、`core_upper_n600_l2`、`core_two_frames` 通过。破坏实验：这个差加 4096 时 `shade_random` 抓到 153 / 50 000 条不一致；
只加 1 时**抓不到**（之后的 `>>> 8` 截掉了），着色用例对这一项低位不敏感。改后重新布局确认 150 MHz（见下一次记录）。

**第二次（`edc0cc7`，2026-11-26，2 小时 37 分钟）：时序通过。** 212 465 ALM（50%）、403 834 个寄存器、2 445 个 RAM 块（90%）、377 DSP；
**Fmax 157.8 MHz，建立裕量 +0.330 ns、保持 +0.013 ns，0 个不达标终点**。最紧的几条：每块复位寄存器 `prst_gbuf` → 缝合属性存储器（+0.330）、
z-buffer 拆分单元的读请求寄存（+0.425）。这是不含外壳、不划 PR 区的单独布局；接进外壳、划 PR 区后要重新确认。


#### PR 区放不下 2 路核心，改为整片平铺编译（2026-11-26）

用户 2026-11-26 定：先试 PR 区，放不下就平铺编译。按资源位置数一遍就能下结论，没有跑 PR 试布局：

- **核心必需的 RAM 块约 2 015 个**（2 路单独布局按存储器统计：z-buffer 两路共 1 110、缝合属性 381、坐标 168、边表 140、
  属主计数 140、属主 pe 76），全部 2 445 个里只有约 430 个是 Quartus 顺手放进 M20K 的小存储器。
- **器件 13 列 M20K，约 2 713 个**（X = 8、20、32、48、70、84、106、134、150、176、194、206、216）。I/O 列在 X = 78 和 X = 142；
  两路 EMIF 都在 X = 142 那一列（Y ≈ 0–91 与 114–172），PCIe 硬核在左边沿（收发器 1D），外壳平铺编译时 PCIe 软逻辑落在 Y ≈ 27–109。
- 不跨 I/O 列的最大矩形：X = 142 右边 5 列约 1 075 个；X = 78 左边 5 列约 1 000 个（还要让出 PCIe）。都不到 2 015。
  绕开 EMIF / DDR 通道 / 端口单元那一条（约 X = 136–185）和左边 PCIe 那一条、做成 U 形，最多约 2 000 个，等于或超过 100%；
  4 路时 RAM 块 99.5% 的布局只有 45 MHz（本节开头），这样的区域收不了时序。
- 所以已定事项第 49 条（SRU 做成 PR persona）对 2 路核心不成立，**整片平铺编译**：`board/shell/sru_shell.sv` 缺省例化 `sru_core #(.LANES(2))`，
  定义宏 `SRU_TEST_CORE` 时仍编测试核心；`sru_shell.qsf` 加了核心的 45 个源文件（与 `tools/rtl/cases_core.py` 的 `_SOURCES` 相同）。
  代价：每换一次比特流都要 JTAG 加载 `.sof` 再热重启电脑（PR 本来可以经 PCIe 换核心）。


#### 外壳 + 2 路核心整片平铺编译（2026-11-26）

`board\shell\build.ps1`（种子 2，3 小时 11 分钟）。第一次：

| 项 | 结果 |
|---|---|
| ALM | 237 939（56%） |
| 寄存器 | 446 819 |
| RAM 块 | 2 502 / 2 713（92%） |
| DSP | 375（25%） |
| `clk_sru`（150 MHz） | **−0.683 ns，787 个终点** |
| PCIe 核心时钟 | −0.168 ns，7 个终点（硬核内部 `hip_inf|rx_input_data_reg`，与外壳单独编译时同一类） |
| EMIF 下路用户时钟 | −0.013 ns，1 个终点（`u_chan_b` 内部） |
| EMIF 上路、保持 | 通过 |

`clk_sru` 的不达标集中在两条：
1. 各路颜色装载的数据 FIFO 计数（M20K 输出）→ 两级读仲裁的 ready → `sru_rd_adapt` → `a_r_ready` → 外壳 `u_chan_a` 读返回 FIFO 的弹出：
   7 级、−0.683 ns，615 + 104 个终点。核心单独布局时 `a_r_ready` 是顶层端口（虚拟引脚），这条链看不到。
   改法：`sru_core` 里 `sru_rd_adapt` 与读仲裁之间加两项寄存片（`sru_stream_reg`，513 位），`a_r_ready` 只来自寄存器。
2. `start_clear` 从 `sru_core` 扇到前端、Hi-Z、缝合、各路（走线两段各约 3 ns）：−0.275 ns，约 40 个终点。
   改法：`sru_gbuf_lanes` 里每组接收者一份寄存器副本（`(* preserve *)`），各组同时晚一拍；`sru_core` 的清空状态相应多等两拍再看 `zbuf_busy`。


第二次（`18b3147`，种子 2，3 小时 10 分钟）：238 405 ALM、2 502 个 RAM 块；`clk_sru` −0.247 ns（28 个终点）、PCIe −0.066 ns（23 个）、
EMIF 上路 −0.055 ns（1 个），保持全部通过。剩下的：

- `clk_sru`：全在缝合单元的属性存储器 `attr_mem`（381 个 M20K，摊得很开）的读地址上——配对队列存储器输出 / 每块复位寄存器 →
  读地址选择 → 最后一段走线 2.0–2.3 ns 到最远的块。核心单独布局时这里也是最紧的（+0.330）。
- PCIe：复制来的 DMA 引擎 `S_ISSUE` 里 `off + dsz` → 比较 → `off` 同步清零在一拍里。改法：在 `S_PREP2` 先算好存寄存器
  （`off_nx` / `last_desc` / `more_pass`），行为不变；`shell_port_*` 11 个用例 × 2 组种子 / 反压通过，把比较改成 `>` 时三个用例都超时（抓到）。
  另有 PCIe 读数据搬运器内部 FIFO 一条 −0.038 ns（IP 内部）。
- EMIF 上路：跨时钟 FIFO 的 `rvalid_r` → 弹出 → MLAB 读地址 → 512 位输出寄存器，−0.055 ns，基本是走线。

第三次改种子 3（只差零点几纳秒，多是走线）。缝合属性存储器如果换种子还不过，再把它的读地址改成寄存器输出（读延迟加一拍，要改缝合单元）。


第三次（`50587bb`，种子 3，3 小时 7 分钟）：241 097 ALM、2 502 个 RAM 块；`clk_sru` −0.071 ns（5 个终点，全是复位：`prst_gbuf` / 外壳的
`rst_sru` → 缝合属性存储器读地址、z-buffer 字缓冲），**PCIe −0.490 ns、468 个终点**（大半在 PCIe IP 内部：写数据搬运器的数据缓冲、
接收 FIFO、读数据搬运器的命令 FIFO；另有外壳 `rst_pcie` → `u_port|u_ddr` 79 个），EMIF 两路通过，保持全部通过。
换种子只是把问题从核心挪到 PCIe：器件 56% ALM、92% RAM 块时布局余量小。第四次的改法：

- `sru_core` 每个子模块的复位只来自寄存器（`prst_x`，`rst_sru` 期间本来就是 1），去掉和外壳 `rst_sru` 的组合或；
- 外壳顶层 `rst_pcie` 给 `u_port` 和两个通道单元各一份副本，`rst_sru` 给两个通道单元各一份副本（`(* preserve *)`）；
- `.qsf` 加 `OPTIMIZATION_MODE "SUPERIOR PERFORMANCE"`（种子仍是 3）。


**第四次（`66ebd08`，种子 3 + `SUPERIOR PERFORMANCE`，3 小时 51 分钟）：时序全部通过。** 248 328 ALM（58%）、452 782 个寄存器、
2 502 个 RAM 块（92%）、375 DSP。建立：PCIe +0.091、EMIF 下路 +0.115、`clk_sru` +0.331、EMIF 上路 +0.335 ns；保持最差 +0.014 ns；
恢复 / 移除 / 最小脉宽通过；没有未约束的时钟与端口。42 组「异步（Timed Unsafe）」传输都是经同步器的准静态量，余量 90 ns 以上，
与外壳单独编译时同一类。出了 `board/shell/output_files/sru_shell.sof`（**还没有上板**）。


### 3.10 上板运行渲染核心（2026-11-27）

一句话：把仿真用例的「寄存器操作 + A 路 DDR 预装内容 + 期望帧」导出成运行包，
经 PCIe 在板卡上回放并逐位比对的主机流程做完了；导出、`sru core-ops`、模拟后端、
驱动脚本和离线测试都通过。**2026-11-27 已在板卡上执行：茶壶整帧与金模型逐位一致，112.8 帧 / 秒**（见下面「上板实测」）；遗留一个 `STATUS` 错误位误报。

新增 / 改动的文件：

| 文件 | 内容 |
|---|---|
| `tools/board_run.py` | `export`：调用 `tools.rtl.cases_core` 的导出函数生成运行包；`run`：按顺序调主机工具并逐字节比较帧 |
| `board/host/cap_sru.c` | 新命令 `sru core-ops FILE [--timeout SEC]`：回放 op 序列（写 / 读并比较 / 等完成 / 延时 / 打印统计），返回 0 / 4 / 其它 |
| `board/host/bar_mock.c` | 核心窗口的渲染核心模型（`SRU_MOCK_CORE=render`）：LANES 返回 2、写 CTRL 后第 4 次读 STATUS 置 done、`SRU_MOCK_CORE_FRAME` 把帧抄进模拟 A 路 DDR、`core-hang` 注入不完成 |
| `board/host/profiles/sru_shell.ini` | 加 `[core]` 段（渲染核心的 ID / CTRL / STATUS / CLK_HZ / LANES / FB_BASE） |
| `tests/test_board_run.py` | 导出包结构、`core-ops` 写 / 读比较 / 等完成 / 超时、模拟后端端到端、单像素不一致、核心不完成，共 8 项 |
| `docs/board.md`、`board/host/README.md`、`tools/README.md` | 本文、命令与上板清单 |

#### 运行包格式

`python -m tools.board_run export <用例名> <目录>`。目前导出 `core_teapot_l2`
（必须，茶壶整帧，`LANES = 2`）与 `core_upper_n600_l2`（需要 `tmp/m41_shade.sru`）。
导出直接调用 `tools/rtl/cases_core.py` 的 `_teapot_export` / `_upper_export`，不复制场景代码；
`LANES` 从 op 流里读 `LANES` 的期望值，不是 2 就报错。

| 文件 | 大小 / 内容 |
|---|---|
| `ops.bin` | 每条 24 字节小端：`op` / 字地址 / 写值 / 期望 / 掩码 / 参数（当前 0）。op 码与 `rtl/tb/top/tb_core.sv` 相同：0 写、1 读并按掩码比较（掩码 0 只读不比较）、2 等完成、3 延时（参数是 `clk_sru` 拍数）、4 导出（主机什么都不做）、5 打印统计 |
| `regionNNN.bin` | A 路 DDR 的一个连续预装区域，每个 512 位字 64 字节小端；`manifest.json` 里给出字地址与字节地址 |
| `regnames.txt` | 每行「字地址 名字」，从 `sru/board/coreregs.py` 生成；`core-ops` 打印寄存器名用，没有也能按地址打印 |
| `expect_frame.bin` | 1 920 000 字节 = 30 000 个字 × 64 字节，按 A 路帧缓冲的字节序（第 0 个字的 bit 0 是第 0 个字节的最低位；每像素 `B, G, R, 0`，行优先），与 `sru ddr-read a` 读回的字节完全同序 |
| `manifest.json` | 用例名、`lanes`、`fb_base_word` / `fb_base_byte`、帧几何与字节数、区域表、op 条数、git 提交与是否脏、金模型来源说明（op / 预装内容 / 期望帧各自的 `Stream.source`） |

`core_teapot_l2` 的实测包（2026-11-27，建模机）：53 751 条 op、1 个区域
（根面片表 128 字 @ 字地址 `0x1000` = 字节 `0x40000`）、`FB_BASE = 0x40_0000`
（字节 `0x1000_0000`）、期望帧 1 920 000 字节。导出约 2.4 s（主要是茶壶整帧金模型）。
`core_upper_n600_l2`（正式资产在时）实测：2 个区域（资产映像 468 781 字 / 30 001 984 字节
@ 字地址 `0x1000`，根面片表 2 400 字 / 153 600 字节 @ 字地址 `0x104000`），导出约 29.4 s。

测试实测（2026-11-27，建模机）：`tests/test_board_run.py` **8 passed，9.69 s**（含编译模拟后端）；
`tests/test_board_host.py` + `tests/test_board_run.py` **24 passed，15.27 s**；
全量 `python -m pytest -q` **824 passed、77 skipped、127.13 s**（预算 180 秒内）。
模拟后端上 `core_teapot_l2` 与 `core_upper_n600_l2`（两个区域、约 30 MB）都跑过完整 `run`，
得到 `FRAME: MATCH`；这只证明主机流程与字节序自洽（模拟核心画出的帧就是期望帧），不是板卡实测。

#### 核心字地址与主机 DMA 字节地址的对应

**结论：同一路 DDR 上，核心的 512 位字地址 W 就是主机 DMA 字节地址 W × 64；A、B 路各自独立计数，B 路在 DMA 地址里用 bit31 = 1 选路，没有额外偏移。** 依据（逐段读过代码）：

1. `board/host/cap_sru.c` 的 `ddr_fpga_addr()`（第 208–211 行）把 `(chan << 31) | byte_addr` 交给 DMA；`sru ddr-write` / `ddr-read` 的地址参数就是**路内字节地址**。
2. `rtl/src/shell/sru_shell_port.sv` 第 17–20 行规定 `addr[32] = 0` 进 `sru_dma_ddr`、`addr[31]` 选路、`addr[30:0]` 是路内字节地址；写方向第 420–429 行把整条突发原样交给桥，读方向第 489–493 行同理。
3. `rtl/src/shell/sru_dma_ddr.sv` 第 9–10 行写明「字地址 = `addr[30:6]`，`addr[5]` 选低 / 高半」；写方向在第 203、215 行取 `in_addr[30:6]` 作为 `a_c_addr` / `b_c_addr` 的命令字地址，读方向在第 392、431 行用 `wrm_address[30:6]` 作为第一个 / 后续字地址。即桥按 64 字节一个字访问 DDR，没有字节内偏移进入核心口。
4. `board/shell/sru_shell.sv` 第 366–374 / 382–390 行把核心的 `p_c_addr` 直接接到 `sru_ddr_chan` 的 P 口，再原样进 EMIF 的 `e_addr`（`sru_ddr_chan` 不做地址换算）；第 227 行的核心寄存器口是 `cbr_addr[11:2]`，即 BAR0 字节偏移 ÷ 4 得到 `csr_addr`。
5. 核心寄存器 `FB_BASE` 是**字地址**：`rtl/src/top/sru_core.sv` 第 541 行只取 `csr_wdata[24:0]`，第 1074 行把它接到 `sru_frame_writer` 的 `cfg_base`；`rtl/src/tex/sru_frame_writer.sv` 第 49、145 行把它直接当行起始字地址。因此 `FB_BASE = 0x40_0000` 对应主机字节地址 `0x1000_0000`。

运行脚本里所有 `sru ddr-write` / `ddr-read` 的地址都按 `word_addr * 64` 计算，`core-ops` 的 op 地址则按 `0x1000 + 字地址 * 4` 写 BAR0（`core_word_off()`）。

#### 命令

```bash
# 1) 导出运行包（正式资产在 tmp/m41_shade.sru 时才能导出 core_upper_n600_l2）
.venv/Scripts/python.exe -m tools.board_run export core_teapot_l2 tmp/board_run/core_teapot_l2
.venv/Scripts/python.exe -m tools.board_run export core_upper_n600_l2 tmp/board_run/core_upper_n600_l2

# 2) 先看要执行的命令（不访问设备）
.venv/Scripts/python.exe -m tools.board_run run tmp/board_run/core_teapot_l2 --dry-run

# 3) 真机回放
.venv/Scripts/python.exe -m tools.board_run run tmp/board_run/core_teapot_l2 \
    --host board/host/build/sru_host.exe --timeout 60

# 4) 模拟后端端到端（不访问板卡；期望帧被当成核心画出的帧）
.venv/Scripts/python.exe -m tools.board_run run tmp/board_run/core_teapot_l2 \
    --mock --host board/host/build/sru_host_mock.exe --timeout 5

# 5) 只测这一套
.venv/Scripts/python.exe -m pytest tests/test_board_run.py -q
```

`run` 的顺序：`sru status`（两路 DDR 校准成功、核心 ID `0x5301` 且不在复位，否则停）
→ 每个区域 `sru ddr-write a` → `sru core-ops` → `sru ddr-read a <FB 字节地址> 1920000`
→ 与 `expect_frame.bin` 逐字节比较 → 存 `frame.png` / `diff.png` 到 `tmp/board_run/<用例>/`
→ 打印 `frame_cycles`、各段拍数与按 150 MHz 折算的帧率。返回码：0 逐位一致、4 不一致
（寄存器读回或帧）、其它为错误（3 状态 / 设备检查失败，6 等完成超时）。

`--mock` 时给所有子进程设 `SRU_MOCK_CORE=render`，并让 `core-ops` 用
`SRU_MOCK_CORE_FRAME=expect_frame.bin`；环境里已经设了 `SRU_MOCK_CORE_FRAME` 时不覆盖
（测试用这个注入一帧坏数据）。模拟 DDR 默认落在 `tmp/board_run/<用例>_ddr.bin`；
环境里已有 `SRU_MOCK_DDR` 时用它、不删除。

#### 上板清单

**2026-11-27 已按这个清单在 FPGA 机上走通一遍**（结果见下一小节）。由用户执行或确认；不要写配置 flash，只用
`.sof` 易失加载。JTAG 的写法照硬件实验室 `docs/toolchain/build-and-program.md` 与
`projects/07_dma/README.md`。

| # | 步骤 | 预期看到 / 不对时先查什么 |
|---|---|---|
| 1 | 确认散热风扇对着散热器吹；给板卡上电（整机 PSU 打开） | 风扇转；Windows 在几分钟内枚举到 PCIe 设备 `1172:E003`。没枚举：先查卡是否上电、槽位、BIOS 的 Above 4G Decoding 与 Gen3 设置 |
| 2 | 确认 JTAG 链：`jtagconfig` | `Microsoft Catapult (64) [USB-0]` 下读出 `02E060DD 10AX115`。读不到或 `Unable to read device chain`：按实验室做法整机 PSU 断电再上电（FT232H 会锁死，重启电脑不够） |
| 3 | 加载比特流（约 9 分钟，5 MHz TCK）：`quartus_pgm -m jtag -o "p;tmp\m6\sru_shell_581e6af.sof"`（2026-11-28 起用这一份，修了 `err_patch_feed` 误报；之前是 `66ebd08`）（与实验室 `scripts/program.ps1 -Sof ...` 同一条命令；只有一根 JTAG 线时不用 `-c`） | `Configuration succeeded`。`.sof` 不在仓库里：时序全部通过的那一份（`66ebd08`，3.9 节第四次）在 FPGA 机上另存为 `tmp/m6/sru_shell_66ebd08.sof`，`board/shell/output_files/` 里的会被下一次编译覆盖；不要用 `-Mock` 版工具，也不要写 flash |
| 4 | 热重启，让 BIOS 重新分配 64 位 BAR：`shutdown /r /t 0` | 重启后设备仍在，BAR0 有地址。热重启不会丢 FPGA 的易失配置；不要断电 |
| 5 | 检查驱动与设备：设备管理器里 `1172:E003` 状态正常，驱动 1.1.0.0；在仓库根目录运行 `board/host/build/sru_host.exe probe` 和 `sru status` | `SHELL_ID 0x53525501`、`CAPS 0x00000015`、两路 `cal ok 1`、`DDR PLL: locked`、`CORE: ... id 0x5301, PR freeze 0, reset 0`。ID 是 `0x5401` 说明加载的是测试核心比特流；`id 0x0000` / `reset 1` 先看 `CORE_CTRL` 与 PLL |
| 6 | 释放核心复位：`sru_host.exe sru core-reset off` | `core released`。如果刚才 `status` 已显示 `reset 0`，这一步是幂等的。运行包的 prologue 期望 `STATUS = 0`，而上一帧的 done 位是粘滞的（核心只在启动时清它）；2026-12-05 起 `board_run run` 在 `core-ops` 之前自己做 `core-reset on` / `off`，连着跑多个包不用再手动复位 |
| 7 | 导出并核对运行包（建模机或 FPGA 机均可）：`python -m tools.board_run export core_teapot_l2 tmp/board_run/core_teapot_l2`，再 `--dry-run` 看命令 | `EXPORT ... lanes=2 ... frame_bytes=1920000`；dry-run 里的 `ddr-write` 地址是 `262144`、`ddr-read` 地址是 `268435456` |
| 8 | 在板卡上回放：`python -m tools.board_run run tmp/board_run/core_teapot_l2 --host board/host/build/sru_host.exe --timeout 60` | 每个区域 `Wrote ... bytes`、`CORE_OPS ... mismatches=0`（2026-11-27 之前的比特流因 `err_patch_feed` 误报是 `mismatches=1`，已修，见下一小节；寄存器不一致时脚本仍读回帧比对，最后返回 4）、`FRAME: MATCH (1920000 bytes identical)`，随后是 `CYCLES: frame=...` 与 `fps`。注意这是 M6.1 要对的茶壶画面（G-buffer 低 16 位按 RGB565 解，不是贴图颜色） |
| 9 | 不一致时 | 先看 `core-ops` 的 `CORE_MISMATCH`（寄存器名、读值、期望）与 `STATUS` 的 8 个错误位；再看 `tmp/board_run/<用例>/diff.png` 的红色像素位置；温度超过 80 ℃ 先停。帧只错一小块时先怀疑 DDR 部分掩码 / 写后读顺序，整帧错位时先怀疑 `FB_BASE` 与字节地址换算 |

#### 上板实测（2026-11-27，FPGA 机）

一句话：**M6.1 的两条验收都实测达到——茶壶整帧回读与金模型逐位一致，核心计数 112.8 帧 / 秒（≥30）**；
另有一个错误位误报（帧内容不受影响），已查到根因并修好，2026-11-28 复测 `STATUS` 干净（本小节末尾）。

过程：JTAG 易失加载 `tmp/m6/sru_shell_66ebd08.sof`（8 分 30 秒，`Configuration succeeded`，没写 flash）
→ 热重启 → `probe` / `sru status`：`SHELL_ID 0x53525501`、`CAPS 0x15`、PCIe Gen3 x8、两路 DDR 校准成功、
DDR PLL 锁定、核心 ID `0x5301`、复位已释放，温度 53.1 ℃（整个过程没有变）→ `board_run run`。

| 用例 | 帧 | `FRAME_CYCLES` | 150 MHz 帧率 | 清空 / 填充 / 读出着色（拍） | 仿真（`_l2_slow`，`rlat = 80`） |
|---|---|---|---|---|---|
| `core_teapot_l2` | **1 920 000 字节逐位一致** | 1 329 529（多次运行 1 329 529–1 329 674） | **112.8** | 243 205 / 575 651 / 510 673 | 1 329 525（243 205 / 575 584 / 510 736） |
| `core_upper_n600_l2`（胸像前 600 个根面片，含 1 130 次贴图装载、29 542 条 A 路读） | **逐位一致** | 942 257（另一次 942 120） | **159.2** | 243 205 / 188 379 / 510 673 | — |

- 板上的各项统计（四边形数、Hi-Z 剔除、缝合三角形、每路片段数、四个 DDR 命令数）与仿真相同或只差
  个位数（两路之间的分配随时序略变）；拍数与 `rlat = 80` 的仿真相差 0.01% 以内，说明这个读延迟设定
  接近真机。同一个包反复跑，拍数在百拍量级上抖动（真实 DDR 的刷新 / 仲裁），帧内容每次都逐位一致。
- 帧率是核心计数的「启动到完成」，不含主机写预装数据与读回帧的 DMA（茶壶预装 8 KB、读回 1.92 MB，
  各几毫秒以内）。
- 回读画面：`tmp/board_run/core_teapot_l2/frame.png`（u8 / v8 按 RGB565 的花纹茶壶，这是 M6.1 约定的验收画面）。
- `tools/board_run.py run` 改为：`core-ops` 报寄存器不一致（返回 4）时仍读回帧比对，打印 `FRAME: MATCH`
  或差异，最后返回 4 并打印 `RESULT` 一行，免得「帧对、某个错误位误报」和「帧错」混在一起。

**遗留：`STATUS` 的 `err_patch_feed`（bit 14）每帧都置位。** 现象与已经排除的：

- 两个用例、每次运行都得 `STATUS = 0x4002`（done + bit 14），而帧逐位一致；同样的 op 序列在仿真里
  （`core_teapot_l2_slow` 种子 7 / 23 / 1、反压 0 / 80 / 50，当前 HEAD）读回 `0x0002`。
- 改运行包里的 `PATCH_COUNT` 扫面片数：0 片不置位；1、2、3、8、16、31、32 片都置位，4 片五次里一次不置位。
  即只要根面片送入收过数据就几乎必然置位，连只有一条 4 字突发的 1 片也会。
- `last` 在读仲裁这一侧是对的：胸像用例里贴图读与根面片读交替经过 `sru_rd_arb`，它靠 `last`
  弹出路由队列，`last` 错了会串路或卡死，而实测帧逐位一致、不卡。根面片数据也全对（帧对）。
  所以问题落在 pf FIFO → `sru_patch_feed` 的 `last` 位置检查这一小段。
- 实现上：`u_rd_adapt|last_mem` 被推成 M20K（读地址寄存器吸收进 RAM、混合端口读写冲突给旧数据，
  见 `fit.place.rpt`）；`pf_fifo_mem`（32 × 513）是触发器。在仿真里把 `last_mem` 换成「每拍重读、旧数据」
  的 M20K 行为模型仍然一致；换成「只在弹出时重读」的模型会置位但随后卡死，与板上不符。都不是答案。
- 2026-11-27 加了诊断寄存器 `PF_DIAG0..3`（`0x170`–`0x17C`，见 3.8 节寄存器表；提交 `789f38d`）：
  `sru_patch_feed` 第一次置 err 时的现场快照，以及「外壳收进 → `sru_rd_adapt` 送出 → 进弹性 FIFO →
  `sru_patch_feed` 收下」各段的字数 / last 数。破坏实验（把期望改成 `rx_left_r == 2`）里快照读出
  `0x80A00001`（有效、last 0、rx_left 2、word_idx 2、rec 1），与测试平台的 `TB_PF_ERR` 一致；
  正常茶壶在仿真里应读出 `PF_DIAG0 = 0`、`PF_DIAG1/2/3 = 0x0010_0080`（128 字、16 个 last）。
- 带诊断的整片编译（第五次，2026-11-27，4 小时 24 分）：249 542 ALM（58%）、2 502 RAM 块、375 DSP；
  `clk_sru` +0.343 ns；**没有全部通过**：PCIe 硬核 IP 内部 2 个终点 −0.083 ns（0 ℃ 慢速角，
  `wys~pld_clk.reg` → `hip_inf|rx_input_data_reg[72]` / `tx_st_ready_reg`，0 级逻辑，差在走线），
  上路 EMIF 用户时钟 1 个终点 −0.020 ns。用户同意只把这份当调试版加载来读诊断
  （另存 `tmp/m6/sru_shell_789f38d.sof`），正式版本仍是 `66ebd08` 那份。
- **板上读诊断（2026-11-27，调试版 `789f38d`，三次运行，帧都逐位一致）**：

  | 位置 | 字数 | last 数 | 仿真 |
  |---|---|---|---|
  | 外壳收进 / `sru_rd_adapt` 送出（`PF_DIAG3`） | 128 | 16 | 128 / 16 |
  | 写进根面片弹性 FIFO（`PF_DIAG2`） | 128 | 16 | 128 / 16 |
  | `sru_patch_feed` 从 FIFO 收下（`PF_DIAG1`） | 128 | **72 / 75 / 75** | 128 / 16 |

  快照 `PF_DIAG0`：一次是 `0x80700001`（第 8 个字、`rx_left = 1` 却没有 last），两次是 `0xC0D00001`
  （第 6 个字、`rx_left = 3` 却有 last）。即 last 进 FIFO 时对、出 FIFO 时坏，数据位不受影响。
- **根因**：`pf_fifo_mem` 原来是 32 × 513 位一个数组（`{last, data}`），Quartus 先把它抽成 RAM、
  因异步读再退回触发器（`Info 276007`）。布局后网表里 `sru_patch_feed` 的 last 输入只扇入
  **16 个** `pf_fifo_mem` 寄存器和读指针 `pf_fifo_rp[4:1]`——**没有 `rp[0]`**，相邻两项共用一个 last 位，
  与 RTL 不等价（`tmp/m6/pf_fanin.tcl` 用 `get_fanins` 查）。仿真当然看不到。
- **修法**（`rtl/src/top/sru_core.sv`）：数据 512 位仍是数组，last 单独存成 32 位向量寄存器
  `pf_fifo_last`，按 `wp` 位写、按读地址位读。只跑综合后用同样的方法查综合网表：last 扇入
  32 个 `pf_fifo_last` 寄存器与完整的 `pf_fifo_rp[4:0]`。仿真 `core_teapot_l2_slow`、`core_upper_n600_l2`、
  `core_two_frames`、`core_teapot` 通过，`PF_DIAG0 = 0`、各段 last 数一致；全量 pytest 824 passed。
  另外两个同样「因异步读退回触发器」的存储器（`sru_zbuf_split` 的 `sw_dat`、`sru_gbuf_lanes` 的
  `out_mem`）每一位都直接进输出像素，两个场景整帧逐位一致已覆盖，暂不改。
  修好后的整片编译与上板复测见后续记录。
- **修好后的整片编译（第六次，`35272d2`，2026-11-27，10:48–14:58）**：编译通过；布局后网表用
  `tmp/m6/shell_fail6.tcl` 复查，last 扇入 32 个 `pf_fifo_last` 寄存器与完整的 `pf_fifo_rp[4:0]`，修复在布局后仍在。
  但时序**没有通过**：`clk_sru` +0.342 ns、PCIe +0.006 ns、下路 EMIF +0.031 ns，上路 EMIF 用户时钟
  （266.667 MHz）慢速 100 ℃ 角 **−0.470 ns、202 个终点**（快速角通过）。全部从同一个寄存器出发：
  `u_chan_a|u_h_cmd|rdata_r[601]`（主机命令 FIFO 输出的 write 位）→ 仲裁的 `sel` / `grant` → 弹出 →
  P 口命令 FIFO 的读地址与输出寄存器、暂存级 `k_wdata / k_be`（4 级逻辑、数据延迟 4.4 ns，主要是走线：
  `sel` 要扇出到约一千二百位的选择）。这条路径的 RTL 在 `66ebd08` 里通过、调试版里差 0.020 ns，是核心改动带来的
  布局变化把它推坏了。用户决定先修时序再上板，这一份不加载（另存 `tmp/m6/sru_shell_35272d2.sof` 备查）。
- **仲裁改成寄存的选口**（`rtl/src/shell/sru_ddr_chan.sv`）：`sel` 由组合轮转改为寄存器，这一拍只看被选中那个口
  能不能发（`grant = sel ? h_ok : p_ok`），数据选择与 FIFO 弹出都只由寄存器加一级逻辑驱动。下一拍换口的规则：
  另一个口此刻可发，并且这一拍取了一条（轮转）或当前口不可发（让出）。不在暂存级满着等的拍里来回换，
  免得 EMIF 隔拍收命令时一个口总落在等的那一拍上被饿死。代价是从一个没命令的口换到另一个口要空一拍。
  仿真（`ddr_chan_random / rate / reset / cross`，多种子与反压）全部通过；`ddr_chan_random` 的拍数不变
  （`--bp 0` 种子 1 / 7 都是 8 149）；`ddr_chan_rate` 只有 H 口读阶段从 1 999 变为 2 026 / 2 026 / 2 022 拍
  （种子 1 / 7 / 23；H 口 250 MHz 的命令 FIFO 偶尔断流时要换口空一拍），仍在验收线 2 100 以内，其余三项仍是 1 999。
  渲染时只有核心一个口在发，不受影响。
- **第七次整片编译（`3f91676`，种子 3，2026-11-27，15:22–21:52，6.5 小时）**：编译通过，249 269 ALM、2 502 RAM 块；
  `shell_fail6` 那条主机命令 FIFO → `sel` 的路径已消失，last 修复在布局后网表里仍在（`tmp/m6/shell_hold7.tcl`）。
  但布线严重拥塞（布线阶段跑了 3 个多小时，第一小时末还有 9 055 处布线资源被多个信号共用；第五、六次没有出现），
  结果**保持时间大面积不过**，而且是在慢速角：`clk_sru` 851 个终点 −0.195 ns（寄存器 → M20K 输入，0 级逻辑），
  两路 EMIF 用户时钟各四十多个 −0.39 ns（EMIF 读数据 → `ret_data`），上路 EMIF `phy_clk_l_1` 4 个、PCIe 9 个；
  建立时间剩上路 EMIF 3 个终点 −0.164 ns（`ret_data` → 主机返回 FIFO）与 PCIe 硬核内部 2 个 −0.087 ns。
  第五、六次的保持时间都通过，判断是布局运气（RAM 块 92%）。没有加载（另存 `tmp/m6/sru_shell_3f91676_seed3.sof`）；
  用户决定 RTL 不动、布局种子 3 → 4 重编。
- **第八次整片编译（`581e6af`，种子 4，2026-11-27 22:02 – 11-28 02:45）**：布线约 1 小时，没有拥塞；
  251 673 ALM（59%）、2 502 RAM 块；last 修复在布局后网表里仍在（`tmp/m6/shell_chk8.tcl`）。
  `clk_sru` +0.296 ns，两路 EMIF 用户时钟 +0.217 / +0.186 ns。剩两处小违例：PCIe 时钟慢速 100 ℃ 角建立时间
  6 个终点 −0.106 ns（外壳 DMA 单元 `u_port|u_ddr` 的 `rq_head[2]` → 写缓冲 `bmem`，5 级逻辑），下路 EMIF
  慢速 0 ℃ 角保持时间 1 个终点 −0.008 ns（`u_chan_b|u_h_cmd|rdata_r[154]` → `k_wdata[90]`）；其他角都过。
  用户同意加载（另存 `tmp/m6/sru_shell_581e6af.sof`）。
- **修好后上板复测（2026-11-28，`581e6af`）**：JTAG 易失加载、热重启，`probe` 正常（两路 DDR 校准成功、
  PLL 锁定、核心 ID `0x5301`），温度 52.4–53.1 ℃。两个用例各跑三次，**每次 `CORE_OPS mismatches=0`
  （`STATUS = 0x0002`，误报消失）、帧 1 920 000 字节逐位一致**：

  | 用例 | `FRAME_CYCLES`（三次） | 帧率 | `PF_DIAG0` | `PF_DIAG1`（last / 字） |
  |---|---|---|---|---|
  | `core_teapot_l2` | 1 329 618 / 1 329 610 / 1 329 708 | 112.8 | 0 | 16 / 128，与 `PF_DIAG2/3` 相同 |
  | `core_upper_n600_l2` | 942 214 / 942 562 / 942 156 | 159.2 | 0 | 300 / 2 400，与 `PF_DIAG2` 相同 |

  拍数与修之前（1 329 529 / 942 257）相差不到 0.02%，各项统计不变。胸像的 `PF_DIAG3` 是 4 600 / 28 452，
  因为它数的是 A 路读适配器送出的全部字（含贴图读），不只根面片。
- 注意：重启后 Claude 的进程环境里没有用户级 `LM_LICENSE_FILE`，直接调 `quartus_sh` 会报
  `No license for family Arria 10`；用 `board/shell/build.ps1`，或先把用户级变量带进进程再启动。

- **运行前自动复位核心（2026-12-05）**：板卡上连续跑第二个运行包时，op 序列第 3 条（开头检查 `STATUS == 0`）读到
  `0x0002`——只是上一帧留下的 done 位，8 个错误位都是 0，帧仍逐位一致，但脚本返回 4。`board_run run` 现在在
  区域写完之后、`core-ops` 之前执行 `sru core-reset on` 再 `off`（只复位核心，不动 DDR）。实测：同一份比特流上
  不手动复位、连续跑茶壶 → 胸像 → 茶壶，三次都 `mismatches=0`、返回码 0、帧逐位一致，
  112.82 / 40.83 / 112.81 帧 / 秒（1 329 599 / 3 673 764 / 1 329 614 拍），温度 51 ℃。

#### 溟月整帧上板（2026-11-28，`581e6af`，2 路）

一句话：**溟月正式资产（全部 16 128 片，位移、属主复制、缝合、颜色全开，不含阴影）三个标准机位的整帧在板上
与金模型逐位一致**；胸像 40.8、全身 35.6、脸部特写 21.1 帧 / 秒（2 路）。

运行包是新加的 `core_mingyue_{upper,face,full}_l2`（`tools/rtl/cases_core.py`，期望帧取 `frame_e2e_<机位>`
全部面片的 fb 流；需要 `tmp/m41_shade.sru`）。预装 A 路 30 MB 映像 + 4 MB 根面片表，导出每个约 30 秒：

```
python -m tools.board_run export core_mingyue_upper_l2 tmp/board_run/core_mingyue_upper_l2
python -m tools.board_run run tmp/board_run/core_mingyue_upper_l2 --host board/host/build/sru_host.exe --timeout 60
```

| 机位 | 帧 | `FRAME_CYCLES` | 150 MHz 帧率 | 清空 / 填充 / 读出着色（拍） | 金模型周期估计（填充） | 4 路仿真（填充，[hardware-budget](hardware-budget.md) 2.1 节） |
|---|---|---|---|---|---|---|
| 胸像 `upper` | **逐位一致** | 3 673 703 | **40.8** | 243 205 / 2 919 789 / 510 709 | 2 448 095 | 2 957 204 |
| 脸部 `face` | **逐位一致** | 7 094 583 | **21.1** | 243 205 / 6 340 666 / 510 712 | 7 572 774 | 5 562 723 |
| 全身 `full` | **逐位一致** | 4 214 907 | **35.6** | 243 205 / 3 461 010 / 510 692 | 2 407 101 | 3 426 947 |

- `CORE_OPS mismatches=0`（`STATUS` 干净），`PF_DIAG0 = 0`，根面片 64 512 字 / 8 064 个 last 在三段计数一致。温度 52.4 ℃。
- 胸像、全身过 30 帧线；**脸部特写 21.1 帧，不到 30**（已定事项第 46 条记的已知缺口；这里是 2 路，
  4 路仿真是 27.0）。胸像 / 全身 2 路的填充拍数与 4 路仿真只差 1%–2%，和 4.11 节「这两个机位卡在每片固定开销、不卡填充」一致。
- 回读画面：`tmp/board_run/core_mingyue_{upper,face,full}_l2/frame.png`。
- 这是 M6.2 的「静态」一半；片段回放（控制点逐帧更新）还没做。

**没做到 / 存疑：**

- ~~没有上板~~ 2026-11-27 已上板，见「上板实测」。
- **当前比特流 `581e6af` 时序没有全部通过**（M6.1 按用户决定 2026-11-28 标完成，这两处记为已知）：
  PCIe 时钟慢速 100 ℃ 角建立时间 6 个终点 −0.106 ns（`u_port|u_ddr` 的 `rq_head` → `bmem`，5 级逻辑，
  可以把这一拍的地址选择提前寄存）；下路 EMIF 慢速 0 ℃ 角保持时间 1 个终点 −0.008 ns。板上两个用例各三次都
  逐位一致，但这不能代替时序收敛；下次因别的改动整片重编时一起修。
- **`core-ops` 等完成是「轮询 `STATUS` 直到 busy = 0 且 done = 1」**，每次轮询间隔 1 ms，
  `--timeout` 是每个 wait op 的墙钟上限；没有做超时后的中止（核心的 `CTRL` 没有 abort 位），
  超时后只能等这一帧自己结束或复位核心。
- **运行包只支持单帧、`LANES = 2` 的用例**；`core_two_frames`、1 路 / 4 路用例不能导出。
  `core_upper_n600_l2` 的资产映像约 30 MB，运行包的 `regionNNN.bin` 会比较大（未在板上验证
  分多次 DMA 的耗时）。
- **期望帧来自 `tools/rtl/cases_core.py` 的金模型**（茶壶：`fill` + `stitch_prepared` +
  `render_prepared` + `shade.shade`；胸像：`frame_e2e_upper` 的 `fb` 流），不是查看器截图；
  茶壶的颜色是 u8 / v8 被当 RGB565 的花纹，这是 M6.1 的验收画面，不是最终外观。
- **模拟后端的「核心画出的帧」就是运行包里的期望帧**，所以模拟端到端只证明主机流程与字节序
  自洽，不证明 RTL / 板卡真的画对；真机的逐位一致仍要靠这次上板回答。
- **`sru core-ops` 的 op 记录按主机小端直接 `fread`**，运行包只在 Windows x86 主机上生成；
  换大端主机要改成逐字段解析。
- **PNG 只是回读帧与差异图**，没有做颜色校正 / 缩放；`diff.png` 把相同像素压暗 4 倍、不同
  像素标红，方便找第一处差异。

### 3.11 主机运行时库 `sru_rt`（2026-11-28）

一句话：**主机侧有了可以直接调用的 C 运行时库**。它从 `.sru` 自己排 DDR 映像、建七张表，写寄存器，
送根面片表，启动，等完成，再读回帧，不再依赖仿真导出的 op 序列。五个上板用例改用它重跑，
**每个连跑 4 帧，根面片槽与帧槽轮流用 0 / 1，全部与金模型逐位一致**，帧率与 3.10 节相同。
依据：已定事项第 52、53 条（动画与实时路径在主机上，用编译代码）。

#### 结构

| 文件 | 内容 |
|---|---|
| `board/host/sru_rt.h` | 对外接口（C11）。资产层 `sru_asset_*` 纯离线，设备层 `sru_dev_*` 经 `bar_access.h` 访问板卡 |
| `board/host/rt_asset.c` | 解析 `.sru`（块 CRC、CTRL / PATCH / STENCIL / BAKE（含 BC1 解码）/ DISP_EDGE，JSON 块用 cJSON）、排映像（照 `ddrimage.build_image`）、边界记录（照 `dispedge.boundary_records`）、面片表 / 材质表（照 `cases_shade._pm_stream` / `_pack_mat_row`）、着色配置打包 |
| `board/host/rt_dev.c` | 设备：外壳检查、DMA 主机内存池与描述符引擎（照 `cap_dma.c`）、两路 DDR 分段读写、写表、每帧参数、两个根面片槽、启动 / 轮询完成、读帧 |
| `board/host/rt_tables.h` | 四张常数表与材质行位域，由 `python -m tools.gen_host_tables` 从金模型生成 |
| `board/host/third_party/cjson/` | cJSON 1.7.18（MIT），见该目录的 README |
| `sru/board/rt.py` | ctypes 绑定，只给测试与对拍用 |
| `tools/board_rt.py` | 用运行时库重跑 3.10 节的运行包并逐位比较 |
| `tests/test_host_rt.py` | 10 项离线测试（模拟后端 DLL） |

- 金模型仍是 Python。C 版的映像、表、着色打包都在测试里与 Python 逐字节核对：合成资产覆盖 8 种常数块组合、
  BC1 / RGB565、单张或两张等级表、有无共享边块；正式资产的 30 001 984 字节映像也逐字节相同。
- 寄存器偏移在 C 里抄成常数，测试核对它们与 `profiles/sru_shell.ini`、`sru/board/coreregs.py` 一致。
- 画面宽高从每帧参数读，没有写死 800×600；超过核心上限 800×600 时报错。
- 驱动 1.1 没有中断，「等完成」是轮询核心 `STATUS`，每次轮询是一次 IOCTL（约 3.3 µs）。

#### DDR 布局

| 路 | 字地址 | 内容 |
|---|---|---|
| A | `0x000_1000` 起 | 资产映像（`SRU_TEX_BASE`，基址可换，M6.4 可多份常驻） |
| A | `0x100_0000`、`0x101_0000` | 每帧输入区：根面片表槽 0 / 1，各 4 MiB（16 384 片 × 256 字节） |
| A | `0x110_0000`、`0x111_0000` | 帧缓冲槽 0 / 1 |
| B | `0x000_4000` 起 | G-buffer 载荷区（核心自用） |

**与规范的差别**（[shell-core-interface-v0](spec/shell-core-interface-v0.md) 第 5 节）：规范写的是帧缓冲在 **B 路**两个槽、
由外壳在帧写完后翻转 `FRAME_FRONT` 并置 `IRQ_STATUS[0]`。实际的核心把帧写在 **A 路** `FB_BASE`，外壳里没有
`FRAME_FRONT` 和中断寄存器。这次不改 RTL，所以双槽改由主机每帧写 `FB_BASE` 来切换。这条差异留给 FPGA 结构
优化的会话决定：要么改规范，要么改外壳。

DMA 主机内存池共 12 块，每块 4 MiB：块 0 放状态记录，块 1、2 是根面片槽（调用方直接往里写记录），块 3 用于读帧，
块 4–11 是 32 MiB 暂存区，装资产时分段走这里。

#### 运行命令

```
# 编库（真机 sru_rt.dll + 模拟 sru_rt_mock.dll）
powershell board/host/build.ps1 -Lib
# 常数表改了之后重新生成
python -m tools.gen_host_tables
# 用运行时库重跑运行包（运行包先按 3.10 节 export）
python -m tools.board_rt tmp/board_run/core_mingyue_upper_l2 --frames 4
python -m tools.board_rt tmp/board_run/core_teapot_l2 --mock          # 不要板卡
python -m pytest tests/test_host_rt.py -q
```

#### 上板实测（2026-11-28，`581e6af` 比特流，2 路，FPGA 机）

| 用例 | 4 帧 | `FRAME_CYCLES` | 帧率 | 根面片表 DMA | 等完成（主机） | 读帧 DMA |
|---|---|---|---|---|---|---|
| `core_teapot_l2` | 全部一致 | 1 329 493–1 329 667 | 112.8 | 0.05 ms（88 KB） | 8.87 ms | 1.04–1.10 ms |
| `core_upper_n600_l2` | 全部一致 | 941 919–942 253 | 159.2 | 0.10 ms | 6.29 ms | 1.12–1.22 ms |
| `core_mingyue_upper_l2` | 全部一致 | 3 673 323–3 673 954 | 40.8 | 1.05 ms（4.13 MB） | 24.50 ms | 1.10–1.38 ms |
| `core_mingyue_face_l2` | 全部一致 | 7 093 902–7 094 914 | 21.1 | 1.05 ms | 47.31 ms | 1.08–1.15 ms |
| `core_mingyue_full_l2` | 全部一致 | 4 214 285–4 214 572 | 35.6 | 1.05 ms | 28.10 ms | 1.05–1.19 ms |

- 装资产一次：C 读 `.sru`、排映像、建表共约 0.2 s（Python `read_sru` + `build_image` 约 2.3 s）；30 MB 映像
  DMA 16–30 ms；七张表经寄存器口写约 0.1 s（每项至少写 `TBL_ADDR` 与 `TBL_WE`，面片表 16 384 项占大头；与上一项相同的数据字不重写）；每帧参数逐个读回约 0.3 ms。
- 根面片表 4.13 MB 一次 DMA 1.05 ms（约 3.9 GB/s）；读帧 1.92 MB 约 1.1 ms（约 1.8 GB/s）。两者都远低于一帧的时间。
- 每帧的拍数与 3.10 节 op 序列回放时只差几百拍（DDR 时序抖动），帧内容逐位相同。

**没做到 / 存疑：**

- 每帧串行执行「送表 → 启动 → 等 → 读帧」只在 `tools/board_rt.py` 里；双缓冲重叠在 3.12 节的 `sru_clip` 里做了。
- 本节的根面片表仍由 Python 算（运行包里的预装区）；C 版见 3.12 节。
- 运行时库只在 Windows（驱动 1.1）上编过；`bar_linux.c` 没有 DMA，Linux 上不能用。
- 读帧的 DMA 速度（约 1.8 GB/s）比实验室吞吐测试的 7.1 GB/s 低，原因是一次只传 1.92 MB，固定开销占比大，
  这个量级不影响帧率，暂不优化。
- 茶壶没有 `.sru`。上板时常数表由 C 给，面片表和一行材质取运行包里的值。M6.4 换资产时要给茶壶编一个带材质
  runtime 参数的 `.sru`。

### 3.12 片段回放上板（M6.2，2026-11-28）

一句话：**整条动画链在主机上用编译代码实时跑**，三个内置片段在胸像机位（正式资产全部 16 128 片，不含阴影）
各连续回放 120 帧。每 15 帧取 1 帧读回，共 24 帧，**全部与金模型逐位一致**。整段片段的端到端帧率
40.2–40.8 帧 / 秒，瓶颈是板卡渲染；主机每帧的计算约 4.5 ms，和板卡渲染上一帧重叠。

依据：已定事项第 52、53、58 条。浮点段（Motion State → 表情权重 → 姿态 → 摇摆骨骼 → 量化）以 C 实现
`rt_skel.c` 为金模型；整数段（控制点更新 → 模板展开 → 视图变换 → 提交顺序 → 邻接表 → 打包）由 `rt_cage.c`
实现，与 Python 金模型逐位一致。

#### 每帧循环（`board/host/sru_clip.c`，双缓冲）

1. 主机算第 k 帧：浮点段，然后整数段，根面片表直接写进槽 k%2 的 DMA 主机缓冲。
2. 根面片表经 DMA 进 A 路槽 k%2。此时板卡在渲第 k−1 帧，读的是另一个槽。
3. 等第 k−1 帧完成，立即启动第 k 帧（帧槽 k%2）。
4. 读回第 k−1 帧（帧槽 (k−1)%2）。

期望帧怎么来：`sru_clip` 把每帧的量化输入（权重 Q16、旋转 Q14、平移 Q20）写进 `inputs.bin`。
`tools/board_clip.py` 用同一份输入走 Python 整数金模型，路径与 `frame_e2e_upper` 相同，只是把控制点换成
动画后的，离线渲染出期望帧；同时用 Python 算根面片表，与 C 写出的表逐字节比较。`Golden` 用静止控制点渲出的帧
和根面片表，与 3.10 节 `core_mingyue_upper_l2` 的运行包逐字节相同（2026-11-28 核对）。机位参数也与那个
运行包的寄存器相同。

```
powershell board/host/build.ps1 -Lib          # 另编出 build/sru_clip.exe
python -m tools.board_clip all --clip look_around --out tmp/m6clip/look_around
python -m tools.board_clip all --clip look_around --out tmp/m6clip/nb --no-board   # 只比根面片表，不要板卡
```

#### 上板实测（2026-11-28，`581e6af` 比特流，2 路，150 MHz，i7-5820K 12 线程）

| 片段 | 抽帧（每 15 帧） | 整段帧率 | 板上等待 |
|---|---|---|---|
| `blink_talk` | 8 / 8 逐位一致 | 40.7 | 19.4 ms |
| `look_around` | 8 / 8 逐位一致 | 40.2 | 19.9 ms |
| `expression_combo` | 8 / 8 逐位一致 | 40.8 | 19.4 ms |

主机每帧分项（三段平均，ms）：

| 摇摆骨骼 + 权重 + 量化 | 控制点更新 | 模板展开 | 视图变换 | 提交顺序 | 邻接表 | 打包 | 主机计算合计 | 根面片表 DMA | 等板卡 | 读帧（只在抽中帧） |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.18 | 0.36 | 0.97 | 0.49 | 0.29 | 1.44 | 0.26 | **约 4.0** | 0.66 | 19.6 | 约 1.1 |

- 同一条链用 Python 金模型算约 677 ms / 帧（摇摆骨骼 94、模板展开 419、邻接表 103，等等），C 快约 150 倍。
- 「等板卡」是主机算完下一帧之后还要等的时间，等于板卡一帧约 24.5 ms 减去主机计算与 DMA。
  主机每帧总耗时（含 DMA）约 4.7 ms，不到一帧时间的 1/5。
- 离线（`--no-board`）整段 120 帧，主机链平均 4.6 ms / 帧（含写抽中帧的根面片表），218.9 帧 / 秒。

**没做到 / 存疑：**

- 只验了胸像机位（用户 2026-11-28 定的抽帧方案）。脸部和全身机位只在离线测试里比过根面片表
  （`tests/test_host_cage.py`），没有上板。
- 回放是「尽快跑」，没有按片段的 24 帧 / 秒定时；浮点段按片段的 dt = 1/24 s 推进，与显示节拍无关。
- 读帧只在抽中帧上做；每帧都读回显示是 M6.3 的事，读一帧约 1.1 ms，和渲染重叠，不影响帧率。
- 子代理测时机器上还有别的负载，各段数字是单次实测，没做多次统计。

### 3.13 端到端实时：面捕 → 主机 → 板卡 → 显示（M6.3，2026-11-28）

一句话：**模拟面捕经 UDP 进来，主机 C 程序算动画，板卡渲染，每帧读回贴进 Win32 GDI 窗口，连跑 30 分钟。**
结果：
- 73 302 帧全部读回并显示，没有一次等待失败；
- 帧间隔最长 26.2 ms（中位 24.5 ms），40.7 帧 / 秒；
- 每分钟存的 31 帧全部与金模型逐位一致；
- 发包到窗口贴图完成的延迟中位 53.0 ms、p99 61.9 ms；
- 本进程 GPU 占用 0。

依据：已定事项第 59–64 条。输入只用模拟器（第 60 条），功耗只用软件读数估算（第 59、64 条），不限帧率（第 63 条）。

#### 结构

| 部分 | 文件 | 内容 |
|---|---|---|
| 收包 | `board/host/rt_face.c`（运行时库，`sru_face_*`） | UDP 收包线程只留最新一包，解析 iFacialMocap 文本、Live Link Face ARKit v6 与 MetaHuman v1，转成 Motion State。与 `sru/rig/ipad.py`、`arkit_to_motion` 逐位一致（[animation](animation.md) 第 5 节） |
| 实时程序 | `board/host/sru_live.c` | 每帧取最新一包 → 浮点段 → 整数段 → 根面片表 → 双缓冲上板（同 3.12 节）→ 读回 → CRC32 → `SetDIBitsToDevice` 贴窗口 |
| 编排与验收 | `tools/board_live.py` | 导出机位，启动 `tools/fake_ipad.py` 和 `sru_live`，用 `typeperf` / `nvidia-smi` 采样 GPU，事后用金模型渲染存下的帧并比较，写 `report.json` |
| 测试 | `tests/test_host_face.py` | 8 项（三种格式的解析、转换、随机报文、坏包、收包计数） |

- **显示不用 GPU。** 板卡回读的帧是 32 位 BGRx，正好是 GDI 的 32 位 DIB 格式，不转换直接贴，800×600 贴一次平均 0.31 ms。
  Windows 桌面合成器（DWM）本身总会用 GPU 合成整个桌面，这不属于本进程。
- **浮点段按实际墙钟间隔推进。** 间隔夹在 [0, 0.1] s，摇摆骨骼内部再按 1/60 s 分子步。
  逐位验收不受影响：每个存下的帧都带着它自己的量化输入（`inputs.bin`），整数段以后的部分由 Python 金模型复算。
- **没收到包时用全零（中性）表情。** 某个包转出的 Motion State 有非有限值时，丢掉它，沿用上一帧的输入（计数 `nonfinite_motion`）。
- **「不丢帧」的判定：**
  - 帧号连续，每一帧都读回并显示；
  - 没有等待超时，`STATUS` 只有 done 位（`0x00000002`）；
  - 帧间隔超过中位 2 倍的帧数为 0。

```
powershell board/host/build.ps1 -Lib            # 另编出 build/sru_live.exe（-Mock 时编 sru_live_mock.exe）
python -m tools.board_live run --seconds 1800 --out tmp/m6live/run30
python -m tools.board_live run --seconds 20 --save-every 5 --out tmp/m6live/smoke
python -m tools.board_live analyze tmp/m6live/run30     # 只重做比较与汇总
```

#### 30 分钟连跑（2026-11-28，`581e6af` 比特流，2 路，150 MHz，胸像机位，i7-5820K 12 线程）

输入：`fake_ipad` 用 iFacialMocap 协议，60 包 / 秒，8 秒一圈：眨眼、张嘴、笑、转头。

| 项 | 实测 |
|---|---|
| 帧数 / 时长 | 73 302 帧 / 1 800.0 s，**40.72 帧 / 秒** |
| 丢帧 | 帧号连续，每帧都读回并显示；等待失败 0；`STATUS` 全是 `0x00000002` |
| 帧间隔 | 中位 24.47 ms，p99 25.13 ms，**最长 26.24 ms**；超过中位 2 倍的 0 帧，超过 50 ms 的 0 帧 |
| 板卡一帧 | `FRAME_CYCLES` 平均 3 674 326 拍（24.5 ms） |
| 金模型 | 每 60 s 存 1 帧，**31 / 31 逐位一致** |
| 收包 | 108 008 包，坏包 0，丢包 0，乱序 0 |
| 延迟（发包 → 贴图完成） | 最小 34.2，中位 **53.0**，p95 60.9，p99 61.9，最大 67.4 ms |
| 主机计算 | 平均 4.32 ms / 帧，最大 12.3 ms |
| 芯片温度 | 53.1–53.8 ℃（每 10 s 读一次，风扇常开） |
| CPU | `sru_live` 平均占 2.18 个逻辑核；按占用率 × TDP 粗估 **约 25 W**（2.18 / 12 × 140 W，估算，不是实测） |
| 板卡（FPGA 片上，估算） | `quartus_pow` 对 `581e6af` 的编译结果做无向量估算：**整片 20.9 W**，其中核心动态 7.46 W、器件静态 4.78 W、I/O 动态 3.90 W / 待机 2.30 W、收发器动态 1.40 W / 待机 1.07 W。Quartus 标为低可信度（默认翻转率 12.5%，没有实测翻转数据）。结温用 `--set` 固定为 55 ℃（自动推算按「不带散热器」超过 100 ℃，报错）；跑前跑后 `sru_shell.qsf` 的哈希相同，工程没改。只算 FPGA 芯片，不含板上 DDR4 颗粒、电源转换损耗和风扇 |
| GPU | 本进程在 `typeperf` 的「GPU Engine」计数器里**没有任何引擎实例**（354 次采样），即 3D 占用 0；全系统 3D 平均 2.0%（桌面合成）；显卡整卡占用 1.1%、功耗 50.8 W（空闲水平，这台机器有 RTX 3070，目标机器没有独立显卡） |

各段耗时（平均 / 最大，ms）：

| 摇摆骨骼 | 控制点更新 | 模板展开 | 视图变换 | 提交顺序 | 邻接表 | 打包 | 根面片表 DMA | 等板卡 | 读帧 | 贴图 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.12 / 0.81 | 0.34 / 3.75 | 0.84 / 4.12 | 0.43 / 3.60 | 0.29 / 2.56 | 1.37 / 5.25 | 0.27 / 3.69 | 0.66 / 1.27 | 14.6 / 19.6 | 0.68 / 1.14 | 0.31 / 1.67 |

延迟分段（中位）：
- 发包到收到 0.21 ms（本机回环）；
- 收到到开始计算 8.35 ms：包每 16.7 ms 一个，平均等半个间隔；
- 开始计算到贴图完成 44.9 ms，约两帧。双缓冲下，第 k 帧要等第 k−1 帧画完才启动，画完后在下一轮循环里读回。

显示器扫描再加最多一个刷新周期（60 Hz 为 16.7 ms），软件测不到，没算进去。

**没做到 / 存疑：**

- **输入是模拟器，不是真 iPad**（已定事项第 60 条），真机的网络延迟、抖动和 Wi-Fi 丢包都没测。
  - 用户 2026-11-28 在另一台机器上用真机 iPad Air 4（Live Link Face 1.5+ MetaHuman）经 Python 桥驱动查看器，已经跑通（[animation](animation.md) 第 5 节）。
  - C 版收包已跟进这个格式并与 Python 逐位一致。真机接 `sru_live` 的命令：`--bind 0.0.0.0 --port 11111 --protocol auto`。
- **延迟约两帧，来自双缓冲。** 第 k 帧的输入在开始计算时取。算完（约 4.3 ms）还要等第 k−1 帧画完（平均 14.6 ms），
  然后第 k 帧自己再画 24.5 ms。
  - 改成「等第 k−1 帧画完再取输入、再计算」，延迟能降到约 30 ms；
  - 但主机计算和根面片表 DMA 不再与渲染重叠，帧率会降到约 34 帧 / 秒。
  - 这次按已定事项第 63 条取帧率优先，没做。
- **功耗都是估算：**
  - CPU 是占用率 × TDP；
  - 板卡只有芯片温度，另有 Quartus 的功耗估算（20.9 W，低可信度，见上表）。
  - 板上 LM25066 能测 12 V 输入功率，但 SRU 外壳没有 I2C 主控，读它要改外壳。
- **「等板卡」是轮询。** 驱动 1.1 没有中断，`sru_live` 平均 2.18 个核里约有 1 个花在轮询 `STATUS` 上。
- **只跑了胸像机位。** 脸部特写（21 帧 / 秒）和全身没有做长跑。
- **GDI 贴图不对齐垂直同步**，可能有撕裂。帧率 40.7 而显示器 60 Hz，帧在刷新周期里的位置是漂的。

### 3.14 换资产：茶壶与溟月常驻、同一份比特流切换（M6.4，2026-11-28）

一句话：**同一份 `581e6af` 比特流，不重编、不重新加载**。茶壶和两份溟月常驻，溟月装在 A 路两个基址，按「茶壶 → 溟月@0x1000 →
茶壶 → 溟月@0x80_0000」交替切换 24 次，**每次切换后的帧都与金模型逐位一致**。一次切换（增量写表 + 寄存器）中位约 0.4 ms。

依据：已定事项第 65–67 条。

#### 做法

- **茶壶也是完整的 `.sru`。** 用 `python -m sru.asset.pack --scene teapot --material teapot --out tmp/teapot.sru` 打包：
  - 32 片 Bezier，直接索引；1 个材质；没有贴图，映像 0 字节。
  - 材质 `TEAPOT_MATERIAL` 从 `tools/rtl/cases_core.py` 挪到 `sru/asset/pack.py`，作为唯一来源，上板茶壶用例改为从那里导入。
  - C 从这份 `.sru` 建出的七张表与上板茶壶用例 `core_teapot_l2` 写的逐项相同（`tests/test_host_rt.py`，`tools/board_switch.py` 上板前也核对一次）。
  - 正式资产的编译路径没动，MD5 不受影响。
- **常驻：**
  - 开始时把溟月映像（30 001 984 B）DMA 进 A 路字地址 0x000_1000 和 0x080_0000，各 7.9 ms；
  - 再整张写一遍七张表，101 ms。
  - 茶壶不占 DDR。
- **切换：** 运行时库新增 `sru_dev_update_tables(d, t, pm_rows, mat_rows, &rows)`。
  - 库记着片上七张表现在的内容（影子副本），只写有变化的行。
  - 每份资产只用得到面片 → 材质表的前「面片数」行和材质表的前「材质数」行，只比、只写这些行，其余行保持片上原样。
    茶壶与溟月之间每次只写 33 行：32 行面片表加 1 行材质。
  - 然后 `sru_dev_set_frame` 写资产基址、开关、相机和着色参数，再送这个资产的根面片表、渲染。
  - 核心复位后、或某张表被单独整张写过后，影子作废，下次整张写。
- 两个溟月基址的期望帧是同一帧，说明映像里的地址都是相对基址的，映像不用按基址重排。

```
python -m sru.asset.pack --scene teapot --material teapot --out tmp/teapot.sru
python -m tools.board_run export core_teapot_l2 tmp/board_run/core_teapot_l2          # 期望帧与根面片表
python -m tools.board_run export core_mingyue_upper_l2 tmp/board_run/core_mingyue_upper_l2
python -m tools.board_switch --switches 24 --out tmp/m6switch
```

#### 上板实测（2026-11-28，`581e6af`，2 路，150 MHz）

| 资产 | 次数 | 逐位一致 | 切换（写表 + 寄存器）中位 / 最大 | 其中写表最大 | 根面片表 DMA | `FRAME_CYCLES` |
|---|---|---|---|---|---|---|
| 茶壶 `T` | 12 | **12 / 12** | 0.37 / 0.60 ms | 0.33 ms | 8 KiB，约 0 ms | 1 329 510–1 329 662 |
| 溟月 @0x000_1000 `M1` | 6 | **6 / 6** | 0.43 / 0.49 ms | 0.35 ms | 0.58 ms | 3 673 323–3 674 387 |
| 溟月 @0x080_0000 `M2` | 6 | **6 / 6** | 0.42 / 0.43 ms | 0.29 ms | 0.58 ms | 3 672 645–3 674 995 |

- 第一版整张比对面片表（16 384 行），茶壶全是 0、溟月大多不是 0，每次要写 16 267 行，要 87–108 ms。
  改成只看资产用得到的行之后，降到约 0.3 ms，结果同样 24 / 24 逐位一致。
- 帧拍数与 3.10 节单独跑时相同（茶壶 112.8 帧 / 秒、胸像 40.8 帧 / 秒），切换不影响渲染。

**没做到 / 存疑：**

- 溟月的期望帧是静态胸像（运行包 `core_mingyue_upper_l2`），没有在切换序列里同时跑片段或面捕；`sru_live` 不支持切换（已定事项第 67 条）。
- 「只写用得到的行」依赖一个前提：根面片表里的面片号都小于该资产的面片数，材质号都小于材质数。
  C 的打包按资产自己的面片号写，满足这个前提；手工拼的根面片表不保证。
- 第二份常驻的是同一个溟月资产，不是另一份不同的带贴图资产；两份不同映像同时常驻只验证了茶壶（0 字节）加溟月这一种组合。

### 3.15 真机 iPad 与鼠标视角（2026-11-28）

一句话：**用户的 iPad（Live Link Face 1.5+，MetaHuman v1）经 Tailscale 直接驱动 `sru_live`**，板卡实时渲染，窗口里看得到效果；
窗口加了鼠标视角：左键转、右键平移、滚轮缩放、R 复位（已定事项第 68 条）。

#### 真机 iPad

```
sru_live --asset tmp/m41_shade.sru --shot <shot.json> --out <dir> --bind 0.0.0.0 --port 11111 --protocol auto
```

- 要先放行 Windows 防火墙。新程序第一次监听时，Windows 没弹提示（或者提示没被处理），只进来了开头 7 个包。
  用户用管理员 PowerShell 加了一条只放行 `sru_live.exe`、UDP 11111、专用网络（Tailscale）的入站规则：
  `New-NetFirewallRule -DisplayName "SRU sru_live UDP 11111 (Live Link Face)" -Direction Inbound -Action Allow -Protocol UDP -LocalPort 11111 -Program <仓库>\board\host\build\sru_live.exe -Profile Private`。
- 两次会话的实测：

| 会话 | 时长 / 帧 | 帧率 | 等待失败 | 收包 | 收到 → 贴图完成（只算包龄 < 20 ms 的帧）中位 / p95 / p99 |
|---|---|---|---|---|---|
| 固定机位 | 749 s / 29 942 帧 | 39.97 | 0 | 8 346 包，坏包 0 | 53.4 / 62.3 / 64.4 ms |
| 鼠标视角 | 115 s / 4 409 帧 | 38.21 | 0 | 5 552 包，坏包 0 | 54.3 / 75.3 / 82.5 ms |

- 真 iPad 的包里没有发送时刻，测不到 iPad 端与网络这一段，只能测这台机器收到包之后的部分。
  这部分约两帧，和模拟器时一样（3.13 节）。
- 序号跳号计数（21 934 / 1 252）大多不是丢包：防火墙放行之前，以及 iPad 暂停推流期间，帧号也在涨，都算了进去。
- 帧间隔各有 2–3 次超过中位的 2 倍，最长 442 / 664 ms。当时用户在通过 RustDesk 操作窗口（拖动、切换），没有单独查原因。

#### 鼠标视角

- **C 端，`board/host/rt_camera.c`（`sru_camera_*`）：**
  - 轨道参数（目标点、距离、方位角、俯仰角）经 `look_at`、`rint(× 2^12)` 得到整数视图矩阵；
  - 灯固定在世界里，按 `shade.viewer_lights` 转到视图空间，再归一化成 Q1.14。
  - 这一步属主机浮点段，以 C 为准（同第 58 条）。`tests/test_host_camera.py` 在 2000 组随机视角上对拍，与 Python 的
    `look_at` + `quantize_camera`、`viewer_lights` 逐项相同。
- **每帧流程：**
  - 按当前视角算视图矩阵与灯光，根面片表用这个视图矩阵；
  - 视角变了，就在等上一帧画完之后、启动这一帧之前重写每帧参数（`sru_dev_set_frame`）。
- **初始视角：** 来自机位文件新加的 `eye` / `target`（`tools/board_clip.py::shot`）。重算出的视图矩阵与文件里的相同，才打开鼠标视角，所以不动鼠标时与原来逐位相同。
- **金模型复算：** 存帧时另写 `camera_NNNN.json`，存那一帧的整数视图矩阵与灯光方向。`tools/board_clip.py` 的金模型（`Golden.set_camera`）直接用这些整数复算期望帧。

#### 逐位比较

- 鼠标视角会话每 5 s 存 1 帧，共 24 帧，含 15 个不同视角：**24 / 24 逐位一致**。
- 固定机位的真机会话每 10 s 存 1 帧，共 75 帧：**75 / 75 逐位一致**。
- 不动鼠标的 15 s 冒烟测试：4 / 4 逐位一致。

**没做到 / 存疑：**

- 没有限制视角范围内一定画得对（比如近平面附近、钻进模型里）。距离限制在 0.3–6 m，俯仰限制在 ±85°，超出这个范围的情况没测。
- 视角变化时的帧率略低（38.2 帧 / 秒，固定机位 40）。不同视角下画面的覆盖面积不同，板卡一帧的拍数随之变化（平均 3 869 629 拍）。

### 3.16 发布包 v1.0.0（2026-11-28）

一句话：M6 完成时的可用比特流、主机工具、驱动和资产打包在 GitHub Release `v1.0.0`
（<https://github.com/flufy3d/SRU/releases/tag/v1.0.0>），作为备份，也给没有建模机 / FPGA 工具的人直接上板用。

| 附件 | 内容 | SHA-256 |
|---|---|---|
| `sru-v1.0.0-bitstream.zip` | `sru_shell_581e6af.sof`（3.10 节那一份，与 `tmp/m6/sru_shell_581e6af.sof` 相同）+ Quartus 综合 / 布局 / 时序 / 功耗摘要 | zip `67c1dd125fb261c9660d454f524bfb2cd3c3cbb1336a0d4e395fa200ce37f29f`；`.sof` `05575857484f688d588c823064f9752ebee089718ac61325f9577cfe847226a8` |
| `sru-v1.0.0-host-windows.zip` | `sru_host.exe`、`sru_live.exe`、`sru_clip.exe`、`sru_rt.dll`（从发布提交重编）、`profiles/sru_shell.ini`、`sru_rt.h`、三个机位文件、内置片段；硬件实验室的 `pcie_bar` 驱动 1.1.0.0（测试签名的 `.sys/.inf/.cat` 与公钥证书 `.cer`，**不含私钥**） | `beb87d15dddd50e94872cfc4f9c48a6d0ee1448216de67337b2abba4d2d5012f` |
| `sru-v1.0.0-assets.zip` | `teapot.sru`、`mingyue_5000.sru`（MD5 `f399d243c28851d43e8111feb4805bf7`）、`m41_shade.sru`；溟月两份按 CC BY-NC-SA 4.0 | `dace8d3b95a056bd23ad61bfd312b6e7e02fd5e3266bc66c28d325af4961c3d3`（各 `.sru` 的哈希见 Release 的 `SHA256SUMS.txt`） |

- 2026-11-28 补发：说明文字补了新电脑的一次性准备（Windows 10 19041+、CPU 要 AVX2、BIOS 开 Above 4G 与 Gen3、关 Secure Boot、
  Quartus Pro 25.1 Programmer 加实验室的 Catapult JTAG 插件 `scripts/install-usb-blaster-plugin.ps1`），并写明还没在全新电脑上从头验证过；
  只改了 zip 里的 `README.txt`，二进制没变，比特流与主机两个 zip 重新上传，上表是新哈希（资产 zip 没变）。
- 打包脚本没进 `tools/`（一次性操作）；每个 zip 里有 `README.txt` 写上板步骤，与本文 3.10 节清单一致。
- 顺带修了 `board/host/build.ps1`：不带参数编 `sru_host.exe` 时，局部变量 `$lib` 与开关 `$Lib` 同名
  （PowerShell 变量名不分大小写），报 `Cannot convert value "System.Object[]" to type SwitchParameter`；改名 `$linkLibs` 后通过。
  这个错是 2026-11-28 加 `-Lib` 时引入的，`-Lib` 与 `-Mock` 两条路径不受影响，所以测试没发现。

## 4. 已知问题与待办
- **FPGA 机 `tmp/` 在 2026-11-28 被误删过一次。** 原因：子代理的 git worktree 里有指向主仓库 `.venv`、`tmp/`
  的目录联接，`git worktree remove --force` 顺着联接删掉了真目录的内容。恢复情况：
  - 资产与控制笼：从建模机重新拷来 `tmp/sru_handoff_assets.zip`（MD5 与 [setup](setup.md) 一致），
    解压后 `tmp/mingyue_5000.sru` 的 MD5 仍是 `f399d243…`。
  - `.venv`：按 setup 第 2 节重建，全量 pytest 862 通过、77 跳过。
  - `tmp/m6/sru_shell_581e6af.sof`：从 `board/shell/output_files/sru_shell.sof` 重新另存。它生成于 02:43，
    落在第八次整片编译的时间段内，之后没有 RTL / 工程改动。
  - 运行包与片段输出：重新导出、重跑。五个用例各 4 帧、三个片段各 8 个抽帧，仍全部逐位一致，帧率不变。
  - 没能恢复：`tmp/m6/` 里其余另存的旧比特流（`66ebd08`、`789f38d`、`35272d2`、`3f91676_seed3`）和
    时序分析脚本。上文提到它们的地方只作历史记录；要用 `66ebd08` 得在那个提交上重编。
  - 以后删 worktree 之前，先 `rmdir` 掉里面的联接。
- **帧率数字只含填充；读出段已解决（2026-11-25 更新）。** [hardware-budget](hardware-budget.md) 2.1 节的
  4 路帧拍数（胸像 2 957 204 等）是「放行输入到通路空闲」的拍数。之后还要读出 G-buffer、着色、写帧：
  - G-buffer 读出已改成流式（每个 512 位字一条 DDR 读、多字在途），48 万像素约 51.1 万拍（含着色与
    30 000 字帧写出；4 路 `rlat = 80` 时 51.07 万拍，基本不变）。仿真见 3.8 节的拍数表。
  - 按这个数字，胸像整帧约 2.96M + 0.51M = 3.47M（43 帧 / 秒，仍过 30 帧线）、全身约 3.94M（38 帧 / 秒）、
    脸部约 6.07M（25 帧 / 秒，离 30 帧差 18%）。茶壶整帧约 1.12M（134 帧 / 秒）。
  - 剩下的待办：着色每拍一个像素的下限（48 万拍）与「读出 + 着色 + 写出」还不与填充重叠；要做
    30 帧以上的余量或脸部，得把着色并行（每拍两个像素）或与下一帧填充重叠，等上板校准之后定。
- **每像素一次 DDR 读的代价已经在 2026-11-25 解决（仿真，见 3.8 节的拍数表）。** 茶壶整帧
  480 000 个像素里 124 702 个被覆盖，`shade_cycles` 从 533 万拍降到 51.1 万拍；胸像 600 片从
  361 万降到 51.1 万。4 路对读出没有额外好处（每一路各读各的像素），但每一路每 64 个全局像素
  才收到两个字，4 项字缓冲就够盖住 80 拍延迟。
- PR 区能圈进多少 M20K 没有实测。单路顶层用 2 490 块（器件共 2 713 块），4 路估计更多；静态区自己也要用一些，
  PR 区又不能包含 I/O 列。要用试布局实测，放不下时如实报告（已定事项第 49 条）。
- 每次 JTAG 加载 `.sof` 之后要热重启主机，主持代理的会话会断；加载前先和用户确认（`AGENTS.md`）。
- 控制点更新（动画）、光源通道、alpha、描边没有 RTL；帧末 flush 靠连续等 64 拍（[rtl](rtl.md) 4.11 节）。
