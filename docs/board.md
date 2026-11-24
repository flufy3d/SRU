# 板级工程（外壳、主机工具、上板）

一句话：2026-11-24 开始；外壳与核心的接口已定稿（本文第 2 节），外壳的 DDR 通道、PCIe DMA 桥与 PCIe 端口单元
（BAR0 寄存器 + 描述符引擎）已在仿真里完成，Quartus 工程还没有；主机工具已从硬件实验室复制并加 SRU 命令、
只在模拟后端上测过（3.1 节），没有上过板。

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
| 外壳 Quartus 工程（Platform Designer 脚本、引脚、PR 区、时序约束） | 未开始 |
| 测试核心（测试图案、DDR 部分掩码、DDR 读延迟直方图） | 未开始 |
| `sru_core`（寄存器块、根面片送入、DDR 口适配、流式读出） | 未开始 |
| 主机工具 `board/host/` | 2026-11-24：从实验室 `host/` 复制 C 源码并加 SRU 命令；模拟后端离线测试 16 项通过，**没有上板**（3.1 节） |
| 4 路顶层布局布线 | 未做（只综合过，估 76% ALM） |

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
`sru ddr-verify`、`sru coretest rw|be|lat|frame`、`sru frame-check`；`dma info|run|bench` 和
`load-pr` 保留。DDR 传输一次最多 63 × 4 MB（块 0 放状态记录），更大的文件自动分多次。每条命令先检查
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
  两个口的读侧轮转仲裁，被选中的命令先进一级输出寄存器，再由寄存器直接驱动 `e_read / e_write / e_addr /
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

## 4. 已知问题与待办
- **帧率数字只含填充，不含读出与着色（2026-11-24 读代码发现，未实测）。** [hardware-budget](hardware-budget.md) 2.1 节的
  4 路帧拍数（胸像 2 957 204 等）是「放行输入到通路空闲」的拍数。之后还要读出 G-buffer、着色、写帧：
  - `sru_gbuf_lanes` 的读出是每像素一次 DDR 读、一次只有一个请求在途（`sru_zbuf_split` 的随机读口）。仿真里 DDR 模型的读延迟只有 1–8 拍；
    上板后每次读要过两次跨时钟域和 EMIF，估计几十拍，48 万像素就是一千万拍以上，比填充还长。
  - 改成连续发读命令（每个字 8 个像素，6 万次读）之后，瓶颈是着色每拍一个像素：至少再加 48 万拍。
    按这个下限，胸像约 344 万拍（43.6 帧 / 秒）、全身约 391 万拍（38.4）、脸部约 604 万拍（24.8，离 30 帧差 21% 而不是 11%）。
    茶壶（填充约 60 万拍）不受影响。
  - 待办：流式读出（排进核心的任务）；着色并行（每拍两个像素）或与下一帧的填充重叠，等上板校准之后和脸部缺口一起定。
- PR 区能圈进多少 M20K 没有实测。单路顶层用 2 490 块（器件共 2 713 块），4 路估计更多；静态区自己也要用一些，
  PR 区又不能包含 I/O 列。要用试布局实测，放不下时如实报告（已定事项第 49 条）。
- 每次 JTAG 加载 `.sof` 之后要热重启主机，主持代理的会话会断；加载前先和用户确认（`AGENTS.md`）。
- 控制点更新（动画）、光源通道、alpha、描边没有 RTL；帧末 flush 靠连续等 64 拍（[rtl](rtl.md) 4.11 节）。
