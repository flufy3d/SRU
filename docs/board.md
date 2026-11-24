# 板级工程（外壳、主机工具、上板）

一句话：2026-11-24 开始；外壳与核心的接口已定稿（本文第 2 节），RTL、Quartus 工程还没有，
主机工具已从硬件实验室复制并加 SRU 命令、只在模拟后端上测过（3.1 节），没有上过板。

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
| `sru_ddr_chan`（外壳，每路 DDR 的两口跨时钟域 + 仲裁） | 未开始 |
| `sru_dma_ddr` 与 DMA 引擎（外壳；引擎复制自实验室 `projects/07_dma`） | 未开始 |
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
