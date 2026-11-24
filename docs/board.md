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
| `sru_ddr_chan`（外壳，每路 DDR 的两口跨时钟域 + 仲裁） | ✅ 2026-11-24：三个 RTL 单元与四个仿真用例完成，4 用例 × 3 种子 × 3 反压全部通过（仿真，不是板卡）；见 3.2 节 |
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
