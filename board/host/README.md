# SRU 外壳的主机工具 `sru_host`

一句话：这是从硬件实验室的主机工具 `fpga1768` 复制进来、再加 SRU 命令的版本；它按 SRU 外壳的
BAR0（`0x0000`–`0xFFFF`）访问两路 DDR、测试核心 / 渲染核心寄存器窗口和 PR 控制器。
**2026-11-27 起在板卡上实测**（M6 全部完成，[`docs/board.md`](../../docs/board.md) 3.10–3.15 节）。本目录另有运行时库 `sru_rt`（`build.ps1 -Lib`，同时编出 `sru_clip.exe` 与 `sru_live.exe`）。渲染核心的上板回放流程
（运行包、`sru core-ops`、上板清单）见 [`docs/board.md`](../../docs/board.md) 3.10 节。

相关文档：[`docs/board.md`](../../docs/board.md)（外壳寄存器与 DDR 地址映射）、
[`docs/setup.md`](../../docs/setup.md)（驱动与板卡环境）。

## 来源与复制范围

来源仓库：`MS-FPGA1768-Hardware-Lab`，原路径 `host/`，对方提交 `3c131eb`，复制日期 2026-11-24。
每个复制的文件头都写了来源和相对原文的改动；原有的英文注释保留。

| 文件 | 相对原文的改动 |
|---|---|
| `fpga1768.c` | 程序名与帮助改成 `sru_host`；去掉 `persona`、`ddr`、`flash-dump`、`i2c`、`retimer` 命令；加 `sru` 命令；probe/info 改用 `CORE_STATUS`；配置键按 SRU 外壳检查 |
| `core.c` | 只改报错文字里的程序名 |
| `profile.c` / `profile.h` | 无逻辑改动（注释里的路径改为 `board/host/`） |
| `bar_access.h` | 注释补充模拟后端；接口不变 |
| `bar_windows.c` | 驱动接口头文件改为本目录的 `pcie_bar.h` |
| `bar_linux.c` | 只改 DMA 报错里的文档路径；代码不变 |
| `pcie_bar.h` | 从 `projects/02_pcie_pio/driver/pcie_bar.h` 复制，内容相同（IOCTL、结构体、GUID 不能改） |
| `sha256.c` / `sha256.h` | 无功能改动 |
| `cap_temp.c` | 无功能改动 |
| `cap_pr.c` | PR 基址由配置提供（SRU 在 `0x2000`）；原 persona 检查改成 `CORE_STATUS`（`0x304`）；`load-pr` 后的 persona 测试改成核心状态检查 |
| `cap_dma.c` | 把主机内存池、块表编程、单次传输和状态轮询抽成共用函数（`dma_pool_*`、`dma_transfer`）；`dma run/bench` 行为不变 |
| `build.ps1` | 输出 `build\sru_host.exe`；`-Mock` 编 `build\sru_host_mock.exe`；源文件表同步 |
| `Makefile` | 目标 `sru_host`；`MOCK=1` 编 `sru_host_mock` |

没有复制的模块：`cap_persona.c`、`cap_ddr.c`、`cap_flash.c`、`cap_i2c.c`、`cap_retimer.c`。它们对应的命令已从命令表删除。

新写的文件：`cap_sru.c`（SRU 命令）、`bar_mock.c`（离线模拟后端）、
`profiles/sru_shell.ini`（SRU 外壳配置）、`tests/test_board_host.py`（离线测试）。

## 构建

需要 gcc（MSYS2 UCRT64 或其它 MinGW-w64），放在 `PATH` 上，或用环境变量 `CC` 指定。

```powershell
# 真机版本（Windows，走实验室的 KMDF 驱动 1.1）
.\build.ps1                       # -> build\sru_host.exe

# 离线模拟版本（不访问板卡、不装驱动）
.\build.ps1 -Mock                 # -> build\sru_host_mock.exe
```

Linux 后端（`bar_linux.c`）沿用实验室的方式，**这次没有在 Linux 上编译过**：

```bash
make -C board/host                # -> board/host/sru_host
make -C board/host MOCK=1         # -> board/host/sru_host_mock
```

编译选项是 `-O2 -Wall -Wextra -std=c99`；Windows 上额外 `-static` 和 `-lsetupapi`。

## 命令

```
sru_host [--bdf BDF] [--profile NAME] <command> [args]
  list / probe / info / read / write / temp / selftest
  load-pr FILE                         [PR]
  sru ...                              SRU 外壳命令（见下）
  dma info|run|bench                   [DMA] 实验室的吞吐测试，命令不变
```

SRU 命令：

| 命令 | 作用 |
|---|---|
| `sru status` | 打印 `DDR_STATUS`、`CORE_STATUS`、`CORE_CTRL`、`DMA_WR_WORDS`/`DMA_RD_WORDS`/`DMA_ERR` 的解码结果和温度 |
| `sru core-reset on\|off` | 写 `CORE_CTRL[0]`，保持 / 释放核心复位 |
| `sru ddr-write a\|b BYTE_ADDR FILE` | 文件经 DMA（H2D）写到这一路；文件长度补 0 到 64 的倍数 |
| `sru ddr-read a\|b BYTE_ADDR LENGTH FILE` | 经 DMA（D2H）读出存成文件；`LENGTH` 可带 K/M/G |
| `sru ddr-fill a\|b BYTE_ADDR LENGTH VALUE32` | 先在主机内存填常数，再经 DMA 写入 |
| `sru ddr-verify a\|b BYTE_ADDR FILE` | 读回比较，打印第一个不同的字节地址与两边的值；不同时返回 4 |
| `sru coretest rw\|be\|lat\|frame [--ch a\|b] [--addr W] [--count N] [--seed S] [--gap G] [--timeout SEC]` | 配好测试核心寄存器、启动、轮询 `STATUS`，打印错误、拍数与 MB/s；`lat` 另打印最小 / 平均 / 最大和直方图 |
| `sru core-ops FILE [--timeout SEC]` | 经 BAR0 核心窗口（`0x1000 + 字地址 × 4`）回放渲染核心的 op 序列：写、读并按掩码比较、等完成、延时、打印统计；返回 0 全部一致 / 4 有不一致 / 其它错误 |
| `sru frame-check BYTE_ADDR SEED [--save FILE]` | 从 A 路读回 1 920 000 字节，与主机按同一式子算出的期望帧逐字节比较；`--save` 保存原始字节 |

约定：

- DDR 的起始地址与长度必须是 32 的倍数；建议 64 对齐。`ddr-write` / `ddr-verify` 会把文件补 0 到 64 的倍数。
- DMA 看到的地址：`bit32 = 1` 是图案窗口；`bit32 = 0` 是 DDR，`bit31` 选 A/B，`bit30:0` 是路内字节地址。
- 每条 SRU 命令先检查 `SHELL_ID`、CAPS 和驱动要求的 `ID`（`0x50434945`）；DDR 命令还要求这一路
  `DDR_STATUS[0] = 1` 且 `[1] = 0`（校准成功、没有失败）。
- DMA 的主机内存池一块 4 MB。块 0 放两个 16 字节状态记录（H2D 在 +0、D2H 在 +64），数据用块 1 起，
  所以一次传输最多 **63 × 4 MB = 252 MiB**；更大的文件自动分多次传输。
- 测试核心的 `frame` 固定写 A 路 30 000 字（800×600）；`frame-check` 的期望像素为
  `R = (x & 0xFF) ^ (SEED & 0xFF)`、`G = (y & 0xFF) ^ ((SEED >> 8) & 0xFF)`、
  `B = (((x >> 8) & 3) << 6) | (((y >> 8) & 3) << 4) | ((((x >> 4) ^ (y >> 4)) & 1) ? 0xF : 0)`，
  打包按 `sru/core/framebuf.py::pack_frame`（每像素 `B, G, R, 0`，行优先）。

退出码沿用实验室工具：0 成功；1 设备 / BAR0 / DMA 内存分配失败；2 用法或文件错误；3 位流或 CAPS 不符；
4 数据错误；5 BAR0 访问错误；6 超时或中止；7 PR 状态不是 SUCCESS；8 PR 前后 link/BAR0 变了。

### `sru core-ops` 的记录格式

`FILE` 由 `tools/board_run.py export` 生成，每条记录 24 字节小端：
`op` / 字地址 / 写值 / 期望 / 掩码 / 参数（当前 0）。op 码与 `rtl/tb/top/tb_core.sv`
相同：

| op | 含义 |
|---|---|
| 0 | 写：`BAR0[0x1000 + 字地址 × 4] = 写值` |
| 1 | 读：掩码非 0 时要求 `(读值 & 掩码) == (期望 & 掩码)`；掩码 0 只读（`read_any`） |
| 2 | 等完成：轮询核心 `STATUS`，`busy = 0` 且 `done = 1` 为完成；写值是轮询次数上限（0 = 不限），另有 `--timeout` 墙钟上限 |
| 3 | 延时：写值是 `clk_sru` 拍数，主机按 `CLK_HZ` 折成睡眠 / 短忙等 |
| 4 | 导出：主机什么都不做（帧由 `sru ddr-read` 读回） |
| 5 | 打印：把之前 `read_any` 的寄存器按一行 `CORE_STAT name=value ...` 输出 |

执行前检查 `SHELL_ID`、CAPS（DDR4 + PR）、两路 DDR 校准、`CORE_STATUS` 的核心标识
`0x5301` 与复位位、核心窗口的 `ID`。读比较不一致时打印
`CORE_MISMATCH addr=... name=... got=... exp=... mask=...`（最多 64 条），最后打印
`CORE_OPS ops=... reads=... mismatches=...`。同目录的 `regnames.txt`（字地址 + 名字）
用来给出寄存器名；没有这个文件时按地址打印。

## 运行时库 `sru_rt`（2026-11-28）

`sru_host.exe` 是命令行工具。实时程序要链接的是运行时库：接口在 `sru_rt.h`，实现在 `rt_asset.c`
（`.sru` 解析、DDR 映像、核心的表）和 `rt_dev.c`（DMA、寄存器、每帧流程），JSON 解析用
`third_party/cjson/`（MIT），常数表在 `rt_tables.h`（`python -m tools.gen_host_tables` 生成）。

```powershell
.\build.ps1 -Lib     # -> build\sru_rt.dll（真机）与 build\sru_rt_mock.dll（模拟后端）
```

动画链：`rt_skel.c`（浮点段，金模型）与 `rt_cage.c`（整数段）；`sru_clip.c` 是片段回放程序（`build.ps1 -Lib` 一起编出 `build\sru_clip.exe`，见 `docs/board.md` 3.12 节）。

面捕输入：`rt_face.c`（UDP 收包线程、iFacialMocap / Live Link Face 解析、ARKit → Motion State，链接 `ws2_32`）。
`sru_live.c` 是端到端实时程序：面捕 → 动画链 → 板卡 → 每帧读回 → Win32 GDI 窗口（不用 GPU）。
`build.ps1 -Lib` 编出 `build\sru_live.exe`，`build.ps1 -Lib -Mock` 编出模拟后端的 `build\sru_live_mock.exe`。
两个程序读机位 JSON 的代码共用 `shot_json.c`。说明见 `docs/board.md` 3.13 节。

鼠标视角：`rt_camera.c`（`sru_camera_*`，轨道相机 → 整数视图矩阵与视图空间灯光），`sru_live` 窗口里左键转、右键平移、滚轮缩放、R 复位，见 `docs/board.md` 3.15 节。

换资产：`sru_dev_update_tables` 记着片上七张表的内容，只写资产用得到的行里有变化的那些；
多份资产的映像可以用不同 `tex_base` 常驻 A 路。验收工具 `tools/board_switch.py`，见 `docs/board.md` 3.14 节。

Python 只在测试里经 `sru/board/rt.py`（ctypes）调用它。设计、DDR 布局、上板实测见
[`docs/board.md`](../../docs/board.md) 3.11 节，离线测试是 `tests/test_host_rt.py`。

## 配置文件

`profiles/sru_shell.ini` 按 `docs/board.md` 的 SRU 外壳寄存器表写成。键名沿用实验室的约定，
模块只按 `section.key` 查偏移：

| 段 | 内容 |
|---|---|
| `[profile]` | `name = sru_shell`、`shell_id = 0x53525501`、`caps = 0x00000015` |
| `[regs]` | `0x000`–`0x2FF` 的外壳寄存器、`0x300`–`0x318` 的 SRU 新寄存器、`0x800` 的主机内存块表、`0x2000` 的 PR 控制器 |
| `[sru]` | 新增外壳寄存器的偏移、核心窗口基址 `0x1000`、DDR 字大小 64 与每路 2 GiB |
| `[dma]` | H2D/D2H 块与检查器的块内偏移、`VERSION`、图案窗口基址 |
| `[pr]` | `alt_pr` 的 `CSR_VERSION = 0xAA500003` |
| `[core]` | 渲染核心的 `ID = 0x00015301`、`CTRL` / `STATUS` / `CLK_HZ` / `LANES` / `FB_BASE` 偏移 |
| `[coretest]` | 测试核心的寄存器偏移（相对 `0x1000`）、`ID = 0x00015401`、`CLK_HZ = 150000000`、帧几何 |

`cap_pr.c` 用 `regs.pr_*`（`0x2000` 起），`cap_dma.c` 用 `regs.dma_chunk_table`（`0x800`）；
这两个模块没有写死偏移。PR 之后的检查读 `sru.core_status`（`0x304`），不是实验室的 persona 寄存器。

搜索路径与实验室工具相同：`FPGA1768_PROFILES`、`<exe>/profiles`、`<exe>/../profiles`、
`./profiles`、`./host/profiles`。在仓库根目录运行 `board/host/build/sru_host.exe` 时，
`<exe>/../profiles` 就是 `board/host/profiles`，不用设环境变量。

## 模拟后端

`bar_mock.c` 实现同一套 `bar_access.h` 接口，行为按 `docs/board.md`：

- 外壳寄存器、`CORE_STATUS` / `CORE_CTRL`、PR 控制器、主机内存块表都按表响应；
- 两路“模拟 DDR”稀疏地按 64 字节字存放在哈希表里；
- DMA 的 H2D / D2H 直接在主机内存块与模拟 DDR 之间拷贝，状态记录照常写进主机内存；
- 四个测试核心测试都给出确定性结果：`rw` / `be` 报 0 错误，`lat` 产生延迟直方图，
  `frame` 真的把 800×600 图案写进 A 路，供 `frame-check` 读回；
- 设 `SRU_MOCK_CORE=render`（或给了 `SRU_MOCK_CORE_FRAME`）时，核心窗口模拟 2 路渲染
  核心 `sru_core`：只读寄存器按 `sru/board/coreregs.py` 返回（`LANES = 2`、`CLK_HZ =
  150000000`、统计值是固定数字），RW 寄存器可写可读；写 `CTRL[0]` 启动后第 4 次读
  `STATUS` 置 done；`SRU_MOCK_CORE_FRAME` 给一个 1 920 000 字节的文件时，启动那一拍
  把它抄进模拟 A 路 DDR 的 `FB_BASE` 字地址处（字地址取自核心寄存器 `0x1054`）；
- 模拟 DDR 落到一个文件，所以 `ddr-write` 与 `ddr-read` 分属两个进程时数据还在：
  `SRU_MOCK_DDR`（默认 `tmp/sru_mock_ddr.bin`）。

```bash
# 在仓库根目录
export FPGA1768_PROFILES=board/host/profiles
export SRU_MOCK_DDR=tmp/sru_mock_ddr.bin
board/host/build/sru_host_mock.exe selftest
board/host/build/sru_host_mock.exe sru status
```

`bar_mock.c` 只用于离线测试，**不要用它判断板卡行为**。注入错误的开关：

| 环境变量 | 效果 |
|---|---|
| `SRU_MOCK_CORE=render` | 核心窗口从测试核心切到 2 路渲染核心（`core-ops` 用） |
| `SRU_MOCK_CORE_FRAME=FILE` | 渲染核心启动时把 FILE 当成画好的帧写进 A 路 `FB_BASE`；也自动切到渲染核心模式 |
| `SRU_MOCK_INJECT=coretest-error` | 下一次 coretest 报 1 个数据错误（`STATUS[2]`，`ERR_*` 有值） |
| `SRU_MOCK_INJECT=coretest-hang` | coretest 一直忙，用来测 `--timeout` 与中止 |
| `SRU_MOCK_INJECT=core-hang` | 渲染核心一直忙，用来测 `core-ops --timeout` |
| `SRU_MOCK_INJECT=d2h-corrupt` | 让第一次 D2H 读回的第一个字节取反，用来测 `ddr-verify` 的失败路径 |
| `SRU_MOCK_CHUNKS=N` | 把模拟外壳的块表项数改成 N（2–64，默认 64），用来在较小文件上测「分多次传输」 |

模拟后端的寄存器每次进程启动都复位；只有 DDR 内容跨进程保留。

## 测试

```bash
.venv/Scripts/python.exe -m pytest tests/test_board_host.py tests/test_board_run.py -q
```

2026-11-24 实测 `test_board_host.py`：**16 passed，5.30 s**（包含编译）；
2026-11-27 加上 `test_board_run.py` 后两个文件合计 **24 passed，15.27 s**。测试按
「PATH → `CC` → 常见 MSYS2 位置」找 gcc，找不到就跳过；它把 `bar_mock.c` 和其余源文件
编到 pytest 的临时目录，然后跑：

- `selftest`；
- `sru status`；
- `ddr-write` → `ddr-read` 比较文件；
- 缩小模拟块数后的 9 MiB 文件（走「一次装不下、分多次传输」）；
- `ddr-verify` 的相同 / 不同两种；
- `load-pr` 在模拟 PR 控制器上走一遍（验证 `0x2000` 基址和 `CORE_STATUS` 检查）；
- `coretest` 的 `rw` / `be` / `lat` / `frame`；
- `coretest frame` → `frame-check`，并把读回的 1 920 000 字节再和 Python
  `sru/core/framebuf.py::pack_frame` 算出的期望帧比一次；另测一次种子不符的失败路径；
- 注入 `coretest-error`、`coretest-hang`、`d2h-corrupt` 时返回码非 0；
- `tests/test_board_run.py`（2026-11-27）：`core-ops` 的写 / 读比较 / 等完成 / 超时，
  用模拟后端把 `core_teapot_l2` 的运行包端到端跑 `board_run.py run`（得到 0），
  改一个像素的帧得到 4 并报对像素坐标，注入 `core-hang` 很快返回非 0。

## 没有做到 / 上板前要注意

- 上面的数字来自模拟后端；板卡实测（2026-11-27 起）见 [`docs/board.md`](../../docs/board.md) 3.10–3.15 节，
  上板清单在 3.10 节。
- Windows 后端依赖实验室的 KMDF 驱动 1.1（`1172:E003`）；驱动安装、签名、热重启后 64 位 BAR 的分配
  沿用实验室流程，本工具没有改动驱动。
- Linux 后端这次没有编译、没有测试；Linux 没有 DMA 内存分配，所以 `sru ddr-*` 和 `dma run` 在 Linux 上
  会停在 `bar_dma_alloc`，这是实验室工具本来的限制。
- `dma run --mode ram` 在 SRU 外壳上没有意义（`RAM_BYTES = 0`），会被拒绝。
- `frame-check` 只读 A 路；`coretest frame` 固定写 A 路。
- 模拟后端的 `STATUS`、`DDR_STATUS`、延迟直方图、拍数都是按规格造的，不是实测；上板后先用
  `sru status`、`probe`、`coretest rw` 小批量核对，再跑 `frame`。
- 第一次上板最可能出问题的地方：PR 控制器基址 `0x2000` 与 `alt_pr` 的地址译码、`CORE_STATUS` 的
  核心标识是否在 PR 后变成 `0x5401`、DDR 的 64 字节字与 DMA 桥的 32 字节对齐、以及 63 个数据块的
  块表回绕（`CHUNK0 + off/4MB` 对 64 取模）。
