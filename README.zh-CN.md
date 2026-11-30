# SRU — Surface Rendering Unit

[English](README.md) | **中文**

一张自己设计的通用 FPGA 显卡：底层原语不是三角形，而是**双三次面片加位移图**，
用只含加法器的前向差分切成亚像素采样点，经微四边形精确覆盖写入 z-buffer。在 300 元的二手 Catapult v3
（Arria 10 GX 1150）上以 800×600 实时渲染溟月，由 iPad 面捕和动作片段驱动，渲染全程不经过 GPU。

![板卡实拍输出：全身、胸像、脸部](docs/images/hero.png)

**2026-11-28：M0–M6 全部完成，真机 iPad 直接驱动板卡渲染。** 上面三张都是板卡经 PCIe 读回的帧。

- **没有三角形。** 16 128 个双三次面片 + 位移图，任何距离轮廓都是光滑曲线；切分只用加法器。
- **逐位一致。** 每个硬件环节先有整数金模型（`sru/`），RTL 仿真和板卡输出都与它逐位相同：
  iPad 实时 75/75 帧、鼠标视角 24/24 帧、30 分钟连跑抽帧 31/31 帧，差异像素都是 0。
- **实时。** 2 路渲染核心 @ 150 MHz：胸像 40.8 / 全身 35.6 帧 / 秒；模拟面捕发包到上屏延迟中位 53 ms；
  主机端 C 运行时每帧约 4 ms；显示走 GDI，GPU 占用 0。
- **便宜。** 二手 Microsoft FPGA 1768 加卡，板卡资料见[硬件实验室](https://github.com/flufy3d/MS-FPGA1768-Hardware-Lab)。

| 真机 iPad 面捕驱动（板卡实拍帧） | 板卡帧 vs 金模型 |
|---|---|
| <img src="docs/images/live_ipad.gif" width="360" alt="iPad 面捕驱动的板卡输出" /> | <img src="docs/images/bitexact.png" width="480" alt="板卡帧与金模型逐位一致" /> |

![数据流：离线资产编译 → 主机 C 运行时 → FPGA 固定功能流水线](docs/images/pipeline.svg)

比特流、主机工具、驱动和资产的打包下载见 [Releases](https://github.com/flufy3d/SRU/releases/latest)。

原代号 NRU / GenGPU。

> **2026-11-14 重新出发**
>
> 项目不再走神经网络渲染路线。A 阶段的神经网络代码和结果在标签 `neural-a-stage-final`，
> B 阶段 H3 教师实验在分支 `backup/b8-full-2026-11-13`，都不再维护。
> 保留并继续使用的是 Motion State v0（18 维）、iPad 面捕接收和 VRM 查看器。

## 目标角色：溟月

<img src="docs/images/reference_viewer.png" width="720" alt="VRM 查看器里的溟月（DeepSeek-chan）与 18 维控制面板" />

<sub>模型：DeepSeek-chan（CC BY-NC-SA 4.0；原作「溟月」上善无形 / 女仆设计 ZipZipPipe / 3D 模型 ニケ）。模型文件不进入本仓库。</sub>

之后的渲染测试和动捕驱动都用她。`vrm-viewer/` 里 three-vrm 渲染的画面是参考答案，
SRU 的软件金模型和板卡输出都与它比较。

## 当前状态

M0–M6 与关卡 G3、G4 已完成（M5 按现状收口，alpha、描边没进 RTL；已知缺口见下文「没做到的」）。详细结论见 [总览](docs/overview.md) 与各子系统的现状文档；
计划书第四节保留每个里程碑的产出/验收原文。

| 阶段 | 内容 | 状态 |
|---|---|---|
| M0 | 文档、框架、种子实现 | ✅ 2026-11-14。整数切分器与规则面片场景（[overview](docs/overview.md)） |
| M1 | 切分器与定点金模型（茶壶、圆环） | ✅ 2026-11-14。可见性一级是微四边形填充加缝合；CPU / CuPy 逐位一致，800×600 茶壶 126 880 采样点（[golden-model](docs/golden-model.md)） |
| M2 | 资产编译器（溟月 VRM → 面片资产） | ✅ 2026-11-18。正式资产 16 128 片 / 19 446 点 / 15.1 MB；三镜头 IoU 0.986 / 1.000 / 0.991，表情转移 40/40（[asset-compiler](docs/asset-compiler.md)） |
| M3 | 动画与驱动（18 维、iPad、身体动作） | ✅ 2026-11-18。控制点更新 18/18、摇摆骨骼、片段回放、带位移孔洞 0.0345%、Motion State v1.1.0；iPad 真机未测（[animation](docs/animation.md)） |
| M4 | 材质、光照、阴影 | ✅ 2026-11-19。全整数 MToon 着色、单层阴影、深度阴影 N=8（默认；2026-11-20 起光源通道按接收面分块，每帧写入 1469 万 → 约 88 万）、贴图 alpha 随机覆盖；统一入口 `sru/shading/lighting.py::render_lit`（[shading-shadow](docs/shading-shadow.md)） |
| G3 | 运动中有无接缝、孔洞、蒙皮错误 | ✅ 2026-11-19 用户决定直接标记通过（[animation](docs/animation.md)） |
| G4 | 画质是否值得上硬件 | ✅ 2026-11-19 用户看图通过；七机位 IoU 0.914–0.995、MAE 7.15–10.56（[shading-shadow](docs/shading-shadow.md) 第 6 节） |
| M5 | RTL 与仿真 | 按现状收口（alpha、描边没做）：M5.0 仿真环境、M5.1 切分器完成（2026-11-20），M5.2–M5.4 的功能验收项已达到（2026-11-21：正式资产三个机位，带位移、缝合、颜色的整帧与端到端着色颜色逐位一致），周期未达到金模型估计、待优化，M5.5 综合已跑：按现状放不进器件（z-buffer 存储、Hi-Z 块表）、主频不到 150 MHz，G5 结论（2026-11-21）：功能通过，资源与时序不通过，进入优化、不降指标，优化单开 M5R；在 FPGA 机上做，Questa 2024.1 + Quartus Prime Pro 25.1，器件 `10AXF40AA`。金模型「颜色贴图填充阶段采样」已实现（2026-11-20，`gbuffer-v0` 0.2.0；脸部机位 1 个深度并列像素不逐位相同，默认未启用）（[rtl](docs/rtl.md)） |
| M5R | RTL 优化 | ✅ 2026-11-24 收口（帧率目标改为相机通道 30 帧 / 秒：胸像 51、全身 44 帧 / 秒达到，脸部 27 帧 / 秒差 11% 记为已知缺口；[计划书](docs/SRU-总体计划书.md) 已定事项第 45、46 条）。过程：2026-11-22 z-buffer 拆分后单路顶层第一次放进器件；2026-11-23 各模块重新分级后**单路顶层整体布局布线 150.35 MHz**；2026-11-24 前端调度改动后重新布局布线 **155.01 MHz**（31% ALM、92% M20K，[rtl](docs/rtl.md) 4.8–4.11 节），4 路帧拍数胸像 296 万、全身 343 万（验收线 250 万，起点 410 / 496 万）；2026-11-24 帧拍数按实测收口（验收线改为胸像低于 300 万，已达到；[计划书](docs/SRU-总体计划书.md) 已定事项第 45 条）；周期模型已按 RTL 校准（误差 5% 以内，[golden-model](docs/golden-model.md) 第 14 节）；帧率评估见 [hardware-budget](docs/hardware-budget.md) 2.1 节；计划：Hi-Z 表改存储器、加流水级、z-buffer 存储划分、前端调度，目标是单路顶层放进器件并达到 150 MHz（[计划书](docs/SRU-总体计划书.md) M5R 一节） |
| M6 | 上板 | M6.0 板卡点亮 ✅ 2026-11-19 由[硬件实验室](https://github.com/flufy3d/MS-FPGA1768-Hardware-Lab)完成（PCIe Gen3 x8、两路 DDR4、局部重配置；DMA 由实验室 07_dma 实测约 7.1 GB/s）；M6.1 茶壶上板 ✅ 2026-11-28 完成（茶壶整帧逐位一致、112.8 帧 / 秒；比特流剩两处小时序违例，记为已知）；2026-11-24 开始：板级工程在建，尚未上板；主机工具 `board/host/` 已复制并加 SRU 命令，模拟后端离线测试通过（未上板）；外壳的 DDR 通道单元、PCIe DMA 桥 `sru_dma_ddr`、PCIe 端口单元 `sru_shell_port`（BAR0 + 两个描述符引擎，10 项测试 × 3 种子）和第一次上板用的测试核心 `sru_core_test`（DDR 读写、部分掩码、读延迟直方图、测试图案帧；7 用例 × 3 种子 × 3 反压）已在仿真里完成（[board](docs/board.md) 3.2–3.5 节）；渲染核心的两个 DDR 输入单元——突发读适配 `sru_rd_adapt`、根面片记录 `sru/board/patchrec.py`、根面片送入 `sru_patch_feed`——也在仿真里完成（3 用例 × 3 种子 × 3 反压，[board](docs/board.md) 3.6 节）；2026-11-25 外壳 + 测试核心的 Quartus 平铺工程编译通过（28 988 ALM、58 块 M20K，EMIF 域与 150 MHz 核心域时序通过，PCIe 域还差 0.08 ns，PR 区未划，3.7 节）；渲染核心 `sru_core` 的整帧通路（寄存器块 + 根面片送入 + 多路填充 + 着色 + 帧写出 + 两个 DDR 口）接完，5 个用例 × 3 种子 / 反压组合下帧缓冲 30000 个字逐位一致（仿真，3.8 节）；2026-11-25 G-buffer 读出改成流式（每个 512 位字一条 DDR 读、多字在途），仿真里茶壶 / 胸像前 600 片的 `shade_cycles` 从 533 / 361 万拍降到 51.1 万拍，`rlat = 80` 时 51.07 万拍；2026-11-25 多路顶层与 `sru_core` 的顶层时序整理（`px`/`py` 计数器、软复位寄存器化、Hi-Z 前后加寄存级），输出逐位不变，新增 2 路整帧用例、24 个多路用例在两组种子 / 反压下全部一致（3.9 节）；2026-11-26 上板用的 2 路 `sru_core`（流式读出 + 时序整理后）单独布局布线 157.8 MHz、50% ALM、RAM 块 90%，时序通过（不含外壳，[board](docs/board.md) 3.9 节）；2026-11-27 外壳 + 2 路渲染核心整片编译时序全部通过（58% ALM、92% RAM 块；PR 区放不下、改平铺）；同日上板运行流程（运行包导出 `tools/board_run.py`、`sru core-ops`、模拟后端核心模型、逐位帧比较与差异图、8 项离线测试）完成；**2026-11-27 上板实测：茶壶整帧与金模型逐位一致，112.8 帧 / 秒；胸像前 600 片逐位一致，159 帧 / 秒**；STATUS 的 `err_patch_feed` 位误报查明是 Quartus 把根面片 FIFO 的 last 位合并错了（相邻两项共用一位），last 单独存后 2026-11-28 复测：两个用例各三次 `STATUS` 干净、帧逐位一致，112.8 / 159.2 帧 / 秒；比特流剩 PCIe −0.106 ns、下路 EMIF 保持 −0.008 ns 两处小违例（[board](docs/board.md) 3.10 节）；M6.2 溟月上板 ✅ 2026-11-28 完成：正式资产三个机位的整帧（全部 16 128 片，不含阴影）在板上与金模型逐位一致，2 路下胸像 40.8 / 全身 35.6 / 脸部 21.1 帧 / 秒（脸部不到 30），片段回放还没做（[board](docs/board.md) 3.10 节）；2026-11-28 主机运行时库 `sru_rt`（C，`board/host/sru_rt.h`）完成：从 `.sru` 自己排映像、建表，送根面片表、启动、轮询、读帧，不再依赖仿真导出的 op 序列；五个上板用例改用它各连跑 4 帧（两个槽轮流用），全部逐位一致（[board](docs/board.md) 3.11 节）；**2026-11-28 片段回放上板**：整条动画链（摇摆骨骼 → 控制点更新 → 模板展开 → 视图变换 → 提交顺序 → 邻接表 → 打包）用 C 实时跑，主机每帧约 4 ms（Python 约 677 ms），双缓冲与板卡渲染重叠；三个内置片段胸像机位各 120 帧、每 15 帧抽 1 帧，24 帧全部与金模型逐位一致，整段 40.2–40.8 帧 / 秒（[board](docs/board.md) 3.12 节、[animation](docs/animation.md) 第 10 节）。M6.2 两条验收（静态、片段回放）都已达到；**M6.3 端到端 ✅ 2026-11-28 完成**：模拟面捕 → C 收包与动画链 → 板卡 → 每帧读回 → GDI 窗口（不用 GPU），胸像机位连跑 30 分钟 73 302 帧全部显示、40.7 帧 / 秒、帧间隔最长 26.2 ms，31 个抽帧与金模型逐位一致，延迟中位 53 ms；功耗只有估算（[board](docs/board.md) 3.13 节）；**M6.4 换资产 ✅ 2026-11-28 完成（M6 全部完成）**：同一份比特流里茶壶与溟月（两个基址）常驻，交替切换 24 次全部与金模型逐位一致，一次切换约 0.4 ms（[board](docs/board.md) 3.14 节）；**2026-11-28 真机 iPad**（Live Link Face）直接驱动 `sru_live`，窗口加鼠标视角，固定机位 75/75、鼠标视角 24/24 帧与金模型逐位一致（[board](docs/board.md) 3.15 节） |

## 没做到的

- 脸部机位 21.1 帧 / 秒，没到 30；原定的 800×600@60 在 M5R 改成相机通道 30 帧（计划书已定事项第 45、46 条）。
- 板上不含阴影；alpha 随机覆盖和描边只在金模型里，没进 RTL。
- 比特流 `581e6af` 剩两处小时序违例（PCIe −0.106 ns、下路 EMIF 保持 −0.008 ns），上板测试没有出错。
- 局部重配置区放不下渲染核心，改成平铺，换核心要 JTAG 重新加载（约 9 分钟）再热重启。
- 功耗只有 Quartus 估算（整片约 20.9 W），没有实测。
- 主机工具只在 Windows 上测过；驱动是测试签名，需要打开 testsigning。

## 上板运行

[Releases](https://github.com/flufy3d/SRU/releases/latest) 里有比特流、主机工具、驱动和资产。步骤（详见
[board](docs/board.md) 3.10 节的上板清单和 3.13、3.15 节）：

1. 板卡上电（风扇对着散热器），`jtagconfig` 能看到 `02E060DD 10AX115`。
2. JTAG 易失加载：`quartus_pgm -m jtag -o "p;sru_shell_581e6af.sof"`（约 9 分钟；**不要写配置 flash**），然后热重启主机。
3. 关 Secure Boot、开 testsigning，导入测试证书 `pcie_bar_test.cer` 后安装 `pcie_bar` 驱动（来自硬件实验室 `projects/02_pcie_pio/driver`，步骤见发布说明），`sru_host.exe probe` 应看到 `SHELL_ID 0x53525501`。
4. `sru_host.exe sru core-reset off`，然后
   `sru_live.exe --asset m41_shade.sru --shot shot_upper.json --out tmp/live --bind 0.0.0.0 --port 11111 --protocol auto`，
   iPad 上的 Live Link Face 把目标设成这台机器的 11111 端口。
5. 没有 iPad 时用模拟面捕（需要本仓库的 Python 环境）：`sru_live.exe` 去掉 `--bind/--port/--protocol` 三个参数，
   默认监听本机 iFacialMocap 端口 49983；另开一个窗口运行
   `.venv/Scripts/python.exe -m tools.fake_ipad --seconds 600`（60 包 / 秒，循环发送眨眼、张嘴、笑、转头）。
   没收到包时角色保持中性表情，两边谁先启动都可以。
6. 窗口里左键拖动旋转、右键拖动平移、滚轮缩放、R 复位到胸像机位；每 60 秒往 `--out` 目录存一帧（`--save-every` 可改），
   `--seconds N` 跑 N 秒后自动退出。

从源码运行时，主机工具用 `powershell board/host/build.ps1 -Lib` 编到 `board/host/build/`，
资产放在 `tmp/`（`tmp/m41_shade.sru`，见 [setup](docs/setup.md)）；机位文件用发布包里的，
或由 `python -m tools.board_live run --out <目录>` 导出到 `<目录>/shot.json`。例如：

```powershell
board\host\build\sru_host.exe sru core-reset off
board\host\build\sru_live.exe --asset tmp/m41_shade.sru --shot shot_upper.json --out tmp/live
.venv\Scripts\python.exe -m tools.fake_ipad --seconds 600     # 另一个窗口
```

## 快速开始

```bash
# Python 环境
uv venv --python 3.12 .venv
uv pip install -r requirements.txt

# 测试（2026-11-28：876 通过、77 跳过，161 s）
.venv/Scripts/python.exe -m pytest

# 用软件金模型渲染测试场景（800×600；2026-11-19 实测通过）
.venv/Scripts/python.exe -X utf8 -m sru.cli.render --scene torus  --out tmp/torus.png
.venv/Scripts/python.exe -X utf8 -m sru.cli.render --scene teapot --out tmp/teapot.png

# 用正式资产出图（需要 tmp/mingyue_5000.sru，见 docs/setup.md）
.venv/Scripts/python.exe -X utf8 -m sru.cli.render --asset tmp/mingyue_5000.sru \
    --preset upper --out tmp/mingyue_upper.png

# 参考渲染器（溟月 + 18 维滑条）
cp ../deepseek-chan-vrm/DeepSeek-chan.vrm vrm-viewer/public/
cd vrm-viewer && npm install && npm run dev      # http://127.0.0.1:5173
```

入口只有四个库内 `python -m`：`sru.asset.compile`、`sru.asset.pack`、`sru.cli.render`、
`sru.rig.ipad`。可重复运行的构建/验收工具在 `tools/`，用法见 [`tools/README.md`](tools/README.md)。

## 可选的 CUDA（CuPy）后端

金模型的**默认与基准都是 CPU/numpy**，显卡只是可选的加速路径：只有
`SRU_BACKEND=cuda` 或 `from sru.core import xp; xp.set_backend('cuda')` 才启用，
输出与 CPU **逐位相同**（整数位宽、舍入、裁决顺序都不变）。安装：

```bash
uv pip install --python .venv/Scripts/python.exe "cupy-cuda13x[ctk]"   # CUDA 13 驱动
# CUDA 12 驱动用 cupy-cuda12x[ctk]；[ctk] 带 CUDA 头文件，少了它 CuPy 的 JIT 会失败。
```

用法：

```bash
SRU_BACKEND=cuda .venv/Scripts/python.exe -X utf8 -m sru.cli.render --scene torus --out tmp/torus.png
.venv/Scripts/python.exe -X utf8 -m tools.render_clip --textured --backend cuda   # 强制单进程
```

搬到显卡的是整批数组运算（模板乘加、投影/法线/位移采样、微四边形填充、z-buffer 裁决、
G-buffer 打包、延迟着色）；小数组（逐面片控制流、切分递推、缝合的逐边配对）仍在 CPU。
溟月三个机位单帧 **1.68/6.05/1.83 s → 0.71/0.72/0.95 s**，但 400×300 片段用 4 进程 CPU
仍比单进程 GPU 快（写操作是内存带宽型），数字与原因见
[golden-model](docs/golden-model.md) 第 6 节。
没有 CuPy 或没有显卡时 `tests/test_backend_cuda.py` 整个跳过。

## 目录

```text
sru/                # 库。sru 不 import tools
├── core/           # 面片、切分、填充、缝合、法线、G-buffer、量化、z-buffer、后端
├── scene/          # 茶壶/圆环测试场景、浮点参考光栅、误差对照
├── asset/          # 离线资产编译：VRM/OBJ、建笼、拟合、烘焙、绑定、.sru 格式、贴图
├── rig/            # Motion State、控制点更新、摇摆骨骼、片段、iPad 桥
├── shading/        # MToon 着色、单层阴影、深度阴影、统一出图入口
├── cli/            # python -m 入口：场景/资产出图
└── data/           # 茶壶控制点与内置 Motion State 片段
tools/              # 可重复运行的构建/验收工具（不做运行时依赖）
├── cage/           # 从 VRM 重建控制笼（playbook 见 tools/cage/README.md）
├── evaluate_bake.py / evaluate_asset.py / evaluate_obj.py / compile_obj.py
├── check_rig.py / check_dims.py / check_spring.py / check_motion_holes.py
├── render_clip.py / render_review.py / wireframe.py
├── make_shade_asset.py / fake_ipad.py / capture_server.py
└── export_motion_clip.py / inventory_vrm.py
tests/              # 按被测模块/子系统命名；conftest 只放共享夹具
vrm-viewer/         # 参考渲染器：three.js + three-vrm
rtl/                # RTL（M5 开始）
docs/               # 现状文档 + spec/ + images/ + 计划书
tmp/                # 本地输出，不进仓库；正式资产与控制笼在这里
```

## 文档

现状文档（从这里开始）：

- [总览与架构](docs/overview.md)
- [原语与金模型](docs/golden-model.md)
- [资产编译](docs/asset-compiler.md)
- [动画与驱动](docs/animation.md)
- [着色与阴影](docs/shading-shadow.md)
- [验收与评估](docs/acceptance.md)
- [硬件预算与限制](docs/hardware-budget.md)
- [参考查看器与面捕](docs/reference-viewer.md)
- [RTL 与仿真](docs/rtl.md)
- [环境与资产](docs/setup.md)

规范：

- [SRU 总体计划书](docs/SRU-总体计划书.md)
- [图形原语 v0：前向差分双三次面片](docs/spec/primitive-fd-bicubic-v0.md)
- [定点格式 v0](docs/spec/fixed-point-v0.md)
- [G-buffer v0](docs/spec/gbuffer-v0.md)
- [资产格式 v0](docs/spec/asset-format-v0.md)
- [Motion State v0](docs/spec/motion-state-v0.md)
- [Motion State v1](docs/spec/motion-state-v1.md)
- [Motion State v0 → VRM 1.0 桥接](docs/spec/vrm-motion-bridge-v0.md)

约定：

- [给实现代理的工作约定](AGENTS.md)

## 许可证

- **代码**（Python、SystemVerilog、C、脚本）：[GPL-3.0](LICENSE)。从[硬件实验室](https://github.com/flufy3d/MS-FPGA1768-Hardware-Lab)复制的文件在文件头注明了来源。
- **角色**：DeepSeek-chan「溟月」，CC BY-NC-SA 4.0（原作上善无形 / 女仆设计 ZipZipPipe / 3D 模型 ニケ，
  [flufy3d/deepseek-chan-vrm](https://github.com/flufy3d/deepseek-chan-vrm)）。`docs/images/` 里的渲染图和发布包里编译出的
  `.sru` 资产是衍生作品，仍按 **CC BY-NC-SA 4.0**；模型文件本身不在本仓库。
