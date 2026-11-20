# RTL 交接说明（换到装有 FPGA 工具的机器）

2026-11-19。M0–M4 与关卡 G4 已完成，M5（RTL 与仿真）起换到另一台装有 FPGA 工具的机器上做。
这份说明写给在那台机器上接手的人或代理：要带什么过去、怎么装环境、怎么确认环境没问题、
M5 各项从哪里取金模型。原文件名 `M5-交接.md`，重构后改为本名。

2026-11-19 补：FPGA 机就是做板卡点亮的那台，板卡已在手。板卡的实测事实见第 6 节「板卡」，
来源是硬件实验室仓库 `../MS-FPGA1768-Hardware-Lab`。仓库在两台 PC 上开发，本文的路径都相对仓库根目录。

## 1. 现状一句话

软件金模型（`sru/`）全整数、CPU 与 CUDA 逐位一致，覆盖切分、投影、微四边形填充与缝合、法线、
G-buffer、MToon 着色、单层阴影与深度阴影、贴图 alpha 随机覆盖、控制点更新、摇摆骨骼。
画质由用户在 G4 看图通过（[shading-shadow.md](shading-shadow.md) 第 6 节）。
下一步按计划书第四节「M5 RTL 与仿真」做，RTL 以金模型为准，验收是逐位一致（`AGENTS.md`）。

## 2. 要带过去的东西

| 东西 | 在哪 | 怎么带 | 备注 |
|---|---|---|---|
| 仓库 | 远端 `flufy3d/SRU` | 两台 PC 都从远端拉取，放在哪个盘都可以 | 重构已合入 `main`；回退标签 `pre-refactor-2026-11-19`；提交状态以 `git log` 为准 |
| 资产与控制笼 | `tmp/sru_handoff_assets.zip`（建模机生成，31.8 MB，1371 个文件，MD5 `ea61286f2d9db3d930e5d67e82d5027b`，不进仓库） | 自己拷，解压到仓库根目录（得到 `tmp/...`） | 溟月 CC BY-NC-SA 4.0，资产和由模型得来的笼都不进仓库、不上传 |
| 溟月模型 | `../deepseek-chan-vrm/DeepSeek-chan.vrm`（与仓库同级） | `git clone https://github.com/flufy3d/deepseek-chan-vrm ../deepseek-chan-vrm` | 重编资产、核对资产 MD5、查看器参考图要用；只做 RTL 对拍可以不带 |

压缩包内容（解压后的路径）：

| 路径 | 用途 |
|---|---|
| `tmp/mingyue_5000.sru` | 正式资产（16 128 片 / 19 446 点 / 15 113 001 B，MD5 `f399d243c28851d43e8111feb4805bf7`） |
| `tmp/m41_shade.sru` | 正式资产加材质表（只多一个 MATERIAL 块），着色 / 阴影用 |
| `tmp/mingyue_5000_pre_m262.sru` | 上一版正式资产，留作对照 |
| `tmp/m3_1_mingyue.sru` | M3 测试用的资产（`tests/test_spring.py`、`test_motion_body.py`、`test_control_update.py` 等读它，没有时这些测试跳过） |
| `tmp/cage_mix/m262_shoe`、`tmp/fit_mix/m262_shoe` | 正式资产的控制笼与拟合（资产 META 里记的就是这两个目录名） |
| `tmp/cage_grid/5000`、`tmp/fit/5000` | 同一份笼的默认目录（`sru.asset.compile` 不带参数时读这里），及 `_pre_m262` 备份 |
| `tmp/cage`、`tmp/cage_quad`、`tmp/m2_3_work` | 旧建笼流程的输入，个别测试和 `sru/asset/cage.py` 读 |
| `tmp/m248_eval/*.json` | 整套评估的基线（`tools/evaluate_asset.py --judge` 对它判定） |

## 3. 新机器的环境

```bash
# Python 3.12
uv venv --python 3.12 .venv
uv pip install -r requirements.txt
# 可选：显卡后端（CUDA 13 驱动；12 用 cupy-cuda12x[ctk]）
uv pip install --python .venv/Scripts/python.exe "cupy-cuda13x[ctk]"
```

- 仿真器：用户自备的商用仿真器（计划书已定事项第 33 条），即 FPGA 机上的 **Questa 2024.1**，
  装在 `D:\questasim64_2024.1`（或由环境变量 `QUESTA_ROOTDIR` 指定）；硬件实验室的 05、06 工程
  用它跑过批处理仿真（`vlib` / `vlog` / `vsim -c`）。不装 Verilator / Icarus；安装和许可证由用户负责，
  M5.0 只做与它对接的脚本。
- Quartus：**Quartus Prime Pro 25.1**（带 Arria 10 器件包），由用户负责。器件字符串 **`10AXF40AA`**
  （板上芯片印 `10AXF40GAA`，微软专用料号，10AX115 级；JTAG IDCODE `0x02E060DD`）；
  Quartus 不认这个名字时退回 `10AX115N4F40E3SG`，引脚相同。
- Blender 4.5：只在重建控制笼、做建笼研究时需要；FPGA 机上没有，相关测试会跳过。
- 查看器：`vrm-viewer/`（Node + Vite），只在要出参考图时需要。

## 4. 确认环境没问题

```bash
.venv/Scripts/python.exe -m pytest            # 2026-11-19 重构后：502 passed，约 64 s（预算 100 s）
# 资产编译可复现（约 15 分钟）
.venv/Scripts/python.exe -X utf8 -m sru.asset.compile --budget 5000 \
    --cage-dir tmp/cage_mix/m262_shoe --fit-dir tmp/fit_mix/m262_shoe --out tmp/check.sru
md5sum tmp/check.sru        # 应为 f399d243c28851d43e8111feb4805bf7
```

注意 META 块记录的是 `--cage-dir` / `--fit-dir` 的字符串：用 `tmp/cage_grid/5000` 编出来的内容相同，
但那两行不同，MD5 对不上（见 [asset-compiler.md](asset-compiler.md) 第 9 节）。

## 5. M5 各项从哪里取金模型

模块划分见 `rtl/README.md`；里程碑与验收见计划书「M5 RTL 与仿真」。

| 里程碑 | 金模型入口 | 测试数据 | 要不要溟月资产 |
|---|---|---|---|
| M5.0 仿真环境 | — | 最小模块 | 不要 |
| M5.1 切分器 | `sru/core/patch.py`（setup、基变换、差分初值、`dice`） | 茶壶、圆环（仓库内，`sru/scene/scenes.py`） | 不要 |
| M5.2 透视与 z-buffer | `sru/core/golden.py`（投影、倒数）、`sru/core/fill.py`（微四边形填充、裁决）、`sru/core/stitch.py`、`sru/core/zbuffer.py` | 同上 | 不要 |
| M5.3 G-buffer 与延迟着色 | `sru/core/golden.py` 的 G-buffer 打包、`sru/core/normal.py`、`sru/shading/shade.py` | 茶壶 / 圆环；着色对拍用 `tmp/m41_shade.sru` | 着色部分要 |
| M5.4 贴图与 DDR | `sru/asset/textures.py::render_kwargs`（位移、颜色等级表）、`sru/asset/format.py` | `tmp/mingyue_5000.sru` | 要 |
| M5 之后：阴影 | `sru/shading/shadow.py`、`sru/shading/dsm.py`、`sru/shading/lighting.py` | 同上 | 要 |
| M5 之后：控制点更新 | `sru/rig/control_update.py`、`sru/rig/motion.py` | `tmp/m3_1_mingyue.sru`、正式资产 | 要 |

规范依据：`docs/spec/primitive-fd-bicubic-v0.md`（0.6.1；位宽、舍入、公共边位移第 14 节）、
`docs/spec/asset-format-v0.md`（0.5.2）、`docs/spec/motion-state-v1.md`（1.1.0）、
`docs/spec/fixed-point-v0.md`、`docs/spec/gbuffer-v0.md`。
金模型与规范不一致时以金模型为准，并在对应子系统的现状文档里单独提出。

## 6. 硬件侧已知要面对的数字

### 板卡（硬件实验室实测，2026-11-17 至 11-19）

来源：`../MS-FPGA1768-Hardware-Lab`（README 状态表、`docs/hardware/fpga.md`、`docs/hardware/ddr4.md`、
`projects/05_ddr4/README.md`）。有冲突时以那边为准，这里只摘 SRU 要用的。

| 项 | 实测 | 对 SRU 的含义 |
|---|---|---|
| 器件 | `10AXF40AA`（10AX115 级）：427 200 ALM、1518 DSP、2713 M20K | M5.5 用这个器件字符串综合 |
| 速度等级 | Quartus 按 2 级建模；社区认为等同 `10AX115N4F40E3SG`（3 级）；**未定** | M5.5 的最高主频按 Quartus 的模型报，并注明这一不确定 |
| 时钟 | 板载 100 MHz（`AP20`）；两路 DDR4 参考时钟 266.667 MHz | SRU 核心时钟（150 MHz 假设）由 PLL 从 100 MHz 生成 |
| PCIe | Gen3 x8 端点、64 位 BAR0、BAR0 寄存器读写已验证；Gen3 DMA 未验证 | 帧回传要的 DMA 还没有现成的，M6 要做 |
| DDR4 | 两路独立，DDR4-2133，每路 72 位（64 数据 + 8 ECC），共 4 GB 数据；两路都校准通过、满容量测试通过（每路 18.2 GB/s，72 位口径） | 理论带宽每路 17.1 GB/s，两路 34.1 GB/s（64 位口径） |
| 外壳的 DDR 用户接口 | 每路 Avalon-MM，266.667 MHz，576 位字宽（8 拍 × 72 位），**目前只支持突发长度 1**，读数据不能反压 | M5.4 的 DDR 仿真模型照这个接口建 |
| 局部重配置 | 05_ddr4 外壳 + PR 区，经 PCIe 换 persona 约 30 s，不丢 DDR 校准 | PR 区只有 X96–X127 × Y72–Y151 一块，装不下 30.7 Mb 的 G-buffer；SRU 要重新划外壳布局或整体平铺编译 |
| 外壳占用 | 19 375 ALM（5%）、49 M20K、0 DSP | 估算 SRU 余量时先扣掉 |
| 散热 | 没有风扇时芯片 130 °C 后掉电；有小风扇 48 °C | 上板必须有风道 |
| 配置 flash | 现在装的是 05_ddr4 外壳；微软原厂镜像已不在 | 上板只用 `.sof` 易失加载，写 flash 先问用户 |

### 预算

摘自 [hardware-budget.md](hardware-budget.md) 与计划书已定事项，进 M5 前心里要有数：

- 面片 16 128，离 14 位片号上限 16 384 只剩 256。
- 每帧周期：单条流水线预算 250 万（已定事项第 21 条放宽为设计假设）；旧资产上胸像 / 脸部机位已经超出，
  16 128 片的正式资产没有重算。深度阴影的光源通道 2026-11-20 起默认按接收面分块（已定事项第 39 条），
  每帧写入 83–88 万（整图 4×4 是 1469 万）；硬件要每片只切一次、把微四边形分箱到块。
- 片上存储 36.2 Mb：G-buffer 占 30.7 Mb；深度阴影（N=8，201.3 Mb）走 DDR（已定事项第 24、25 条）。
- DDR：预算表的 360 MB/s 是用量估计不是容量；深度阴影每帧读约 1.5 GB/s，占两路理论带宽 34.1 GB/s 的约 4.4%。
- 光源通道已定按接收面分块（已定事项第 39 条）；其余省法（多片共用采样要改填充、隔帧更新等）留到 M5 做硬件预算时定
  （已定事项第 24、26 条）。

## 7. 工作约定

照 `AGENTS.md`：一次只做一个里程碑；验收数字全部实测；工作结果写进对应子系统的现状文档
（`docs/` 下八份之一，或新增一份按子系统命名的文档），不再按里程碑编号建结果文档；
完成后更新 `README.md` 状态表与计划书；不提交模型、资产、贴图；全量 pytest 不超过 100 秒
（找不到仿真器的 RTL 测试要跳过）；改动后核对基线（pytest 全过、正式资产编译 MD5）。

## 8. 给实现者的设计建议

2026-11-20 与用户讨论后整理。第 1–8 条是写 RTL 的原则，第 9 条是一处金模型改动。
术语（选切分幂次、拆分、面片设置、前向差分、填充、缝合、路）见计划书 M5 节和 [golden-model.md](golden-model.md)。

1. **先定外壳，再写核心。** 静态区放 PCIe Gen3 x8 + DMA、两路 DDR4（加宽口，支持长突发和多个主端口）、
   PR 控制器、PLL 与复位、寄存器块（SHELL_ID/CAPS）、温度监控与过温停时钟；渲染核心整个放在 PR 区。
   外壳 ↔ 核心的接口（DDR 口数量 / 位宽 / 突发、寄存器口、帧缓冲布局）在 M5.1 之前写成规范，定了就不改——
   改了就要重编所有 persona，还要走 JTAG 加重启。
2. **PR 区里没有初值。** 倒数表、rsqrt 表、sRGB 表等查找表，由主机在 persona 启动时写入，或复位后由状态机生成。
   M20K 能否用 .mif 初始化，先查 Intel 文档确认再定写法。
3. **全部做成流。** 每级每拍处理一个元素（II=1）；片、四边形、像素三级数量差几十倍，级间用 FIFO 解耦。
   帧时间由最慢的一级决定，不是各级相加。
4. **随机访问只在片上 M20K。** DDR 只做顺序突发：按片的顺序成块读控制点和贴图，帧按顺序写出。
5. **拿乘法器换周期。** DSP 很充裕（1518 块，原预算只用约 3%）。四边形建立做成每拍一个，
   不照搬周期模型（`golden.frame_cycles`）里的 12 拍串行。
6. **填充 + z-buffer 做成 N 路并行，路数是参数。** 屏幕按小方块交错分给各路，每路独占自己那份 z-buffer，
   总存储量不变；深度相等的裁决与顺序无关（计划书已定事项第 34 条），所以多路结果仍与金模型逐位一致。
   先用 1 路做逐位一致验收，再扩到 2、4 路；目标 4 路。上游（切分、投影）1 路就够。
   2026-11-19 正式资产实测：脸部特写每帧 208 万次写入，1 路约等于整帧预算，4 路约 40%（含着色这一遍）。
7. **一切有上界。** 拆分深度、每片采样数、每纹素层数都要有最坏情况的上限；不接受无界链表、无界递归。
8. **主机算少、FPGA 算多。** 骨骼姿态和摇摆骨骼（`sru/rig/spring.py` 本来就是浮点）在主机算，每帧只传几 KB 矩阵；
   控制点更新及之后的一切在 FPGA 上。
9. **颜色贴图在填充阶段采样（计划书已定事项第 40 条）。** 现在 `sru/shading/shade.py` 在延迟着色时按（片号, u, v）对每个像素随机读 DDR。
   改为填充时按片的顺序预取贴图块、当场采样，RGB565 写进 G-buffer 原来 u8、v8 的 16 位（u、v 只有这一处在用），
   G-buffer 仍是 64 位。条件（用户 2026-11-20 定）：**不影响画质和速度**才改——改前改后整帧颜色要逐位相同，
   金模型出图时间不变慢；同时改 `docs/spec/gbuffer-v0.md` 并升版本。在写 M5.3 的 RTL 之前完成。
