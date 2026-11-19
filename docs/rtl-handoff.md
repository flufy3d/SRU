# RTL 交接说明（换到装有 FPGA 工具的机器）

2026-11-19。M0–M4 与关卡 G4 已完成，M5（RTL 与仿真）起换到另一台装有 FPGA 工具的机器上做。
这份说明写给在那台机器上接手的人或代理：要带什么过去、怎么装环境、怎么确认环境没问题、
M5 各项从哪里取金模型。原文件名 `M5-交接.md`，重构后改为本名。

## 1. 现状一句话

软件金模型（`sru/`）全整数、CPU 与 CUDA 逐位一致，覆盖切分、投影、微四边形填充与缝合、法线、
G-buffer、MToon 着色、单层阴影与深度阴影、贴图 alpha 随机覆盖、控制点更新、摇摆骨骼。
画质由用户在 G4 看图通过（[shading-shadow.md](shading-shadow.md) 第 6 节）。
下一步按计划书第四节「M5 RTL 与仿真」做，RTL 以金模型为准，验收是逐位一致（`AGENTS.md`）。

## 2. 要带过去的东西

| 东西 | 在哪 | 怎么带 | 备注 |
|---|---|---|---|
| 仓库 | 本机 `D:/Projects/SRU` | 推到远端后在新机器拉取，或用 `git bundle` 拷过去 | 重构分支 `refactor/final-structure`（2026-11-19）与回退标签 `pre-refactor-2026-11-19`；提交状态以 `git log` 为准 |
| 资产与控制笼 | `tmp/sru_handoff_assets.zip`（本机生成，31.8 MB，1371 个文件，MD5 `ea61286f2d9db3d930e5d67e82d5027b`，不进仓库） | 自己拷，解压到仓库根目录（得到 `tmp/...`） | 溟月 CC BY-NC-SA 4.0，资产和由模型得来的笼都不进仓库、不上传 |
| 溟月模型 | `../deepseek-chan-vrm/DeepSeek-chan.vrm` | 自己拷到新机器同样的相对位置 | 重编资产、查看器参考图要用；只做 RTL 对拍可以不带 |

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

- 仿真器：计划书 M5.0 定的是 MSYS2 装 Verilator 和 Icarus Verilog。本机 2026-11-19 试装过
  `mingw-w64-ucrt-x86_64-verilator`（5.046）和 `mingw-w64-ucrt-x86_64-iverilog`（13.0），
  包名可用，随后按用户要求卸掉了。
- Quartus：由用户负责，目标器件 10AX115（Arria 10 GX 1150，Catapult v3）。
- Blender 4.5：只在重建控制笼、做建笼研究时需要；没有时相关测试会跳过。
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

规范依据：`docs/spec/primitive-fd-bicubic-v0.md`（0.6.0；位宽、舍入、公共边位移第 14 节）、
`docs/spec/asset-format-v0.md`（0.5.2）、`docs/spec/motion-state-v1.md`（1.1.0）、
`docs/spec/fixed-point-v0.md`、`docs/spec/gbuffer-v0.md`。
金模型与规范不一致时以金模型为准，并在对应子系统的现状文档里单独提出。

## 6. 硬件侧已知要面对的数字

摘自 [hardware-budget.md](hardware-budget.md) 与计划书已定事项，进 M5 前心里要有数：

- 面片 16 128，离 14 位片号上限 16 384 只剩 256。
- 每帧周期：单条流水线预算 250 万（已定事项第 21 条放宽为设计假设）；旧资产上胸像 / 脸部机位已经超出，
  16 128 片的正式资产没有重算。深度阴影的光源通道约等于再跑一遍相机通道。
- 片上存储 36.2 Mb：G-buffer 占 30.7 Mb；深度阴影（N=8，201.3 Mb）走 DDR（已定事项第 24、25 条）。
- DDR：预算表的 360 MB/s 是用量估计不是容量；深度阴影每帧读约 1.5 GB/s。
- 光源通道的省法（多片共用采样要改填充、隔帧更新、tile 索引等）留到 M5 做硬件预算时定
  （已定事项第 24、26 条）。

## 7. 工作约定

照 `AGENTS.md`：一次只做一个里程碑；验收数字全部实测；工作结果写进对应子系统的现状文档
（`docs/` 下八份之一，或新增一份按子系统命名的文档），不再按里程碑编号建结果文档；
完成后更新 `README.md` 状态表与计划书；不提交模型、资产、贴图；全量 pytest 不超过 100 秒
（找不到仿真器的 RTL 测试要跳过）；改动后核对基线（pytest 全过、正式资产编译 MD5）。
