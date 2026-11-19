# SRU — Surface Rendering Unit

一张自己设计的通用 FPGA 显卡：底层原语不是三角形，而是**双三次面片加位移图**，
用只含加法器的前向差分切成亚像素采样点写入 z-buffer。目标是在 300 元的二手 Catapult v3
（Arria 10 GX 1150）上以 800×600@60 实时渲染溟月，由面捕和动捕驱动，渲染不经过 GPU。

原代号 NRU / GenGPU。

> **2026-11-14 重新出发**
>
> 项目不再走神经网络渲染路线。A 阶段的神经网络代码和结果在标签 `neural-a-stage-final`，
> B 阶段 H3 教师实验在分支 `backup/b8-full-2026-11-13`，都不再维护。
> 保留并继续使用的是 Motion State v0（18 维）、iPad 面捕接收和 VRM 查看器。

## 目标角色：溟月

<img src="docs/images/vrm_viewer.png" width="720" alt="VRM 查看器里的溟月（DeepSeek-chan）与 18 维控制面板" />

<sub>模型：DeepSeek-chan（CC BY-NC-SA 4.0；原作「溟月」上善无形 / 女仆设计 ZipZipPipe / 3D 模型 ニケ）。模型文件不进入本仓库。</sub>

之后的渲染测试和动捕驱动都用她。`vrm-viewer/` 里 three-vrm 渲染的画面是参考答案，
SRU 的软件金模型和板卡输出都与它比较。

## 当前状态

详细记录在 [计划书](docs/SRU-总体计划书.md) 第四节的里程碑表和 `docs/results/` 下各结果文档；这里只列结论。

| 阶段 | 内容 | 状态 |
|---|---|---|
| M0 | 文档、框架、种子实现 | ✅ 2026-11-14 |
| M1 | 切分器与定点金模型（犹他茶壶、圆环） | ✅ 2026-11-14。可见性一级是微四边形填充加缝合（M1.8）；单帧批处理与可选 CuPy 后端，CPU / 显卡逐位一致（`docs/results/m1_perf_batch.md`、`m1_perf_cuda.md`） |
| M2 | 资产编译器（溟月 VRM → 面片资产） | ✅ 2026-11-18。正式资产 16 128 片 / 19 446 控制点 / 15.1 MB（公共边共用位移 + 按面片定贴图等级，格式 0.5.x，原语规范 0.6.0）；三镜头轮廓重合度 0.986 / 1.000 / 0.991，表情转移 40/40（`docs/results/m2_63_default_switch.md`）。通用 OBJ 编译入口在 Spot 上验证过（`m2_57_spot.md`）。自动建笼的布局研究暂停（计划书已定事项第 23 条） |
| M3 | 动画与驱动（18 维、iPad、身体动作） | ✅ 2026-11-18。控制点更新 18/18、摇摆骨骼、片段回放、带位移的运动孔洞 0.0345%（线 0.05%）、身体动作与相机六自由度（Motion State v1.1.0）；iPad 面捕只验证了连线（模拟发送端），真机未测（`docs/results/m3_*.md`）。G3 关卡材料已备，用户未单独评审 |
| M4 | 材质、光照、阴影 | ✅ 2026-11-19。全整数 MToon 着色（M4.1）、阴影深度图（M4.2）、深度阴影每纹素 8 节点并设为默认（M4.3）、贴图 alpha 随机覆盖（M4.4，溟月无透明部件，用合成测试板验收）。统一出图入口 `sru/lighting.py::render_lit`（`docs/results/m4_*.md`） |
| G4 | 画质是否值得上硬件 | ✅ 2026-11-19 用户看图通过（`docs/results/g4_review.md`） |
| M5 | RTL 与仿真 | 未开始；在另一台装有 FPGA 工具的机器上做，交接说明见 [docs/M5-交接.md](docs/M5-交接.md) |
| M6 | 上板 | 未开始 |

M0 已有：位精确的整数前向差分切分器（与多项式精确值逐位相等，相邻面片公共边无接缝）、
种子金模型和规则面片测试场景。

## 快速开始

```bash
# Python 环境
uv venv --python 3.12 .venv
uv pip install -r requirements.txt

# 测试
.venv/Scripts/python.exe -m pytest

# 用软件金模型渲染测试场景
.venv/Scripts/python.exe -m sru.render --scene torus --out tmp/torus.png
.venv/Scripts/python.exe -m sru.render --scene teapot --out tmp/teapot.png

# 参考渲染器（溟月 + 18 维滑条）
cp ../deepseek-chan-vrm/DeepSeek-chan.vrm vrm-viewer/public/
cd vrm-viewer && npm install && npm run dev      # http://127.0.0.1:5173
```

## 可选的 CUDA（CuPy）后端

金模型的**默认与基准都是 CPU/numpy**，显卡只是可选的加速路径：只有
`SRU_BACKEND=cuda` 或 `from sru import xp; xp.set_backend('cuda')` 才启用，
输出与 CPU **逐位相同**（整数位宽、舍入、裁决顺序都不变）。安装：

```bash
uv pip install --python .venv/Scripts/python.exe "cupy-cuda13x[ctk]"   # CUDA 13 驱动
# CUDA 12 驱动用 cupy-cuda12x[ctk]；[ctk] 带 CUDA 头文件，少了它 CuPy 的 JIT 会失败。
```

用法：

```bash
SRU_BACKEND=cuda .venv/Scripts/python.exe -m sru.render --scene torus --out tmp/torus.png
.venv/Scripts/python.exe scripts/m3_3_render_clip.py --textured --backend cuda   # 强制单进程
```

搬到显卡的是整批数组运算（模板乘加、投影/法线/位移采样、微四边形填充、
z-buffer 裁决、G-buffer 打包、延迟着色）；小数组（逐面片控制流、切分递推、
缝合的逐边配对）仍在 CPU。溟月三个机位单帧 **1.68/6.05/1.83 s → 0.71/0.72/0.95 s**，
但 400×300 片段用 4 进程 CPU 仍比单进程 GPU 快（写操作是内存带宽型），
数字与原因见 [docs/results/m1_perf_cuda.md](docs/results/m1_perf_cuda.md)。
没有 CuPy 或没有显卡时 `tests/test_backend_cuda.py` 整个跳过。

## 目录

| 路径 | 内容 |
|---|---|
| `sru/patch.py` | 双三次面片：浮点参考、位精确前向差分切分 |
| `sru/golden.py`、`sru/fill.py`、`sru/stitch.py`、`sru/normal.py`、`sru/quantize.py` | 全定点金模型：切分、投影、微四边形填充、缝合、法线、量化 |
| `sru/shade.py`、`sru/shadow.py`、`sru/dsm.py`、`sru/lighting.py` | MToon 着色、单层阴影、深度阴影、统一出图入口 |
| `sru/motion.py`、`sru/control_update.py`、`sru/spring.py`、`sru/clips.py`、`sru/ipad.py` | Motion State、控制点更新、摇摆骨骼、片段、iPad 面捕桥 |
| `sru/asset/` | 资产编译器（VRM / OBJ → `.sru`）、格式读写、烘焙、位移、等级 |
| `sru/xp.py` | 数组后端选择：默认 numpy，可选 CuPy（`SRU_BACKEND=cuda`） |
| `sru/raster.py`、`sru/render.py`、`sru/scenes.py` | 种子版浮点参考、命令行、测试场景 |
| `scripts/` | 各里程碑的实验与验收脚本（文件名以里程碑编号开头）；`scripts/tools/` 是实验期一次性工具 |
| `vrm-viewer/` | 参考渲染器：three.js + three-vrm |
| `rtl/` | RTL（M5 开始） |
| `docs/` | 计划书、规范（`docs/spec/`）、结果（`docs/results/`）、图（`docs/images/`） |
| `tmp/` | 本地输出，不进仓库；正式资产 `tmp/mingyue_5000.sru` 与它的控制笼在这里 |

## 文档

- [SRU 总体计划书](docs/SRU-总体计划书.md)
- [图形原语 v0：前向差分双三次面片](docs/spec/primitive-fd-bicubic-v0.md)
- [Motion State v0](docs/spec/motion-state-v0.md)
- [Motion State v0 → VRM 1.0 桥接](docs/spec/vrm-motion-bridge-v0.md)
- [资产格式 v0](docs/spec/asset-format-v0.md)
- [Motion State v1](docs/spec/motion-state-v1.md)
- [G4 评审](docs/results/g4_review.md)
- [M5 交接说明](docs/M5-交接.md)
- [VRM 查看器结果](docs/results/vrm_viewer.md)
- [给实现代理的工作约定](AGENTS.md)
