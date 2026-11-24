# SRU 总览与架构

一句话：**在一张二手 Catapult v3（Arria 10 GX 1150）上，用自己设计的曲面原语实时渲染溟月，
由面捕和动捕驱动，渲染不经过 GPU。** 原语不是三角形，而是双三次面片加位移图；可见性一级是
2×2 采样点构成的微四边形精确覆盖填充，不是点采样。

本文是现状文档的入口。其余： [golden-model](golden-model.md)、
[asset-compiler](asset-compiler.md)、[animation](animation.md)、
[shading-shadow](shading-shadow.md)、 [acceptance](acceptance.md)、
[hardware-budget](hardware-budget.md)、[reference-viewer](reference-viewer.md)、
[rtl](rtl.md)（RTL 与仿真）、[board](board.md)（板级工程与上板）；环境与资产见 [setup](setup.md)。

![VRM 查看器里的溟月](images/reference_viewer.png)

<sub>目标角色溟月（DeepSeek-chan，CC BY-NC-SA 4.0；原作「溟月」上善无形 / 女仆设计 ZipZipPipe /
3D 模型 ニケ）。模型文件不进仓库。</sub>

## 1. 最终形态

一台没有独立显卡的普通电脑，插着 Catapult v3。屏幕上是 800×600@60 的溟月：

- 面部跟随 iPad 面捕（18 维 Motion State），身体动作走 Motion State v1 的 body / root / camera 通道。
- 轮廓在任何距离都光滑，没有多边形折角；头发、睫毛有多层遮挡的阴影。
- 皮肤、头发、眼睛、布料各有专用着色电路；同一份电路换一份资产就能渲染别的角色或物体。
- 画面经 PCIe 传回主机显示（板卡没有视频输出）。

## 2. 数据流

```text
离线（资产编译器，PC）
  溟月 VRM ──→ 部件/单元清点 ──→ 四边控制笼 ──→ 拟合（面片曲面）
        ──→ 位移/颜色/alpha 烘焙 + 蒙皮权重 + 41 个表情增量 ──→ .sru 资产（格式 0.5.2）

运行时
  iPad / 滑条 / 片段 ──→ Motion State（v0 18 维 / v1 加 body、root、camera）
        ──→ 控制点更新（约 2 万个笼顶点的整数 LBS + 表情增量）
        ──→ 面片设置（剔除、选切分幂次）──→ 前向差分切分 ──→ 位移
        ──→ 透视 ──→ 微四边形填充 / 缝合 ──→ z-buffer / G-buffer
        ──→ 按材质的延迟着色 + 深度阴影 ──→ 帧 ──→ PCIe ──→ 主机显示
```

## 3. 三条设计原则

1. **金模型先行。** 每个硬件环节先有一份位精确的整数软件模型（`sru/`），再写 RTL。
   RTL 的唯一验收标准是仿真输出与金模型逐位一致（见 [golden-model](golden-model.md)）。
2. **所有几何走同一条流水线。** 面片 → 切分 → 采样点/微四边形，不为某类零件开特例。
   按材质配专用着色电路，不做通用着色器。
3. **复杂计算离线。** 控制笼、拟合、位移/颜色/alpha 烘焙、蒙皮与表情增量都在资产编译期完成；
   运行时只做控制点更新、切分、填充和固定功能着色。

另外两条贯穿全项目的工程原则：先把数字测出来再定预算（[acceptance](acceptance.md)）；
参考画面只来自 `vrm-viewer/`，不为了让对比数字好看去改查看器（[reference-viewer](reference-viewer.md)）。

## 4. 子系统索引

| 子系统 | 代码 | 现状文档 |
|---|---|---|
| 原语、切分、填充、缝合、法线、G-buffer、z-buffer、后端 | `sru/core/` | [golden-model.md](golden-model.md) |
| 测试场景与浮点参考（茶壶、圆环、参考光栅） | `sru/scene/` | [golden-model.md](golden-model.md)、[acceptance.md](acceptance.md) |
| 资产编译：VRM/OBJ、建笼、拟合、烘焙、绑定、格式 | `sru/asset/` | [asset-compiler.md](asset-compiler.md) |
| 动画：Motion State、控制点更新、摇摆骨骼、片段、iPad 桥 | `sru/rig/` | [animation.md](animation.md) |
| 着色与阴影：MToon、单层阴影、深度阴影、统一出图 | `sru/shading/` | [shading-shadow.md](shading-shadow.md) |
| 命令行：场景/资产出图 | `sru/cli/` | 本文第 6 节 |
| 构建/验收工具（可重复运行，不做运行时依赖） | `tools/` | [acceptance.md](acceptance.md)、`tools/README.md` |
| 参考查看器 | `vrm-viewer/` | [reference-viewer.md](reference-viewer.md) |

## 5. 当前状态

M0–M4 与关卡 G3、G4 已完成；M5（RTL 与仿真）尚未开始，在 FPGA 机上做，
见 [rtl.md](rtl.md)。里程碑的产出/验收原文与日期保留在
[总体计划书](SRU-总体计划书.md) 第四节；本套文档只记录**现在是什么样**。

- **M0–M1（2026-11-14）**：位精确的整数前向差分切分器（与多项式精确值逐位相等，相邻面片公共边无接缝）；
  茶壶与圆环的全定点金模型；法线、64 位 G-buffer、z-buffer 周期模型；Hi-Z 剔除；
  可见性一级改为微四边形填充加缝合。
- **M2（2026-11-18）**：溟月 VRM 编译成正式资产 16 128 片 / 19 446 控制点 / 15 113 001 B；
  公共边共用位移 + 每片自定贴图等级；表情转移 40/40；通用 OBJ 入口在 Spot 上验证。
- **M3（2026-11-18）**：18 维控制点更新、摇摆骨骼、片段回放、iPad 双协议桥、
  身体动作与相机六自由度（Motion State v1.1.0）；运动中的孔洞与接缝在线内。
- **M4（2026-11-19）**：全整数 MToon 着色、单层阴影、每纹素 8 节点的深度阴影（默认）、
  贴图 alpha 随机覆盖；统一入口 `sru/shading/lighting.py::render_lit`。
- **G3（2026-11-19）**：用户决定直接标记通过（M4、G4 已在同一套动画上通过）。
- **G4（2026-11-19）**：用户看图通过，画质值得上硬件；遗留问题见
  [shading-shadow.md](shading-shadow.md) 第 7 节。

![G4 全身对比（左查看器 / 中 SRU / 右线框）](images/final_full.png)

## 6. 怎么运行

```bash
# Python 环境
uv venv --python 3.12 .venv
uv pip install -r requirements.txt

# 全量测试（2026-11-19 重构后 502 项，约 62 s）
.venv/Scripts/python.exe -m pytest

# 软件金模型渲染测试场景（800×600）
.venv/Scripts/python.exe -X utf8 -m sru.cli.render --scene torus  --out tmp/torus.png
.venv/Scripts/python.exe -X utf8 -m sru.cli.render --scene teapot --out tmp/teapot.png

# 用正式资产出一帧（需要 tmp/mingyue_5000.sru，见 setup.md）
.venv/Scripts/python.exe -X utf8 -m sru.cli.render --asset tmp/mingyue_5000.sru \
    --preset upper --out tmp/mingyue_upper.png

# 参考查看器
cp ../deepseek-chan-vrm/DeepSeek-chan.vrm vrm-viewer/public/
cd vrm-viewer && npm install && npm run dev      # http://127.0.0.1:5173
```

命令入口只有四个库内 `python -m`：`sru.asset.compile`、`sru.asset.pack`、`sru.cli.render`、
`sru.rig.ipad`；可重复运行的构建/验收工具在 `tools/`，用法见 `tools/README.md`。

## 7. 关键数字总表

数字都来自实测，日期与被删的结果文档名写在 [acceptance.md](acceptance.md) 第 9 节的基线表里。

| 项 | 值 | 日期 |
|---|---|---|
| 正式资产 | 16 128 片 / 19 446 点 / 15 113 001 B，MD5 `f399d243c28851d43e8111feb4805bf7` | 2026-11-19 |
| 三镜头轮廓 IoU（上半身 / 脸 / 全身） | 0.9859 / 0.9996 / 0.9908（带位移，800×600） | 2026-11-18 |
| 三镜头深度中位 | 0.344 / 0.082 / 0.373 mm | 2026-11-18 |
| 三镜头颜色（1 像素口径） | 2.92 / 2.97 / 3.79 | 2026-11-18 |
| 表情转移 | 40/40，严格口径 `strict_failed = []` | 2026-11-18 |
| 运动孔洞（带位移） | 内部最大 0.0345%（线 0.05%）、轮廓偏移 0.156 px（线 0.25）、公共边 0 不一致 | 2026-11-18 |
| G4 七机位 | IoU 0.9140–0.9953、颜色 MAE 7.15–10.56、ΔE 4.92–7.40 | 2026-11-19 |
| 每帧采样点（相机 + 光源） | 约 14.3 万 + 14.6 万 ≈ 28.9 万 | 2026-11-19 |
| 每帧周期（胸像，6103 片资产） | 296 万（单遍增量 Hi-Z，插值法线） | 2026-11-15 |
| G-buffer | 64 位/像素，480 000 像素 = 30.7 Mb | 2026-11-14 |
| 测试 | 502 项通过，63.5 s（预算 100 s 内） | 2026-11-19 |

## 8. 明确不做

三角形光栅化、通用可编程着色器、光线追踪、神经网络渲染、训练与蒸馏、运行时依赖游戏引擎。
填充单元只接受切分网格上固定拓扑的微四边形和相邻子片的缝合扇形，不接受任意三角形输入；
没有顶点着色器和通用属性插值器（只支持深度、u、v、法线外加一路可选标量）。

## 9. 试过但没采用的路线

- **点采样可见性**：孔洞率与采样密度不能同时满足，已改为微四边形填充（详见 [golden-model](golden-model.md) 第 5 节）。
- **通用三角形光栅化 / 神经网络 / 通用着色器**：不在本方案范围内，也不作为临时方案。
- **QuadriFlow、弦收缩自适应、局部细分建笼**：研究暂停，主线维持自动建笼 + 约 1.6 万片
  （详见 [asset-compiler](asset-compiler.md) 第 11 节）。
- **区域取色、位移后取色、边界圈钳制**：实测未达标或收益不足，默认不启用
  （详见 [asset-compiler](asset-compiler.md) 第 11 节）。

![上半身：SRU 与查看器（G4 默认画面）](images/shot_upper.png)

![运动片段并排联系表](images/clip_look_around_sheet.png)

![深度阴影下的脸特写](images/dsm_face.png)

![茶壶全定点金模型着色图](images/teapot_shaded.png)
