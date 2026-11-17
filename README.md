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

| 阶段 | 内容 | 状态 |
|---|---|---|
| M0 | 文档、框架、种子实现 | ✅ 2026-11-14 |
| M1 | 切分器与定点金模型（犹他茶壶） | ✅ 2026-11-14；可见性一级已改为微面元填充加缝合（M1.8），溟月上半身一条填充单元够用，脸部特写需两条；单帧批处理（模板表缓存、按层整批拆分、缝合整数组化）后胸像机位 9.42 s → 1.67 s，逐位不变，见 `docs/results/m1_perf_batch.md`；可选 CuPy 显卡后端逐位一致，三机位 1.68/6.05/1.83 → 0.71/0.72/0.95 s，见 `docs/results/m1_perf_cuda.md` |
| M2 | 资产编译器（溟月 VRM → 面片资产） | 进行中（**M2.45：公共边共用位移的位移场本身修好了。端到端三维残差探针（逐像素反投影 + 逐顶点，`scripts/m2_45_probe.py`）定位到两处方向/参数错误：①`fill.prepare` 的深度分量符号写反（`d_q` 是 −z，却写成 `+= d·n_z`），实际位移方向被沿视线轴镜像，掠射面片横向位移整体反号；②边列的侧槽位（把 `d[v,u]` 当 `d[u,v]`）与沿边参数（u 边用了 u 参数，整条边退化成端点值）双错，所有公共边读到错的常数。只在共享边分支修（默认模式逐位不变，CPU/CUDA 14/14 数组 0 不一致），另加「命中点必须与同分量最近点一致」的筛与「边列写回片内边缘」。修后三维残差：身体皮肤 1.0 像素 p50/p95 0.711/5.59 → **0.313/2.80 mm**、0.5 档 2.138/13.66 → **0.490/10.75 mm**，主发块 1.0 0.322/1.83 → **0.167/1.11**、0.5 档 0.399/1.65 → **0.151/1.10**；画面身体皮肤 1.0 IoU 0.9416 → **0.9420**、深度 p95 11.82 → **6.90 mm**，0.5 档 0.8179 → **0.8345**、深度中位 4.26 → **1.54 mm**；主发块 0.5 的深度 p95 4.10 → 2.44 mm。接缝仍 0 处不一致。0.5 档「p95 降一半」只脸皮达到（−64%），身体皮肤 −21%、主发块 −33%，卡在公共边两侧法线夹角与钉 0 的开放边界；脸皮/上衣/裙摆的新模式比例扫描在时间上限时未跑完。见 `docs/results/m2_45_disp_field.md`。** **M2.44：公共边位移不为零的原型（可选模式）。金模型里公共边按笼边共用一列位移样本、角点用逐顶点样本，边界顶点由「面片号最小」的属主一侧算位置、另一侧逐位复用；身体皮肤/主发块/脸皮/上衣 1.0 的跨片接缝 **0 处**位置/深度不一致（上衣 0.5 有 6/24057 对退化面角点差 ≤0.3 像素），M3.4 口径内部/接缝破洞 0–0.02%，表情（aa/happy）变形后仍为 0；默认模式在 `tmp/mingyue_5000.sru` 上 CPU/CUDA 与改动前逐位相同。但按 M2.43 的每片位移上限烘焙时真实位移从 p95 0.53 mm 涨到 3.48 mm，画面变差（身体皮肤 1.0 的 IoU 0.9416 → 0.9185），换回旧的每单元上限是 0.9335；即边界规则本身只差 −0.004，剩下是位移场幅度问题。规范草案 `docs/spec/draft-shared-edge-displacement.md`，结果见 `docs/results/m2_44_shared_edge_disp.md`。** **M2.43：位移贴图为什么没起作用——诊断证明原因不是上限/nohit/等级/量化，而是「面片四边位移恒为 0」这条规则：片内误差中位只比边上大 1.8–2.4 倍、被 Coons 减掉的边界位移与总误差同量级（身体皮肤 0.5：理想片内+边界 0 的残差 p95 6.60 mm，比不位移的 4.92 mm 还差；放开边界后 0.28 mm）。烘焙侧按要求把上限改成按面片几何自动定、nohit 改成最近点投影回退（nohit 39.5% → 12.7%），但画面不变好（IoU −0.001~−0.006），正式资产烘焙 +75 KB（+0.39%）、三镜头深度 p95 4.72/1.94/6.71 → 4.87/1.95/7.16 mm；要不要改「边界为零」规则需决定，见 `docs/results/m2_43_displacement.md`。** **M2.42：单零件减点实验台（`scripts/m2_42_rd.py`）：按「带位移渲染后的画面误差」量 8 个大零件的面片数—误差曲线；按任务四条门槛只有 4 个零件能减（脸皮 0.9 −192 片、头发-主发块 0.8 −305、身体皮肤 0.9 −84、配饰-丝带 0.85 −77，合计 −658 片，15903 → 15245）；上衣/摇摆束/裙摆/头饰褶边的褶片在弦收缩下有高于现有笼的点数地板，见 `docs/results/m2_42_rate_distortion.md`。**控制笼 19232 点、15903 片（1 万点上限已取消，已定事项 23），胸像 0.983 / 0.975，全身 0.987 / 0.991，脸部 1.000 / 0.966，三镜头都达标（M2.38 重测，纯几何）；颜色误差按 1 像素错位口径 3.3 / 3.9 / 4.0（目标 8，达标；原口径 7.2 / 6.0 / 8.8，已定事项 24；颜色数字是 M2.36 资产的；M2.30–M2.32 修了嘴部白色镂空、嘴唇一圈细缝、脸颊色块和取色最近点的错误，M2.33 重建了发饰蝴蝶结和双手的控制笼，M2.34 把袖口的箍改成方球网格，M2.36 口腔内壁改回原模型的开口拓扑、牙齿和舌头改弦收缩（张嘴时能看到上排牙齿和舌头），M2.37 领口立褶领改回弦收缩（435 → 834 点，褶子回来、脖子不再露皮肤），M2.38 睫毛 / 眉毛 / 脸皮改走弦收缩（睫毛外眼角的尖刺回来、眼白的反距离 3.9 → 0.7 mm；脸皮把下眼睑内卷的折找回来，眼下红斑消失，1796 点），M2.39 头顶头饰花边（`head_back_Head_p0`）不再走荷叶边带状网格、改弦收缩（455 → 864 点，原→我们中位 / 95 分位 2.49 / 8.86 → 0.18 / 1.30 mm，褶子一个个分开），M2.40 颜色贴图的纹素按金模型的取样约定放在参数 `i/L`（原来在 `i/(L-1)`，片内被压缩一格；头饰褶边近景 7.88 → 7.28、头发-主发块 4.58 → 4.42，控制点/面片不变），参考图改按角点取 UV，数字与之前不能直接比）；袖口与肩带花边改走环形褶带网格；三角面基线：1 万点时同样点数的三角网格比面片资产更接近原模型，见 `docs/results/m2_26_tri_baseline.md`；硬边在编译期支持，胸口宝石切面已还原，纽扣与小蝴蝶结走方球网格；刘海发梢未做） |
| M3 | 动画与驱动（18 维、iPad、身体） | 待做 |
| M4 | 材质、光照、Deep Shadow Maps | 待做 |
| M5 | RTL 与仿真 | 待做 |
| M6 | 上板 | 待板卡到货 |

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
| `sru/golden.py`、`sru/quantize.py` | 全定点金模型与离线量化 |
| `sru/raster.py`、`sru/render.py` | 软件金模型（种子版）与命令行；`sru/raster.py` 仅作浮点参考，金模型以 `sru/golden.py` 为准 |
| `sru/scenes.py` | 测试场景 |
| `sru/xp.py` | 数组后端选择：默认 numpy，可选 CuPy（`SRU_BACKEND=cuda`） |
| `sru/motion.py`、`sru/ipad.py` | Motion State v0、iPad 面捕 UDP 接收 |
| `vrm-viewer/` | 参考渲染器：three.js + three-vrm |
| `rtl/` | RTL（M5 开始） |
| `docs/` | 计划书、规范、结果 |

## 文档

- [SRU 总体计划书](docs/SRU-总体计划书.md)
- [图形原语 v0：前向差分双三次面片](docs/spec/primitive-fd-bicubic-v0.md)
- [Motion State v0](docs/spec/motion-state-v0.md)
- [Motion State v0 → VRM 1.0 桥接](docs/spec/vrm-motion-bridge-v0.md)
- [VRM 查看器结果](docs/results/vrm_viewer.md)
- [给实现代理的工作约定](AGENTS.md)
