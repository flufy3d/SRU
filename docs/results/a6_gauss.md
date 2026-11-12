# A6 自由视角预研：360° 高斯特征 splatting

版本：`0.1.0`（预研）  
日期：2026-11-11  
状态：完成；静态中立姿态、单角色、proof of concept

## 0. 结论

| 项 | 实测 |
|---|---|
| 数据 | 108 视角（36 azimuth × 3 elevation），256×256，中立姿态 |
| 108 视角渲染 | **38.1 s**（RGB 平均 0.2046 s + mask 平均 0.1377 s） |
| 高斯数 | **20,000**（半身区域 0.455 m² 表面采样，切向 σ=5.13 mm） |
| 训练 | 2,000 step，batch 2，96 train / 12 val |
| 训练耗时 | 409.9 s；step median **172.3 ms**，最后 100 步平均 157.1 ms |
| 验证 PSNR | **35.59 dB**（全图）/ **30.71 dB**（角色区域） |
| 验证 SSIM | **0.9785**（全图） |
| mask IoU | **0.9816**（A2 decoder alpha）/ 0.9836（高斯 splat alpha） |
| 单帧 GPU 时间 | **26.48 ms** median（低负载；高负载测到 46.20 ms；min 4.66 ms，共享 RTX 5080 Laptop） |
| 每帧算力 @20k | **0.1311 GMAC/frame**；60 fps → **7.86 GMAC/s** |
| 200k 高斯外推 | 0.2889 GMAC/frame；60 fps → **17.34 GMAC/s** |

一句话：20k 高斯 + 128² 特征 + A2 4 通道像素解码器可以在 108 个 360° 视角上过拟合到
val PSNR 35.59 dB / SSIM 0.9785 / mask IoU 0.9816；按实测覆盖像素估算，
20k 高斯每帧 0.1311 GMAC，外推到 200k 高斯约 17.34 GMAC/s（含解码器），
与总体计划 3.2 节“20 万高斯十几 GMAC/s”同一量级。纯 PyTorch 光栅器实测单帧
26.48 ms（共享 GPU，低负载）～46.20 ms（高负载），**还不是 60 fps 实现**；
算力不是瓶颈，CPU 侧 kernel launch 才是。

## 1. 目标与范围

- 只做**静态、中立姿态、单角色**：A6 是“自由视角预研”，不是最终动画模型。
- 目标是跑通
  `Blender 360° 多视角 → 3D Gaussian feature splatting → A2 像素解码 → 高斯数量/每帧算力`，
  不追求最终画质。
- 不改 A1/A2/A3 的代码与产物；只读加载 A2 checkpoint（`runs/*/best.pth`）。
- 所有数字来自本机实际运行，训练曲线、checkpoint、预测图均保留。

## 2. 360° 多视角数据

### 2.1 渲染设置

脚本：`blender/render_orbit.py`，Blender 4.5.16：

```bash
"D:/Tools/blender-4.5.16-windows-x64/blender.exe" -b assets/grey_model.blend \
  -P blender/render_orbit.py -- --out data/gauss/orbit --force
```

- 加载 `assets/grey_model.blend`，`apply_motion(zeros(18))` 固定中立表情/姿态。
- 相机绕 `nru_camera_target` 做完整 360°：36 个 azimuth（0°…350°，步长 10°）×
  3 个 elevation（-15°, 0°, +15°）= **108 个视角**。
- 保持场景 50 mm 镜头 / 14 mm sensor，距离 base distance **2.2002 m**；
  水平/垂直 FOV 均为 **15.94°**；分辨率 256×256。
- `azimuth 0°` 定义为正面（相机在 -Y，角色面向 -Y）；正 azimuth 向角色左侧（+X）旋转。
- 隐藏 `NRU_Background`：灰模是半身像，背景布景只适合正面，360° 时背面会穿帮。
- 关闭小资产（眼睛、眉毛、牙齿、舌头）的 SUBSURF；Human 保留 Armature 和
  “Hide helpers” MASK 修改器，避免露出 helper 几何。
- RGB：16 TAA samples；mask：1 sample、关阴影、透明背景，转 8-bit 灰度。
- 输出：
  - `data/gauss/orbit/views/000000.png … 000107.png`
  - `data/gauss/orbit/masks/000000.png … 000107.png`
  - `data/gauss/orbit/meta.json`（每视角外参/内参/时间）
  - `data/gauss/orbit/mesh.npz`（中立姿态世界坐标 mesh，17,960 顶点 / 35,216 三角面）

### 2.2 相机模型与校验

`meta.json` 每视角包含：

- `world_to_camera`（4×4，`p_cam = R p_world + t`，-Z 前向、+Y 上）
- `camera_to_world` / `rotation_matrix`
- `lens_mm=50`、`sensor_width_mm=14`、`fov_x_deg=15.939`
- `fx_px=fy_px=914.2857`、`cx_px=cy_px=128`（256×256）
- `position`、`target`、`distance_m`、`azimuth_deg`、`elevation_deg`

像素坐标按**像素中心 `(i+0.5, j+0.5)`** 处理，与 Blender 的针孔相机一致。

`scripts/verify_orbit.py` 用 meta 的相机矩阵把 17,960 个 mesh 顶点反投影回图像，
检查是否落在渲染 mask 内：

```text
108/108 views: inside_mask = 100.00% (min 100.00%)
```

另外人工查看了 6 张（az 0/60/120/180/240/300）RGB 与 mask：灰模居中、360° 均可见、
无 helper 几何、mask 与 RGB 对齐。`data/gauss/orbit/contact_sheet.png` 是
0°…330° 每 30° 一张的 12 宫格。

### 2.3 渲染耗时

一次完整 `--force` 运行（108 视角，含 shader 编译）：

| 项 | 数值 |
|---|---|
| wall time | **38.1 s** |
| RGB 平均 | 0.2046 s / 视角 |
| mask 平均 | 0.1377 s / 视角 |
| 总渲染时间 | 37.84 s |

远低于 5 分钟预算。108 张 RGB + 108 张 mask + meta/mesh 的整个 `data/gauss/orbit`
目录约 2.4 MB（大面积平色，PNG 压缩很好）。

## 3. 方法：3D Gaussian feature splatting

实现：`nru/gauss/model.py`、`nru/gauss/init.py`、`nru/gauss/data.py`。

### 3.1 每个高斯的参数

| 参数 | 维度 | 说明 |
|---|---|---|
| position | 3 | 世界坐标，mesh 表面采样 |
| log_scale | 3 | 切向 ×2 + 法向；`scale=exp(log_scale)` |
| quaternion | 4 | wxyz；local +Z 对齐表面法向 |
| opacity logit | 1 | `σ(o)` |
| feature | 16 | 与 A2 `char_decoder` 输入通道一致 |

### 3.2 初始化

- 从 `mesh.npz` 的三角面按面积加权采样 **20,000** 个点；只取可见半身区域
  `x,y∈[-0.5,0.5] m, z∈[1.0,1.85] m`，排除牙齿/舌头/口腔内部。
- 采样区域面积 0.455 m²，4-NN 间距中位数 5.13 mm。
- 切向 σ = 5.13 mm，法向 σ = 0.2×切向 = 1.03 mm（surfel 形状）。
- quaternion 由表面法向构造（local +Z → normal）。
- feature 初始化为 2 个随机平面波之和（波长 0.12–0.5 m），逐通道归一化到
  mean 0 / std 1，再加 0.03 噪声；与 A2 特征表的统计量一致。
- opacity logit = 2.0（σ≈0.88）。

### 3.3 投影与 EWA

世界协方差：

```text
Σ = R diag(s²) Rᵀ
```

相机投影 `p_cam = R_wc (μ - C)`，`z=-p_cam.z`，`u = fx·x/z + cx`，
`v = cy - fy·y/z`。2D 协方差：

```text
J = ∂(u,v)/∂p_cam
Σ₂ = (J R_wc) Σ (J R_wc)ᵀ + εI,   ε = 0.3 px²
```

`ε` 是 EWA 的低通项，抑制小高斯走样。

### 3.4 光栅化

- **128×128 特征图 + alpha**（不是 256×256）；每个高斯固定 **9×9 窗口**
  （`window_radius=4`），没有 Python 逐高斯循环、没有按半径分桶、没有 host 同步。
- 所有高斯一次性展平成 `(N·81)` 个 (高斯, 像素) 对，用 `index_add_` 累加
  17 通道（16 feature + 1 alpha）。
- **顺序无关的 soft-depth 合成**：

```text
a_i(p) = σ(o_i) · exp(-½ (p-μ₂ᵢ)ᵀ Σ₂ᵢ⁻¹ (p-μ₂ᵢ))
A(p)   = Σ_i a_i(p)
α(p)   = 1 - exp(-A(p))
f(p)   = Σ_i a_i(p) f_i / (Σ_i a_i(p) + ε)
```

  不做深度排序；前后表面重叠时会混合而不是遮挡。对闭合灰模 + 背面剔除，影响较小。
- **背面剔除**：以高斯 local +Z 作为 surfel 法向，
  `dot(normal, camera_center - μ) <= 0` 剔除；每帧约 7,200 / 20,000 个高斯可见。
- 128² 特征和 alpha 用双线性上采样到 256×256，再送入 A2 的
  `renderer.char_decoder`（1×1 Conv 16→32→32→3/4），sigmoid 得到 RGB + alpha。
- 最终图像：`image = α·rgb + (1-α)·bg`，`bg` 是数据集中 mask 外像素的均值
  `[0.3849, 0.3849, 0.3849]`（sRGB）。

### 3.5 损失

```text
L = MSE(image, target)
  + 0.1 · BCE(decoder_alpha, mask)
  + 0.05 · BCE(splat_alpha, mask)
```

第二项是 A2 解码器的 4 通道 alpha；第三项是高斯几何 alpha 的辅助约束，
让 splat 覆盖不出现洞。没有 L1、没有感知损失、没有对抗损失。

### 3.6 与 A2 的关系

- 像素解码器直接复用 A2 `StudentModel.renderer.char_decoder` 的结构与权重
  （`16→32→32→4`，1×1 Conv + SiLU）。
- A6 是静态表示：不使用 A2 的 `FrameNet`、`z`、FiLM、`char_warp`/`scene_warp`
  或 64×64/128×128 特征表；高斯特征图直接替代 `grid_sample(char_feature_table)` 的输出。
- 因此这是一个**接口可行性验证**，不是 A2 的最终替换实现。集成路径见第 7 节。

## 4. 训练

脚本：`nru/gauss/train.py`：

```bash
.venv/Scripts/python.exe -m nru.gauss.train --out runs/a6_gauss \
  --data data/gauss/orbit --num-gaussians 20000 --feature-res 128 \
  --steps 2000 --batch-size 2
```

| 项 | 设置 |
|---|---|
| 训练/验证视角 | 96 / 12（验证 = azimuth 0/90/180/270 × 3 elevation） |
| 高斯数 | 20,000 |
| 特征分辨率 / 输出 | 128×128 / 256×256 |
| window radius | 4（9×9） |
| batch size | 2 |
| steps | 2,000 |
| 优化器 | Adam，梯度裁剪 1.0 |
| lr（means / scales / quats / opacity / features / decoder） | 1e-4 / 5e-3 / 1e-3 / 5e-3 / 5e-3 / 1e-3 |
| 调度 | 100 步 warmup + cosine 到 1% |
| 损失 | MSE + 0.1 BCE + 0.05 splat BCE |
| A2 decoder 初始化 | `runs/overfit20/best.pth`（step 2000，best_psnr 49.42），**微调** |

说明：

- 运行时 `runs/train_256/best.pth` 不存在。`find_a2_checkpoint()` 在所有
  `runs/*/best.pth` 中按 checkpoint 自带的 `best_psnr` 排序，选中
  `runs/overfit20/best.pth`。A2 主代理并发产生的 `runs/smoke_real` 等 smoke
  checkpoint 不会因为“文件更新”而被误选。
- `runs/overfit20` 是 A2 的 20 帧合成 fallback 过拟合 run（`data/testsets/overfit20`
  不存在，config 里 `synthetic_fallback: true`）。它只是一个可用的 4 通道解码器
  初始化；换成最终 `runs/train_256/best.pth` 后重跑命令见第 9 节。
- 训练总耗时 **409.9 s**；step 时间 median 172.3 ms，
  最后 100 步平均 157.1 ms。GPU 是共享的 RTX 5080 Laptop，
  其他 agent 同时在跑，step 时间有 100–450 ms 的波动。

### 4.1 训练曲线

`runs/a6_gauss/metrics.csv` / `runs/a6_gauss/eval/curve.png`。

| step | train loss | val PSNR | val char PSNR | mask IoU | splat IoU |
|---:|---:|---:|---:|---:|---:|
| 100 | 0.06244 | 20.17 | 13.39 | 0.3305 | 0.9429 |
| 300 | 0.00271 | 32.24 | 25.67 | 0.9781 | 0.9744 |
| 500 | 0.00142 | 34.20 | 27.75 | 0.9833 | 0.9785 |
| 800 | 0.00117 | 35.15 | 29.06 | 0.9825 | 0.9808 |
| 1100 | 0.00096 | 35.52 | 30.06 | 0.9823 | 0.9828 |
| 1500 | 0.00095 | 35.51 | 30.56 | 0.9810 | 0.9837 |
| 1700 | 0.00086 | 35.59 | 30.71 | 0.9816 | 0.9836 |
| 1800 | 0.00086 | 35.49 | 30.68 | 0.9812 | 0.9837 |
| 2000 | 0.00074 | 35.51 | 30.72 | 0.9811 | 0.9837 |

验证 PSNR 在 300 步左右快速上升，之后缓慢爬升；2000 步时 cosine lr 接近 1%，
曲线基本进入平台。没有发散或 NaN。

## 5. 结果

### 5.1 最终指标

从 `runs/a6_gauss/best.pth`（step 1700）重新加载，在 12 个验证视角上评估：

| 指标 | 全图 | 角色区域（mask>0.5） |
|---|---:|---:|
| PSNR (dB) | **35.59** | **30.71** |
| SSIM | **0.9785** | — |
| mask IoU | **0.9816**（decoder alpha） | — |
| splat mask IoU | 0.9836 | — |

训练集 24 个**已见**视角上的对照：PSNR 36.98 dB / char PSNR 30.53 dB /
SSIM 0.9824 / IoU 0.9956。这些视角参与了梯度更新，只能作为拟合程度参考，
不是泛化指标。验证与训练全图差约 1.4 dB、角色区域基本持平，说明 20k 高斯对
96 个训练视角的覆盖没有严重过拟合；但验证视角只离训练视角 10°，属于**插值**
而不是外推。

逐视角（108 视角）的范围：PSNR 33.30–40.45 dB，
见 `runs/a6_gauss/eval_all/per_view.csv`。最低值出现在 az 90/270、elevation +15°
的侧视（33.3 dB），最高值在 az 110–190° 的 3/4 视角（40.4 dB）；侧视时肩部被
FOV 裁切、轮廓误差更大，与这个分布一致。

### 5.2 视觉检查

- `runs/a6_gauss/eval/grid_000.png … grid_007.png`：target / pred / alpha / error。
- `runs/a6_gauss/eval/contact_sheet.png`：12 个验证视角的预测。
- `runs/a6_gauss/eval_all/contact_sheet.png`：全部 108 个视角的预测。
- 结论：
  - 轮廓（alpha）很好，mask IoU 0.9816；360° 背面/侧面都没有破洞。
  - 五官偏软：眼睛、眉毛、嘴的对比度明显低于 target；脸部的镜面高光被平均掉。
  - 侧视（az 90/270）时鼻尖、下巴轮廓偏软；后脑勺/颈部有一块偏暗区域，
    是静态、视角无关的 feature 对背面 rim light 取平均的结果。
  - 肩部/锁骨附近有少量暗斑和条纹，是 16D 特征 + 1×1 解码器 + 128² 特征图的
    表达能力限制。
  - 没有 helper 几何、没有背景布景穿帮。
  - 整体更像“带颜色的软灰模”，不是最终画质；符合“预研不要求最终画质”的定位。

## 6. 每帧算力

### 6.1 口径

- 1 MAC = 1 次 multiply-accumulate。
- 投影/协方差/背面剔除：固定按 **120 MAC/高斯** 估算。
- splat：**24 MAC / (高斯, 覆盖像素)**，其中 16 MAC 是 16 通道特征累加，
  8 MAC 是 2D 高斯权重、opacity、alpha 累加等标量运算。
- 上采样：4 tap × (16 feature + 1 alpha) × 256²。
- 解码器：`16×32 + 32×32 + 32×4 = 1664 MAC/pixel` × 256²。
- 覆盖像素用 `coverage_stats()` 在验证视角上按 3σ 椭圆 + 图像边界裁剪统计，
  不是简单按 9×9 窗口上限估算。

### 6.2 数字

| 项 | 20,000 高斯（实测覆盖） | 200,000 高斯（线性外推） |
|---|---:|---:|
| 可见高斯 / 帧 | 7157 | ~71566 |
| 有效 (高斯, 像素) 对 / 帧 | 630995 | ~6309950 |
| 投影 MAC | 2.4 M | 24.0 M |
| splat MAC | 15.1 M | 151.4 M |
| 上采样 MAC | 4.46 M | 4.46 M |
| 解码器 MAC | 109.05 M | 109.05 M |
| **合计** | **0.1311 GMAC** | **0.2889 GMAC** |
| **60 fps** | **7.86 GMAC/s** | **17.34 GMAC/s** |
| 其中高斯部分（投影+splat+上采样） | 0.0220 GMAC/frame | 0.1799 GMAC/frame |
| 高斯部分 60 fps | 1.32 GMAC/s | 10.79 GMAC/s |

外推假设：200k 高斯仍覆盖同一半身表面，每个高斯的覆盖像素数与 20k 时相同
（保守；如果同时缩小高斯尺度保持密度，splat 项增长会更慢，投影项仍线性增长）。

实现细节：为了完全向量化，rasterizer 对每个高斯固定处理 9×9=81 个像素，
20k 高斯 → **1.62 M 对/帧**（其中约 631k 落在 3σ 有效覆盖内，其余权重接近 0）。
上表按**有效 3σ 覆盖**计（与“每个高斯覆盖像素”的计划口径一致）；若按固定窗口
上限计，20k 时 splat 项为 38.9 M，总 **154.8 M MAC/frame**（60 fps → 9.29 GMAC/s）；
200k 时总 **526.3 M MAC/frame**（60 fps → 31.6 GMAC/s），这是一个更保守的实现上界。

### 6.3 与总体计划 3.2 节对照

总体计划 3.2 节的口径是“20 万高斯十几 GMAC/s”。本预研：

- **20 万高斯 + 256² A2 解码器：17.34 GMAC/s**（60 fps）。
- **只算高斯部分（投影 + splat + 上采样）：10.79 GMAC/s**。
- 20k 高斯时解码器占 83.2%（109.1 M / 131.1 M）；
  200k 时解码器占 37.7%，高斯部分重新成为主项。

因此“20 万高斯十几 GMAC/s”在**含解码器**的口径下是 17.34 GMAC/s，
在**只算高斯**的口径下是 10.79 GMAC/s，两者都落在同一量级，
计划里的数字是合理的。

口径说明：以上只含**角色层 + 角色解码器**。若同时运行 A2 的 scene decoder
（`16→32→32→3`，1632 MAC/pixel），每帧再加 106.95 M MAC；200k 高斯时总计约
**23.75 GMAC/s**（60 fps）。本报告的主数字 17.34 是角色层口径，比较时请注意。

### 6.4 实测单帧时间

在共享 RTX 5080 Laptop 上，batch=1、256×256 输出、128² 特征、20k 高斯：

| 项 | 数值 |
|---|---:|
| median | **26.48 ms** |
| mean | 27.59 ms |
| min | 4.66 ms |
| max | 58.98 ms |
| 等效帧率（median） | 37.8 fps |

另一次 `eval_all`（108 视角）测量的 median 为 27.98 ms、min 7.78 ms；之后一次
12 视角验证评估（GPU 高负载）median 为 46.20 ms。三次测量都在共享 GPU 上进行，
其他 agent 的负载会明显影响尾延迟；**26.5–46.2 ms 是可信范围，对应约 22–38 fps**。

**这不是 60 fps 实现**。纯 PyTorch 光栅器每次 forward 有几十个 kernel launch，
Windows + 共享 GPU 下 host 侧开销占主导；实测 MACs 只有 0.1311 GMAC/frame，
远低于 GPU 的算力上限。要真正 60 fps，需要把投影 + 窗口 splat + 合成写成一个
CUDA kernel（或至少用 CUDA Graph / `torch.compile` 融合），本次预研没有做。

## 7. 与 A2 的接口 / 差异

### 7.1 已经对上的部分

- `renderer.char_decoder` 的 state dict 可以**逐键加载**：
  `0.weight/bias (32,16,1,1)`、`2.* (32,32,1,1)`、`4.* (4,32,1,1)`。
- 高斯特征图是 `(B,16,H,W)`，与 A2 的 `char_feat` 形状一致；直接接
  `char_decoder` 即可得到 RGB + alpha。
- 训练时 decoder 参与微调（lr=1e-3），不是冻结；报告里所有指标都是微调后的。

### 7.2 还没对上的部分

- A2 的 `WarpedFeatureRenderer` 需要 `z`、`char_warp`、`scene_warp`，并对
  64×64/128×128 特征表做 `grid_sample` + FiLM；A6 是静态高斯，没有这些输入。
- 若要把 A6 接进 A2 的实时管线，建议：
  1. 保留 `FrameNet`，但把 `char_feature_table + grid_sample` 换成
     `GaussianRasterizer(char_gaussians, camera)` 输出 `(C,H,W)`；
  2. 让 `FrameNet` 额外输出每个高斯的 `Δposition/Δscale/Δopacity`（或一个低维
     形变场），FiLM(z) 作用在高斯 feature 或解码前的特征图上；
  3. scene 层继续用 A2 的 `scene_feature_table`，最终
     `out = alpha·char_rgb + (1-alpha)·scene_rgb`。
  这些都不在本次预研范围内；本次只验证了“高斯特征 → A2 像素解码器”这一段。
- `runs/train_256/best.pth` 目前不存在；等 A2 最终 checkpoint 出现后，用第 9 节
  的命令重跑，`find_a2_checkpoint()` 会自动优先选它。

## 8. 局限

1. **静态、单姿态**：高斯位置/尺度/特征对所有 108 个视角共享，不能随表情/骨骼变化；
   不是 A2 的动画模型。
2. **只覆盖半身**：采样区域 z∈[1.0,1.85] m、|x|,|y|≤0.5 m；腿和下半身没有高斯。
   按本实验密度（20k / 0.455 m² ≈ 44k 高斯/m²）粗估，全身（约 1.8 m²）约需
   80k 高斯；200k 相当于全身约 2.5× 密度。这只是面积外推，不是实测。
3. **128² 特征 + 双线性上采样**：没有做 256² 直接 splat；五官细节被平滑，
   这是画质的主要限制之一。64² 也试过（初始化 splat IoU 0.853 vs 128² 的 0.920），
   128² 在几乎相同的 step 时间下明显更好，所以选 128²。
4. **soft-depth、无深度排序**：前后表面会混合；背面剔除只能缓解，不能完全等价于
   z-buffer/α-compositing。
5. **静态光照**：目标是固定世界光的灰模；高斯 feature 与视角无关，镜面高光/阴影
   被平均，背面和侧面的 PSNR 会低一些。
6. **A2 decoder 初始化不是最终模型**：`runs/overfit20/best.pth` 是合成 fallback
   过拟合 run；最终指标会随 A2 checkpoint 变化。
7. **非确定性**：`index_add_` 的 CUDA 原子累加、随机视角采样、cuDNN 非确定性
   kernel；A6 不在 A2 的逐位确定性契约内。
8. **单帧时间不是 60 fps**：见 6.4；算力估算与实测时间是两件事，报告里分开写。
9. **只做了 1 个 N=20k 的主实验**：没有系统的 N/步数 ablation；200k 的数字是线性外推，
   不是实测。

## 9. 复现命令

```bash
# 数据（约 38 s）
"D:/Tools/blender-4.5.16-windows-x64/blender.exe" -b assets/grey_model.blend \
  -P blender/render_orbit.py -- --out data/gauss/orbit --force

# 相机/mask 校验（可选）
.venv/Scripts/python.exe scripts/verify_orbit.py --root data/gauss/orbit \
  --views 1,19,37,55,73,91

# 训练（约 409.9 s）
.venv/Scripts/python.exe -m nru.gauss.train --out runs/a6_gauss \
  --data data/gauss/orbit --num-gaussians 20000 --feature-res 128 \
  --steps 2000 --batch-size 2

# 重新评估 + 导出全部 108 视角预测
.venv/Scripts/python.exe -m nru.gauss.evaluate \
  --checkpoint runs/a6_gauss/best.pth --split all \
  --out runs/a6_gauss/eval_all --save-images

# 换成 A2 最终 checkpoint 后重跑（示例）
.venv/Scripts/python.exe -m nru.gauss.train --out runs/a6_gauss_train256 \
  --a2-checkpoint runs/train_256/best.pth --steps 2000
```

只跑单视角构图检查：

```bash
blender -b assets/grey_model.blend -P blender/render_orbit.py -- \
  --out data/gauss/orbit_test --only 1
```

## 10. 产物

| 路径 | 内容 |
|---|---|
| `blender/render_orbit.py` | Blender 360° 渲染 |
| `scripts/verify_orbit.py` | 相机/mask 反投影校验 |
| `nru/gauss/model.py` | 高斯参数、EWA 投影、向量化 splat、A2 解码器 |
| `nru/gauss/init.py` | mesh 表面采样 / 尺度 / quaternion / feature 初始化 |
| `nru/gauss/data.py` | orbit 数据加载与 train/val 划分 |
| `nru/gauss/train.py` | 训练入口 |
| `nru/gauss/evaluate.py` | 重新加载 / 评估 / 导出预测 |
| `data/gauss/orbit/views/` | 108 张 RGB |
| `data/gauss/orbit/masks/` | 108 张 mask |
| `data/gauss/orbit/meta.json` | 相机参数 + 渲染时间 |
| `data/gauss/orbit/mesh.npz` | 中立姿态 mesh |
| `data/gauss/orbit/contact_sheet.png` | 12 视角 360° 拼图 |
| `data/gauss/orbit/camera_check_all.json` | 108 视角反投影校验 |
| `runs/a6_gauss/best.pth` | 最优 checkpoint（val PSNR） |
| `runs/a6_gauss/last.pth` | 最后一步 checkpoint |
| `runs/a6_gauss/config.json` | 训练配置快照 |
| `runs/a6_gauss/metrics.json` | 最终指标 + 算力 |
| `runs/a6_gauss/metrics.csv` | 训练曲线 |
| `runs/a6_gauss/eval/` | 8 张对比图 + contact sheet + curve |
| `runs/a6_gauss/eval_all/` | 108 视角预测 + per_view.csv + metrics.json |
