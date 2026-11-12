# B4.5 中间教师：灰模 → 鲸鱼娘 图到图框架与过拟合证明

> **2026-11-12 路线修订注记**：中间教师降为**可选数据放大器**。新主线是 H3 自由表演 +
> 视频→18D 标签反推 + base/asset。本框架保留，用于直接训练效果不足时的对照/放大。

日期：2026-11-12　子代理：W3　状态：**框架完成，proto_1s 过拟合通过（管线级）**

本步只回答“中间教师这条路能不能训、数据/损失/产物管线是否通”，不做全长训练，也不替代 G3b 的主观画质验收。所有数字均来自本仓库 `runs/midteacher_overfit/` 的实测产物。

## 1. 结论

| 项 | 结果 |
|---|---|
| 模型 | 紧凑残差 U-Net，15ch → 3ch，512×512，**8.43 M 参数** |
| 数据 | 5 帧灰模 RGB 堆叠（15ch）→ 中心帧鲸鱼娘；24 帧严格对齐，20 train / 4 val |
| 过拟合 | 500 step，batch 4，**445.9 s**（RTX 5080 Laptop 16GB，bf16，确定性 kernel） |
| L1（未加权） | 随机基线 val 0.3144 → **0.0629**（all 24 帧）/ **0.0772**（held-out val） |
| PSNR / SSIM（全 24 帧） | **18.94 dB / 0.5406**；held-out val 4 帧 **17.52 dB / 0.4772** |
| 闪烁（相邻帧差分 / 目标） | 全 24 帧 **0.745×**；held-out val **1.419×** |
| 灰模残留 | 预测 chroma 0.2262 vs 目标 0.2281 vs 灰模 0.0064；近中性像素 1.56% vs 目标 3.22% vs 灰模 99.8%。**无灰模残留** |
| 五官跟随 | 网格中眼睛、嘴、头饰、领结、背景均随灰模头部姿态变化；但细节明显偏软（见第 6 节局限） |
| 测试 | `pytest -q` **156 passed**（含新增 9 项） |

判定：**管线成立，可以等 B4 数据做全长训练**；当前画质不足以直接作为学生教师，细节/闪烁仍需在 B4 阶段解决。

## 2. 新增文件

```text
nru/midteacher/__init__.py     包导出
nru/midteacher/data.py         成对视频读取、5 帧堆叠、train/val split、frame_gap
nru/midteacher/model.py        残差 U-Net（GroupNorm + SiLU）
nru/midteacher/losses.py       face-weighted L1 + VGG16 感知 + 时间一致性
nru/midteacher/train.py        配置驱动训练、checkpoint、metrics.csv、eval grid
configs/midteacher_overfit.yaml
tests/test_midteacher.py       前向形状 / 损失反传 / 数据对齐 / 1 step smoke
docs/results/b4p5_framework.md 本文件
runs/midteacher_overfit/       主过拟合产物
runs/midteacher_overfit_ft/    辅助实验：500 step 后再以感知权重 0.2 微调 200 step
```

未修改 `nru/models/student.py`、`nru/train.py`、`nru/data/dataset.py`；未调用 RunningHub API；未提交 git。

## 3. 数据

### 3.1 数据源

| 角色 | 文件 | 帧数 | 分辨率 | fps |
|---|---|---|---|---|
| 驱动（灰模） | `data/teacher/b2/drivers/clip_000000_b1_closeup_1s.mp4` | 24 | 512×512 | 24 |
| 目标（H3 鲸鱼娘） | `data/teacher/b2/proto_1s/proto_0.mp4` | 124（只用前 24） | 512×512 | 24 |

- 用 `imageio` + `imageio-ffmpeg` 解码，无 pyav 依赖；每个视频只解码一次并缓存为 uint8。
- 只取前 24 帧（H3 只有第一秒与灰模严格对齐）；目标后 100 帧不参与。
- 解码后校验两边分辨率/fps 一致，帧数取两者最小值。

### 3.2 样本定义

```text
input  = concat(grey[t-2], grey[t-1], grey[t], grey[t+1], grey[t+2])  # 15×512×512
target = whale[t]                                                     # 3×512×512
centre = grey[t]                                                      # 诊断用
```

- 邻居索引在片段边界 clamp；`frame_gap` 可选（默认 1），实际使用的源帧号随样本返回。
- `dt = frame_gap / fps` 随样本返回，便于以后做可变帧率/时间差实验。
- 默认 tail split：train = 帧 0–19，val = 帧 20–23；也支持 `val_mode=stride`。
- 分辨率默认 512；内部用 bilinear + antialias 缩放，256 只作为显存不足时的降级选项（本次未用）。

### 3.3 对齐注意

B2 的灰模近景与 H3 输出并非像素级同一构图：灰模脸部更靠上、鲸鱼娘因头发/头饰整体更大。模型实际学到的是一个“外观 + 空间重映射”，不是简单的颜色替换。这也是当前输出偏软的原因之一（见第 6 节）。B4 需要输出 `regions.npz` 或至少做逐帧光流/人脸框对齐质检。

## 4. 模型

`MidTeacherUNet`：

```text
stem 3×3, 15 → 48
encoder: 48 → 96 → 192 → 384   (3 次 stride-2 下采样，512 → 64)
每级 2 个 ResidualBlock；bottleneck 384 通道 1 个 ResidualBlock
decoder: 384 → 192 → 96 → 48   (bilinear ×2 + concat skip，每级 2 个 ResidualBlock)
head: GroupNorm + SiLU + 3×3 conv → 3ch → sigmoid
```

- 每个 ResidualBlock：`GN → SiLU → 3×3 → GN → SiLU → 3×3` + shortcut（通道不同时 1×1）。
- GroupNorm 8 组、SiLU；无 BatchNorm，batch=2~4 也稳定。
- 输入尺寸不是 `2^depth` 倍数时 replicate pad，输出再裁回，测试覆盖 60×68。
- 输出严格在 [0,1]，与数据、损失同一量纲。
- 参数量：**8,432,211（8.43 M）**，落在要求的 5~10 M。base 取 48（在 32 与 64 之间），是为了在 3 级 U-Net 下同时满足参数预算和 512 显存/速度。

设计取舍：

- 3 级下采样保留 64×64 的 bottleneck，512 下显存/速度可控；没有用 4 级（512 通道）避免参数和显存爆炸。
- 时间信息通过 5 帧输入堆叠提供，网络本身仍是逐帧独立；时间一致性靠损失约束，而不是循环结构。这样中间教师可以任意并行出数据，不引入推理时的序列状态。

## 5. 损失与训练

### 5.1 损失

```text
L = 1.00 * L1_face
  + 0.05 * L_perceptual
  + 0.50 * L_temporal
  + 0.00 * L_flicker      (可选，默认关)
```

- **脸部加权 L1**：人脸软框 `[0.27, 0.30, 0.72, 0.72]`（归一化坐标，覆盖灰模与鲸鱼娘脸部的并集），feather 0.08，框内权重 2.0；smoothstep 过渡，无硬缝。
- **感知损失**：torchvision VGG16，取 `relu1_2 / relu2_2 / relu3_3`（feature 索引 3/8/15），ImageNet 归一化，输入缩到 256 计算。权重已缓存在本机 `~/.cache/torch/hub/checkpoints/vgg16-397923af.pth`，本次状态为 **`vgg16_pretrained`**。
  - 若权重不可下载：自动降级为**冻结的随机初始化 VGG16 前几层**，并把 `status="vgg16_random"` 和异常写进 checkpoint / `eval/metrics.json`，不会静默冒充预训练。
- **时间一致性**：只对 batch 内 `frame_id[t] == frame_id[t-1] + 1` 的相邻对计算 `|(pred_t - pred_{t-1}) - (target_t - target_{t-1})|`。训练 batch 由 `ConsecutiveBatchSampler` 生成连续帧窗口，保证每批都有时间对。
- 可选 `flicker_weight` 直接惩罚 `|pred_t - pred_{t-1}|`，默认 0；本次实验表明它可能是 B4 阶段需要加的项。

### 5.2 训练配置

| 项 | 值 |
|---|---|
| step / batch | 500 / 4 |
| 优化器 | AdamW，lr 2.5e-4，cosine 到 2.5e-5，warmup 20 |
| weight decay / grad clip | 1e-4 / 1.0 |
| 精度 | bf16 autocast（CUDA），fp32 主权重 |
| 分辨率 | 512×512（未先降 256） |
| 随机性 | seed 20261112；`cudnn.deterministic=True`，TF32 关，`use_deterministic_algorithms(warn_only=True)` |
| 耗时 | 445.9 s 训练循环（含初始验证）；整条命令约 8 min |
| 显存 | 16 GB 笔记本 5080，batch 4 无 OOM |

`python -m nru.midteacher.train --config configs/midteacher_overfit.yaml`

产物：

```text
runs/midteacher_overfit/
  best.pth            val PSNR 最优（实际为 step 500）
  last.pth
  metrics.csv         每 10 step 训练项 + 每 50 step 验证项 + final_all
  config.yaml         合并后的完整配置
  eval/metrics.json   all/train/val 指标 + grey_leakage
  eval/grid_all_00..03.png
  eval/grid_train_00..03.png
  eval/grid_val.png
```

网格每行：`灰模中心帧 | 目标 | 预测 | |误差|×4`；每页 6 帧，标题栏标注帧号。

## 6. 过拟合结果

### 6.1 主指标

| split | 帧数 | L1 | PSNR | SSIM | 闪烁 pred | 闪烁 target | 闪烁比 | 时间一致性 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 随机基线（val） | 4 | 0.3144 | 8.92 | 0.1938 | — | — | 0.85× | — |
| **all（过拟合域）** | 24 | **0.0629** | **18.94** | **0.5406** | 0.005114 | 0.006861 | **0.745×** | 0.00968 |
| train | 20 | 0.0601 | 19.22 | 0.5533 | 0.004132 | 0.006840 | 0.604× | 0.00876 |
| val（held-out tail） | 4 | 0.0772 | 17.52 | 0.4772 | 0.010215 | 0.007200 | **1.419×** | 0.01464 |

说明：

- 训练日志里的 `train_l1` 是**脸部加权** L1：step 10 为 0.2459，step 500 为 0.0701；表中的 L1 是未加权全图均值。
- PSNR/SSIM 为逐帧计算后取均值（`nru.metrics` / scikit-image）。
- “闪烁”= 相邻帧平均绝对差；`闪烁比 = pred_flicker / target_flicker`，<1 表示比目标更平滑，>1 表示更抖。
- “时间一致性”= `mean |(pred_t-pred_{t-1}) - (target_t-target_{t-1})|`，越小越好。
- **all 包含训练帧，是过拟合数字，不是泛化数字**；真正 held-out 的只有 val 4 帧，且仍是同一段动作的尾帧。

### 6.2 灰模残留检查

| 量 | pred | target | grey |
|---|---:|---:|---:|
| 平均 chroma（max-min RGB） | 0.2262 | 0.2281 | **0.0064** |
| 近中性像素比例（chroma < 0.03） | 1.56% | 3.22% | **99.83%** |

预测的色度与目标几乎一致，灰模的 0.0064 色度没有泄漏到输出；网格上头发、皮肤、服装、背景均着色，没有灰皮/灰背景块。**“无灰模残留”这一条通过。**

### 6.3 五官跟随

网格 `eval/grid_all_*.png` / `grid_val.png` 中：

- 头部位置、大小、左右转动随灰模中心帧变化；
- 眼睛、眉毛、嘴部在每帧的位置与灰模五官位置对应，能看出眨眼/口型变化；
- 头饰、领结、头发轮廓、背景灯/鲸鱼剪影稳定。

但五官是**低频近似**：眼瞳高光、发丝、睫毛、布料褶皱等高频细节明显丢失，脸部边缘偏软。对“证明管线能过拟合”足够，对“作为 B5 学生教师”还不够。

### 6.4 辅助实验：提高感知权重

`runs/midteacher_overfit_ft/`：从主 run 的 `best.pth` 继续 200 step（累计 700 step），感知权重 0.05 → 0.2，lr 6e-5：

| split | L1 | PSNR | SSIM | 闪烁比 | 时间一致性 |
|---|---:|---:|---:|---:|---:|
| all 24 | 0.0524 | 20.38 | 0.6010 | 0.923× | 0.01027 |
| val 4 | 0.0710 | 18.25 | 0.5041 | **1.787×** | 0.01678 |

感知权重提高后 PSNR/SSIM 上升、细节略好，但 **held-out 闪烁比从 1.42× 升到 1.79×**。这说明“更清晰”和“更稳”在当前逐帧结构下是冲突的，B4 阶段需要显式的时间约束/结构，而不能只调感知权重。

## 7. 产物与复现

主产物：

```text
runs/midteacher_overfit/best.pth
runs/midteacher_overfit/metrics.csv
runs/midteacher_overfit/config.yaml
runs/midteacher_overfit/eval/metrics.json
runs/midteacher_overfit/eval/grid_all_00.png ... grid_all_03.png
runs/midteacher_overfit/eval/grid_train_00.png ... grid_train_03.png
runs/midteacher_overfit/eval/grid_val.png
```

辅助实验：

```text
runs/midteacher_overfit_ft/best.pth
runs/midteacher_overfit_ft/eval/grid_all_00.png ...
```

复现：

```bash
.venv/Scripts/python.exe -m nru.midteacher.train --config configs/midteacher_overfit.yaml
.venv/Scripts/python.exe -m pytest tests/test_midteacher.py -q
```

不依赖 RunningHub，不联网也能跑（VGG 权重不在缓存时会自动降级为随机 VGG 并在产物中记录）。

## 8. 局限

1. **单片段、单身份、单视角范围**：只用了 `proto_1s` 一段 24 帧；val 是同段尾帧，不是未见灰模/未见姿态。不能据此判断 G3b 泛化。
2. **画质偏软**：18.94 dB / SSIM 0.54 是“过拟合证明”水平，不是教师画质。L1 + 低权重感知在 20 个训练帧上倾向于均值解；H3 与灰模的空间/时序对齐也不完美。
3. **held-out 闪烁仍高**：val 1.42× 目标；全 24 帧 0.745× 被训练帧拉低。逐帧独立网络 + 0.5 时间权重不足以消除闪烁。
4. **脸部框是硬编码先验**：B2 没有 `regions.npz`，当前用固定归一化框覆盖灰模/鲸鱼娘脸部并集；B4 应导出真实 face/eye/mouth 区域，避免框不准导致权重浪费。
5. **未做错位过滤**：B2 配方只保证“动作跟随”，不保证逐帧严格对齐；当前直接全量训练，错位帧会把模型拉向模糊。B4 需加光流/人脸关键点/SSIM 过滤。
6. **速度**：确定性 512/batch4 约 0.9 s/step；B4 若几分钟视频（数千帧），全长训练需要更多优化（更大 batch、编译、梯度累积、分块）。
7. **随机 VGG 降级路径未实测画质**：逻辑与状态记录已实现，但本次权重可用，未触发；换机器时需检查 `eval/metrics.json` 的 `perceptual.status`。

## 9. 下一步（等 B4 数据）

1. **数据**：B4 多段关键姿态 + 全长灰模；按 clip/姿态分 train/val，不能再用同段尾帧当 val；导出 `regions.npz`（脸/眼/嘴）和相机参数。
2. **对齐质检**：对每个配对片段算光流/人脸框偏移/前后景 SSIM，过滤错位严重的片段；必要时先做薄板样条/光流 warp 再送网络。
3. **画质**：在 B4 上把感知权重从 0.05 提到 0.1~0.2，并试更强的感知层组合；若仍软，考虑轻量判别器或参考图外观注入（AdaIN/SPADE），但必须先过时间一致性关卡。
4. **闪烁**：把 temporal weight 提高并加 `flicker_weight`；试“上一帧预测 + 当前灰模”作为额外输入，或对相邻输出做一致性正则；目标 held-out 闪烁比 ≤1.1。
5. **验收指标**：held-out clip 的 PSNR/SSIM、闪烁比、chroma/近中性比例、人脸区域 L1，加人工看网格；G3b 仍由用户主观评审。
6. **全长训练**：先 512/batch 4 跑通 2~3 分钟数据，再按显存调 batch/梯度累积；保留 `frame_gap` 与 5/7 帧堆叠的对照。

## 10. 阻塞

无。VGG16 预训练权重本次可下载并已缓存；随机 VGG 降级路径已实现但未触发。当前唯一“未通过”的是画质/闪烁层面，属于预期内的 B4.5 框架阶段结论，不是管线阻塞。
