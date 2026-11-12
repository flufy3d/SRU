# W2：单帧脸 crop → 18D Motion State 回归器

日期：2026-11-12　状态：完成（训练 + 灰模/H3 评估）

> 后续（2026-11-12）：弱维度攻坚的诊断、E1/E2/E3/E5 实验与推荐路线见
> `docs/results/b3_weak_dims_final.md`。要点：逐维仿射校准把 face15 0.0464→0.0297；
> E2 快速瞬态/硬组合数据把它进一步降到 0.0277、blink 事件 F1 0.888→0.966、
> O/U 0.032/0.029→0.016/0.017；E1 分类辅助头是负结果；H3 blink/gaze 仍是域 gap。

本文件是 W2 的交付报告。代码在 `nru/labels/regressor/`，训练入口
`scripts/train_label_regressor.py`，配置 `configs/label_regressor.yaml`，
权重与曲线在 `runs/label_regressor/`。

## 0. 结论摘要

| 项 | 结果 |
|---|---|
| 训练 | ResNet18，20 epoch，**25m52s**（RTX 5080 Laptop 16GB，bf16，batch 128） |
| 灰模 held-out（camera-compensated，15 维） | head **0.0189**、eyes 0.0422、brows 0.0757、mouth 0.0458、face15 **0.0464** |
| 灰模 held-out（apparent，原始输出） | head **0.0129**、face15 **0.0459** |
| 关键维度 | yaw 0.0113（r 0.999）、pitch 0.0260（0.991）、roll 0.0164（0.998）、blink 0.021/0.031、mouth_open 0.026、smile 0.026 |
| vs W1 MediaPipe（同一 3,600 帧） | face15 **0.0464 vs 0.1966（4.2× 更好）**；head 0.0189 vs 0.0776（4.1×） |
| H3 zero-shot（vs MediaPipe 伪标签） | yaw r 0.72/0.34、pitch 0.58/0.52、roll 0.57/0.78；幅度 slope 仅 0.13–0.30 |
| H3 每角色线性校准（split-half） | yaw MAE 0.036/0.022、pitch 0.050/0.026、roll 0.034/0.027 |
| G3' | **部分通过**：灰模上远优于 MediaPipe，但未达 ≤0.003–0.005；H3 zero-shot 头姿幅度严重压缩，需每角色校准/微调 |

一句话：**灰模同域上这是可用的高精度标签器（比 MediaPipe 好 4 倍）；
H3 零样本只能给出方向/相关性，幅度需要每角色标定或短微调，不能直接当逐帧真值。**

## 1. 数据

| 项 | 事实 |
|---|---|
| 主数据 | `data/pool512/train`：600 段 × 120 帧 = **72,000 帧**（计划写的 77,400 与实际不符） |
| 划分 | 按 clip 5%：570 段训练 / 30 段验证（3,600 帧），`runs/label_regressor/split.json` |
| 输入 | `regions.npz` 的 **face box**；外扩 30%，取正方形；resize 256×256 |
| 缓存 | JPEG q95，`runs/label_regressor/cache/train/<clip>/<frame>.jpg`，约 994 MB |
| 标签 | 18D Motion State；前 15 维监督，相机 3 维固定 0 |
| 域随机化 | 颜色抖动、灰度、亮度/对比度/饱和度/色相、gamma、模糊、噪声、随机矩形遮挡、±6° 旋转/缩放/平移 |

### 1.1 相机轨道与头姿：用“表观姿态”当标签（重要）

A1 池的 `cam_orbit_x/y` 有真实运动（逐帧 std ≈ 0.37）。相机绕角色旋转会让脸在
图像里看起来“转了”，与头 yaw/pitch 完全同构；单张脸 crop 无法区分两者。
早期方案（v1，保留为消融）只在 `|cam| ≤ 0.15` 的帧上监督真实头姿，但阈值内
残余相机仍会带来最多 `20°×0.15 = 3°`（Motion State 0.1）的标签噪声。

最终方案（v2）回归**表观头姿**，与 W1 MediaPipe 的 facial transform 语义一致：

```text
apparent_yaw   = clamp(head_yaw   - (20/30) * cam_orbit_x, -1, 1)
apparent_pitch = clamp(head_pitch - (15/20) * cam_orbit_y, -1, 1)
apparent_roll  = head_roll                     # 相机轨道不含 roll
```

- 训练：15 维全部监督，不再按相机 mask 丢帧（72k 帧全用）；
- 表情 12 维与真实标签相同（相机不改变表情）；
- H3 固定相机（camera=0）时 apparent ≡ 真实头姿，所以这是 H3 的正确目标；
- 离线评估可做 **camera compensation**：`head_true ≈ apparent + cam·scale`，
  把“已知相机”从误差里去掉，单独衡量头姿估计精度；
- 相机 3 维输出恒 0，不参与损失。

评估给三个口径：

| 口径 | 含义 |
|---|---|
| `apparent` | 原始输出 vs 图像空间表观标签（直接可用的标签质量） |
| `compensated` | 原始输出 + 已知相机 → 与真实头姿比较（头姿估计上限，H3 即此口径） |
| `still` | 相机接近 0 的帧上原始输出 vs 真实标签（H3 条件的最接近灰模切片） |

相机 3 维在表里会显示 RMS ≈0.35，这不是回归误差，而是灰模池真实相机运动的
标准差（模型按设计恒输出 0，与 W1 baseline 相同）。G3' 只看前 15 维。

### 1.2 crop 几何

`crop_box_pixels`：以 face box 中心为中心，边长 = `max(w,h) × 1.6`，正方形；
超出图像时平移/裁剪到边界。face box 缺失时退回 head box，再退回中心 72% 裁剪。
训练与 H3 评估共用 `nru.labels.regressor.dataset.crop_image`。

## 2. 模型

- Backbone：`torchvision` ResNet18（ImageNet 预训练），输入 256×256 RGB，11.7M 参数。
- 三个头：
  - `pose_head`：3 维，`tanh`；
  - `expr_head`：12 维，blink/brow/mouth 用 `sigmoid`，gaze 用 `tanh`；
  - `blink_head`：2 维 logits，仅用于 BCE 辅助。
- 输出 18D = 3 pose + 12 expr + 3 个精确 0（camera）。
- 3 维 pose 是**表观头姿**（见 §1.1），不是世界坐标头姿；H3 固定相机时两者相同。
- 可切换 `mobilenet_v3_small`（2.5M 参数）作为速度 fallback。
- 损失：

```text
L = Σ w_i · mask_i · (pred_i - target_i)^2 / Σ mask_i
  + Σ w_j · (pred_j - target_j)^2 / (B·12)
  + 0.1 · BCE(blink_logits, blink_target)
```

权重：头 2.0×3、blink 1.5×2、gaze 1.0×2、brow 0.5×2、嘴 1.0×6。

## 3. 训练

| 项 | 值 |
|---|---|
| 优化器 | AdamW，lr 3e-4，weight decay 1e-4 |
| 调度 | 2 epoch warmup + cosine 到 2% |
| Batch | 128（534 step/epoch） |
| 精度 | bf16 autocast |
| Epochs | **20**（best = 20） |
| 数据增强 | 在 GPU 上按 batch 做（CPU 只解码 JPEG，uint8 H2D） |
| 耗时 | **25m52s**（约 75 s/epoch，含每 epoch 960 帧验证） |
| GPU | RTX 5080 Laptop 16 GB |

消融 v1（masked true-head，8 epoch）单独训练 13m56s。两次合计约 40 分钟 GPU，
在 2 小时预算内。

训练曲线：`runs/label_regressor/training_curves.png`。

![training curves](../../runs/label_regressor/training_curves.png)

训练 loss（epoch 平均）从 0.174 降到 0.018；val face15 从 0.164 降到 0.036
（最后一个 epoch 仍在缓慢改善，未完全饱和，但 cosine 已到 2% 下限）。

## 4. 灰模 held-out 结果

30 段 held-out clip / 3,600 帧，逐维（camera-compensated，全部帧）：

| dim | RMS | MAE | r | target std |
|---|---:|---:|---:|---:|
| `head_yaw` | **0.0113** | 0.0076 | +0.999 | 0.233 |
| `head_pitch` | **0.0260** | 0.0103 | +0.991 | 0.188 |
| `head_roll` | **0.0164** | 0.0093 | +0.998 | 0.206 |
| `eye_blink_l` | 0.0208 | 0.0118 | +0.998 | 0.251 |
| `eye_blink_r` | 0.0308 | 0.0148 | +0.991 | 0.216 |
| `eye_gaze_x` | 0.0565 | 0.0277 | +0.974 | 0.211 |
| `eye_gaze_y` | 0.0505 | 0.0261 | +0.975 | 0.199 |
| `brow_raise` | 0.0693 | 0.0296 | +0.939 | 0.194 |
| `brow_furrow` | 0.0816 | 0.0540 | +0.964 | 0.245 |
| `mouth_open` | 0.0261 | 0.0208 | +0.997 | 0.258 |
| `mouth_smile` | 0.0259 | 0.0168 | +0.993 | 0.196 |
| `mouth_frown` | 0.0494 | 0.0267 | +0.974 | 0.195 |
| `mouth_o` | 0.0472 | 0.0225 | +0.981 | 0.197 |
| `mouth_u` | 0.0663 | 0.0320 | +0.952 | 0.214 |
| `mouth_close` | 0.0462 | 0.0271 | +0.962 | 0.167 |

分组（三个口径）：

| 口径 | head | eyes | brows | mouth | face15 |
|---|---:|---:|---:|---:|---:|
| compensated | 0.0189 | 0.0422 | 0.0757 | 0.0458 | 0.0464 |
| apparent | **0.0129** | 0.0422 | 0.0757 | 0.0458 | **0.0459** |
| still | 0.0238 | 0.0422 | 0.0757 | 0.0458 | 0.0480 |

（still 比 apparent 差，是因为 `|cam| ≤ 0.15` 的残余相机仍最多 3°；H3 是
camera=0，直接输出应参考 apparent 口径。）

### 4.1 难例分桶（target condition）

| bucket | n | head | eyes | brows | mouth | face15 |
|---|---:|---:|---:|---:|---:|---:|
| side_face (`|yaw|≥0.5`) | 306 | 0.0162 | 0.0484 | 0.0825 | 0.0414 | 0.0477 |
| closed_eyes (blink≥0.6) | 262 | 0.0115 | 0.0805 | 0.0591 | 0.0397 | 0.0534 |
| open_mouth (≥0.5) | 559 | 0.0202 | 0.0131 | 0.0572 | 0.0849 | 0.0587 |
| mouth_o (≥0.5) | 264 | 0.0191 | 0.0169 | 0.0659 | 0.0877 | 0.0617 |
| mouth_u (≥0.5) | 369 | 0.0440 | 0.0870 | 0.1581 | 0.0509 | 0.0823 |
| extreme_gaze (`|gx|≥0.6`) | 94 | 0.0166 | **0.1358** | 0.1003 | 0.0818 | 0.0948 |
| neutral (all expr<0.1) | 488 | 0.0049 | 0.0067 | 0.0126 | 0.0079 | **0.0080** |

结论：中性帧非常准（0.008）；误差主要来自极端 gaze、O/U、张嘴和闭眼。
这些是单帧 256 crop 的信息上限附近（嘴部只有几十像素、gaze 依赖虹膜位置）。

### 4.2 遮挡鲁棒性（合成 18% 面积矩形）

| case | head | eyes | brow | mouth | face15 | Δ face15 |
|---|---:|---:|---:|---:|---:|---:|
| clean | 0.0126 | 0.0422 | 0.0760 | 0.0456 | 0.0474 | 0 |
| 左上（额头/头发） | 0.0366 | 0.1434 | 0.1162 | 0.0449 | 0.0942 | +0.047 |
| 中心（鼻/嘴） | 0.1389 | 0.2581 | 0.2295 | 0.2144 | 0.2215 | +0.174 |
| 右下（下颌/脖子） | 0.0642 | 0.0412 | 0.0680 | 0.0536 | 0.0544 | +0.007 |

中心遮挡是结构性失败；训练时的随机矩形遮挡（p=0.15）不足以覆盖“脸部中心大
面积丢失”。实际 H3 若出现手/麦克风挡嘴，应做时序插值或标记为缺帧。

### 4.3 消融：v1 “masked true-head” 方案

第一版（`runs/label_regressor_masked_v1/`，8 epoch，13m56s）只在相机接近 0 的
帧上监督真实 yaw/pitch，阈值 `|cam| ≤ 0.15`。best epoch 7，camera-still 切片：

| 维度 | RMS | MAE | r | 有效帧 |
|---|---:|---:|---:|---:|
| `head_yaw` | 0.0272 | 0.0147 | +0.997 | 1795 |
| `head_pitch` | 0.0201 | 0.0127 | +0.990 | 1748 |
| `head_roll` | 0.0204 | 0.0137 | +0.996 | 3600 |
| `eye_blink_l` | 0.0255 | 0.0172 | +0.996 | 3600 |
| `eye_blink_r` | 0.0233 | 0.0158 | +0.995 | 3600 |
| `eye_gaze_x` | 0.0568 | 0.0300 | +0.969 | 3600 |
| `eye_gaze_y` | 0.0635 | 0.0412 | +0.957 | 3600 |
| `brow_raise` | 0.0745 | 0.0380 | +0.928 | 3600 |
| `brow_furrow` | 0.0922 | 0.0622 | +0.950 | 3600 |
| `mouth_open` | 0.0446 | 0.0340 | +0.991 | 3600 |
| `mouth_smile` | 0.0380 | 0.0290 | +0.985 | 3600 |
| `mouth_frown` | 0.0512 | 0.0376 | +0.970 | 3600 |
| `mouth_o` | 0.0690 | 0.0374 | +0.959 | 3600 |
| `mouth_u` | 0.0716 | 0.0407 | +0.944 | 3600 |
| `mouth_close` | 0.0500 | 0.0357 | +0.955 | 3600 |

分组：head 0.0222 / eyes 0.0460 / brows 0.0838 / mouth 0.0555 / face15 0.0548。
v2（20 epoch，表观标签）把 head 压到 0.0189（compensated）/0.0129（apparent），
face15 到 0.0464；表情也随更长训练改善。注意 v1 只有 8 epoch，两组并非严格
单变量消融；但 v1 的 yaw/pitch 标签受残余相机污染是结构性问题，v2 从标签
定义上消除了它。

## 5. H3 域结果

H3 无逐帧真值。下表与 **W1 MediaPipe 18D 标签**（`tmp/verify/labels18/`）
比较；两边的 15 维都做了 per-video 中性校准（前 3 个共同有效帧的中位数），
与 W1 的 `pose_baseline=first` + `blendshape_baseline=first` 一致。

> 注意：MediaPipe 不是真值。相关性衡量“曲线形状是否一致”，MAE 是绝对差；
> `calib MAE` 是“偶数帧拟合 per-dim 线性 a·x+b，奇数帧评估”的 split-half
> 校准结果，用来把幅度压缩与形状误差分开。

### 5.1 pilot_02_turn（大幅转头；联合有效 88/124 帧）

| dim | r | MAE | calib MAE | slope | pred std | MP std |
|---|---:|---:|---:|---:|---:|---:|
| `head_yaw` | +0.723 | 0.2272 | **0.0358** | +0.13 | 0.063 | 0.341 |
| `head_pitch` | +0.579 | 0.1606 | 0.0500 | +0.24 | 0.090 | 0.215 |
| `head_roll` | +0.566 | 0.0631 | 0.0340 | +0.30 | 0.054 | 0.102 |
| `eye_blink_l` | +0.532 | 0.0571 | 0.0323 | +0.23 | 0.053 | 0.123 |
| `eye_blink_r` | -0.054 | 0.0982 | 0.0643 | -0.04 | 0.081 | 0.111 |
| `eye_gaze_x` | +0.185 | 0.2084 | 0.0977 | +0.09 | 0.129 | 0.259 |
| `eye_gaze_y` | -0.505 | 0.1799 | 0.0573 | -0.26 | 0.086 | 0.166 |
| `brow_furrow` | +0.706 | 0.0516 | 0.0242 | +0.30 | 0.054 | 0.128 |
| `mouth_o` | +0.364 | 0.0722 | 0.0674 | +4.43 | 0.095 | 0.008 |
| `mouth_u` | -0.538 | 0.1916 | 0.0467 | -0.24 | 0.077 | 0.171 |

头姿角度：yaw r=0.723，MAE 6.8°；预测范围仅 [-5.4°, +4.1°]，MP 是
[-27.2°, +23.1°]。**模型看到了转头方向，但幅度压缩约 7 倍。**

### 5.2 pilot_03_face_chain（正面表情链；联合有效 120/124 帧）

| dim | r | MAE | calib MAE | slope | pred std | MP std |
|---|---:|---:|---:|---:|---:|---:|
| `head_yaw` | +0.341 | 0.0364 | **0.0219** | +0.25 | 0.028 | 0.039 |
| `head_pitch` | +0.518 | 0.1156 | 0.0260 | +0.16 | 0.045 | 0.143 |
| `head_roll` | +0.781 | 0.1579 | 0.0272 | +0.21 | 0.057 | 0.210 |
| `eye_blink_l` | +0.610 | 0.0339 | 0.0229 | +0.37 | 0.043 | 0.071 |
| `eye_blink_r` | +0.423 | 0.0663 | 0.0527 | +2.46 | 0.090 | 0.015 |
| `eye_gaze_x` | +0.023 | 0.1199 | 0.0696 | +0.04 | 0.091 | 0.050 |
| `eye_gaze_y` | +0.020 | 0.0793 | 0.0466 | +0.01 | 0.059 | 0.085 |
| `brow_raise` | +0.204 | 0.3556 | 0.0865 | +0.06 | 0.134 | 0.425 |
| `brow_furrow` | +0.584 | 0.0192 | 0.0085 | +0.22 | 0.021 | 0.055 |
| `mouth_open` | -0.223 | 0.0990 | 0.0509 | -0.71 | 0.062 | 0.020 |
| `mouth_smile` | +0.391 | 0.1339 | 0.0913 | +0.33 | 0.118 | 0.140 |
| `mouth_o` | +0.272 | 0.0892 | 0.0611 | +0.26 | 0.078 | 0.082 |

### 5.3 H3 结论

1. **头姿方向可用，幅度不可用**：yaw r 0.72/0.34，pitch 0.58/0.52，roll
   0.57/0.78；但 slope 只有 0.13–0.30，直接输出会把 ±27° 转头压成 ±5°。
2. **每角色线性校准有效**：split-half 校准后 yaw MAE 降到 0.036/0.022，
   pitch 0.050/0.026，roll 0.034/0.027；说明误差主要是幅度/中性偏移，不是
   完全无信号。
3. **表情零样本偏差大**：动漫脸的中性嘴/眉被读成 O/挑眉；中性校准可消除
   常数偏移，但微笑/张嘴的相关性只有 0.2–0.4，幅度仍压缩。
4. **闭眼/侧脸是硬失败**：见 §7；动漫眼睑与灰模几何差异大，zero-shot 漏检
   闭眼（MP 0.68/0.64 → 预测 0.02/0.14）。
5. MediaPipe 的 gaze_y 在灰模上 r=0.047，本身不可靠；H3 的 gaze 对比不作为
   结论依据。

## 6. 与 MediaPipe baseline 对比

同一批 30 段灰模验证帧（3,600 帧，MediaPipe 检测率 100%），两边都做
camera compensation，逐维：

| dim | MP RMS | reg RMS | MP r | reg r |
|---|---:|---:|---:|---:|
| `head_yaw` | 0.0349 | **0.0113** | +0.990 | +0.999 |
| `head_pitch` | 0.1009 | **0.0260** | +0.861 | +0.991 |
| `head_roll` | 0.0817 | **0.0164** | +0.929 | +0.998 |
| `eye_blink_l` | 0.1636 | **0.0208** | +0.835 | +0.998 |
| `eye_blink_r` | 0.1341 | **0.0308** | +0.820 | +0.991 |
| `eye_gaze_x` | 0.1401 | **0.0565** | +0.769 | +0.974 |
| `eye_gaze_y` | 0.2343 | **0.0505** | +0.047 | +0.975 |
| `brow_raise` | 0.2057 | **0.0693** | +0.613 | +0.939 |
| `brow_furrow` | 0.2556 | **0.0816** | +0.417 | +0.964 |
| `mouth_open` | 0.0794 | **0.0261** | +0.969 | +0.997 |
| `mouth_smile` | 0.1568 | **0.0259** | +0.707 | +0.993 |
| `mouth_frown` | 0.2139 | **0.0494** | +0.287 | +0.974 |
| `mouth_o` | 0.1805 | **0.0472** | +0.665 | +0.981 |
| `mouth_u` | 0.4333 | **0.0663** | +0.443 | +0.952 |
| `mouth_close` | 0.1946 | **0.0462** | +0.482 | +0.962 |

分组：

| 方法 | head | eyes | brows | mouth | face15 |
|---|---:|---:|---:|---:|---:|
| MediaPipe 18D | 0.0776 | 0.1727 | 0.2320 | 0.2362 | 0.1966 |
| W2 回归器 | **0.0189** | **0.0422** | **0.0757** | **0.0458** | **0.0464** |

- 灰模同域：回归器 **4.2×** 优于 MediaPipe；MediaPipe 的 pitch/roll 偏差和
  blendshape 中性偏差是主要误差源。
- 与 W1 报告（`docs/results/b3_label_extractor.md`）一致：MediaPipe 在 H3 上
  blendshape 幅度被压缩、90° 侧脸检不到，不足以作为训练级 18D 标签器；本工作
  在同一批灰模帧上把 face15 从 0.1966 降到 0.0464，验证了专用回归器的必要性。
- 速度：MediaPipe 在 3,600 帧上约 5–10 分钟（IMAGE 模式，单进程 CPU，且与训练并发）；
  回归器在 16GB GPU 上约 10 秒（batch 128），且不依赖外部模型文件。
- 域外（H3）：MediaPipe 的头部 transform 对大幅转头更稳；回归器 zero-shot
  幅度压缩。两者是互补关系：**H3 用 MediaPipe 头姿 + 回归器表情（校准后）
  或直接对回归器做每角色微调**。

## 7. 失败案例

contact sheets（每桶按目标维度误差取 top-6）：

- 灰模综合：`runs/label_regressor/eval/contact_sheets/failures_grey.png`
- 侧脸：`.../failure_side_face.png`
- 闭眼：`.../failure_closed_eyes.png`
- 张嘴：`.../failure_open_mouth.png`
- O：`.../failure_mouth_o.png`
- U：`.../failure_mouth_u.png`
- H3 pilot_02：`runs/label_regressor/eval/h3/pilot_02_turn_failures.png`
- H3 pilot_03：`runs/label_regressor/eval/h3/pilot_03_face_chain_failures.png`

观察：

| 失败类型 | 证据 |
|---|---|
| 侧脸 | H3 f85：MP yaw −27°，预测 −6°；f33：MP +23°，预测 0° |
| 闭眼 | H3 f92：MP blink 0.68/0.64，预测 0.02/0.14（动漫眼睑漏检） |
| 张嘴 | 灰模 open_mouth 桶 mouth RMS 0.085；H3 相关为负/接近 0 |
| O/U | 灰模 O 桶 mouth RMS 0.088；U 桶 brow 0.158、eyes 0.087（U 与眉/眼耦合） |
| 遮挡 | 中心 18% 遮挡使 face15 从 0.047 → 0.222（结构性失败） |
| 极端 gaze | eyes 0.136（虹膜在 140px 原图里只有几个像素） |
| 中性 | face15 0.008（最好的一档） |

## 8. G3' 结论

**判定：部分通过（灰模通过，H3 零样本未通过）。**

依据：

1. 灰模 held-out 上 head 0.0189（compensated）/0.0129（apparent），
   face15 0.0464/0.0459，比 W1 MediaPipe 好 4.2×；中性帧 0.008。
2. 但没有达到 ≤0.003–0.005；≤0.01 只有 `head_yaw`（0.0113）接近，
   pitch/roll 0.016–0.026，表情 0.02–0.08。考虑到输入是约 140×170 px 的
   单帧脸 crop，这个量级已接近信息上限。
3. H3 zero-shot 头姿方向相关 0.34–0.78，但幅度 slope 0.13–0.30；闭眼/侧脸
   有硬失败。**不能把 zero-shot 输出直接当 H3 逐帧真值。**
4. 每角色 split-half 线性校准把 yaw MAE 压到 0.022–0.036，说明“先校准再用”
   是可行路径。

建议（按优先级）：

1. **W5 用“每角色校准 + 短微调”**：对每个 H3 角色，用 W1 MediaPipe 跑一遍
   18D 伪标签，前 1–2 秒估中性偏移 + 线性幅度，或在伪标签上微调 1–2 epoch
   （单帧回归器比 MediaPipe 平滑，能去掉 tracking 抖动）。
2. **混合方案**：H3 头姿用 MediaPipe transform（大幅转头更稳），表情用回归器
   经中性校准后的输出；两者都输出同一套 18D 语义。
3. **不要把 zero-shot H3 标签直接喂 asset 训练**；至少做中性校准和幅度
   检查（否则学到的表演会“幅度减半”）。
4. 若要继续提升灰模精度：优先解决极端 gaze / O/U / 遮挡；可加眼部/嘴部
   局部高分辨率输入或关键点辅助头，而不是单纯加 epoch。
5. 相机 3 维在 H3 固定相机下为 0；若未来有相机运动素材，需要单独的相机
   估计头，不能从脸 crop 里分离。

## 9. 产物

| 路径 | 内容 |
|---|---|
| `nru/labels/regressor/` | dataset / model / train / eval / metrics / h3 / h3_boxes / mp_baseline |
| `configs/label_regressor.yaml` | 训练配置 |
| `scripts/train_label_regressor.py` | 缓存 + 训练 |
| `scripts/eval_label_regressor.py` | 灰模/H3 评估、contact sheet、遮挡、曲线 |
| `tests/test_label_regressor.py` | 16 项（形状/反传/对齐/缓存/1 step） |
| `runs/label_regressor/best.pth` | 最终权重（epoch 20） |
| `runs/label_regressor/cache/` | 72k face crop JPEG 缓存（994 MB） |
| `runs/label_regressor/metrics.csv` / `history.json` | 训练曲线数据 |
| `runs/label_regressor/training_curves.png` | 曲线图 |
| `runs/label_regressor/eval/eval_grey_val.json` | 灰模逐维/分桶/遮挡 |
| `runs/label_regressor/eval/eval_grey_val_mp.json` | 与 MediaPipe 的逐维对比 |
| `runs/label_regressor/eval/h3/` | H3 曲线、对比 JSON、contact sheets |
| `runs/label_regressor_masked_v1/` | v1 消融（masked true-head，8 epoch） |
| `runs/label_regressor/mp_baseline/val_mp.npz` | 同一批灰模帧的 W1 MediaPipe 18D |

## 10. 复现

```bash
# 1) 渲染 face-crop 缓存（一次，约 4.6 分钟 / 12 workers）
.venv/Scripts/python.exe scripts/train_label_regressor.py --build-cache

# 2) 训练（v2，20 epoch，约 26 分钟）
.venv/Scripts/python.exe scripts/train_label_regressor.py \
    --config configs/label_regressor.yaml

# 3) 灰模评估 + 失败案例 + 遮挡 + 训练曲线 + MediaPipe 对比
.venv/Scripts/python.exe scripts/eval_label_regressor.py \
    --ckpt runs/label_regressor/best.pth --split val \
    --mp-baseline runs/label_regressor/mp_baseline/val_mp.npz \
    --contact-sheets --occlusion --plot

# 4) H3 pilot 脸框 + 评估
tmp/labels_env/Scripts/python.exe -m nru.labels.regressor.h3_boxes \
    --video data/teacher/b2free/pilot/pilot_02_turn/pilot_02_turn_0.mp4 \
    --out runs/label_regressor/h3/pilot_02_turn_boxes.npz
.venv/Scripts/python.exe scripts/eval_label_regressor.py \
    --ckpt runs/label_regressor/best.pth --h3
```

测试：`.venv/Scripts/python.exe -m pytest -q tests/test_label_regressor.py`（16 passed）；
全仓 `pytest -q`（202 passed, 1 skipped）。

## 11. 限制

- 输入是单帧，没有时序平滑；H3 逐帧抖动需要后处理（W5 可加低通）。
- 相机 3 维恒 0；灰模池的相机运动被折进“表观头姿”，真实世界头姿需要已知
  相机补偿。
- H3 零样本对动漫眼睑/大幅转头泛化差；本报告不宣称 H3 逐帧真值。
- 训练数据只有灰模一个角色；跨角色泛化需要 per-character 校准/微调。
- 目标 ≤0.003–0.005 是规划用的 1dB 代理，本次未达到；是否影响下游画质需
  W5 的 asset 训练验证。
