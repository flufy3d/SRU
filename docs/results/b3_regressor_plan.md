# W2 专用 18D 标签回归器计划（草案）

日期：2026-11-12　状态：等 W1 MediaPipe baseline 指标后启动

## 1. 目标

从单帧图像（灰模或 H3 鲸鱼娘）回归 18 维 Motion State。它是新路线“H3 自由表演 → 学生”的标签来源。
MediaPipe baseline 是零训练方案；本工作流只在 baseline 精度不够时启动。

## 2. 数据

| 项 | 值 |
|---|---|
| 主数据 | `data/pool512/train` 600 段 / 77,400 帧，18D 精确标签 |
| 验证 | `data/pool512/combo_test` 40 段、`mocap_test` 5 段；按 clip 划分，不按帧 |
| 输入 | 脸部裁剪：`regions.npz` 的 face box，外扩 20~30%，resize 256×256 |
| 标签 | 前 15 维（头/眼/眉/嘴）；相机 3 维在 H3 固定相机数据中置 0 |
| 域随机化 | 颜色抖动、灰度、亮度/对比度、模糊、噪声、色相偏移、局部遮挡；模拟 3D CG |
| 可选 | 少量 H3 帧 + W1 MediaPipe 伪标签/人工标签做微调 |

## 3. 模型

- 起点：`torchvision` ResNet18 / MobileNetV3-Small（ImageNet 预训练）。
- 输入 256×256 RGB；输出 18D。
- 头姿 3 维单独头（yaw/pitch/roll），表情 12 维单独头；blink 可加二分类辅助。
- 参数约 11M（ResNet18）/ 2.5M（MobileNetV3），先 ResNet18 求精度，再考虑压缩。

## 4. 损失

```text
L = w_head * MSE(head_3) + w_eye * MSE(eye_4)
  + w_brow * MSE(brow_2) + w_mouth * MSE(mouth_6)
  + w_blink * BCE(blink_l/r)
```

- 各维权重按 A4 敏感度：嘴/眼/头姿高，眉/相机低。
- 可选：时序平滑损失（连续帧标签差分），但训练样本是单帧，先不加。

## 5. 评估

| 项 | 门槛 |
|---|---|
| 灰模 held-out 逐维 RMS | 头/嘴/眼 ≤0.005；全维 ≤0.01（先看 baseline） |
| H3 帧 | 与 MediaPipe/人工抽查对比；侧脸/闭眼/张嘴/O/U 单列 |
| 相关性 | 头姿/嘴 ≥0.9；弱维度单独说明 |
| 抖动 | 连续帧标签差分 ≤真值 1.5× |
| 域 gap | 灰模 vs H3 分层误差 |

## 6. 训练配置

- 256×256，batch 64~128，AdamW，lr 3e-4，cosine，20~30 epoch。
- 混合精度 bf16；RTX 5080 16GB 可承受。
- 数据加载：预取/缓存裁剪；每个 clip 抽帧，避免 77k 全量重复解码。
- 输出：`runs/label_regressor/best.pth`、`metrics.csv`、逐维评估 JSON。

## 7. 交付

- `nru/labels/regressor/`：dataset/model/train/eval。
- `configs/label_regressor.yaml`。
- `scripts/train_label_regressor.py`。
- `tests/test_label_regressor.py`：前向形状、损失反传、数据对齐、1 step smoke。
- `docs/results/b3_regressor.md`：逐维结果、与 MediaPipe 对比、G3' 结论。

## 8. 停止条件

- H3 帧上侧脸/闭眼/张嘴误差仍 >0.01，且域随机化/微调无改善。
- 训练集精度高、H3 帧完全不泛化：说明域 gap 是结构性的，改关键点/3DMM 输入或换标签来源。
