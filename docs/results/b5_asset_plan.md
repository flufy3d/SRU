# W5 溟月 asset 训练计划（草案）

日期：2026-11-12　状态：等 W1/W3/W4 第一波结果后启动

## 1. 目标

在共享 base 上训练溟月的表示层 asset，数据来自 **H3 自由表演视频 + 反推 18D 标签**。
验证“换角色只换 asset”是否成立，并给出直接训练 vs 中间教师放大的对照。

## 2. 数据流

```text
H3 自由表演 mp4（10~15s）
  → 帧提取（512×512，24fps）
  → 标签反推器（W1/W2）逐帧 18D
  → 角色 mask（MediaPipe Selfie Segmentation / 人像分割）
  → ClipDataset 兼容 clip：frames + params.npz + masks + meta.json
```

- 相机 3 维置 0（固定相机）；后续相机由裁剪/缩放单独合成。
- H3 帧无灰模 mask，需要人像分割；mask 只用于 alpha 弱提示，不要求像素级精确。
- 标签与帧天然同帧；不需要时间对齐。
- 若反推器输出抖动，先低通/中值滤波，并记录对画质的影响。

## 3. 训练

| 项 | 方案 |
|---|---|
| base | 来自 A2+ 学生或 A1 灰模预训练；**冻结** |
| asset | `char_feature_table`、`scene_feature_table`、`char_dyn_basis`、`face_box`；可加轻量 adapter |
| 分辨率 | 512×512 |
| 损失 | L1/MSE + 区域权重（face/eye/mouth）+ 可选 VGG 感知 + 时间平滑 |
| batch | 4~8 |
| 步数 | 先 2k~5k，看曲线 |
| 对照 A | 完整学生从 A2+ 微调（所有参数） |
| 对照 B | base 冻结 + asset 训练 |
| 对照 C | 中间教师放大数据后再训 asset |

## 4. 评估

| 项 | 目标 |
|---|---|
| 教师帧重建 | PSNR/SSIM/face PSNR；与完整学生对照 |
| 时间稳定性 | 相邻帧差分/闪烁；不高于 H3 目标 1.5× |
| alpha | 与分割 mask IoU；无大面积漏/溢 |
| 泛化 | 留出 H3 片段（不同表演/头姿） |
| 换角色 | 第二个角色只训 asset，比较画质/成本 |
| 运行时 | 512/256 Intel iGPU 帧率；ONNX base+asset 加载 |

## 5. 关卡 G2'

- asset 训练画质接近完整学生：换角色成本成立。
- asset 明显低于完整学生：解冻 base 最后一块/加 adapter/加数据。
- 中间教师放大是否值得：看画质/时间成本，不预设必须。

## 6. 交付

- `nru/assets/train_asset.py` 或 `scripts/train_asset.py`
- `configs/asset_mingyue.yaml`
- `runs/b5_asset_mingyue/`（best/last、metrics、eval grids）
- `docs/results/b5_asset.md`
- `tests/test_asset_training.py`（1 step smoke、base 冻结、asset 梯度）

## 7. 风险

1. H3 帧没有精确 mask；分割误差会进 alpha 监督。
2. 反推标签误差直接进学生输入；需要 W1/W2 的 G3' 先过。
3. **标签幅度尺度**：MediaPipe baseline 的 blink 幅度只有灰模真值的 0.31、O 0.44；如果直接拿它训练、运行时却用 iPad 的全幅标签，学生会“反应不足”。W5 pilot 可用 MediaPipe 标签验证管线，但正式训练优先用 W2（灰模精确标签训练）；若仍用 MediaPipe，必须按维度做幅度校准（blink×~3.2、O×~2.3）并记录。
4. 固定相机假设下，H3 仍可能自己运镜；需要 QA/过滤或相机归一化。
5. 单角色数据不足以证明“通用 base”；第二角色验证是加分项，不是第一代硬门槛。
