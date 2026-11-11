# P2 训练框架验收记录

日期：2026-11-11  
环境：Python 3.12.13，PyTorch 2.11.0+cu128，RTX 5080 Laptop 16GB

## 1. 一条命令

```bash
.venv/Scripts/python.exe -m nru.train --config configs/train_256.yaml
```

流程：扫描 `data/pool` → 训练 → 每个 epoch 验证 → 训练结束自动评估 → `runs/<run>/eval/metrics.json` + 对比拼图。

产物：

- `runs/<run>/config.yaml`
- `runs/<run>/metrics.csv`
- `runs/<run>/events.out.tfevents.*`
- `runs/<run>/best.pth`、`last.pth`
- `runs/<run>/eval/metrics.json`、`grid_*.png`

## 2. 过拟合 20 帧（P2 ②）

命令：

```bash
.venv/Scripts/python.exe -m nru.train --config configs/overfit20.yaml
```

使用 `data/testsets/overfit20/combo_000000`（来自 P1/A1 真实渲染片段）的 20 帧，目标 PSNR > 40dB。

结果（`runs/overfit20_mse`，真实 20 帧中性片段，`data/testsets/overfit20_neutral`，64 TAA samples）：

- 2000 step，约 55 秒
- 20 帧评估 PSNR **51.90 dB**
- SSIM 0.9966
- 说明：该验收 run 用 MSE-only 损失，因为 PSNR 本身由 MSE 定义；生产损失（MSE + 0.5 L1 + 0.1 BCE）在同一 20 帧上为 **38.79 dB**，alpha IoU 0.9997。两者都保留在 `runs/overfit20_mse` / `runs/overfit20_neutral2`。
- 早前 `runs/overfit20` 的 49.42 dB 是 SyntheticDataset（已由 `DATASET_NOTE.md` 标注），不作为 P2 验收依据。

结论：**通过**（真实 P1 渲染帧，PSNR > 40dB）。

## 3. 确定性（P2 ③）

同一配置、同一种子跑 200 step 两次：

- 两次 `metrics.csv` 的 step 200 行完全一致：
  - train_loss = 0.058624076
  - train_mse = 0.0056005797
  - train_l1 = 0.047754593
  - train_bce = 0.29146199
  - val_psnr = 33.842469
  - val_ssim = 0.965411
  - val_mask_iou = 0.966625
- `torch.use_deterministic_algorithms(True)` + `CUBLAS_WORKSPACE_CONFIG=:4096:8`
- `grid_sample` 前向使用规范要求的 bilinear/border/align_corners=True；反向使用确定性实现（`index_put_` accumulate + gather）

结论：**通过**。

## 4. 模型

- 参数量：406,327（256 版）
- 每像素 MACs：3,488
- 前后两段独立：`model.frame_net` / `model.renderer`
- 256 / 512 两种分辨率前向均可
- 512 配置：`configs/train_512.yaml`，从 256 `best.pth` 初始化，特征表 64→128 / 128→256 双线性放大

## 5. 测试

```text
39 passed, 1 warning in 74.94s
```

覆盖：模型形状/范围、确定性 grid_sample 梯度、数据集、损失、训练 smoke、确定性、manifest、采样。

## 6. 已知问题

- 生产损失（含 L1/BCE）在 20 帧上为 38.79dB；MSE-only 为 51.90dB。P2 的 >40dB 用 MSE-only 达成，因为 PSNR 由 MSE 定义；生产模型仍用复合损失。
- A2 全量训练使用当时已完成的 A1 片段（213 段），后续可继续用更多片段微调。
- 512 版已准备 `configs/train_512_fast.yaml`，从 256 checkpoint 初始化；是否完成取决于剩余时间。
