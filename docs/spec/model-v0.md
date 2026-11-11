# 学生模型 v0（A2 浮点基线）

版本：`0.1.0`  
冻结日期：2026-11-11

## 1. 总体结构

严格按总体计划 3.2 节的两段式、双层结构：

```text
Motion State 18 + velocity 18
  └─ FrameNet（每帧一次）
       ├─ z            16
       ├─ char_warp    2×16×16
       └─ scene_warp   2×16×16

角色层：
  base grid (H×W,2)
    + upsample(char_warp) * warp_scale
    → grid_sample(char_feature_table)  → (C,H,W)
    → FiLM(z) → PixelMLP → RGB + alpha

场景层：
  base grid (H×W,2)
    + upsample(scene_warp) * warp_scale
    → grid_sample(scene_feature_table) → (C,H,W)
    → FiLM(z) → PixelMLP → RGB

合成：out = alpha * char_rgb + (1-alpha) * scene_rgb
```

前后两段是独立模块：`FrameNet` 与 `PixelRenderer` 可分别保存/加载、分别量化。

## 2. 默认超参

| 项 | 256 版 | 512 版 |
|---|---|---|
| 输出分辨率 | 256×256 | 512×512 |
| 特征通道 C | 16 | 16 |
| 角色特征表 | 64×64 | 128×128 |
| 场景特征表 | 128×128 | 256×256 |
| warp 网格 | 16×16 | 16×16 |
| warp_scale | 0.15 | 0.15 |
| PixelMLP 隐藏层 | 32, 32 | 32, 32 |
| 参数量（约） | 0.36M | 1.4M |

## 3. 关键实现约定

- 所有采样使用 `F.grid_sample(..., mode="bilinear", padding_mode="border", align_corners=True)`，保证后续整数参考模型可复现。
- `char_warp` / `scene_warp` 输出层零初始化，训练开始时等价于恒等采样。
- FiLM：`gamma, beta = Linear(z, 2C)`；`feat = feat * (1 + gamma) + beta`，gamma 零初始化。
- 输出 RGB / alpha 用 sigmoid，损失在 sRGB `[0,1]` 空间计算。
- 不使用任何依赖 batch 的归一化（BatchNorm），便于逐帧/逐像素部署；可用 LayerNorm/GroupNorm，但默认不用。
- 模型对 H、W 完全卷积/逐像素，256 训练权重可直接在 512 推理；512 微调只改特征表尺寸或上采样。

## 4. 损失

```text
L = 1.0 * MSE(out, target)
  + 0.5 * L1(out, target)
  + 0.1 * BCE(alpha, mask)
```

可选：`0.05 * MSE(alpha * char_rgb, mask * target)`，默认关闭。

## 5. 训练

- 优化器：AdamW，lr=1e-3，weight_decay=1e-4。
- 调度：cosine，warmup 500 steps。
- batch size：16（256）；8（512）。
- 混合精度：默认关闭以保证逐位可复现；可选 bf16。
- 训练帧：从 clip 中随机取帧；速度取前一帧差分。
- 数据增强：不做几何/颜色增强（教师画面固定）。
- 日志：TensorBoard + `runs/<name>/metrics.csv`。
- 断点：每个 epoch 保存 `last.pth`，并保留 `best.pth`（按验证 PSNR）。

## 6. 评估

- PSNR（RGB，逐帧平均）、SSIM、mask IoU（alpha>0.5 vs mask）。
- 组合测试集与真人动捕测试集分别报告。
- 保存 8 张对比图：target / pred / alpha / error heatmap。

## 7. 命令行契约

```bash
# 一条命令：训练 → 评估 → 结果
python -m nru.train --config configs/train_256.yaml

# 过拟合 20 帧（P2 验收）
python -m nru.train --config configs/overfit20.yaml

# 只评估
python -m nru.evaluate --checkpoint runs/.../best.pth --split combo_test
```

输出目录：

```text
runs/<run_name>/
  config.yaml
  metrics.csv
  events.out.tfevents...
  best.pth
  last.pth
  eval/
    metrics.json
    grid_000.png ...
```

## 8. 确定性

固定 `seed` 后两次运行必须逐位一致：

- `random.seed`、`numpy.random.seed`、`torch.manual_seed`、`torch.cuda.manual_seed_all`。
- `torch.use_deterministic_algorithms(True)`。
- 环境变量 `CUBLAS_WORKSPACE_CONFIG=:4096:8`。
- DataLoader 使用固定 generator 和 `worker_init_fn`。
- 不使用 `torch.backends.cudnn.benchmark`。

验收脚本 `tests/test_determinism.py`：同一配置跑 200 step 两次，比较最终 loss 与 `state_dict` 的 SHA256。

## 9. A3 预留接口

- `model.frame_net`、`model.renderer.char_decoder`、`model.renderer.scene_decoder` 分别可导出 ONNX。
- 量化脚本 `nru/quantize.py` 读取 `best.pth`，产出 `int8.pth`（含每层 scale）和 `int8.json`（逐层算力/位宽清单）。
- 整数参考模型 `nru/reference_int.py` 与量化模型输出逐位一致（允许 0 误差）。

## 10. A2+ 扩展（512 清晰学生，全部默认关闭）

默认值下所有旧配置/旧 checkpoint 的行为与数值不变（同种子逐位一致）。

- **数据**：clip 目录可选 `regions.npz`（`head/face/eye_l/eye_r/mouth`，各 `(T,4)`，归一化 `[x0,y0,x1,y1]`）。
  样本多出 `regions`（`(5,4)`，固定顺序，clamp 到 [0,1]）与 `has_regions`；没有该文件则为全零 + False。工具函数在 `nru/regions.py`。
- **模型** `model.pos_enc`（默认 0）：为 1 时把输出像素坐标 (x,y)∈[-1,1] 拼到两个像素解码器输入（+2 通道）。
  仅在开启时写入 `to_config()`；INT8 量化对其抛 `NotImplementedError`。
- **初始化** `model.init_from` 支持从更小的模型扩展（`channels`/`pixel_hidden`/`frame_hidden`/`z_dim`/`warp_grid`/特征表尺寸/`pos_enc`）；
  `model.init_expand`: `preserve`（默认，新单元的输入权重置零，初始函数不变）| `fresh` | `skip`。
- **损失** `train.loss`：`face_weight`/`eye_weight`/`mouth_weight`（默认 1.0）、`region_pad`（默认 0.25，眼/嘴框外扩比例）、
  `ssim`（默认 0.0，人脸裁剪 `1-SSIM`，裁剪重采样到 `ssim_size`=128）。
  像素权重取适用权重的最大值，MSE/L1 都除以 batch 的 `mean(w)`；无 regions 的样本 w=1。
- **训练**：`train.val_metric`（默认 `psnr`；`face_psnr` 则按人脸裁剪 PSNR 选 `best.pth`，无 regions 时回退 psnr）；
  `train.fast_grid_sample`（默认 false；true 且 `determinism: false` 时等同 `NRU_FAST_GRID_SAMPLE=1`）；
  `train.amp: bf16` 时仅前向在 autocast 内，损失在 float32 中计算。
  `metrics.csv` 在原 11 列之后追加 `train_mse_w,train_l1_w,train_ssim,val_face_psnr,val_face_ssim,val_score`；`train_mse`/`train_l1` 始终为未加权值。
- **评估** `nru.evaluate`：有 regions 时额外输出 `face_psnr`、`face_psnr_p10`、`face_ssim`（裁剪重采样到 128×128）、
  `head_psnr`、`eye_mae`、`mouth_mae`，并保存 `face_grid_XXX.png`（target | pred | error）。
- **逐维响应** `python -m nru.response`（或 `scripts/a2p_response.py`）；**验收** `scripts/a2p_acceptance.py`。
- 配置：`configs/a2p_512_base.yaml`、`configs/a2p_512_big.yaml`、`configs/a2p_512_smoke.yaml`。
