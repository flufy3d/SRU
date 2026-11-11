# 阶段 P / A 交付总结

日期：2026-11-11  
范围：P1、P2（P3 按用户要求跳过）、A0–A6

## 1. 一句话

Blender 灰模数据管线、两段式学生、INT8 整数参考、iPad 软件通路和 360° 高斯预研均已跑通；瓶颈从“流程是否成立”转为“画质与数据量”。

## 2. 环境（P1）

| 项 | 锁定值 |
|---|---|
| Blender | **4.5.16 LTS**（portable） |
| MPFB | **2.0.18** |
| 资产 | makehuman_system_assets、faceunits01（52 ARKit）、visemes01/02 |
| Python / PyTorch | 3.12.13 / **2.11.0+cu128** |
| GPU | RTX 5080 Laptop 16GB（sm_120） |

详见 `docs/results/p1_environment.md`、`tools/env.lock.json`。

## 3. P1 Blender

- `assets/grey_model.blend`：中性灰模、default rig、52 ARKit 形变、眼睛/眉毛/牙齿/舌头、口腔内膛、灰背景+柱子、三灯、头肩胸像相机。
- 18 维参数脚本；5 秒 120 帧 256×256 测试片段；真实 ARKit CSV / stand-in 驱动路径。
- 18 维扫描：44 张 512 面板 + 18 条对比 + 总览，全部响应方向正确。
- 0 帧对齐：5/5 整帧 + 5/5 mask SHA 相同；扰动后 98.25% 像素改变。
- 可复现：两次独立渲染 frames/masks/params/meta 逐字节一致。
- 渲染：安静机器约 0.15–0.2 s/帧（fast path）；600×120 约 3–4h。本机负载下基准见 `p1_render_benchmark.md`。

详见 `docs/results/p1_blender.md`。

## 4. P2 训练框架

- 一条命令：`python -m nru.train --config configs/train_256.yaml` → 训练 → eval → metrics/grids。
- 断点续训、TensorBoard/CSV、配置、数据集、评估、确定性 grid_sample 反向。
- 真实 20 帧过拟合：**51.90 dB**（MSE-only，`runs/overfit20_mse`）；生产损失同数据 38.79dB（alpha IoU 0.9997）。
- 确定性：200 step 两次运行最终 loss 与 state_dict SHA256 **逐位一致**（`tmp/train/determinism_256_report.json`）。
- **58 个测试通过**（含整数参考/量化）。

详见 `docs/results/p2_framework.md`。

## 5. A0 规范

- Motion State v0（18 维 + 预留字段）
- ARKit 52→18、18→Blender 映射
- 数据包格式 v0、测试集定义、指标脚本
- 版本规则：字段变化必须升版本

详见 `docs/spec/`、`docs/results/a0_spec.md`。

## 6. A1 数据管线

- 计划：600 训练 + 40 组合 + 5 真实 ARKit 动捕（AI-SPEAK，CC BY 4.0）；**全部完成，645 段 / 77,400 帧 / 5.20GB**。
- 组合集与训练集激活集合完全不相交；18 维训练覆盖 ≥156。
- 测试集已冻结：`data/manifests/combo_test_v0.json`、`mocap_test_v0.json`，verify 通过；全量 `pool_v0.json` 645 段 verify 0 errors。
- 审计：train 600 段、combo 40 段、mocap 5 段均 **0 errors / 0 warnings**。
- 0 帧对齐；可复现；断点续跑；in-progress clip 自动跳过。

详见 `docs/results/a1_pipeline.md`、`docs/results/a1_combo_audit.md`、`docs/results/a1_mocap_audit.md`。

## 7. A2 浮点学生

- 两段式双层：FrameNet → z + 2×16×16 warp；角色/场景特征表 + 1×1 MLP → RGB+alpha；按 alpha 合成。
- 参数 0.406M，3488 MAC/像素（256）。
- 组合测试：**33.48 dB / SSIM 0.947 / mask IoU 0.994**。
- 真人动捕测试：**35.84 dB / SSIM 0.963 / IoU 0.997**。
- 18 维响应全部非零；相机维响应最大，表情维较小但可读。
- 带滑条查看器 `nru/viewer.py`，支持回放与 iPad 模式。
- 512 版：`configs/train_512_fast.yaml` 从 256 初始化，800 step 评估 **PSNR 33.86dB / SSIM 0.9676 / IoU 0.9897**（`runs/train_512/eval/metrics.json`）。

详见 `docs/results/a2_student.md`、`docs/results/a2_param_sweep/`。

## 8. A3 INT8

- 权重 per-channel INT8、激活 per-tensor INT8、INT32 累加、round-half-away、LUT。
- **验收通过（preview A2 模型）**：combo 30.14→29.42dB（**-0.73dB**），mocap 31.96→31.01dB（**-0.95dB**）。
- numpy 参考 vs PyTorch 整数仿真：34 个中间张量 + 最终输出 **max_abs_diff = 0**。
- 逐层清单：3510 MAC/像素、2.30 亿 MAC/帧（256）、13.81 GMAC/s@60fps、约 40 DSP。
- **stage1 checkpoint（33.09dB）**的 PTQ 掉点 3.16dB：char 分支激活重尾，per-tensor 激活 scale 被极端值撑大；percentile 校准最好 -3.04dB。QAT 尝试因 freeze/尺度 bug 失败（18.0dB），已停止。
- 结论：A3 整数工程完整且逐位一致；≤1dB 在 preview 模型上成立。33dB 级 checkpoint 需修 QAT 或 per-channel 激活量化，留给 B 阶段。

详见 `docs/results/a3_quantization.md`。

## 9. A4 标签噪声

- Motion 噪声 σ≈0.03 → 1dB；建议 B2/B3 控制在 0.02。
- 标签像素噪声 ≈2.5/255（1%）→ 1dB。
- 时间错位在当前平滑片段上 <0.1dB；建议仍按 <1 帧对齐，B2 用快速动作复测。

详见 `docs/results/a4_noise.md`。

## 10. A5 iPad

- Live Link Face（UDP 11111 JSON）与 iFacialMocap（UDP 49983 文本）解析、后台接收、ARKit→Motion State、GPU 推流查看器。
- 本机模拟包验证：两种协议各 50+ 包连续接收、头部角度与表情正确。
- 真实 iPad 设备验收待连接；软件路径与回放路径相同。

详见 `docs/results/a5_ipad.md`。

## 11. A6 自由视角高斯

- 108 视角（36 azimuth × 3 elevation）360° 灰模数据；顶点反投影 100% 落在 mask 内。
- 20,000 高斯 + 128² 特征 + A2 解码器；2000 step，96/12 划分。
- 验证 PSNR **35.59dB** / SSIM 0.9785 / mask IoU 0.9816。
- 单帧 26.5ms（纯 PyTorch，非 60fps 实现）；**0.131 GMAC/帧**，60fps→7.86 GMAC/s；200k 高斯外推 ~17.3 GMAC/s，与计划同一量级。

详见 `docs/results/a6_gauss.md`、`runs/a6_gauss/metrics.json`。

## 12. 未完成 / 下一步

- **A3 final checkpoint 的 QAT / per-channel 激活**：preview 已通过 ≤1dB，final stage1 PTQ 掉 3.16dB；QAT 实现有 bug，已停并记录。
- **A5 真实 iPad 连接验收**：软件通路、回放、模拟 UDP 已验证，等待设备。
- **A2 继续加数据/画质**：256/512 已过 30dB；画质仍偏软，B 阶段可继续加大特征表/数据量。
- P3（Quartus）按用户要求跳过。
