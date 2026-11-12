# W2 弱维度攻坚：诊断、实验与推荐路线

日期：2026-11-12　基线：`5713b1a`　状态：**完成**（C0/E1/E2/E3/E5；E4 未跑，理由见 §6）
计划与完整诊断证据：`docs/results/b3_weak_dims_plan.md`

---

## 0. 结论摘要

1. **校准是零成本第一杠杆**：5-fold 按 clip 交叉拟合后，灰模 face15 **0.0464 → 0.0297**，
   gaze_x 0.0565→0.0395，gaze_y 0.0505→0.0378，mouth_u 0.0663→0.0288，
   mouth_close 0.0462→0.0190；`combo_test` 迁移后 face15 0.0502→0.0275。
2. **嘴部误差的主因是多维亚型歧义**：≥2 个 mouth 维 >0.3 的帧占 35%，贡献 76.5% mouth MSE；
   校准后 ≤1 维帧 0.0184、≥2 维帧 0.0343。
3. **A1 池没有快速瞬态**：blink run 中位 61 帧，≤5 帧 0%；H3/真人 blink 2–5 帧。
4. **E2（快速瞬态 + 硬组合数据）是当前最佳 val_main 灰模方案**：face15
   **0.0297→0.0277**，mouth 组 0.0256→**0.0198**，O 0.0320→**0.0159**，
   U 0.0288→**0.0171**，blink_l 0.0132→**0.0082**，blink 事件 F1
   **0.888→0.966**，viseme 0.954→**0.975**。代价：gaze_x 0.0395→0.0468，
   blink_r 0.0172→0.0216，smile 0.0131→0.0186。**注意**：combo_test 的
   −29% mouth 是 val_main transfer 校准；combo 内部 5-fold 时 E2/W2 face15
   都是 0.0330，mouth E2 0.0369 vs W2 0.0344，**E2 在 unseen combo 上不占优**。
5. **E1（分类辅助头）是负结果**：三个 CE 头与回归共享特征，校准后 face15
   0.0451 vs W2 0.0297；brows/smile 明显退化。分类头“学会了”但没帮到回归。
   **不要采用 E1 的 3 头设计**；最多保留 blink3 作独立事件分类器。
6. **H3 的 MediaPipe 嘴部标签不可信**：pilot_02 mouth 全 0，pilot_03 open≤0.124；
   画面明显张嘴/微笑。W2 嘴部 open/smile 与像素相关性更好，但 W2 frown 是明显假阳性
   （0.67–0.78，画面为 O 形张嘴/中性）。H3 必须人工审计。
7. **H3 人工审计（141 帧）**：blink 在 0.5 阈值 F1=0；校准阈值 0.2 下 W2 左眼 0.70、
   MP 0.52；gaze 9 类 0.55、3 类 1.0；mouth hybrid 非 neutral 0.349 vs MP 0.174，
   仍远低于 0.85。**H3 blink/gaze 是真实域 gap，不是灰模 epoch 能解决的。**
8. **E2 的 H3 零样本迁移不干净**：blink-L F1@0.20 0.32（W2 0.70）、blink-R 0.60
   （W2 0.55）；gaze 9 类 0.156（W2 0.546）；mouth 非 neutral 0.570（最高）但
   neutral 假阳性多。E2 用于灰模标签，不直接用于 H3 gaze/blink。
9. **W5 下游是弱阳性**：hybrid 标签 face PSNR +0.08 dB、eye MAE −0.003，mouth MAE 略差；
   视觉差异几乎不可见。W5 当前瓶颈是 248 帧外观/几何欠拟合，不是标签质量。
10. **推荐**：灰模用 **E2 + 校准**；H3 用 **MP 头姿 + W2/E2 open/smile +
    人工/MP minor mouth + 每角色 blink 阈值 0.2**；不要用 E1；不要追求 H3 9 类 gaze
    或 H3 blink F1≥0.9 而没有动漫眼数据/更高分辨率。下一步是补 H3 动漫眼/嘴数据或
    提高 H3 分辨率，而不是继续加 epoch。

---

## 1. 诊断（摘要）

### 1.1 灰模逐维（val 30 clip / 3600 帧，camera-compensated）

| dim | raw RMS | 校准后 RMS | 目标 | 判定 |
|---|---:|---:|---:|---|
| head_yaw | 0.0113 | 0.0038 | — | 好 |
| head_pitch | 0.0260 | 0.0137 | — | 好 |
| head_roll | 0.0164 | 0.0090 | — | 好 |
| eye_blink_l | 0.0208 | 0.0132 | ≤0.01 | 接近；0.7 以上视觉饱和 |
| eye_blink_r | 0.0308 | 0.0172 | ≤0.01 | 接近；尾部 |
| eye_gaze_x | 0.0565 | 0.0395 | ≤0.02 | 中心 0.006，极端 0.14 |
| eye_gaze_y | 0.0505 | 0.0378 | ≤0.02 | 垂直虹膜信号弱 |
| mouth_open | 0.0261 | 0.0170 | ≤0.015 | 接近 |
| mouth_smile | 0.0259 | 0.0131 | ≤0.015 | 达标 |
| mouth_frown | 0.0494 | 0.0354 | — | 组合/假阳性 |
| mouth_o | 0.0472 | 0.0320 | ≤0.02 | 组合歧义 |
| mouth_u | 0.0663 | 0.0288 | ≤0.02 | 组合歧义 |
| mouth_close | 0.0462 | 0.0190 | — | 视觉弱维 |
| **face15** | **0.0464** | **0.0297** | ≤0.028 | 校准后接近 |

### 1.2 误差主因排序（灰模，校准后残差）

1. 组合覆盖/组合泛化（mouth 多维亚型、gaze+3/4 侧脸）——40–50%。
2. 极端值视觉饱和（blink>0.7、gaze>0.6）——20–25%。
3. 眼部特征分配 / 3/4 侧脸——15%。
4. 18D 映射歧义（mouth 独立维、close vs neutral）——10–15%。
5. 模型容量/损失——5–10%。

原始 RMS 中另有约 60% MSE 是全局增益/偏移（校准去掉），不是“不会看”。

### 1.3 H3

- **参考标签**：MediaPipe 在 H3 嘴部几乎全 0；pilot_03 画面明显张嘴/微笑/ O 形，
  MP `mouth_open` 最大 0.124。用 MP 当唯一真值会奖励“嘴不动”。
- **W2 失败**：yaw 幅度压缩 3–7×；动漫 wink 漏检（f79 MP 0.85 / W2 0.08）；
  `mouth_frown` 假阳性 0.67–0.78（画面为 O 形张嘴/中性侧脸）。
- **W2 可用**：mouth_open/smile 与像素嘴部暗区/宽度相关性优于 MP；
  头姿方向在；每角色校准后 yaw MAE 0.022–0.036。
- **分辨率**：H3 512 视频里 eye≈40 px、iris≈15 px；这是硬上限。

### 1.4 信息上限

- blink 0.7/0.85/1.0 三档渲染几乎相同 → 精确 RMS ≤0.01 不现实，应做二/三分类 + 事件 F1。
- gaze 0.6/0.8/1.0 三档可分 → 极端 gaze 仍有信息，但 3/4 侧脸压缩。
- mouth O 单维可分，多维组合歧义 → 主 viseme 分类 + 残差回归。

---

## 2. C0：逐维仿射校准（完成）

脚本：`scripts/calibrate_label_regressor.py`；产物：
`runs/label_regressor/calibration/calibration.json` / `.md`。
方法：val 30 clip 上 5-fold **按 clip** 交叉拟合，拟合与评估不共享轨迹。

关键结果（详见 §1.1）：

| 口径 | raw | 校准后 |
|---|---:|---:|
| head | 0.0189 | **0.0097** |
| eyes | 0.0422 | **0.0294** |
| brows | 0.0757 | **0.0525** |
| mouth | 0.0458 | **0.0256** |
| face15 | 0.0464 | **0.0297** |
| combo_test face15 | 0.0502 | **0.0275** |

校准斜率：head 0.95–1.01、blink 0.93–0.95、gaze 0.81–0.83、mouth 0.85–0.98。
**结论：模型形状比 raw RMS 好；输出被系统性压扁。任何后续模型都必须报 raw + 校准后两套数。**

---

## 3. E1：ordinal / 分类辅助头（完成，负结果）

- 子代理 B；报告 `docs/results/b3_heads.md`。**代码/权重/run 已在最终清理中移除**
  （负结果，不进入推荐链路）；本文件保留结论与表格。
- 设计：blink 3 类 ordinal、gaze 3×3 方向、mouth 7 类主 viseme + 回归；
  同 ResNet18、同 72k、同 split、20 epoch（55m39s，best epoch 19）。
- 结果（val 30，5-fold 校准）：

| group | E1 cal | W2 cal | Δ |
|---|---:|---:|---:|
| head | 0.0134 | **0.0097** | +0.0037 |
| eyes | 0.0298 | **0.0294** | +0.0003 |
| brows | 0.1036 | **0.0525** | +0.0511 |
| mouth | 0.0289 | **0.0256** | +0.0033 |
| **face15** | 0.0451 | **0.0297** | **+0.0155** |

- combo_test face15 0.0404 vs W2 0.0275；brows 0.0903 vs 0.0466。
- 事件指标基本持平；E1 raw blink F1 0.933 vs W2 0.898，但校准后 0.845 vs 0.888。
- **结论：E1 假设基本被证伪。** 三个 CE 辅助头与回归共享特征，损害连续回归
  （尤其 smile/brows），只有 close/frown/gaze_x 小幅改善。分类头“学会了”
  （blink3 closed F1 0.896、gaze9 acc 0.955、mouth7 acc 0.929），但没帮到回归。
  保留：blink3 可作独立事件分类器；主回归不要加 gaze9/mouth7 CE。
- 下一步：校准（C0）+ 快速瞬态数据（E2）+ H3 审计（E3），不加辅助头/epoch。

---

## 4. E2：快速瞬态 + 硬组合数据（完成，最佳）

- 子代理 A；产物 `runs/label_regressor_hard/`、`docs/results/b3_hard_pool.md`。
- 设计：80 条 120 帧硬 clip（快速 blink 3/4/5/7 帧、wink、半闭；快速 viseme 序列；
  gaze saccade；极端 yaw+pitch+roll），70 train + 10 hard-val。
- 数据对照（`runs/label_regressor_hard/pool_comparison.json`）：

| 指标 | A1 原池 | E2 硬池 |
|---|---:|---:|
| clips / frames | 600 / 72,000 | 80 / 9,600 |
| blink run 中位 | 61 帧 | **4 帧** |
| blink ≤5 帧占比 | **0%** | **86.2%** |
| mouth run 中位 | 91 帧 | **14 帧** |
| mouth ≥2 维 >0.3 | 32.8% | 6.6% |
| gaze 极端占比 | 9.0% | 11.0% |
| yaw 极端占比 | 5.8% | 7.6% |

- 验收：原 30 val + combo_test 40 + hard-val 10；raw + 校准；blink F1 / viseme accuracy。
- 训练：20 epoch，**43m05s**，best epoch 19；640 train clip / 76,800 帧。
- 结果（val_main 30 clip，5-fold 校准）：

| dim | W2 cal | E2 cal | Δ |
|---|---:|---:|---:|
| head_yaw | 0.0038 | 0.0046 | +0.0008 |
| head_pitch | 0.0137 | 0.0137 | 0 |
| head_roll | 0.0090 | 0.0111 | +0.0021 |
| eye_blink_l | 0.0132 | **0.0082** | **−0.0050** |
| eye_blink_r | **0.0172** | 0.0216 | +0.0044 |
| eye_gaze_x | **0.0395** | 0.0468 | +0.0073 |
| eye_gaze_y | **0.0378** | 0.0396 | +0.0018 |
| mouth_open | 0.0170 | **0.0156** | −0.0014 |
| mouth_smile | **0.0131** | 0.0186 | +0.0055 |
| mouth_frown | 0.0354 | **0.0283** | −0.0071 |
| mouth_o | 0.0320 | **0.0159** | **−0.0161** |
| mouth_u | 0.0288 | **0.0171** | **−0.0117** |
| mouth_close | **0.0190** | 0.0204 | +0.0014 |
| **face15** | 0.0297 | **0.0277** | **−0.0020** |
| mouth 组 | 0.0256 | **0.0198** | **−0.0058** |

（计划目标 face15 ≤0.028；0.0277 达标。子代理自设更严的 ≤0.027，差 0.0007。）

- 事件（val_main）：blink F1 raw 0.714 → **cal 0.966**（W2 cal 0.888）；
  viseme accuracy cal **0.975**（W2 0.954）。
- combo_test（val_main transfer 校准）：face15 0.0255 vs W2 0.0275；
  mouth 0.0179 vs 0.0251；O 0.0164 vs 0.0320；U 0.0182 vs 0.0288；
  blink F1 0.977；viseme 0.973。
  **Caveat**：combo 内部 5-fold 时 E2/W2 face15 均为 0.0330，
  mouth 0.0369 vs 0.0344（E2 略差）；所以 combo 的“−29%”只能作为
  “校准一致性”证据，不能当作纯模型增益。E2 的稳健增益在 val_main 与 hard-val。
- hard_val 10 clip：face15 0.0078，blink F1 1.000，viseme 0.999。
  **同一 hard-val 上 W2 raw face15 0.0269 → E2 0.0095（2.8×）**；blink 组
  0.0327→0.0039（8.4×）、head 0.0336→0.0104、gaze 0.0340→0.0123、
  mouth 0.0127→0.0090。这是“瞬态+组合覆盖不足”的强证据
  （`runs/label_regressor_hard/eval_w2/`）。
- contact sheet 复核（`runs/label_regressor_hard/contact_sheet.png`）：
  double blink 目标 0.99/0.97 → 预测 0.96/0.97；U 0.62 → 0.62；
  open+U 1.0/0.85 → 0.93/0.58；gaze ±0.85 → 0.85/0.93；
  neutral 预测 ≈0。**快速事件确实学会了，不是只降 loss。**
- **结论：E2 是当前最佳灰模方案。** 快速 blink 把事件 F1 从 0.888 提到 0.966，
  O/U 校准 RMS 从 0.032/0.029 降到 0.016/0.017，face15 0.0297→0.0277。
  代价：gaze_x 0.0395→0.0468（硬池的 gaze saccade 可能干扰）、blink_r 略差、
  smile 略差。目标 blink_l ≤0.01、O/U ≤0.02、mouth_open ≤0.015 基本达到；
  gaze ≤0.02 仍未达到。下一步：减小/重配 gaze 硬池、blink_r 单独加权。
- **H3 零样本迁移不干净**：E2 在 H3 审计集 blink-L F1@0.20 0.32（W2 0.70）、
  blink-R 0.60（W2 0.55）；gaze 9 类 0.156（W2 0.546，E2 强右偏）；
  mouth 非 neutral 0.570（W2 0.070、hybrid 0.349）但 neutral 假阳性多。
  **E2 可用于灰模标签，不可直接把 E2 的 H3 gaze/blink 当真值。**

---

## 5. E3：H3 人工审计（完成，141 帧有效）

- 子代理 C：`scripts/h3_audit.py`、6 张 contact sheet、180 帧候选 CSV、候选统计。
- 主代理：逐张看 sheet，填 **141 帧**（pilot_02 55 + pilot_03 86）；39 帧因
  MP/W2 都丢脸或 hold-filled 跳过。产物 `runs/h3_audit/frames.csv`、
  `runs/h3_audit/metrics.json`、`docs/results/b3_h3_audit.md`。
- 这是**主代理 first-pass**，不是双人复标；profile 帧 blink/gaze 置信度 0.5。

### 5.1 Blink（闭眼为正，跳过 0.5）

| 阈值 | W2-L F1 | W2-R F1 | MP-L | MP-R | hybrid-L | hybrid-R |
|---:|---:|---:|---:|---:|---:|---:|
| 0.20 | **0.70** | 0.39 | 0.52 | 0.24 | 0.52 | 0.25 |
| 0.25 | 0.45 | **0.55** | 0.38 | 0.00 | 0.38 | 0.00 |
| 0.50 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

**没有任何模型在 0.5 阈值下抓到动漫闭眼**；校准阈值 0.2 下 W2 左眼 0.70，
仍远低于目标 0.9。H3 blink 是最大失败；`max(W2,MP)` 不如 W2 单独。

### 5.2 Gaze

| 口径 | W2 raw | MP | hybrid |
|---|---:|---:|---:|
| 9 类 accuracy | 0.546 | **0.560** | 0.553 |
| 3 类 (L/C/R) accuracy | 1.000 | 1.000 | 1.000 |

粗方向可用，细方向/垂直不可用；MP 与 W2 打平，不能把 MP 当唯一真值。

### 5.3 Mouth viseme（7 类）

| 口径 | W2 raw | MP | hybrid |
|---|---:|---:|---:|
| 7 类 accuracy | 0.043 | 0.397 | **0.404** |
| 非 neutral accuracy | 0.070 | 0.174 | **0.349** |

hybrid 比 MP 好 2×（非 neutral），但仍远低于 0.85；W2 raw 的 O 偏置不可用；
MP 的 U/O/close 有假阳性。下游 W5 的 +0.08 dB 与“小幅改善”一致。

### 5.4 结论

1. H3 blink：0.5 阈值 F1=0，校准 0.2 下 W2 0.70；需要 E2 快速 blink 数据/眼专家。
2. H3 gaze：3 类 1.0、9 类 0.55；只能声称粗方向。
3. H3 嘴部：hybrid 0.349 非 neutral，比 MP 0.174 好，但离 0.85 远；
   W2 的 frown/O/U/close 不能直接用。
4. 需要 30 帧二次复标才能升级为正式人工结论；当前作为方向性证据。

---

## 6. E4：384 / 区域融合（未跑，有理由）

- 目的：验证“分辨率/特征分配”假设。
- 已有证据：256 crop 里 eye 30 px≈0.94 个 ResNet18 最终 feature cell；128 px
  tight eye crop 探针只把 gaze_x raw 0.0565→0.0509、blink 无改善。
- E2 用**数据**把 face15 0.0297→0.0277、O/U 0.032/0.029→0.016/0.017，
  收益大于“只换分辨率”的预期；E4 的 2× 训练成本不值得在 E2 已达标时先跑。
- 保留为**下一步 gaze 专项**：若 gaze ≤0.02 是硬目标，再做 384/区域 + 虹膜
  heatmap/几何融合；单独 384 预计只降 5% 以内。

---

## 7. E5：W5 下游对照（完成）

- 基线 A：W5 full + W1/MP labels18（`runs/b5_asset_mingyue_full`）。
- 处理 B：hybrid labels（MP head/brows/minor mouth + W2 open/smile + max blink），
  `runs/b5_asset_mingyue_hybrid_full`，2000 step full，同 248 帧/同 split/同 masks/regions。
- 唯一变量：`params.npz['motion']`（`scripts/relabel_asset_clips.py`，hybrid 模式）。
- 指标（32 个帧级留出）：

| 指标 | A: MP labels | B: hybrid labels | Δ (B−A) |
|---|---:|---:|---:|
| PSNR | 22.366 | **22.445** | +0.079 |
| SSIM | 0.6920 | **0.6932** | +0.0012 |
| face PSNR | 21.370 | **21.451** | +0.081 |
| face SSIM | 0.6692 | **0.6726** | +0.0034 |
| head PSNR | 21.469 | **21.542** | +0.073 |
| mask IoU | 0.9400 | 0.9403 | +0.0003 |
| eye MAE | 0.1088 | **0.1055** | −0.0033 |
| mouth MAE | **0.0776** | 0.0799 | +0.0023 |
| flicker ratio | 0.5366 | 0.5732 | +0.037 |

**结论**：hybrid 标签带来**很小但方向一致**的画质/眼部改善（face PSNR +0.08 dB，
eye MAE −0.003），但 mouth MAE 略差、视觉差异几乎不可见。W5 在 248 帧单角色上
仍是**外观/几何欠拟合**主导，标签质量不是当前瓶颈；换标签不会显著改变画质。
这与 W5 报告的“val 是帧级留出、不能证明新表演泛化”一致。若要验证标签对
*运动泛化*的影响，需要第三段 H3 或整段留出，而不是继续调标签。

产物：`runs/b5_asset_mingyue_hybrid_full/`、`data/teacher_whale/asset_mingyue_hybrid/`、
`configs/asset_mingyue_hybrid.yaml`、`scripts/compare_asset_runs.py`。
旧 asset-only 的 `runs/b5_asset_mingyue/` 已清理，只保留
`runs/archive/b5_asset_mingyue/summary.json` 与 `eval/compare_asset_vs_full.png`。

---

## 8. 失败分析

### 8.1 被证伪的假设

| 假设 | 结果 | 原因 |
|---|---|---|
| E1：分类辅助头能修尾部/组合 | **证伪** | 三个 CE 头共享 512-d 特征，类别极不均衡；校准后 face15 0.0451 vs 0.0297，brows/smile 明显退化 |
| “只换 128 eye crop 就能修 blink/gaze” | **证伪** | 区域探针 gaze_x 0.0565→0.0509，blink 无改善；信息/特征分配不是唯一瓶颈 |
| “H3 用 MP 伪标签评估即可” | **证伪** | MP 嘴部几乎全 0；W2 嘴部预测更接近画面；MP gaze 也有侧脸污染 |
| “更多 epoch/更大模型能解决 H3” | **证伪** | H3 眼 40 px/iris 15 px；E2 灰模提升不迁移到 H3 blink/gaze |

### 8.2 到信息上限的维度

- **blink >0.7**：0.7/0.85/1.0 三档渲染几乎相同；精确 RMS ≤0.01 不现实，
  应做二/三分类 + 事件 F1。E2 已把 blink_l 校准 RMS 做到 0.0082，事件 F1 0.966。
- **gaze 极端/3/4 侧脸**：中心 |gx|<0.2 校准 RMS 0.0058，但 >0.6 仍 0.14；
  H3 9 类 0.55。继续追全区间 ≤0.02 的性价比低。
- **H3 9 类 gaze / blink F1≥0.9**：没有动漫眼标注/更高分辨率时不可达；
  当前最好 H3 blink 左眼 F1 0.70（阈值 0.2），9 类 gaze 0.55。
- **mouth_close vs neutral**：视觉差极小；H3 建议置 0 或弱维，不做硬回归。

### 8.3 E2 的代价

- gaze_x 0.0395→0.0468：硬池的 16 条 gaze saccade（±0.9、gaze+yaw）把 gaze 推向
  更大但更噪；下一版缩小到 ±0.7/8 条。
- blink_r 0.0172→0.0216：硬池 blink 多为双眼同步，wink 右眼样本不足。
- smile 0.0131→0.0186：硬池 smile 多为 one-hot/快速序列，连续幅度分布偏移。
- H3 迁移：E2 的灰模 blink F1 0.966 没有迁移到 H3（左眼 0.32、右眼 0.60）；
  动漫眼睑是域 gap，不是“缺快速 blink 数据”能单独解决的。

### 8.4 W5 下游

- hybrid 标签只 +0.08 dB face PSNR、eye MAE −0.003，mouth MAE 略差；视觉几乎不可见。
- W5 是 248 帧、单角色、帧级留出；外观/几何欠拟合主导，标签不是瓶颈。
- 若要验证标签对**运动泛化**的影响，需要第三段 H3 或整段留出，而不是继续调标签。

### 8.5 评估口径

- 30 val clip 的逐维 MSE 48–90% 来自 top-3 clip；聚合 RMS 不稳健。
- 已补 `combo_test` 40 clip（unseen 组合）和 clip-balanced/per-clip 报告；
  后续应把“top-3 clip 占比”作为固定指标。

---

## 9. 推荐路线

### 9.1 灰模标签器（立即可用）

1. **采用 E2 + 校准**：`runs/label_regressor_hard/best.pth` +
   `runs/label_regressor_hard/eval/eval_hard_pool.json` 的 5-fold 校准系数。
   val_main face15 **0.0277**、blink F1 **0.966**、O/U **0.0159/0.0171**。
   注意：稳健收益在 val_main/hard-val；unseen combo 内部 5-fold 不占优
   （face15 0.0330，与 W2 持平），部署时仍需每角色校准/抽检。
2. **不要采用 E1 的 3 头设计**；若需要独立 blink 事件分类器，可单训 blink3，
   不要和 gaze9/mouth7 一起塞进主回归。
3. **下一版硬池**：24 blink + 24 mouth + 8 gaze（±0.7，不含 gaze+yaw）+ 12 head
   + 4 neutral；目标 gaze_x 回 ≤0.042、blink_r ≤0.015、保持 blink F1 ≥0.96。

### 9.2 H3 标签器（当前可交付）

1. **头姿**：MP head pose（W2 零样本压缩 3–7×）。
2. **嘴部**：W2/E2 `mouth_open`/`mouth_smile` + MP/人工 `frown/O/U/close`；
   W2 frown 是假阳性，不能直接用。E2 的非 neutral 更敢输出（0.570），
   但 neutral 假阳性多，需每角色校准。
3. **blink**：W2 + 每角色阈值 0.2（左眼 F1 0.70）；不要用 MP/max 当唯一真值；
   目标 0.9 需要动漫眼数据/眼专家。
4. **gaze**：粗方向 3 类可用（1.0），9 类/垂直不可用；不要用 E2 的 H3 gaze
   （强右偏，9 类 0.156）。
5. **每角色校准**：中性 + 线性幅度；校准/微调只用一半审计帧，另一半留出。

### 9.3 下一步（按性价比）

| 优先级 | 方向 | 理由 |
|---|---|---|
| P0 | **H3 动漫眼/嘴人工数据**（100–300 帧，已有 141 帧 first-pass） | H3 blink/gaze/mouth 的瓶颈是域 gap，不是灰模 epoch |
| P0 | **E2 硬池缩小 gaze、补 wink/右眼** | 保持 blink/mouth 收益，修 gaze_x/blink_r |
| P1 | **384/区域 + 虹膜 heatmap/几何** | 仅当 gaze ≤0.02 是硬目标；单独 384 预计 <5% |
| P1 | **W5 整段留出/更多 H3 数据** | W5 标签已不是瓶颈；画质靠数据/几何 |
| P2 | **E1 blink3 独立分类器** | 只保留 blink 事件，不碰主回归 |

### 9.4 停止条件

- 没有动漫眼标注/更高分辨率时，不再追 H3 blink F1≥0.9 或 9 类 gaze≥0.8。
- 不再加 CE 辅助头/epoch；E1 已证伪。
- 若 E2 下一版 gaze_x 仍 >0.045，接受“gaze 方向可用、幅度校准”作为上限。
- 若 W5 整段留出仍无改善，转数据/几何，不再调标签。

---

## 10. 产物与复现

### 10.1 关键 checkpoint

| 用途 | 路径 | 说明 |
|---|---|---|
| W2 基线 | `runs/label_regressor/best.pth` | ResNet18，20 epoch，face15 0.0297 校准 |
| **E2 推荐** | `runs/label_regressor_hard/best.pth` | 硬池 70 clip，epoch 19，face15 0.0277 校准 |
| E1 负结果 | 已清理 | 报告 `docs/results/b3_heads.md` 保留 |
| W5 hybrid | `runs/b5_asset_mingyue_hybrid_full/best.pth` | full 2000 step，face PSNR 21.45 |
| 校准系数 | `runs/label_regressor/calibration/calibration.json` | W2 5-fold 仿射 |
| E2 校准 | `runs/label_regressor_hard/eval/eval_hard_pool.json` → `sets.val_main.calibration.coeff` | E2 5-fold 仿射 |

### 10.2 代码/文档/数据

| 路径 | 内容 |
|---|---|
| `docs/results/b3_weak_dims_plan.md` | 诊断、假设、实验矩阵、预算 |
| `scripts/calibrate_label_regressor.py` | C0 校准（5-fold by clip） |
| `scripts/audit_weak_dims.py` | 像素尺寸/覆盖/歧义/分桶诊断 |
| `scripts/region_probe.py` | 128 px eye/mouth 区域探针 |
| `scripts/geom_probe.py` | MediaPipe 478 几何探针 |
| `scripts/eval_combo_test.py` | combo_test 40 clip 评估 |
| `scripts/relabel_asset_clips.py` | W5 标签替换（W2/hybrid/MP） |
| `scripts/compare_asset_runs.py` | W5 下游对照表 |
| `runs/weak_dims_audit/` | 诊断 JSON、contact sheets、三档渲染 |
| `runs/label_regressor/calibration/` | 校准系数 + 表 |
| `runs/label_regressor/eval/eval_combo_test.json` | unseen 组合逐维结果 |
| `scripts/render_hard_pool.py` | E2 80 条硬 clip 渲染 |
| `scripts/eval_hard_pool.py` | E2 val_main/combo_test/hard_val 评估 |
| `scripts/predict_h3_checkpoint.py` | 任意 W2-compatible ckpt 的 H3 预测 |
| `runs/label_regressor_hard/best.pth` | E2 权重（epoch 19） |
| `runs/label_regressor_hard/eval/eval_hard_pool.json` | E2 全部指标/校准/切片 |
| `runs/label_regressor_hard/contact_sheet.png` | E2 hard 对照 |
| `docs/results/b3_hard_pool.md` | E2 报告 |
| `docs/results/b3_heads.md` | E1 负结果报告（代码/权重已清理） |
| `scripts/h3_audit.py` | E3 抽样/sheet/CSV/候选统计 |
| `runs/h3_audit/frames.csv` | 141 帧人工 first-pass |
| `runs/h3_audit/metrics.json` | H3 事件指标 |
| `docs/results/b3_h3_audit.md` | E3 报告 |
| `runs/b5_asset_mingyue_hybrid_full/` | E5 下游 hybrid 标签 full 训练 |
| `docs/results/b3_weak_dims_final.md` | 本文件 |

---

## 11. 最终保留与清理（2026-11-12）

用户要求“保留一个版本的过程数据，清理过时内容”。本次按**激进清理**执行，
工作区从约 45GB 降到约 26GB（回收约 19GB）。

### 11.1 保留（最终链路）

| 路径 | 内容 |
|---|---|
| `runs/label_regressor/` | W2 基线 + 校准系数 + val/combo 曲线（cache 已删） |
| `runs/label_regressor_hard/` | **E2 最佳灰模** checkpoint/eval/contact sheet/cache |
| `runs/b5_asset_mingyue_full/` | W5 基线 full（best.pth/summary/final eval） |
| `runs/b5_asset_mingyue_hybrid_full/` | **W5 最佳** hybrid full（best.pth/summary/final eval） |
| `runs/a2p_512_final/` | A2+ 基础学生 |
| `runs/a2p_512_qat2_distill/` | A3 INT8 部署权重 |
| `runs/assets/`、`runs/onnx/` | base/asset 与 ONNX 运行时 |
| `runs/h3_audit/` | 141 帧 H3 人工审计 + 6 张 sheet + metrics |
| `runs/weak_dims_audit/` | 诊断 JSON、contact sheet、几何/三档渲染（原始 crop 缓存已删） |
| `runs/labels_baseline/` | MediaPipe face_landmarker 模型 + 基线标签 |
| `runs/archive/b5_asset_mingyue/` | 旧 asset-only 的 summary + compare 图 |
| `data/pool512/` | A1 600 train + 80 hard + combo/mocap test |
| `data/teacher/b2free/` | H3 pilot 源视频 |
| `data/teacher_whale/asset_mingyue{,_hybrid}/` | W5 基线/最佳 248 帧 |
| `tmp/b5_asset/`、`tmp/hard_motion/`、`tmp/verify/labels18/` | W5 masks/aux、硬池 motion、H3 labels |

### 11.2 删除（过时/可重建）

- E1 负结果：`runs/label_regressor_heads/`、`nru/labels/regressor/heads.py`、
  `train_heads.py`、`scripts/*heads*`、`configs/label_regressor_heads.yaml`
  （报告 `docs/results/b3_heads.md` 保留）。
- 旧 W2 v1：`runs/label_regressor_masked_v1/`。
- 旧 asset-only：`runs/b5_asset_mingyue/`（仅 archive 保留 summary/compare）。
- 旧 phase-A/B 消融：`runs/a2p_*`（除 `a2p_512_final`/`a2p_512_qat2_distill`）、
  `runs/midteacher_*`、`runs/b5_smoke`、`runs/overfit20*`、`runs/train_256*`、
  `runs/train_512` 等。
- 旧数据：`data/pool`（256 旧池）、`data/teacher/b2`、`data/teacher_whale/asset_mingyue_w2`、
  `data/sweep512`、`data/gauss`、`data/pool512/train/hard_000000..3`、
  `hard_fastblink_000000`、`ceiling_*`。
- 缓存/中间：`runs/label_regressor/cache`、`runs/weak_dims_audit/{regions,probe}_*.npz`、
  W5 `last.pth` 与 `eval/step_{000000,000500,001000,001500}`、
  `tmp/labels_env`、`tmp/a2p*`、`tmp/a2q`、`tmp/a3` 等。
- `data/pool512/train` 的 600 + 80 hard clip 保留；E2 cache 保留，W2 cache 删除。

### 11.3 复现注意

- 重跑 W2 val/combo 评估前需重建 cache：
  `scripts/train_label_regressor.py --config configs/label_regressor.yaml --build-cache`
  （会同时训练；只想建 cache 可调用 `nru.labels.regressor.dataset.build_cache`）。
- 重跑诊断 `--analyse`/区域探针前需先 `--extract`。
- 重跑 H3 几何/MediaPipe 审计需按 `b3_label_extractor.md` §10 重建 `tmp/labels_env`。
- E2 的 `runs/label_regressor_hard/cache` 保留，`eval_hard_pool.py` 可直接复跑。
- W5 的 `best.pth`/summary/final eval 保留；`last.pth` 与中间 eval 已删。
