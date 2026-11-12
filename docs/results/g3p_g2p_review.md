# G3' / G3b' / G2' 第一波复核（2026-11-12）

主代理独立复核。输入：W1 MediaPipe baseline、W2 18D 回归器、W3 H3 自由表演
pilot、W4 base/asset 拆分、W5 溟月 asset 训练。
证据：`runs/label_regressor/`、`runs/b5_asset_mingyue*/`、`data/teacher/b2free/`、
`runs/assets/mingyue/`。全仓 **202 passed, 1 skipped**。

## 1. G3'：标签反推器

### 1.1 灰模同域

| 方法 | head | eyes | brows | mouth | face15 |
|---|---:|---:|---:|---:|---:|
| MediaPipe 18D | 0.0776 | 0.1727 | 0.2320 | 0.2362 | 0.1966 |
| W2 回归器 | **0.0189** | **0.0422** | **0.0757** | **0.0458** | **0.0464** |

- W2 比 MediaPipe 好 **4.2×**；head_yaw RMS **0.0113**（r=0.999），中性帧 face15 **0.0080**。
- 未达到计划目标 ≤0.003–0.005；≤0.01 只有 head_yaw 接近。考虑输入只有约 140×170 px
  的单帧脸 crop，这已接近信息上限。
- 难例：极端 gaze（0.136）、O/U（0.05–0.09）、张嘴/闭眼；中心大遮挡 face15 恶化到 0.222。

### 1.2 H3 零样本

- pilot_02_turn：head_yaw 预测范围仅 **−5.4°..+4.1°**，MediaPipe 为 −27.2°..+23.1°；
  幅度压缩 3–7×，r=0.72；每角色线性校准后 MAE 0.036。
- pilot_03_face_chain：yaw 小、表情为主；校准后 yaw MAE 0.022。
- 动漫闭眼漏检（MediaPipe 0.68 → 预测 0.02）；中线遮挡是硬失败。
- 结论：**H3 零样本不能直接当逐帧真值**；必须先做每角色中性 + 幅度校准，
  或 1–2 epoch MediaPipe 伪标签微调。

### G3' 判定

**部分通过。**
- 灰模同域：可作为训练级标签器（头姿很好，表情中等）。
- H3 域：信号在，但幅度/闭眼/侧脸需要校准或微调。
- 下一步优先级：每角色校准 + 伪标签微调 > 继续加大灰模训练 > 混合方案
  （头姿用 MediaPipe transform，表情用校准回归器）。

## 2. G3b'：H3 自由表演

| 片段 | 结果 | 判定 |
|---|---|---|
| `pilot_01` 10.83s full | 身份/表情在，但相机 1.94× 推近、偏航仅 ±8° | **不可用**（固定相机失败、转头被稀释） |
| `pilot_02_turn` 5.17s | 左右各约 35–45° 3/4 侧脸；背景 SSIM 0.89–0.90、位移 <0.4px；身份 0.867 | **通过** |
| `pilot_03_face_chain` 5.17s | 身份 0.978；背景 0.902；表情稳定 | **通过** |
| `stitched_turn_face` 10.29s | 247 帧，边界无跳变 | 可用作拼接参考 |

结论：**H3 自由表演可以替代灰模驱动**，但必须用 **2–3 条 5 秒专注脚本**
（turn → face → pitch），不要一条 10 秒密集脚本；相机锁定 prompt 要写明
“三脚架锁定、不推近/拉远/变焦”。成本：3 条 pilot **35.02 积分**。

## 3. G2'：base + asset

| 方案 | PSNR | SSIM | face PSNR | mask IoU | 训练 |
|---|---:|---:|---:|---:|---:|
| A2+ 灰模初始 | 8.73 | 0.271 | 10.00 | 0.641 | — |
| asset-only（冻结 base） | 16.76 | 0.487 | 19.35 | 0.883 | 11.1 min |
| **full fine-tune** | **22.37** | **0.692** | **21.37** | **0.940** | 14.6 min |

- asset-only 能切换身份/配色，但发虚、重影、低饱和；full 明显更锐、更接近目标。
- full 只多 0.36M 参数（base 的 1.6%），但 base 的 **27/28 个 key 变化 >10%**；
  `frame_net` 的 warp 头变化尤其大。瓶颈是冻结 base 的几何/解码与新角色不匹配。
- 数据只有 248 帧、2 段同一视频的帧级留出，两个模型都欠拟合；val 不能证明新表演泛化。

### G2' 判定

**asset-only 不通过；full fine-tune pilot 通过。**
- 第一代建议：一段 H3 视频 + full fine-tune（约 15 分钟/角色），base+asset 格式保留作打包/分发。
- 通用 base 需要至少一项：
  1. per-character adapter（warp/decoder 残差）；
  2. 解冻 decoder/FiLM（+ 轻量 adapter）；
  3. 多角色 base 训练后再冻结。
- 在 adapter 实验前，不再声称“冻结 base、只换 asset”已成立。

## 4. 成本与产物

- W3 H3：35.02 积分；余额 **6183.09**。
- W1/W2/W4/W5：零 RunningHub API；GPU 约 40 分钟（W2）+ 26 分钟（W5 两个模型）。
- 关键产物：
  - 标签：`runs/label_regressor/`、`runs/labels_baseline/`
  - H3：`data/teacher/b2free/pilot/`
  - base/asset：`runs/assets/mingyue/`
  - asset 训练：`runs/b5_asset_mingyue*/`
  - 报告：`b3_label_extractor.md`、`b3_regressor.md`、`b2free_recipe.md`、
    `base_asset_format.md`、`b5_asset.md`

## 5. 建议的下一波

1. **W6 adapter vs full**：冻结 base + 小 adapter（warp/decoder 残差）或解冻 decoder/FiLM，
   同一 248 帧训练，目标把与 full 的差距从 5.6dB 压到 ≤1–2dB。
2. **H3 数据扩展**：补 1 条 `pitch`、1 条 `mouth`（张大嘴/O/U/抿嘴），约 10–25 积分；
   再补 1 条独立表演用于留出泛化。
3. **标签校准**：用每角色中性帧 + 线性幅度校准，或 1–2 epoch MediaPipe 伪标签微调；
   对比“MediaPipe 标签 vs 校准 W2 标签”对 asset/full 的画质影响。
4. 若 adapter 失败：第一代直接 full fine-tune 交付，通用 base 留到多角色数据后再攻。
