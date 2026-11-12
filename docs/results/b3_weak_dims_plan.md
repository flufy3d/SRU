# W2 弱标签维度攻坚：诊断与破局计划

日期：2026-11-12　基线：`5713b1a`　状态：**计划已执行；结果见 `b3_weak_dims_final.md`**
范围：18D 标签反推器的 **眼 / 嘴 / 极端头姿** 弱项；不改 `nru/models/student.py` 数值路径；
零 H3 API；每个 GPU 实验 <2h。

> 执行摘要：C0 校准完成；E1 负结果；E2 硬组合/快速瞬态数据为最佳灰模方案；
> E3 H3 人工审计 141 帧完成；E5 W5 下游弱阳性；E4 未跑（理由见 final §6）。

---

## 0. 结论先行

1. **灰模 held-out 的聚合 RMS 被 3–5 条 clip 主导**：逐维 MSE 的 48–90% 来自 top-3 clip。
   30 段 val 实际只有 30 条平滑轨迹，不是 3600 个独立样本。
2. **一半以上的误差是“全局增益/偏移”而不是形状错误**：逐维仿射校准（5-fold 按 clip
   交叉拟合）把 face15 从 **0.0464 → 0.0297**，gaze_x 0.0565→0.0395，gaze_y 0.0505→0.0378，
   mouth_u 0.0663→0.0288，mouth_close 0.0462→0.0190。校准可迁移到设计好的
   `combo_test`（unseen 组合）且同样有效。
3. **嘴部误差的主因是“多维同时激活”的标签/渲染歧义**：≥2 个 mouth 维 >0.3 的帧只占
   35%，却贡献 **76.5% 的 mouth MSE**（RMS 0.0208 对 0.0720）。校准后仍为 0.0184 对 0.0343。
   这不是单纯分辨率问题。
4. **眼睛分辨率不是唯一瓶颈，但特征分配很差**：256 face crop 里 eye box 中位 **30.2 px**，
   mouth 82.5×38.8 px；ResNet18 最终 8×8 特征图一格 32 px，**一只眼≈1 格**。
   128 px 专用 eye crop 的初步探针只把 gaze_x 从 0.0565 降到 0.0509，blink 没有改善，
   说明“仅换 crop”不够，必须配合几何/分类/时序。
5. **H3 的“更差”有一半是参考标签的问题**：pilot_02 的 MediaPipe mouth 全为 0，
   pilot_03 的 mouth_open 最大 0.124 / U 0.007 / close 0.001；但画面里角色明显张嘴、
   微笑、O/U。视觉抽查 18 帧后，W2 的嘴部预测比 MediaPipe 更可信。**不能用 MediaPipe
   当 H3 嘴部/凝视的唯一真值。**
6. **H3 头姿与 blink 是真实域 gap**：yaw 幅度压缩 3–7×；动漫 wink 漏检（f79 MP 0.85 /
   预测 0.08，f94 MP 0.54 / 预测 0.26）。这部分必须靠每角色校准/微调或新数据。
7. **A1 池没有快速瞬态**：blink/嘴型 run 中位数 49–67 帧（2–2.8 s），**没有 ≤5 帧的 blink**；
   而 H3/真人 blink 是 2–5 帧。这是 blink 事件与动态嘴型的关键数据缺口。
8. **首要破局顺序**：校准（零成本）→ 快速瞬态 + 硬组合数据（~50 min）→ 损失/头重设计
   （~30 min）→ H3 人工审计 + 域适应（~15 min GPU）→ 384/区域消融（~60 min，选做）
   → W5 下游对照（~30 min）。**不要先加 epoch。**

---

## 1. 诊断协议与证据

所有诊断脚本 / 中间产物在 `scripts/audit_weak_dims.py`、`scripts/region_probe.py`、
`scripts/geom_probe.py`、`scripts/eval_combo_test.py`、`runs/weak_dims_audit/`。

### 1.1 标签审计（灰模 + H3）

**灰模**：标签是程序化生成的精确 18D，不存在人工标注噪声；问题在“18D → 图像”是否可逆。
抽 6 个失败桶各 18 帧（blink / gaze / smile / O / U / close），共 108 帧，逐帧看：

| 现象 | 证据 | 判定 |
|---|---|---|
| blink top-18 全来自 `clip_000241`，目标 0.91–0.94，预测 0.80–0.82 | 眼睑已完全闭合；0.7/0.85/1.0 三档渲染几乎相同（§1.6） | **标签在 0.7 以上不可分辨**，模型饱和到 0.8 是信息上限附近 |
| gaze top-18 全来自 `clip_000542`（yaw +0.5，gaze_x 0.81，预测 0.46） | 虹膜在眼角，3/4 侧脸压缩 | **模型错**（不是标签错）；侧脸+极端 gaze 组合缺失 |
| U top-18 全来自 `clip_000257`（yaw −0.37，open 0.44，smile 0.45，u 0.38，预测 u 0.15） | 嘴是 open+pucker 的混合形 | **组合歧义**：模型选了 open，丢了 u |
| smile top-18 全来自 `clip_000092`（smile 0.59，预测 0.45） | 嘴角上扬可见 | **全局衰减**，校准后 0.097→0.017 |
| 中性帧 face15 0.0080 | 无表情时极准 | 模型不是“不会看脸”，是尾部和组合问题 |

**H3**：抽 pilot_02/03 各 18 帧做嘴部/眼部 contact sheet（`runs/weak_dims_audit/h3_*_audit.png`）：

- pilot_03 角色在 f14/f21/f28/f43/f50/f57/f65/f72/f86/f94/f101/f108/f115 明显张嘴/微笑；
  MediaPipe `mouth_open` 只有 0.00–0.05，W2 预测 0.31–0.48。**W2 更接近画面。**
- pilot_02 在 yaw ±0.67–0.91 时，W2 yaw 只给 ±0.03–0.20；MP 给 ±0.67–0.91。
  画面确实是 3/4 侧脸，**W2 头姿压缩是真实失败**。
- pilot_02 f79/f94：角色 wink/闭眼，MP blink 0.85/0.54，W2 0.08/0.26。**W2 漏检动漫闭眼。**
- **W2 `mouth_frown` 在 H3 是明显假阳性**：pilot_03 f4/f101/f102/f63 画面是 O 形张嘴或中性，
  W2 frown 0.67–0.78，MP 0.00；pilot_02 侧脸闭嘴帧同样 0.66–0.78（`h3_*_w2_frown.png`）。
  因此下游不能直接把 W2 六维嘴部全部当真值；需按维混合（见 §4 E5）。

> 结论：灰模标签可信；H3 的 MediaPipe 嘴部/凝视标签不可信，头姿相对可信，blink 介于两者之间。
> H3 必须建立 100–300 帧人工/半自动验证集（§4 E3）。

### 1.2 误差分桶

**按 eye / mouth 像素尺寸**（256 crop 内，val 3600 帧）：

| eye px 四分位 | n | blink_l | blink_r | gaze_x | gaze_y |
|---|---:|---:|---:|---:|---:|
| 27.3–29.5 | 900 | 0.0148 | 0.0118 | 0.0239 | 0.0459 |
| 29.5–30.2 | 900 | 0.0275 | 0.0116 | 0.0279 | 0.0571 |
| 30.2–30.6 | 900 | 0.0255 | 0.0131 | 0.0610 | 0.0614 |
| 30.6–36.2 | 900 | 0.0101 | 0.0579 | 0.0878 | 0.0328 |

尺寸与误差**没有单调关系**；最大 eye 反而 gaze_x 最差。说明不是“像素越多越好”，
而是该 clip 的 pose/gaze 组合在主导。

| mouth px 四分位 | n | open | smile | O | U | close |
|---|---:|---:|---:|---:|---:|---:|
| 66–79 | 900 | 0.0375 | 0.0269 | 0.0846 | 0.0977 | 0.0787 |
| 79–82 | 900 | 0.0217 | 0.0235 | 0.0334 | 0.0304 | 0.0353 |
| 82–84 | 900 | 0.0188 | 0.0153 | 0.0155 | 0.0391 | 0.0161 |
| 84–96 | 900 | 0.0220 | 0.0343 | 0.0203 | 0.0749 | 0.0292 |

小嘴（<79 px）明显更差，但 84–96 px 的 U 又变差——同样是组合/pose 主导。

**按 |yaw|**：

| yaw | n | eyes | mouth | gaze_x |
|---|---:|---:|---:|---:|
| 0–0.2 | 2787 | 0.0392 | 0.0404 | 0.0453 |
| 0.2–0.4 | 337 | 0.0512 | 0.0483 | 0.0787 |
| 0.4–0.6 | 258 | 0.0625 | 0.0898 | 0.1094 |
| 0.6–1.0 | 218 | 0.0342 | 0.0231 | 0.0531 |

3/4 侧脸（0.4–0.6）是最差区间；极端侧脸反而因为标签/渲染进入另一组分布。

**按 mouth 同时激活数（目标 >0.3）**：

| # mouth dims | n | mouth RMS | open | smile | frown | O | U | close |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1314 | 0.0166 | 0.017 | 0.011 | 0.027 | 0.014 | 0.014 | 0.012 |
| 1 | 1029 | 0.0252 | 0.021 | 0.023 | 0.032 | 0.029 | 0.023 | 0.021 |
| 2 | 1007 | 0.0586 | 0.027 | 0.038 | 0.080 | 0.047 | 0.078 | 0.062 |
| 3 | 198 | 0.1083 | 0.064 | 0.034 | 0.041 | 0.093 | 0.208 | 0.108 |
| 4 | 52 | 0.1190 | 0.034 | 0.037 | 0.023 | 0.240 | 0.082 | 0.133 |

**≥2 维占 35% 帧、76.5% mouth MSE。** 这是嘴部第一主因。

**按 clip 集中度**（逐维 MSE top-3 clip 占比）：

| dim | RMS | top-3 clip 占比 | 最差 clip |
|---|---:|---:|---|
| head_yaw | 0.0113 | 48% | 000257 (24%) |
| head_pitch | 0.0260 | **90%** | 000514 (86%) |
| eye_blink_l | 0.0208 | 71% | 000241 (58%) |
| eye_blink_r | 0.0308 | 82% | 000542 (54%) |
| eye_gaze_x | 0.0565 | 79% | 000542 (44%) |
| eye_gaze_y | 0.0505 | 75% | 000241 (55%) |
| mouth_smile | 0.0259 | 61% | 000092 (47%) |
| mouth_o | 0.0472 | 71% | 000568 (40%) |
| mouth_u | 0.0663 | 81% | 000257 (54%) |
| mouth_close | 0.0462 | 71% | 000449 (31%) |

**分段校准（split-half，per-clip）不能修复难 clip**：clip_000241 gaze_y 0.206→0.202，
clip_000542 gaze_x 0.206→0.198，clip_000257 u 0.268→0.262。说明不是单纯幅度/偏移，
是形状/组合没学到。**但全局（跨 clip）仿射校准能修大部分**，见 §1.4。

### 1.3 数据覆盖

- A1 池 600 clip × 120 帧，18D 各维独立随机（mouth 六维两两相关 ≈ 0）。
- 11.3% 帧 ≥2 个 mouth 维 >0.5；9.6% ≥3 个 >0.3。
- 硬 clip 的 15D 均值组合在 train 中几乎不存在：z-space 距离 <2 的 train 帧为
  0 / 0 / 0 / 0 / 0（5 个硬 clip），<3 也只有 92–127 帧（0.1–0.2%）。
- 相关子空间有少量覆盖（如 open+smile+u 在 <2 内有 88 帧），但不足以学组合。
- **没有快速瞬态**：blink run 中位 49 帧，嘴型 51–67 帧，**≤5 帧 0%**；H3/真人 blink 2–5 帧。
- H3 pilot 覆盖：pilot_02 嘴部全 0，pilot_03 open≤0.124、U≤0.007、close≤0.001；
  **O/U/大张嘴/close 在 H3 评估集中基本没有覆盖**，无法回答 H3 嘴部精度。

### 1.4 校准（零成本，必须先做）

在 val 的 30 条 clip 上做 5-fold **按 clip** 交叉拟合：每折用 24 条 clip 拟合
`pred = a·target + b`，在 6 条 clip 上评估。结果（RMS）：

| dim | raw | 校准后 | 目标 |
|---|---:|---:|---:|
| head_yaw | 0.0113 | **0.0038** | — |
| head_pitch | 0.0260 | **0.0137** | — |
| head_roll | 0.0164 | **0.0090** | — |
| eye_blink_l | 0.0208 | **0.0132** | ≤0.01 |
| eye_blink_r | 0.0308 | **0.0172** | ≤0.01 |
| eye_gaze_x | 0.0565 | **0.0395** | ≤0.02 |
| eye_gaze_y | 0.0505 | **0.0378** | ≤0.02 |
| mouth_open | 0.0261 | **0.0170** | ≤0.015 |
| mouth_smile | 0.0259 | **0.0131** | ≤0.015 |
| mouth_frown | 0.0494 | **0.0354** | — |
| mouth_o | 0.0472 | **0.0320** | ≤0.02 |
| mouth_u | 0.0663 | **0.0288** | ≤0.02 |
| mouth_close | 0.0462 | **0.0190** | — |
| **face15** | **0.0464** | **0.0297** | — |
| head | 0.0189 | **0.0097** | — |
| eyes | 0.0422 | **0.0294** | — |
| mouth | 0.0458 | **0.0256** | — |

校准在 `combo_test`（40 条 unseen 组合，4800 帧）上同样有效：
gaze_x 0.0587→0.0381，gaze_y 0.0996→0.0321，u 0.0777→0.0311，close 0.0342→0.0206。
说明 **模型学到的曲线形状比原始 RMS 好得多，输出被系统性压扁**（slope 0.81–0.95）。

校准后按“组合数”拆 mouth：

| 子集 | n | open | smile | frown | O | U | close |
|---|---:|---:|---:|---:|---:|---:|---:|
| ≤1 维 | 2343 | 0.018 | 0.011 | 0.023 | 0.021 | 0.021 | 0.013 |
| ≥2 维 | 1257 | 0.014 | 0.016 | 0.041 | 0.051 | 0.040 | 0.027 |

**无歧义帧已经接近目标；剩余差距集中在组合帧的 frown/O/U/close。**

校准后按 gaze 幅度拆：

| |gaze_x| | n | gaze_x RMS |
|---|---:|---:|
| 0–0.2 | 2908 | **0.0058** |
| 0.2–0.4 | 229 | 0.0576 |
| 0.4–0.6 | 369 | 0.0901 |
| 0.6–1.0 | 94 | 0.1404 |

gaze 的 top 5% 帧占 48% MSE。**中心凝视已经极准；目标是“方向 + 中心幅度 + 极端幅度校准”，
不是全区间 ≤0.02。**

### 1.5 模型失败案例（contact sheets）

- `runs/weak_dims_audit/audit_blink_l.png`、`audit_gaze_x.png`、`audit_smile.png`、
  `audit_mouth_o.png`、`audit_mouth_u.png`、`audit_mouth_close.png`
- `runs/weak_dims_audit/h3_pilot_02_turn_mouth_audit.png`、`h3_pilot_03_face_chain_mouth_audit.png`
- `runs/weak_dims_audit/h3_pilot_02_turn_eye_audit.png`
- 失败模式：闭眼饱和（0.94→0.80）、3/4 侧脸极端 gaze（0.81→0.46）、
  open+pucker 丢 U（0.38→0.15）、微笑全局衰减（0.59→0.45）、动漫 wink 漏检（0.85→0.08）。

### 1.6 信息上限：三档渲染对照

用同一个灰模、只改一个维度，渲染 3 帧并对比 256 crop 内的局部：

| 维度 | 0.6 / 0.8 / 1.0 的视觉差 | 结论 |
|---|---|---|
| gaze_x | 虹膜位置明显左移，三档可分 | **不是渲染饱和**；模型在 3/4 侧脸丢信号 |
| mouth_o | 嘴唇前突逐渐增强，三档可分但差异小 | 单维可学；组合才是主因 |
| blink | 0.7/0.85/1.0 几乎完全一样 | **0.7 以上不可分辨**；精确 RMS ≤0.01 不现实，应做二/三分类 |

产物：`runs/weak_dims_audit/ceiling_{gaze,moutho,blink}_crops.png`。

---

## 2. 六个诊断问题的回答

### Q1. 误差主要来自哪一层？各占多少？

灰模（校准后 face15 0.0297）的残差归因（估计，按 MSE 贡献）：

| 层 | 估计占比 | 证据 |
|---|---:|---|
| 组合覆盖 / 组合泛化（嘴多维亚型、gaze+pose） | **40–50%** | ≥2 mouth 维占 76.5% mouth MSE；硬 clip 的 15D 组合在 train 几乎不存在 |
| 极端值视觉饱和（blink>0.7、gaze>0.6、O/U 大振幅） | **20–25%** | gaze top 5% 帧占 48% MSE；blink 三档渲染不可分 |
| 输入分辨率 / 特征分配（eye 30 px≈1 个 feature cell；3/4 侧脸） | **15%** | 256 crop 几何；128 eye crop 探针只小改善 |
| 18D 映射歧义（mouth 六维独立、close vs neutral） | **10–15%** | 11.3% 帧 ≥2 维 >0.5；close 与中性视觉差极小 |
| 模型容量 / 损失 | **5–10%** | 校准后无歧义帧已接近目标；train/val gap 存在但非主因 |

原始 RMS 里另有 **~60% 的 MSE 是全局增益/偏移**（校准可去掉），这不是“模型不会看”，
而是 MSE 回归 + 尾部样本少导致的系统性压扁。

H3（表观误差）的归因：

| 层 | 估计占比 | 证据 |
|---|---:|---|
| 参考标签质量（MediaPipe 嘴/凝视/blink 不可靠） | **40%** | pilot_02 mouth 全 0；pilot_03 open≤0.12 但画面明显张嘴 |
| 灰模→动漫域 gap（眼睑/虹膜/脸型） | **35%** | yaw 压缩 3–7×；wink 漏检；嘴部预测反而更合理 |
| H3 输入分辨率（eye≈40 px，iris≈15 px） | **15%** | 512 视频里脸≈150 px；eye crop 原生只有 19×40 px |
| 每角色幅度/中性偏移 | **10%** | 每角色校准后 yaw MAE 0.022–0.036 |

### Q2. 256 face crop 里眼睛/嘴各多少像素？专用高分辨率 crop 是否显著？

- 源图 512：face 138×171，eye 32.5×30.7，mouth 89×41.7 px。
- 256 crop（pad 0.30，scale≈0.93）：**eye 30.2 px，mouth 82.5×38.8 px**。
- ResNet18 最终 8×8 特征图：一格 32 px → **一只眼≈0.94 格，嘴≈2.6×1.2 格**。
- 384 crop：eye 45 px≈1.4 格；512 crop：eye 60 px≈1.9 格；128 eye crop：eye 填满，4×4 格。
- **初步探针（128 px tight eye crop，ResNet18，12 epoch，13.7k 帧）**：
  gaze_x 0.0509（W2 0.0565）、blink 0.0229/0.0257（W2 0.0208/0.0308）、
  gaze_y 0.0510（W2 0.0505）。**仅换 crop 没有显著提升**；但 gaze_x 在 0.2–0.6 区间
  从 0.077/0.102 降到 0.044/0.091，说明区域 crop 对“中等极端”有效，对 >0.6 无效。
- 结论：分辨率/特征分配是**贡献项**，不是主因；必须与几何、分类、组合数据一起用。

### Q3. blink/gaze 是否本质上需要时序或几何？

- **blink**：单帧在 0.7 以上不可分辨（三档渲染几乎相同），但“开/半闭/闭”三态可分。
  单帧足够做三分类；精确 0–1 回归不可能 ≤0.01。H3 的 wink 漏检是域 gap（动漫眼睑），
  不是单帧信息不足；5 帧时序可进一步稳事件。
- **gaze**：中心凝视单帧已到 0.006 RMS；极端/3/4 侧脸的单帧信号被压缩。
  虹膜几何（MediaPipe 478）在灰模上只有 r≈0.69、RMS 0.15，**不如 RGB CNN**（r 0.974）；
  颜色分割更差（r≈−0.46）。所以“几何替代 RGB”不成立；“几何作为辅助 + 区域 crop +
  pose 条件”才可能有用。
- **嘴型**：单维多数学得会；多维亚型组合是主要歧义。需要“主 viseme 分类 + 残差回归”
  或成对组合数据，而不是更强的单帧回归。

### Q4. 18D 映射是否把 ARKit 语义压扁？mouth_close 是否几乎不可学？

- `mouth_close` 与“中性闭嘴”在灰模上视觉差极小；校准后 RMS 0.019，但 H3 上模型输出
  0–0.28 而 MP 恒 0，说明域内偏置。**建议：H3 第一代把 `mouth_close` 视为弱维/置 0，
  或用“抿嘴”二分类 + 人工标签。**
- mouth 六维在 A1 池独立随机，11.3% 帧 ≥2 维 >0.5；渲染是多 shape key 叠加，
  图像对组合的分辨力有限。**应改成“viseme 分类（neutral/open/smile/frown/O/U/close）
  + 类内回归 + 互斥/不确定度约束”**，而不是硬回归六维。
- O/U/smile/open 不必完全改成分类；建议 **主分类 + 残差回归**，保留连续驱动能力。

### Q5. A1 池覆盖够不够？H3 pilot 覆盖 O/U、半闭眼、极端 gaze 吗？

- A1 池：单维覆盖好（每维 7–12% 帧 >0.5），**组合覆盖差**；硬 clip 的联合组合在 train
  几乎为 0；**无快速瞬态**（blink run 中位 49 帧）。
- H3 pilot：pilot_02 嘴部全 0；pilot_03 open≤0.124、U≤0.007、close≤0.001；
  **O/U/大张嘴/close 基本没覆盖**。pilot_02 有极端 yaw（±0.9）和 gaze（±0.9），
  但 blink 只有 0.66/0.64；pilot_03 blink≤0.48。
- 结论：**用现有 H3 pilot 无法评估 O/U/大张嘴/close**；必须人工审计 + 明确的“覆盖不足”
  标注，不能把 MP 的 0 当成真值。

### Q6. 用 MediaPipe 伪标签评估 H3 是否会奖励“复制 MediaPipe 的错误”？如何建验证集？

- **会**。pilot_02 的 MP mouth 恒 0，任何预测非零都会被判错；pilot_03 的 MP open≤0.12，
  而画面明显张嘴。用 MP 当唯一真值会奖励“嘴不动”的模型。
- 验证集方案（E3）：
  1. 从 pilot_02/03 分层抽 **180 帧**：blink 闭眼 40、gaze 四方向 40、嘴型 smile/open/O/U/close 50、
     中性 20、侧脸 30。
  2. 人工/半自动标注：head yaw/pitch/roll 五档、每眼 blink 三态、gaze 3×3 方向、
     mouth 7 类 viseme（neutral/smile/open/O/U/frown/close）+ 强度 0/0.5/1。
  3. 30 帧双人/隔日复标，报告 agreement；低于 0.8 的维度不用于结论。
  4. 指标：blink 事件 F1（按角色/按眼）、gaze 方向 accuracy、mouth viseme accuracy、
     head yaw MAE（只用粗档）。
  5. 校准/微调只用一半帧，另一半留出；禁止在评估帧上拟合。

---

## 3. 主因排序（最终）

**灰模**：
1. 组合覆盖/组合泛化（尤其 mouth 多维亚型、gaze+3/4 侧脸）——最大。
2. 全局增益/偏移（校准可去掉 ~60% MSE）——最大且最便宜。
3. 极端值视觉饱和（blink>0.7、gaze>0.6）——不可完全消除，应改指标。
4. 眼部特征分配/3/4 侧脸——中等，区域 crop 单独不够。
5. 18D 映射歧义（mouth 独立维、close vs neutral）——中等，需改标签/头。
6. 模型容量/损失——次要。

**H3**：
1. 参考标签质量（MP 嘴/凝视不可信）——最大。
2. 动漫域 gap（眼睑/虹膜/脸型）——次大。
3. 输入分辨率（eye 40 px / iris 15 px）——硬上限。
4. 每角色幅度/中性偏移——可用校准解决。

---

## 4. 破局假设与实验矩阵

按性价比排序。每个实验都必须与 W2 基线**同数据、同划分、同指标**对比；
报告 raw + 校准后两套数；灰模用 val 30 clip + `combo_test` 40 clip；H3 用人工审计集。

### C0（P0，零 GPU，主代理）：校准基线

- 在 val 的 30 clip 上做 5-fold 按 clip 交叉拟合，得到每维 `a,b`；
  保存 `runs/label_regressor/calibration/calibration.json`。
- 同时报告 `combo_test` 的迁移结果。
- 产出：校准后的逐维表、`docs/results/b3_calibration.md`。
- 成功标准：face15 ≤0.032，mouth_open/smile ≤0.018，gaze ≤0.042；不达标则检查拟合方式。

### E1（P1，~30 min GPU，子代理 B）：损失/头重设计

假设：尾部饱和与组合歧义可用** ordinal/分类辅助头 + 不确定度**缓解，不必换 backbone。

- blink：3 类 ordinal（open/half/closed）+ 回归；BCE 权重 0.5。
- gaze：3×3 方向分类辅助 + 回归；方向标签由 gaze_x/y 分箱。
- mouth：7 类主 viseme 分类辅助 + 六维回归；per-dim log-variance（Kendall）或
  “组合数”辅助头。
- 同 ResNet18、同 72k、同 split、20 epoch。
- 产出：`runs/label_regressor_heads/`、`docs/results/b3_heads.md`。
- 成功标准：校准后 blink ≤0.011、gaze ≤0.035、u/o ≤0.026、face15 ≤0.028；
  若 only 分类指标提升而 RMS 不降，也记录为“指标应改事件级”。

### E2（P0，~50 min GPU，子代理 A）：快速瞬态 + 硬组合数据

假设：A1 池没有快速 blink/viseme 和极端组合，是 blink 事件与 O/U 的主因。

- 渲染 **80 条新 clip**（120 帧，512，tight512，regions）：
  - 24 条快速 blink（3/4/5/7 帧闭眼、单眼 wink、半闭、双眨、blink+gaze）；
  - 24 条快速嘴型序列（one-hot open/smile/frown/O/U/close + plausible pairs：
    open+smile、open+O、open+U、smile+close、frown+close、U+close）；
  - 16 条 gaze saccade（±0.9 x/y、对角、gaze+yaw）；
  - 12 条极端头姿组合（yaw+pitch+roll、±0.9）；
  - 4 条中性/微动。
- 用 `--motion-npz` 直接渲染（不改 `nru/sampling.py`）；`scripts/render_hard_pool.py`。
- 加入 train（不改 val/combo_test 的 30/40 条），重训 20 epoch；
  另留 10 条 hard clip 作 hard-val。
- 产出：`runs/label_regressor_hard/`、`docs/results/b3_hard_pool.md`。
- 成功标准：校准后 blink ≤0.009、u/o ≤0.022、gaze 极端（>0.6）≤0.10、
  face15 ≤0.027；hard-val 不崩。

### E3（P0，~15 min GPU + 人工审计，子代理 C + 主代理）：H3 人工审计 + 域适应

假设：H3 的“表情差”主要是参考标签和域 gap；每角色校准 + 少量人工标签微调可解决。

- 建 180 帧审计集（§2 Q6），主代理负责最终视觉判定；子代理 C 负责 contact sheet、
  CSV schema、候选标签、一致性统计。
- 评估 W2（raw/calibrated）、MediaPipe、混合方案（MP 头姿 + W2 表情）。
- 每角色 split-half 线性校准 + 60–100 帧人工标签 1–2 epoch 微调（grey replay 50%）。
- 产出：`runs/h3_audit/`、`docs/results/b3_h3_audit.md`。
- 成功标准：blink 事件 F1 ≥0.9、gaze 方向 ≥0.8、mouth viseme ≥0.85、
  yaw MAE ≤0.02；若达不到，明确是分辨率还是标签上限。

### E4（P2，~60 min GPU，子代理 D）：384 / 区域融合消融

假设：更大 face crop 或 face+eye/mouth 双分支能补 3/4 侧脸的眼部信号。

- 384 cache + ResNet18 20 epoch；对比 256 + 校准。
- 可选：face 256 + eye 128 + mouth 128 三分支，特征拼接；同 split。
- 成功标准：校准后 face15 ≤0.028，gaze ≤0.036；若只降 5% 以内，判定分辨率不是主因，
  停止该方向。

### E5（P0，~30 min GPU，主代理）：W5 下游对照

假设：更好的标签能改善 asset/full 训练画质或事件对齐。

- 用 E2/E3 的最佳标签重建 `data/teacher_whale/asset_mingyue`：
  - A：MP labels18（W5 现状，baseline）；
  - B：**混合标签**：MP head pose + W2 calibrated `mouth_open`/`mouth_smile`
    + MP（或 0）`mouth_frown`/`O`/`U`/`close` + 人工/MP blink；
    W2 的 frown 已证实是 H3 假阳性，不能直接用；
  - C：B + 人工修正的 blink/mouth 事件（若审计显示必要）。
- 同 248 帧、同 split、同 2000 step full fine-tune，对比 face PSNR/SSIM、
  eye/mouth MAE、flicker ratio。
- 成功标准：B/C 的 face PSNR ≥ A，且 blink/mouth 事件对齐更好；否则说明
  当前 W5 瓶颈不是标签，停止继续优化标签。

### 实验矩阵总表

| ID | 假设 | 数据 | 改动 | GPU | 预期 | 优先级 |
|---|---|---|---|---:|---|---|
| C0 | 全局压扁 | val 30 clip | 后处理仿射 | 0 | face15 0.046→0.030 | P0 |
| E1 | 尾部/组合 | 72k | ordinal/分类/不确定度 | 30m | blink 0.013→0.011, gaze 0.039→0.035 | P1 |
| E2 | 瞬态/组合缺口 | 72k+80 clip | 新数据 + 重训 | 50m | blink 0.013→0.009, u/o→0.022 | P0 |
| E3 | H3 参考/域 gap | 180 人工帧 | 校准+微调 | 15m | F1≥0.9, viseme≥0.85 | P0 |
| E4 | 分辨率/特征 | 72k | 384/双分支 | 60m | face15→0.028 | P2 |
| E5 | 标签→画质 | 248 帧 | W5 full | 30m | face PSNR↑ | P0 |

---

## 5. 成功标准（按诊断调整）

灰模（5-fold 校准后）：

| 指标 | 目标 | 备注 |
|---|---:|---|
| face15 | **≤0.028** | 校准后 0.0297 起步 |
| blink_l/r | **≤0.012 / ≤0.015** | 精确 ≤0.01 受 0.7 饱和限制；同时报事件 F1≥0.98 |
| gaze_x/y（中心 |g|<0.4） | **≤0.02** | 当前校准后中心 0.006 |
| gaze 方向 3×3 | **≥0.95** | 新增指标 |
| gaze 极端（>0.6）幅度斜率 | **0.8–1.2** | 不要求 RMS≤0.02 |
| mouth_open / smile | **≤0.015 / ≤0.013** | 校准后已 0.017/0.013 |
| O/U（≤1 维激活） | **≤0.022** | 校准后 0.021/0.021 |
| O/U（≥2 维激活） | **≤0.035** | 校准后 0.051/0.040；靠 E1/E2 |
| mouth_close | **≤0.018** | 或 H3 置 0 |

H3（人工审计集）：

| 指标 | 目标 |
|---|---:|
| blink 事件 F1（闭眼） | **≥0.90** |
| gaze 方向 accuracy | **≥0.80** |
| mouth viseme accuracy | **≥0.85** |
| head yaw MAE（每角色校准后） | **≤0.02** |
| 不得用 MP 伪标签作为唯一真值 | 硬要求 |

---

## 6. 预算与排期

| 项 | GPU | 说明 |
|---|---:|---|
| C0 校准 | 0 | 主代理，立即 |
| E1 头/损失 | 30 min | 子代理 B |
| E2 硬组合数据 | 15 min 渲染 + 35 min 训练 | 子代理 A |
| E3 H3 审计 | 15 min 微调 | 子代理 C + 主代理视觉判定 |
| E4 384/区域 | 60 min | 子代理 D，第二波 |
| E5 W5 下游 | 2 × 15 min | 主代理 |
| **合计** | **~2.5 h** | 每实验 <2h，零 H3 API |

排期：

```text
第 1 波（并行）：C0（主代理）、E2（A）、E1（B）、E3 审计工具（C）
第 2 波：主代理验证 E1/E2，合并最佳标签；E3 人工判定 + 微调
第 3 波：E5 下游对照；E4 若时间允许
```

GPU 16 GB：E1/E2 同跑可能互相拖慢；若显存/速度冲突，先 E2 后 E1。

---

## 7. 子代理边界

| 子代理 | 任务 | 可写目录 | 禁止 |
|---|---|---|---|
| A | E2 硬组合池 | `scripts/render_hard_pool.py`、`scripts/make_hard_pool.py`、`configs/label_regressor_hard.yaml`、`runs/label_regressor_hard/**`、`docs/results/b3_hard_pool.md`、`data/pool512/train/hard_*/**` | 改 `nru/models/student.py`、改 val/combo_test、改 `nru/sampling.py` 数值路径 |
| B | E1 头/损失 | `nru/labels/regressor/heads.py`、`configs/label_regressor_heads.yaml`、`runs/label_regressor_heads/**`、`docs/results/b3_heads.md` | 改 `nru/models/student.py`、改 W2 `best.pth` |
| C | E3 审计工具 | `scripts/h3_audit.py`、`runs/h3_audit/**`、`docs/results/b3_h3_audit.md` | 改模型/数据；只做工具 + 候选标签 |
| D | E4 384/区域 | `configs/label_regressor_384.yaml`、`runs/label_regressor_384/**`、`docs/results/b3_resolution.md` | 改 256 cache / W2 run |

公共只读：`nru/models/student.py`、`nru/train.py`、`nru/data/dataset.py`、`nru/motion.py`。
主代理负责：C0、E3 最终视觉判定、E5、合并、复现、失败分析、推荐路线。

---

## 8. 失败分析与停止条件

- 若 E2 硬组合数据在 val/combo_test 上 **face15 不降反升**：说明 256 crop 的容量/特征分配
  是硬瓶颈，转 E4 或接受上限；不要继续加数据。
- 若 E1 只提升分类指标、RMS 不降：说明指标应改为事件级；保留校准 + 分类头，
  停止追求逐帧 RMS。
- 若 E3 人工审计显示 W2 嘴部/凝视并不比 MP 好：回到 E1/E2，不要做 H3 微调。
- 若 E5 下游 face PSNR 不升：说明 W5 瓶颈是 248 帧欠拟合/几何，不是标签；
  停止标签侧投入，转 W6 adapter/数据扩展。
- 任何实验若 GPU >2h 或需要 H3 API，先停，写失败报告。

---

## 9. 产物清单（本计划阶段已生成）

| 路径 | 内容 |
|---|---|
| `scripts/audit_weak_dims.py` | 像素尺寸、覆盖、kNN、歧义、分桶诊断 |
| `scripts/region_probe.py` | 128 px eye/mouth 区域探针 |
| `scripts/geom_probe.py` | MediaPipe 478 landmarks 几何探针 |
| `scripts/eval_combo_test.py` | `combo_test` 40 clip 评估 |
| `runs/weak_dims_audit/audit_summary.json` | 分辨率/覆盖/歧义/分桶汇总 |
| `runs/weak_dims_audit/probe_results.json` | 区域探针逐维结果 |
| `runs/label_regressor/eval/eval_combo_test.json` | unseen 组合逐维结果 |
| `runs/label_regressor/eval/calibration_val.npz` | val 拟合的逐维仿射参数 |
| `scripts/calibrate_label_regressor.py` | C0 校准（5-fold by clip），已复现 |
| `runs/label_regressor/calibration/calibration.json` / `.md` | 校准系数 + raw/calibrated 表 |
| `scripts/relabel_asset_clips.py` | W5 标签替换（W2 / hybrid / MP） |
| `configs/asset_mingyue_w2.yaml` / `_hybrid.yaml` | 下游对照配置 |
| `runs/weak_dims_audit/audit_*.png` | 逐维失败 contact sheets |
| `runs/weak_dims_audit/h3_*_audit.png` | H3 嘴/眼视觉审计 |
| `runs/weak_dims_audit/ceiling_*_crops.png` | 三档渲染信息上限对照 |

> 说明：本文件是**计划 + 诊断**，不是最终实验报告。E1–E5 的结果、失败分析、
> 推荐路线将在各自报告中给出，并由主代理合并到 `docs/results/b3_weak_dims_final.md`。
