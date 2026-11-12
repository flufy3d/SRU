# E1 损失/头重设计：分类辅助头（W2 弱维度攻坚，2026-11-12）

> **清理说明（2026-11-12）**：E1 是负结果，代码/权重/run 已在“保留一个最终版本”的
> 清理中移除；本文件保留结论、表格和失败分析。复现所需的 `heads.py`/`train_heads.py`/
> 配置/脚本不再在仓库中；如需重跑，按本文件 §2–§4 重建即可。

基线：`5713b1a`（W2 `runs/label_regressor/best.pth`，20 epoch，ResNet18，72k 灰模）。
本实验只新增文件，未修改 `nru/models/student.py`、`nru/train.py`、`nru/data/dataset.py`、
`nru/motion.py`，也未修改 W2 的 `nru/labels/regressor/model.py`/`train.py`、
`runs/label_regressor/best.pth` 和数据 split。

状态：**完成；主假设被证伪（负结果）**。

## 0. 结论先行

1. **分类辅助头没有修尾部/组合，反而显著拉低回归精度。** 校准后 face15
   **0.0451 vs W2 0.0297（+52%）**；combo_test **0.0404 vs 0.0275（+47%）**。
   clip-level bootstrap 95% CI：`[+0.0105, +0.0209]`，`P(E1 better)=0.000`。
2. **三个辅助头确实学会了分类**：blink3 acc 0.9925、gaze9 acc 0.9553、
   mouth7 acc 0.9292（val）。但在任务定义的 **闭眼 >0.5** 事件上，3 类头并不是
   更好的检测器（头 0.586 vs 回归 raw 0.933）；它只在 **>0.75 尾部**上有价值
   （头 0.896 vs W2 raw 0.869 / W2 cal 0.775），且没有改善回归的尾部 RMS。
   gaze 3×3 头 0.955 vs 回归 raw 0.953、mouth viseme 头 0.929 vs 回归 raw 0.932，
   也没有优势。
3. **只有窄维度的收益**：`mouth_close` 0.0078 vs 0.0190（close 主导帧
   0.0134 vs 0.0464）、`mouth_frown` 0.0267 vs 0.0354、`eye_gaze_x`
   0.0373 vs 0.0395（极端 |gaze_x| 更好，中心更差）。代价是 `mouth_smile`
   0.0436 vs 0.0131（smile 主导帧 **0.1045 vs 0.0230**）、`brow_furrow`
   0.1290 vs 0.0630、`brow_raise` 0.0696 vs 0.0393、blink 尾部 RMS
   0.0337 vs 0.0288。
4. **机制**：三个 CE 头与回归共享 512-d 特征；分类目标鼓励“类内不变/量化”，
   与 smile、brow 这类连续强度回归直接冲突。额外参数只有 11,286（0.10%），
   不是容量问题，是**目标冲突**。`mouth_close` 近似二值，所以受益；`smile`
   是类内连续强度，所以受损最大。
5. **建议**：保留 W2 作为标签回归主线；不要用共享特征的分类辅助头替换回归。
   下一步优先 E2（快速瞬态 + 硬组合数据）。若还要试辅助头，应改成
   **分离/stop-gradient 分类分支、ordinal regression、较小 λ 或 class weight**；
   这些在本实验中**没有验证**，不能当作已证结论。

## 1. 假设与实验设计

诊断（`docs/results/b3_weak_dims_plan.md` §1.2/§1.6）给出两条可检验的失败机制：

1. **尾部视觉饱和**：blink 目标 >0.7 后三档渲染几乎相同（0.7/0.85/1.0），
   W2 在此区间系统性饱和到 0.80–0.85；纯 MSE 仍在为不可分辨的差异分配容量。
2. **组合歧义**：mouth ≥2 维同时 >0.3 的帧只占 35%，却贡献 76.5% 的 mouth MSE；
   六维独立回归在 open+pucker 等组合上会丢次要维度（u 0.38 → 0.15）。

E1 的假设是：**在同一 ResNet18 特征上增加 ordinal/方向/viseme 分类辅助头，
可以让特征学习到“离散状态”，从而修正尾部与组合，而不必换 backbone 或加数据。**
实验与 W2 严格同数据、同 split、同 batch、同 epoch、同学习率日程；唯一变量是
模型多三个分类头、损失多三项 CE。

## 2. 模型结构

`nru/labels/regressor/heads.py::LabelRegressorHeads`：

```text
ResNet18 (ImageNet1K_V1, fc=Identity) -> 512-d
├─ pose_head    Linear(512, 3)  -> tanh        -> head yaw/pitch/roll
├─ expr_head    Linear(512, 12) -> 分段激活     -> blink sigmoid, gaze tanh, brow/mouth sigmoid
├─ blink_head   Linear(512, 2)  -> BCE logits  (与 W2 完全一致，保留 0.1 BCE)
├─ blink3_head  Linear(512, 6)  -> 2 眼 × 3 类 CE (open/half/closed)
├─ gaze9_head   Linear(512, 9)  -> 3×3 方向 CE
├─ mouth7_head  Linear(512, 7)  -> 6 viseme + neutral CE
└─ logvar_head  Linear(512, 15) -> 可选 Kendall 消融，默认关闭
motion = [pose(3), expr(12), 0,0,0]  # 18D，camera 维恒 0，与 W2 相同
```

`motion` 的 15 个监督维与 W2 **逐位相同**：同一 backbone 定义、同一 `pose/expr`
激活。已用相同权重做过核对（`torch` 前向 `max abs diff = 0.0`）。

参数量：W2 11,185,233；E1 11,196,519；**多 11,286（0.10%）**。backbone 占
11,176,512，三个辅助头本身只有 512×(6+9+7)=11,264 个参数。

### 2.1 类别定义

| 辅助头 | 标签规则 | 类别数 | 备注 |
|---|---|---:|---|
| blink3 | `<0.25` open；`[0.25, 0.75]` half；`>0.75` closed | 3/眼 ×2 | 两眼独立，避免 wink 被单头压平 |
| gaze9 | gaze_x/y 各按 `-1/3, +1/3` 分 3 箱，class = `bx*3+by` | 9 | 3×3 方向 |
| mouth7 | 六维 argmax；六维**全部** `<0.2` 为 neutral | 7 | neutral/open/smile/frown/o/u/close |

类别分布（源：`runs/label_regressor_heads/eval/class_balance.json`，由训练/验证
`params.npz` 统计）：

| split | blink open/half/closed | gaze 中心格 | mouth neutral |
|---|---|---:|---:|
| train (570 clip) | 78.9% / 19.4% / 1.8% | 70.9% | 27.4% |
| val (30 clip) | 71.2% / 26.1% / 2.7% | 77.8% | 28.4% |
| combo_test (40 clip) | 69.5% / 29.0% / 1.5% | 79.6% | 40.7% |

类别极不均衡（blink closed 仅 1.8%，gaze 角格 <1%）。E1 **没有**使用 class weight
或重采样；这是刻意保持主实验单一变量，代价是稀有类召回偏低，见 §7.3/§9。

## 3. 损失与权重

`HeadsLoss` = W2 masked MSE + 0.1 blink BCE + 三项 CE：

```text
L = L_pose + L_expr + 0.1 * L_blink_BCE
  + 0.2 * CE(blink3_logits, blink3_label)
  + 0.1 * CE(gaze9_logits,  gaze9_label)
  + 0.1 * CE(mouth7_logits, mouth7_label)
```

* `L_pose` / `L_expr` 与 W2 `RegressionLoss` 完全一致：dim weights
  `[2,2,2, 1.5,1.5, 1,1, .5,.5, 1,1,1,1,1,1, 0,0,0]`；pose 按有效 `head_mask`
  归一，expr 按 `B*12` 归一。
* CE 在 float32 logits 上计算，避免 bf16 下的 log-softmax 精度损失。
* 权重记录在 `runs/label_regressor_heads/config.json` 与 `history.json.loss_weights`。
* 可选 Kendall per-dim log-variance 已实现（`model.uncertainty` / `loss.uncertainty`），
  **默认 false，本报告未运行**；实现中 log-variance clamp 到 `[-10, 5]`。

## 4. 数据与训练配置

| 项 | 值 | 与 W2 是否相同 |
|---|---|---|
| 数据 | `data/pool512/train`，570 clip / 68,400 帧 | 同 |
| split | `runs/label_regressor/split.json`（30 val clip，5%） | 同（只读） |
| crop | 256×256，face box，pad 0.30 | 同 |
| per-epoch val | 前 8 个 val clip（960 帧） | 同 |
| backbone | ResNet18 ImageNet1K_V1 | 同 |
| batch | 128 | 同 |
| epoch | 20 | 同 |
| optimizer | AdamW，lr 3e-4，wd 1e-4，warmup 2 epoch，cosine → 2% | 同 |
| amp / clip | bf16 / grad-norm 1.0 | 同 |
| 增强 | GPU domain randomisation，种子 20261112+17 | 同 |
| checkpoint 选择 | `0.5*val_head + 0.5*val_face15`（8 clip） | 同 |
| run_dir | `runs/label_regressor_heads/` | 新 |

## 5. 评估协议

* **val 30 clip / 3,600 帧**：raw RMS；再按 clip 做 5-fold 交叉拟合的逐维仿射
  校准（与 `scripts/calibrate_label_regressor.py` 相同的 fold 种子和代码路径），
  报告校准后 RMS。所有 head 维先做相机补偿（与 W2 `evaluate_split` 相同）。
* **combo_test 40 clip / 4,800 帧**：用 val 全量拟合的仿射迁移，对应
  `scripts/eval_combo_test.py` 的加载方式（同一 crop cache、同一 `FaceCropDataset`）。
* **事件指标**（raw 和校准后都报）：
  - blink 闭眼二分类 F1：`pred > 0.5` 对 `target > 0.5`，分左/右/微平均；
  - gaze 3×3 方向 accuracy：校准后 gaze_x/y 按 `-1/3,+1/3` 分箱，另报相邻格准确率；
  - mouth viseme accuracy：六维 argmax，六维全 `<0.2` 为 neutral，报 7 类混淆矩阵。
* 辅助头自身准确率直接用 `blink3/gaze9/mouth7` logits 的 argmax，与回归输出分箱
  对照，用来区分“头没学会”与“头学会了但没帮到回归”。
* 难例切片：mouth ≤1 / ≥2 个激活维（>0.3）、|gaze_x| 四档、blink target >0.7、
  逐 clip face15。
* **统计显著性**：30 条 clip 不是 3,600 个独立样本，因此所有关键差值用
  **clip-level paired bootstrap**（30 clip 有放回重采样，2,000 次，
  `scripts/analyze_heads_eval.py`，`runs/label_regressor_heads/eval/bootstrap.json`）。

W2 参考数字（源：`runs/label_regressor/calibration/calibration.json`；本次 eval
用同一 fold 重新计算，`max_abs_slope_diff=0.0`，face15 cal `0.029656` 与报告值
完全一致，见 `eval_heads.json.val.w2_reference_check`）：

| dim | W2 raw | W2 cal |
|---|---:|---:|
| head_yaw | 0.0113 | 0.0038 |
| head_pitch | 0.0260 | 0.0137 |
| head_roll | 0.0164 | 0.0090 |
| eye_blink_l | 0.0208 | 0.0132 |
| eye_blink_r | 0.0308 | 0.0172 |
| eye_gaze_x | 0.0565 | 0.0395 |
| eye_gaze_y | 0.0505 | 0.0378 |
| mouth_open | 0.0261 | 0.0170 |
| mouth_smile | 0.0259 | 0.0131 |
| mouth_frown | 0.0494 | 0.0354 |
| mouth_o | 0.0472 | 0.0320 |
| mouth_u | 0.0663 | 0.0288 |
| mouth_close | 0.0462 | 0.0190 |
| **face15** | **0.0464** | **0.0297** |
| mouth 组 | 0.0458 | 0.0256 |
| eyes 组 | 0.0422 | 0.0294 |

combo_test W2：face15 0.0502 → **0.0275**；eyes 0.0601 → 0.0271；
mouth 0.0515 → 0.0251。

## 6. 训练过程

训练日志：`runs/label_regressor_heads/train_log_20ep.txt`；
逐 epoch 指标：`runs/label_regressor_heads/metrics.csv`；
完整 history：`runs/label_regressor_heads/history.json`。

* 20 epoch，wall time **55m39s**（3,340 s），best epoch **19**
  （8-clip val score 0.03285）。
* epoch 19（8 clip）vs W2 epoch 20（同 8 clip）：
  head 0.0157 vs 0.0072；eyes 0.0273 vs 0.0226；mouth 0.0527 vs 0.0396；
  face15 **0.0500 vs 0.0363**。E1 在训练选择集上就已经差 ~38%。
* epoch 19 训练损失构成：pose 0.00239 + expr 0.00159 + 0.1·BCE 0.01660 +
  CE 0.00154/0.00210/0.00294 = 0.02715。**回归项占 14.7%，分类项占 85.3%
  （其中 CE 24.2%）**；W2 的回归项只占 9.4%。E1 的回归绝对损失是 W2 的 2.3×
  （pose+expr 0.00398 vs 0.00171）。
* best（epoch 19）与 last（epoch 20）全量 val：face15 0.0451 vs 0.0459；
  combo 0.0404 vs 0.0407。结论对 checkpoint 选择不敏感
  （`runs/label_regressor_heads/eval_last/eval_heads.md`）。

## 7. 结果

完整 JSON：`runs/label_regressor_heads/eval/eval_heads.json`；
机器生成的表：`runs/label_regressor_heads/eval/eval_heads.md`；
bootstrap：`runs/label_regressor_heads/eval/bootstrap.json`；
幅度分桶：`runs/label_regressor_heads/eval/error_bins.json`、
`error_bins_combo.json`。

### 7.1 val 30 clip / 3,600 帧（raw + 5-fold 校准）

| group | E1 raw | E1 cal | W2 raw | W2 cal | Δ cal (E1−W2) |
|---|---:|---:|---:|---:|---:|
| head | 0.0267 | 0.0134 | 0.0189 | **0.0097** | +0.0037 |
| eyes | 0.0525 | 0.0298 | 0.0422 | **0.0294** | +0.0003 |
| brows | 0.1338 | 0.1036 | 0.0757 | **0.0525** | **+0.0511** |
| mouth | 0.0575 | 0.0289 | 0.0458 | **0.0256** | +0.0033 |
| **face15** | 0.0677 | 0.0451 | 0.0464 | **0.0297** | **+0.0155** |

| dim | E1 raw | E1 cal | W2 raw | W2 cal | Δ cal |
|---|---:|---:|---:|---:|---:|
| head_yaw | 0.0174 | **0.0025** | 0.0113 | 0.0038 | −0.0013 |
| head_pitch | 0.0320 | 0.0162 | 0.0260 | **0.0137** | +0.0024 |
| head_roll | 0.0286 | 0.0164 | 0.0164 | **0.0090** | +0.0074 |
| eye_blink_l | 0.0306 | 0.0177 | 0.0208 | **0.0132** | +0.0045 |
| eye_blink_r | 0.0320 | **0.0165** | 0.0308 | 0.0172 | −0.0007 |
| eye_gaze_x | 0.0599 | **0.0373** | 0.0565 | 0.0395 | −0.0022 |
| eye_gaze_y | 0.0738 | 0.0395 | 0.0505 | **0.0378** | +0.0017 |
| brow_raise | 0.1007 | 0.0696 | 0.0693 | **0.0393** | +0.0302 |
| brow_furrow | 0.1603 | 0.1290 | 0.0816 | **0.0630** | **+0.0659** |
| mouth_open | 0.0482 | 0.0210 | 0.0261 | **0.0170** | +0.0039 |
| mouth_smile | 0.0603 | 0.0436 | 0.0259 | **0.0131** | **+0.0304** |
| mouth_frown | 0.0455 | **0.0267** | 0.0494 | 0.0354 | −0.0088 |
| mouth_o | 0.0536 | 0.0328 | 0.0472 | **0.0320** | +0.0008 |
| mouth_u | 0.0747 | **0.0285** | 0.0663 | 0.0288 | −0.0003 |
| mouth_close | 0.0580 | **0.0078** | 0.0462 | 0.0190 | **−0.0112** |

E1 的逐维收益/损失并不对称：`mouth_close`、`mouth_frown`、`gaze_x`、`head_yaw`、
`blink_r` 小幅或大幅改善；`brow_*`、`mouth_smile`、`head_roll`、`blink_l` 明显退化。

### 7.2 事件指标（val 30）

| 模型 | blink closed F1 (L/R/micro) | gaze 3×3 exact | gaze 3×3 balanced | mouth viseme acc | mouth balanced |
|---|---:|---:|---:|---:|---:|
| E1 raw | **0.921 / 0.953 / 0.933** | 0.953 | 0.724 | **0.932** | **0.934** |
| E1 cal | 0.765 / 0.962 / 0.845 | **0.966** | **0.885** | 0.948 | 0.932 |
| W2 raw | 0.871 / 0.943 / 0.898 | 0.956 | 0.780 | 0.909 | 0.889 |
| W2 cal | 0.842 / 0.960 / 0.888 | 0.959 | 0.848 | **0.954** | **0.936** |

* **raw blink F1 E1 更好（0.933 vs 0.898），但校准后反而更差（0.845 vs 0.888）**。
  E1 blink_l 的校准斜率 0.928 把闭眼帧压到 0.5 以下：闭眼 recall 从 raw 0.867
  掉到 cal 0.619。W2 的校准也略伤 blink F1（0.898→0.888），但幅度小得多。
* gaze 3×3 exact E1 cal 略好（0.966 vs 0.959），balanced 0.885 vs 0.848；
  bootstrap 95% CI 为 `[−0.0022, +0.0203]`（exact），**不显著**。收益集中在
  x=−1 的两格：x0y0 0.718→0.929、x0y2 0.885→0.942；x1y0 反而 0.833→0.786。
* mouth viseme acc raw E1 好（0.932 vs 0.909），cal 后 W2 好（0.954 vs 0.948）；
  balanced 基本相同。**事件指标看不出强度回归的巨大退化**（见 §7.4）。

mouth 逐类 F1（val）：

| 模型 | open | smile | frown | o | u | close | neutral |
|---|---:|---:|---:|---:|---:|---:|---:|
| E1 raw | 0.877 | 0.910 | 0.922 | 0.833 | 0.985 | 0.940 | 0.976 |
| E1 cal | 0.929 | 0.908 | 0.945 | 0.898 | 0.991 | 0.917 | 0.978 |
| W2 raw | 0.883 | 0.911 | 0.884 | 0.795 | 0.926 | 0.846 | 0.968 |
| W2 cal | 0.923 | **0.976** | 0.899 | 0.891 | **0.993** | **0.943** | **0.985** |

注意：E1 的 `mouth_close` **RMS** 大幅改善（0.0078 vs 0.0190），但 cal 后的
close **事件 F1** 反而略低（0.917 vs 0.943）。这是 RMS 与 argmax 事件的又一次
解耦：close 强度更准，但当其他维更高时仍会被 argmax 判成别的类。

### 7.3 辅助头自身：学会了，但只在 blink >0.75 尾部有优势

| split | blink3 acc / closed F1 | gaze9 acc / balanced | mouth7 acc / balanced |
|---|---:|---:|---:|
| val | 0.9925 / 0.896 | 0.9553 / 0.7373 | 0.9292 / 0.9277 |
| combo_test | 0.9896 / 0.866 | 0.9244 / 0.7560 | 0.9250 / 0.8620 |

* **blink3**：3 类头的 `closed` 类对应 `>0.75`，不是任务定义的 `>0.5`。
  因此必须按同一阈值比较（下表）：在 `>0.5` 事件上头（class ≥ half）F1 只有
  0.586，远低于 raw 回归 0.933；但在 `>0.75` 尾部上头 0.896，**优于 W2 raw
  0.869 / W2 cal 0.775**（combo：头 0.866 vs W2 raw 0.857 / cal 0.828；但 combo
  上 E1 raw 回归 0.926 最好）。所以它是一个可用的
  “完全闭眼”尾部 flag，不是更好的 `>0.5` 事件检测器，也没有把回归尾部 RMS
  拉回来（§7.4：0.0337 vs 0.0288）。
* **gaze9** 总 acc 0.955 看似很高，但 **balanced 只有 0.737**：中心格 recall 0.99，
  角格 x0y0 0.29、x0y2 0.00（52 帧）。总 acc 被 78% 的中心帧主导；回归 cal 的
  balanced 0.885 反而更高。
* **mouth7** acc 0.929 / balanced 0.928，逐类 F1：open 0.852、smile 0.927、
  frown 0.923、o 0.780、u 0.966、close 0.968、neutral 0.983。分类头确实学会了
  smile/close，但**这没有转化为 smile 强度回归**（§7.4）。

**头 vs 回归，同一阈值/同一任务（val）**：

| 任务 | 辅助头 | E1 raw | E1 cal | W2 raw | W2 cal |
|---|---:|---:|---:|---:|---:|
| blink >0.5 F1 | 0.586 (≥half) | **0.933** | 0.845 | 0.898 | 0.888 |
| blink >0.75 F1 | **0.896** (closed) | 0.770 | 0.763 | 0.869 | 0.775 |
| gaze 3×3 exact | 0.955 | 0.953 | **0.966** | 0.956 | 0.959 |
| mouth viseme acc | 0.929 | 0.932 | **0.948** | 0.909 | 0.954 |
| mouth balanced | 0.928 | **0.934** | 0.932 | 0.889 | 0.936 |

结论：**辅助头不是 `>0.5` 事件检测器，也没有超过回归的 gaze/mouth 事件能力。**
唯一可用的额外读出是 blink3 的 `>0.75` 尾部 flag；但它的收益只在事件 F1，
不在回归 RMS，也不能替代连续 blink 输出。数值源：
`runs/label_regressor_heads/eval/event_thresholds.json`。

### 7.4 难例切片（val，校准后）

| slice | n | E1 | W2 |
|---|---:|---|---|
| mouth ≤1 active | 2343 | open 0.0213 / smile 0.0302 / u 0.0197 / close 0.0083 | open **0.0181** / smile **0.0109** / u **0.0188** / close 0.0142 |
| mouth ≥2 active | 1257 | open 0.0203 / smile 0.0611 / u 0.0401 / close **0.0066** | open **0.0148** / smile **0.0165** / u 0.0414 / close 0.0256 |
| blink >0.7 | 299 | blink_l 0.0369 / r 0.0302 | blink_l **0.0263** / r 0.0311 |
| gaze 0.6–1.0 | 94 | gaze_x **0.0978** / y 0.0100 | gaze_x 0.1082 / y **0.0032** |

**按主导 viseme 的强度 RMS（校准后，val）**——这是最关键的表：

| 主导类 | n | E1 | W2 | 判定 |
|---|---:|---:|---:|---|
| open | 598 | 0.0216 | **0.0099** | E1 差 2.2× |
| smile | 528 | 0.1045 | **0.0230** | **E1 差 4.5×** |
| frown | 528 | **0.0608** | 0.0893 | E1 好 |
| o | 178 | 0.0834 | **0.0798** | 基本持平 |
| u | 441 | 0.0610 | **0.0555** | 基本持平 |
| close | 304 | **0.0134** | 0.0464 | **E1 好 3.5×** |

smile 强度分档（smile 主导帧）：

| target smile | n | E1 | W2 |
|---|---:|---:|---:|
| 0.2–0.5 | 256 | 0.0721 | **0.0138** |
| 0.5–0.8 | 263 | 0.1254 | **0.0286** |
| 0.8–1.0 | 9 | 0.1837 | **0.0416** |

close 强度分档（close 主导帧）：

| target close | n | E1 | W2 |
|---|---:|---:|---:|
| 0.2–0.5 | 190 | **0.0105** | 0.0376 |
| 0.5–0.8 | 114 | **0.0172** | 0.0582 |
| 0.8–1.0 | 0 | — | — |

blink_l 按目标幅度（校准后）：

| target blink_l | n | E1 | W2 |
|---|---:|---:|---:|
| 0.50–0.70 | 354 | 0.0326 | **0.0229** |
| 0.70–0.85 | 118 | 0.0454 | **0.0344** |
| 0.85–1.00 | 77 | 0.0392 | **0.0247** |

gaze_x 按 |target|（校准后）：

| \|gaze_x\| | n | E1 | W2 |
|---|---:|---:|---:|
| 0.0–0.2 | 2908 | 0.0124 | **0.0066** |
| 0.2–0.4 | 229 | **0.0513** | 0.0591 |
| 0.4–0.6 | 369 | **0.0911** | 0.0985 |
| 0.6–1.0 | 94 | **0.0978** | 0.1082 |

解读：
* **blink 尾部没有修好**：0.85–1.0 档 E1 0.0392 vs W2 0.0247，0.70–0.85 也更差。
  3 类头学得再好，也没有把 0.7 以上的连续强度拉回来。
* **gaze 是唯一“尾部变好、中心变差”的维度**：极端 |x| 三档都小幅改善，但中心
  0.0124 vs 0.0066（几乎翻倍）。净 gaze_x 0.0373 vs 0.0395。
* **smile 是灾难**：主导 smile 帧 0.1045 vs 0.0230，且随强度单调恶化
  （0.072→0.125→0.184）。事件 acc 仍是 0.948，因为 argmax 还是 smile；
  **事件指标完全掩盖了强度崩溃**。
* **close 是唯一稳健收益**：主导 close 帧 0.0134 vs 0.0464，≥2 激活帧
  0.0066 vs 0.0256。close 近似二值，符合“分类头适合离散状态”的解释。

### 7.5 统计显著性（clip-level paired bootstrap）

`runs/label_regressor_heads/eval/bootstrap.json`（2,000 次，30 clip 有放回）：

| metric | E1 | W2 | Δ | 95% CI | P(E1 better) |
|---|---:|---:|---:|---|---:|
| face15 RMS (cal) | 0.0451 | 0.0297 | +0.0155 | [+0.0105, +0.0209] | 0.000 |
| brows RMS (cal) | 0.1036 | 0.0525 | +0.0511 | [+0.0372, +0.0640] | 0.000 |
| mouth ≥2 smile RMS (cal) | 0.0611 | 0.0165 | +0.0446 | [+0.0179, +0.0670] | 0.001 |
| mouth ≥2 close RMS (cal) | 0.0066 | 0.0256 | −0.0190 | [−0.0250, −0.0126] | 1.000 |
| blink tail >0.7 RMS (cal) | 0.0337 | 0.0288 | +0.0049 | [+0.0019, +0.0084] | 0.002 |
| smile-dominant RMS (cal) | 0.1045 | 0.0230 | +0.0815 | [+0.0652, +0.1016] | 0.000 |
| close-dominant RMS (cal) | 0.0134 | 0.0464 | −0.0330 | [−0.0395, −0.0261] | 1.000 |
| open-dominant RMS (cal) | 0.0216 | 0.0099 | +0.0118 | [+0.0026, +0.0186] | 0.008 |
| blink F1 raw | 0.9327 | 0.8983 | +0.0343 | [−0.0251, +0.1111] | 0.841 |
| blink F1 cal | 0.8445 | 0.8877 | −0.0432 | [−0.0865, −0.0070] | 0.001 |
| gaze exact cal | 0.9664 | 0.9594 | +0.0069 | [−0.0022, +0.0203] | 0.909 |
| gaze balanced cal | 0.8851 | 0.8480 | +0.0371 | [−0.0096, +0.1478] | 0.915 |
| mouth acc raw | 0.9322 | 0.9089 | +0.0233 | [−0.0200, +0.0650] | 0.858 |
| mouth balanced raw | 0.9336 | 0.8894 | +0.0442 | [−0.0126, +0.1398] | 0.935 |
| mouth acc cal | 0.9478 | 0.9542 | −0.0064 | [−0.0411, +0.0322] | 0.323 |

**统计上稳健的只有**：face15/brows/smile/blink tail/open 变差；close 变好；
校准后 blink F1 变差。**所有事件级的“提升”（raw blink、raw mouth、cal gaze）
的 95% CI 都跨 0**，不能当作真实收益。

### 7.6 combo_test（40 clip / 4,800 帧）

| group | E1 raw | E1 cal | W2 raw | W2 cal | Δ cal |
|---|---:|---:|---:|---:|---:|
| head | 0.0378 | 0.0138 | 0.0323 | **0.0096** | +0.0041 |
| eyes | 0.0684 | **0.0264** | 0.0601 | 0.0271 | −0.0007 |
| brows | 0.0891 | 0.0903 | 0.0467 | **0.0466** | +0.0438 |
| mouth | 0.0684 | 0.0283 | 0.0515 | **0.0251** | +0.0032 |
| **face15** | 0.0668 | 0.0404 | 0.0502 | **0.0275** | **+0.0129** |

事件（combo_test）：

| 模型 | blink closed F1 (L/R/micro) | gaze exact / balanced | mouth acc / balanced |
|---|---:|---:|---:|
| E1 raw | 0.919 / 0.936 / 0.928 | 0.952 / 0.898 | 0.896 / 0.791 |
| E1 cal | 0.961 / 0.957 / 0.959 | **0.960** / 0.827 | 0.936 / 0.935 |
| W2 raw | 0.935 / 0.961 / 0.949 | 0.935 / 0.788 | 0.930 / 0.878 |
| W2 cal | **0.974 / 0.957 / 0.965** | 0.955 / 0.814 | **0.951 / 0.938** |

combo 主导 viseme 强度 RMS（校准后；源 `error_bins_combo.json`）：

| 主导类 | n | E1 | W2 |
|---|---:|---:|---:|
| open | 263 | 0.0094 | 0.0092 |
| smile | 678 | 0.0898 | **0.0215** |
| frown | 221 | **0.0660** | 0.0859 |
| o | 600 | **0.0803** | 0.0893 |
| u | 757 | **0.0639** | 0.0647 |
| close | 327 | **0.0153** | 0.0558 |

combo 上同样的 trade-off 复现：**smile 强度差 4.2×，close 好 3.6×**；frown/o
略好，u/open 持平。说明这不是 val 某几条 clip 的偶然。

### 7.7 最差 clip

| 模型 | clip | face15 | 主要误差 |
|---|---|---:|---|
| E1 | `train/clip_000495` | 0.0922 | brow_furrow 0.3506（W2 0.1595） |
| E1 | `train/clip_000092` | 0.0756 | brow_raise 0.2296、gaze_y 0.1241、smile 0.0669 |
| E1 | `train/clip_000044` | 0.0746 | brow_furrow 0.2839（W2 0.1302） |
| W2 | `train/clip_000092` | 0.0516 | gaze_y 0.1215、brow_raise 0.1337 |
| W2 | `train/clip_000039` | 0.0466 | mouth 0.0597 |
| W2 | `train/clip_000495` | 0.0446 | brow_furrow 0.1595 |

E1 的最差 clip 误差约为 W2 的 1.5–2×，且由 **brow_furrow / brow_raise** 主导；
这两个维没有辅助类，正是“分类目标挤占连续特征”的直接证据。

## 8. 失败案例（contact sheets）

产物：`runs/label_regressor_heads/eval/contact_sheets/`（`failure_closed_eyes.png`、
`failure_mouth_u.png`、`failure_mouth_o.png`、`failure_open_mouth.png`、
`failure_side_face.png`、`failures_grey.png`）。W2 对照在
`runs/label_regressor/eval/contact_sheets/`。

1. **闭眼**：`failure_closed_eyes.png` 选中的帧 target 0.76 → E1 cal 0.71，
   比 W2 同 sheet 的 0.92→0.80 更接近；但这只是“最差 6 帧”的抽样。分档统计
   显示 E1 在 0.70–0.85 和 0.85–1.0 都更差（§7.4）。说明 E1 修了一部分
   中间闭眼，却把高闭眼尾部弄得更差；3 类头没有解决 0.7 以上的连续饱和。
2. **U（撅嘴）**：`failure_mouth_u.png` 仍是“嘴部明显收圆、模型给接近 0 的 u”。
   与 W2 的失败模式相同；u 的 RMS 也基本没变（0.0285 vs 0.0288），
   ≥2 激活帧 0.0401 vs 0.0414。**组合歧义没有被分类头修复。**
3. **smile 强度**：contact sheet 看不出“类别错”，但主导 smile 帧 RMS
   0.1045 vs 0.0230；模型把 smile 压到 0.39（target 0.49），且随强度越差。
   这是 E1 最严重的隐性失败，事件 acc 完全看不出来。
4. **brow**：最差 clip 的 brow_furrow 0.35；视觉上 brow 是低对比度连续形变，
   没有辅助类，被 CE 目标挤掉。
5. **侧脸/极端 gaze**：`failure_side_face.png` 仍是 3/4 侧脸；E1 的极端
   gaze_x 略好（0.0978 vs 0.1082），但中心 gaze 变差（0.0124 vs 0.0066），
   整体 eyes 组持平。

## 9. 是否支持“分类辅助头能修尾部/组合”？

**不支持“分类辅助头能修回归尾部/组合”。** 窄收益只出现在离散维度：
`mouth_close` 的 RMS、blink `>0.75` 的事件 F1；连续尾部（blink 0.7–1.0、
smile 强度）和组合帧都变差。至少“共享特征 + CE 辅助头”这一形式不支持。分项回答：

| 问题 | 证据 | 结论 |
|---|---|---|
| blink 尾部（>0.7）修好了吗？ | 回归 RMS：0.85–1.0 档 0.0392 vs 0.0247、tail 0.0337 vs 0.0288（CI [+0.0019,+0.0084]）；但 blink3 头在 >0.75 的 F1 0.896 vs W2 raw 0.869 | **RMS 否，显著更差**；3 类头只在 >0.75 事件 F1 上有小优势 |
| gaze 尾部修好了吗？ | 极端 \|x\| 三档略好；中心 0.0124 vs 0.0066；gaze 组 0.0298 vs 0.0294 | **部分/净持平**，且中心退化 |
| mouth 组合修好了吗？ | ≥2 激活 smile 0.0611 vs 0.0165（CI [+0.018,+0.067]）；o/u 持平；close 0.0066 vs 0.0256 | **否；只修了 close，smile 更差** |
| 事件指标提升了吗？ | raw blink +0.034、raw mouth +0.023、cal gaze +0.007，bootstrap CI 全跨 0；cal blink −0.043 显著 | **没有稳健提升** |
| 分类头学会了吗？ | blink3 0.9925、gaze9 0.9553、mouth7 0.9292 | **学会了** |
| 头比回归更会做事件吗？ | blink >0.5：0.586 vs raw 0.933；blink >0.75：0.896 vs W2 raw 0.869；gaze 0.955 vs 0.953；mouth 0.929 vs 0.932 | **只在 blink >0.75 尾部有优势，其余没有** |

对照计划 §4 E1 的成功标准（校准后）：

| 指标 | 目标 | E1 | W2 | 达标 |
|---|---:|---:|---:|---|
| face15 | ≤0.028 | 0.0451 | 0.0297 | 否 |
| blink_l / r | ≤0.012 / ≤0.015 | 0.0177 / 0.0165 | 0.0132 / 0.0172 | 否 |
| gaze_x / y | ≤0.035 | 0.0373 / 0.0395 | 0.0395 / 0.0378 | 否 |
| mouth_u / o | ≤0.026 | 0.0285 / 0.0328 | 0.0288 / 0.0320 | 否 |
| mouth_close | ≤0.018 | **0.0078** | 0.0190 | **是** |
| blink 事件 F1 | ≥0.98 | 0.933 raw / 0.845 cal | 0.898 / 0.888 | 否 |
| gaze 3×3 | ≥0.95 | 0.966 cal | 0.959 | 是（但增益不显著） |
| mouth viseme | ≥0.85（H3 目标） | 0.948 cal | 0.954 | 是 |

**机制解释（有证据的假说）**：CE 只监督“哪个类”，对类内强度不变；共享
backbone 因此把 smile/brow 这类连续强度信息压掉。证据链：

1. `mouth7` 的 smile F1 0.927（类分对了），但 smile 主导帧强度 RMS 0.1045
   vs W2 0.0230（强度崩了）。
2. `mouth_close` 近似二值 → 强度 RMS 0.0134 vs 0.0464（受益）。
3. `brow_*` 没有辅助类 → 退化最大（0.1290/0.0696 vs 0.0630/0.0393）。
4. 额外参数仅 0.10%，排除容量解释。
5. E1 回归项训练损失是 W2 的 2.3×，且 CE 占最终损失 24%，不是“CE 太小无关”。

**不建议的路线**：直接拿 E1 替换 W2；用 gaze9/mouth7 头替代回归输出（它们
并不更好）；在校准后输出上做 `>0.5` 事件阈值（校准是 MSE 最优，会伤 F1）。
blink3 头可以作为**额外的 >0.75 “完全闭眼” flag**，但不要用它替代连续 blink。

**仍可尝试但未验证**：
* 分类头走**独立分支 / stop-gradient**，不反传 backbone；
* 对连续维用 **ordinal regression / CORAL** 而不是 one-hot CE；
* 大幅降低 λ（如 0.02/0.01/0.01）或加 class weight；
* 给 mouth 增加“强度”辅助目标（如每维 >0.3 的多标签 BCE），而不是只做 argmax 类。

但在当前证据下，**首选仍是 E2（快速瞬态 + 硬组合数据）**：E1 说明损失/头不是
主要瓶颈，数据覆盖才是。

## 10. 复现命令与产物

```bash
# 1) 训练（复用 W2 cache/split，只读）
.venv/Scripts/python.exe scripts/train_label_regressor_heads.py \
    --config configs/label_regressor_heads.yaml \
    > runs/label_regressor_heads/train_log_20ep.txt 2>&1

# 2) 全量评估（val 30 + combo_test 40；raw/校准/事件/切片）
.venv/Scripts/python.exe scripts/eval_label_regressor_heads.py \
    --ckpt runs/label_regressor_heads/best.pth \
    --out-dir runs/label_regressor_heads/eval

# 3) 显著性 + 幅度分桶
.venv/Scripts/python.exe scripts/analyze_heads_eval.py

# 4) 训练曲线
.venv/Scripts/python.exe -c "from nru.labels.regressor.eval import plot_history; plot_history('runs/label_regressor_heads/history.json','runs/label_regressor_heads/training_curves.png')"

# 5) 回归测试
.venv/Scripts/python.exe -m pytest tests/test_label_regressor.py -q
```

产物：

| 路径 | 内容 |
|---|---|
| `nru/labels/regressor/heads.py` | 模型 + HeadsLoss + 类别标签函数 |
| `nru/labels/regressor/train_heads.py` | 与 W2 同日程的训练循环 |
| `scripts/train_label_regressor_heads.py` | 训练 CLI |
| `scripts/eval_label_regressor_heads.py` | val/combo 评估 + 校准 + 事件 |
| `scripts/analyze_heads_eval.py` | clip bootstrap + 幅度分桶 |
| `configs/label_regressor_heads.yaml` | 配置（λ=0.2/0.1/0.1） |
| `runs/label_regressor_heads/best.pth` / `last.pth` | epoch 19 / 20 |
| `runs/label_regressor_heads/metrics.csv` / `history.json` | 逐 epoch |
| `runs/label_regressor_heads/eval/eval_heads.json` | 全量指标 |
| `runs/label_regressor_heads/eval/eval_heads_curves.npz` | val pred/target/cal/logits |
| `runs/label_regressor_heads/eval/eval_heads_combo_test_curves.npz` | combo 曲线 |
| `runs/label_regressor_heads/eval/calibration_heads.json` | 逐维仿射系数 |
| `runs/label_regressor_heads/eval/bootstrap.json` | clip bootstrap CI |
| `runs/label_regressor_heads/eval/event_thresholds.json` | blink >0.5 / >0.75 公平阈值对比 |
| `runs/label_regressor_heads/eval/error_bins*.json` | 幅度/主导类分桶 |
| `runs/label_regressor_heads/eval_last/` | epoch 20 复核（face15 0.0459） |
| `runs/label_regressor_heads/eval/contact_sheets/` | 失败案例 |
| `runs/label_regressor_heads/training_curves.png` | 训练曲线 |

## 11. 异常与限制

1. **wall time 55m39s vs W2 25m52s**：训练期间同机有 E2 的 Blender 渲染和
   `train_asset` 作业，GPU 争用导致 epoch 1 286s、后续 ~135s；W2 基线是
   75–110s/epoch。模型本身只多 0.10% 参数。总 GPU 时间仍 <2h。
2. **单 seed、无 λ 搜索**：按任务约束没有跑超参搜索；负结果针对
   λ=0.2/0.1/0.1 + 共享特征 + 无 class weight。不能推断“所有分类辅助头都无效”。
3. **类别不均衡**：blink closed 1.8%、gaze 角格 <1%；没有 class weight，
   gaze9 balanced 只有 0.737，角格 recall 0.00–0.29。头“总 acc 高”有误导性。
4. **per-epoch 8-clip val 噪声大**：best epoch 19 是 8-clip 选择；
   已用 last epoch 20 复核（face15 0.0459 vs 0.0451），结论不变。
5. **校准与事件解耦**：5-fold 仿射是 MSE 最优，不是 F1 最优；E1 cal blink
   F1 0.845 vs raw 0.933。事件部署应使用 raw 或按事件目标重新校准。
6. **Kendall per-dim log-variance 未运行**：代码已实现（默认关闭），
   本报告不包含其结论。
7. **未做 H3**：本实验按约束零 H3 API；H3 的 blink/嘴部结论需 E3 人工审计。
8. **W2 复现核对**：本次 eval 用同一 fold 重算 W2 校准，`max_abs_slope_diff=0.0`，
   face15 cal 0.029656 与 `calibration.json` 的 0.029656 一致，比较基线可信。
