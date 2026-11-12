# E3 H3 人工审计集：抽样、候选统计与标注说明

日期：2026-11-12　基线：`5713b1a`　状态：**工具 + 候选集 + 141 帧主代理 first-pass 完成；未做二次复标**
范围：`pilot_02_turn` 与 `pilot_03_face_chain` 两段 H3 pilot，180 帧分层审计集。
零 API、零训练；只读视频/npz，产物在 `runs/h3_audit/`。

---

## 0. 结论先行

1. **180 帧审计集已生成**：pilot_02 90 帧 + pilot_03 90 帧；6 张 5×6 contact
   sheet，每帧 face 220 px + 左右眼/嘴三块 zoom。`frames.csv` 提供 `human_*` 列；
   主代理已在原文件上开始填写（截至本报告更新时 141/180），脚本重跑会保留已有标签。
2. **MediaPipe 嘴部在 H3 上不可用作真值**：pilot_02 的 MP `mouth_open/smile/O/U/close`
   均值约 0.005/0.046/0.016/0.058/0.000；pilot_03 也只有 open≤0.124、U≤0.007、
   close≤0.001。画面里明显张嘴/微笑/O 型嘴的帧，MP 仍可能给 0。
3. **W2 嘴部 O 维系统性偏高**：216 个 MP 检测帧里，W2 `mouth_o` 均值 **0.740**，
   MP 0.016；W2 的 viseme argmax 有 **205/216 = 94.9%** 落在 O。W2 的 O 不能直接
   当成画面 O 型嘴，必须看 zoom。
4. **blink 上 MP 和 W2 各错一半**：阈值 0.5 时没有一帧两者同时为正；MP 抓到
   pilot_02 f92–94 的双眼闭合（EAR 0.10–0.21），W2 只有 0.22–0.31；W2 在
   pilot_03 f8–9 把 wink 的**未闭右眼**给到 0.52–0.54，闭的左眼只有 0.25–0.29，
   f10–12 双眼闭时也只给 `blink_r` 0.52、`blink_l` 0.29。属于错眼/漏眼。
5. **头姿是 W2 的真实域 gap**：MP yaw 范围 [−0.906, 0.771]，W2 只有
   [−0.082, 0.232]；W2~MP 斜率 **0.126**。pitch/roll 也压缩。MP 头姿与鼻尖几何
   的一致性（r=−0.936）远高于 W2（r=−0.613）。
6. **凝视不能简单说“MP 不可信”**：MP gaze 有侧脸污染，但仍比 W2 更接近虹膜几何
   （r=0.57 对 −0.05，符号在 pilot_02 上校准）；W2 有明显向下偏置。两者都不是真值。
7. **候选一致率不是准确率**：下面的 MP-vs-W2 一致率只用于挑分歧帧，不能写成
   “W2 准确率 x%”。最终指标必须用 `human_*`。

---

## 1. 产物

| 路径 | 内容 |
|---|---|
| `scripts/h3_audit.py` | 抽样、contact sheet、CSV、候选统计、README 生成 |
| `runs/h3_audit/frames.csv` | 180 行；schema 见 §3；`human_*` 由主代理填写，脚本重跑保留 |
| `runs/h3_audit/sheet_00.png` … `sheet_05.png` | 6 张 contact sheet，每张 30 帧 |
| `runs/h3_audit/candidate_stats.json` | MP vs W2 候选一致率、分歧帧、landmark 支持度 |
| `runs/h3_audit/first_pass.csv` | 30 帧 first-pass 候选标注，**candidate, not verified** |
| `runs/h3_audit/README.md` | 标注 schema、规则、30 帧复标协议 |
| `docs/results/b3_h3_audit.md` | 本文件 |

Sheet 路径：

```text
runs/h3_audit/sheet_00.png   pilot_02  f001–f033
runs/h3_audit/sheet_01.png   pilot_02  f034–f076
runs/h3_audit/sheet_02.png   pilot_02  f077–f121
runs/h3_audit/sheet_03.png   pilot_03  f000–f038
runs/h3_audit/sheet_04.png   pilot_03  f039–f081
runs/h3_audit/sheet_05.png   pilot_03  f082–f123
```

---

## 2. 抽样协议

### 2.1 输入与检测覆盖

| 片段 | 帧数 | W2 检测 | MP labels 检测 | 478 landmarks |
|---|---:|---:|---:|---:|
| `pilot_02_turn` | 124 | 90 | 92 | 90 |
| `pilot_03_face_chain` | 124 | 120 | 124 | 120 |

- W2：`runs/label_regressor/eval/h3/*_pred.npz`（`motion` raw，未校准）。
- MP：`tmp/verify/labels18/*_labels.npz`（18D）。
- Landmarks：`runs/weak_dims_audit/geom_*.npz`（478×3，normalized）。
- 视频：`data/teacher/b2free/pilot/*/…_0.mp4`（512×512，24 fps）。

### 2.2 分层定义与配额

目标 180 帧；每帧只记一个 **primary stratum**（先选的层拥有该帧），
重叠候选由同层下一名替补，因此 primary 计数仍等于目标。

| 层 | 候选规则（不要求真值） | 目标 |
|---|---|---:|
| blink | MP 或 W2 任一眼 blink > 0.4；或 EAR < 0.26 | 40 |
| gaze | MP/W2 `|gaze_x|>0.4` 或 `|gaze_y|>0.3`；或虹膜偏移大 | 40 |
| mouth | W2 open/smile/O/U 高、MP 高、或 W2–MP 分歧大；分 5 个子桶 | 50 |
| neutral / frontal | 头姿小 + 表情幅度低 | 20 |
| profile | `|MP yaw|>0.5` 或 `|W2 yaw|>0.5` 或鼻尖偏移大 | 30 |

Mouth 子桶：open 11、smile 11、O 10、U 6、disagree 12（合计 50）。
`disagree` 只比较 open/smile/U/close，不含 O（MP 的 O 几乎恒 0，含 O 会全帧分歧）。

### 2.3 实际计数

| 层 | pilot_02 | pilot_03 | 合计 |
|---|---:|---:|---:|
| gaze | 30 | 10 | 40 |
| profile | 30 | 0 | 30 |
| blink | 12 | 28 | 40 |
| mouth_open | 3 | 8 | 11 |
| mouth_smile | 3 | 8 | 11 |
| mouth_O | 3 | 7 | 10 |
| mouth_U | 4 | 2 | 6 |
| mouth_disagree | 2 | 10 | 12 |
| neutral | 3 | 17 | 20 |
| **合计** | **90** | **90** | **180** |

说明：
- pilot_03 没有 profile 帧（MP yaw 最大 0.032，鼻尖偏移 <0.10），profile 30 帧全部
  来自 pilot_02。
- pilot_03 只有 3 帧超过 gaze 阈值；gaze 10 帧是“top 候选”，不是 10 个强凝视。
- 去重后 primary 计数仍命中目标；`frames.csv` 的 `notes` 记录 `primary=...`。

### 2.4 时间轴覆盖

每段 124 帧分成 10 个等长 bin（约 12–13 帧），选择时按 bin 轮转，避免只取
连续高分段。实际每 bin 帧数：

| bin（帧号） | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pilot_02 | 9 | 12 | 13 | 6 | 5 | 13 | 12 | 11 | 4 | 5 |
| pilot_03 | 11 | 10 | 8 | 8 | 8 | 8 | 12 | 8 | 8 | 9 |

pilot_02 的 bin 1/2/5/6 更密，因为转头/凝视候选集中在那里；bin 8/9 只有 4–5 帧，
但仍有覆盖。pilot_03 基本均匀。这个分布是“尽量覆盖”，不是均匀抽样。

---

## 3. Contact sheet 与 CSV

### 3.1 Sheet 布局

每张 5 列 × 6 行，共 30 帧；单帧 tile：

- 左：face 220×220（W2 box 扩 2×；检测丢失时用固定大 crop）。
- 右：三块 170×90 zoom，上到下为
  `R eye (img-L)`、`L eye (img-R)`、`mouth`。
- 下：4 行 caption：
  - `fNNN mp  yaw… pitch… roll… blink l/r gz x/y`
  - `      mp  open… smile… O… U… close…`
  - `      w2  yaw… pitch… roll… blink l/r gz x/y`
  - `      w2  open… smile… O… U… close…`
- `mp*` = 该帧 MediaPipe 没有检测到脸；MP 数值不可信。
- 边框/左下角 tag = primary stratum：
  gaze 品红、profile 黄、blink 青、mouth 橙、neutral 绿。

注意：`L` / `R` 是**角色**左右。`L eye (img-R)` 是画面右侧的眼，对应
`human_blink_l`；`R eye (img-L)` 对应 `human_blink_r`。

### 3.2 CSV schema

`frames.csv` 列（与任务要求一致）：

```text
split, frame, sheet, tile,
mp_yaw, mp_pitch, mp_roll, mp_blink_l, mp_blink_r, mp_gaze_x, mp_gaze_y,
mp_mouth_open, mp_mouth_smile, mp_mouth_o, mp_mouth_u, mp_mouth_close,
w2_yaw, w2_pitch, w2_roll, w2_blink_l, w2_blink_r, w2_gaze_x, w2_gaze_y,
w2_mouth_open, w2_mouth_smile, w2_mouth_o, w2_mouth_u, w2_mouth_close,
human_yaw, human_pitch, human_roll,
human_blink_l, human_blink_r, human_gaze_dir,
human_mouth_viseme, human_strength, human_confidence, notes
```

- `human_yaw/pitch/roll`：整数 −2/−1/0/+1/+2。
- `human_blink_l/r`：0/0.5/1。
- `human_gaze_dir`：`LU,CU,RU,LC,CC,RC,LD,CD,RD`。
- `human_mouth_viseme`：`neutral, smile, open, O, U, frown, close`。
- `human_strength`：0/0.5/1。
- `human_confidence`：0–1（建议 0/0.5/1）。
- `notes`：抽样信息；可追加 `ambiguous: ...`、`occluded: ...`。
- CSV 未包含 `mouth_frown`（按任务列清单）；frown 只在
  `candidate_stats.json` 的统计里使用。

标注规则、五档定义、复标协议见 `runs/h3_audit/README.md`。这里只强调：

- yaw **+ = 鼻尖指向画面左**（角色向自己的右转），与 `mp_yaw`/`w2_yaw` 同号；
  yaw − = 鼻尖指向画面右。
- pitch **+ = 仰头/下巴抬起**；− = 低头。
- roll **+ = 头顶向画面右倾**；− = 向画面左倾。
- gaze 是**画面坐标**，不是角色解剖方向。
- 两眼方向不一致时标主导眼，`notes` 写 `divergent_gaze`。

---

## 4. 候选统计（MP vs W2，**不是真值**）

统计口径：全部 248 帧；gaze/mouth/头姿只算 MP 检测到的 216 帧。
`candidate_stats.json` 同时给出 `selected_180` 子集，结论几乎相同。

### 4.1 Blink

“任一眼 > 阈值”：

| 阈值 | MP+ | W2+ | 两者+ | MP only | W2 only | 一致率 | kappa |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 4 | 5 | **0** | 4 | 5 | 0.964 | −0.018 |
| 0.4 | 6 | 15 | **0** | 6 | 15 | 0.915 | −0.036 |
| 0.3 | 9 | 41 | 5 | 4 | 36 | 0.839 | 0.149 |

解读：

- 阈值 0.5 时**没有一帧两者同时为正**；96.4% 的“一致”几乎全来自“两者都低”，
  不能当成 blink 准确率。
- MP 抓到 pilot_02 f92–94：MP 0.60/0.66/0.54，W2 0.22–0.30；EAR 0.10–0.21，
  画面确实闭眼。W2 漏检。
- W2 在 pilot_03 f8–9 把 wink 的**未闭右眼**给到 `blink_r` 0.52–0.54，闭的左眼
  只有 0.25–0.29（`blink_l`，画面右眼），属于**错眼**；f10–12 双眼闭时也只给
  `blink_r` 0.52、`blink_l` 0.29，属于漏左眼。MP 在这几帧接近 0。
- 阈值 0.3 时 W2 有 41 帧为正，MP 只有 9 帧；W2 明显过触发。
- EAR 支持：左眼 EAR vs MP blink_l r=−0.783、vs W2 −0.616；右眼 −0.688 vs −0.566。
  MP 与自己的 landmark 更一致，但这不是独立真值。

**结论：blink 必须逐眼人工标；MP 和 W2 都不能单独当真值。**

### 4.2 Gaze 方向

3×3 分箱：`|gaze_x|<0.2` 为 C，否则 L/R；`|gaze_y|<0.15` 为 C，否则 U/D。

| 指标 | 值 |
|---|---:|
| n（MP 检测帧） | 216 |
| MP vs W2 一致率 | 0.560 |
| kappa | 0.057 |

主要混淆（行 MP，列 W2）：

- MP `CC` 164 帧：W2 `CC` 116、`RC` 14、`CD` 24、`RD` 9，其余 1。
- MP `CU` 15 帧：W2 `CC` 8、`CD` 6、`RD` 1。
- MP `LC` 7 帧：W2 `CC` 1、`CD` 6。
- W2 整体偏下：W2 `CD` 40 帧、`RD` 11 帧（合计 51），MP 的 `CD/RD` 只有 16 帧。

解读：

- 一致率 56% 主要来自“两者都判 CC”，不是方向精度；kappa 0.057 接近随机。
- W2 有明显向下偏置（gaze_y 负），在 pilot_02 前几帧就能看到：
  MP `CC`，W2 `CD`，W2 gaze_y ≈ −0.16…−0.28。
- MP 在侧脸/转头时 gaze 被头姿污染；但虹膜几何支持 MP 多于 W2：
  `iris_gx` vs MP gaze_x r=0.569，vs W2 −0.052（符号在 pilot_02 上校准过，
  不是独立验证）。`iris_gy` vs MP −0.317，vs W2 0.001。
- 95 个分歧帧完整列表在 `candidate_stats.json` → `all_frames.gaze.disagreements`。

**结论：gaze 方向也必须人工标；候选统计只能用来挑分歧帧。**

### 4.3 Mouth

逐维（216 MP 检测帧，W2 raw）：

| 维度 | MP 均值 | W2 均值 | Pearson r | MAE |
|---|---:|---:|---:|---:|
| open | 0.005 | 0.315 | 0.013 | 0.311 |
| smile | 0.046 | 0.228 | 0.233 | 0.197 |
| O | 0.016 | **0.740** | 0.202 | **0.724** |
| U | 0.058 | 0.036 | −0.237 | 0.091 |
| close | 0.000 | 0.138 | −0.108 | 0.138 |

Viseme argmax（6 维，阈值 0.15，O 也算）：

| MP \ W2 | neutral | open | smile | frown | O | U | close |
|---|---:|---:|---:|---:|---:|---:|---:|
| neutral (148) | 0 | 0 | 1 | 9 | 138 | 0 | 0 |
| open (0) | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| smile (23) | 0 | 0 | 0 | 1 | 22 | 0 | 0 |
| frown (0) | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| O (6) | 0 | 0 | 0 | 0 | 6 | 0 | 0 |
| U (39) | 0 | 0 | 0 | 0 | 39 | 0 | 0 |
| close (0) | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

- 一致率 **0.028**，kappa 0.001。W2 的 viseme 有 **205/216 = 94.9%** 是 O；
  MP 有 148 帧 neutral、39 帧 U。两者在嘴部几乎没有共同语言。
- 这不是“W2 错 97%”，而是说明 **viseme argmax 不是可用的评估口径**；W2 的 O
  维被系统性抬高，MP 的嘴部又几乎恒 0。

**MP 嘴部为 0 的例子**（规则：MP 检测到脸；MP 五维 max < 0.02，且
W2 open/smile/U max > 0.3）：

- 在 MP 检测到的 216 帧里，共 **67/216** 帧；若把 W2 O 也算进去是 **104/216**
  （O 偏高，数字会虚高）。另有 30 帧 MP 未检测，未计入；全 248 帧口径为
  97/136，仅作参考。
- 典型：
  - pilot_02 f35：MP 嘴部 max 0.003，W2 smile 0.629 / open 0.516；画面是闭嘴微笑。
  - pilot_02 f94：MP 0.003，W2 smile 0.562；画面是闭眼微笑。
  - pilot_03 f004：MP 0.000，W2 O 0.840；画面是明显圆 O（见 sheet_03 tile 2）。
  - pilot_03 f008：MP 0.000，W2 smile 0.543；画面是 wink + 微笑（sheet_03 tile 6）。
- 完整 top-40 在 `candidate_stats.json` → `mp_mouth_zero_examples`。

**结论：H3 嘴部只能靠人工 viseme + strength；MP 的 0 不能当“闭嘴”标签，
W2 的 O 也不能当“O 型嘴”标签。**

### 4.4 头姿

216 MP 检测帧，W2 raw vs MP：

| 维度 | Pearson r | MAE | W2~MP 斜率 | MP 范围 | W2 范围 |
|---|---:|---:|---:|---|---|
| yaw | 0.632 | 0.168 | **0.126** | [−0.906, 0.771] | [−0.082, 0.232] |
| pitch | 0.419 | 0.269 | 0.154 | [−0.473, 0.607] | [−0.434, 0.040] |
| roll | 0.669 | 0.121 | 0.222 | [−0.442, 0.335] | [−0.140, 0.121] |

- W2 yaw 幅度只有 MP 的约 **1/8**；pitch/roll 也明显压扁。
- MP 头姿与鼻尖几何高度一致（r=−0.936），W2 只有 −0.613。
- 这确认了计划里的“W2 yaw 压缩 3–7×”，并且 pitch/roll 同样存在。
- 但 MP 也不是完美真值：侧脸时 MP 会丢脸（pilot_02 f16–32 等），头姿档位
  仍需人工看画面。

### 4.5 Landmark 支持度

478 landmarks 的几何特征 vs MP/W2（208 帧同时有 landmark 和 MP 检测）：

| 几何特征 vs 维度 | n | r(geom, MP) | r(geom, W2) | 读法 |
|---|---:|---:|---:|---|
| EAR 左 vs blink_l | 208 | **−0.783** | −0.616 | MP 更贴近眼睑几何 |
| EAR 右 vs blink_r | 208 | **−0.688** | −0.566 | MP 略好 |
| 嘴 gap/width vs open | 208 | 0.572 | 0.494 | 两者中等 |
| 嘴角 lift vs smile | 208 | 0.301 | **0.542** | W2 更贴近嘴角几何 |
| 虹膜 gx vs gaze_x | 208 | **0.569** | −0.052 | MP 有信号，W2 几乎没有 |
| 虹膜 gy vs gaze_y | 208 | −0.317 | 0.001 | MP 略好 |
| 鼻尖偏移 vs yaw | 208 | **−0.936** | −0.613 | MP 头姿明显更准 |

注意：MP 和 landmark 来自同一个 MediaPipe 模型，二者的相关性不是独立验证；
这张表主要用于判断“W2 是否比 MP 更贴近几何”，答案是：
**头姿/blink/gaze 上 MP 更贴近几何；smile 上 W2 更贴近；嘴 open 两者都一般。**

---

## 5. 标注注意事项与已知参考偏差

1. **MP 嘴部几乎全 0**：pilot_02 的 MP mouth 五维最大 0.003/0.003/0.058/0.513/0.000；
   pilot_03 为 0.124/0.555/0.533/0.007/0.001。画面明显张嘴/微笑/O/U 时也可能是 0。
   不要把 `mp_mouth_* = 0` 当作“嘴闭着”。
2. **W2 O 维偏高**：W2 `mouth_o` 两段均值 0.74，viseme 94.9% 判 O。
   看到 W2 O 高时先看 mouth zoom，不要直接标 O。
3. **W2 头姿压缩**：W2 yaw 只到 +0.23/−0.08，MP 可到 +0.77/−0.91；不要用
   W2 的数值反推五档。以画面为准。
4. **MP 会丢脸**：pilot_02 有 34 帧 W2 未检测、32 帧 MP 未检测（部分重叠）；
   `mp*` 帧的 blink/gaze 不可信。`lm_ok=0` 的帧 zoom 用 face box 比例回退，
   也可能偏。
5. **动漫眼型与 478 网格不完全匹配**：eye zoom 以上下眼睑是否可见为准；
   刘海遮挡、侧脸、闭眼时降低 confidence。
6. **close vs neutral**：只有明确看到嘴唇压紧/变薄才标 close；否则 neutral。
   这是最容易分歧的一对，复标时重点看。
7. **gaze 符号**：CSV 的 `human_gaze_dir` 是画面坐标；不要用角色左右。
   侧脸时一眼被遮住，标可见眼 + `human_confidence=0.5` + `notes=gaze_occluded`。
8. **闭眼帧的 gaze 不可观测**：标 `CC`、confidence 0.5、notes 写
   `eyes_closed_gaze_unobservable`，不要猜。

---

## 6. First-pass（30 帧，**candidate, not verified**）

`runs/h3_audit/first_pass.csv` 是对 **sheet_03**（pilot_03 前 30 个选中帧）的
视觉 first-pass，仅用于启动人工标注和对照，不是验证过的标签。

- 30 帧，`status=candidate_not_verified`，每行 notes 以
  `candidate, not verified;` 开头。
- 标签分布：smile 26、O 2、open 2；`blink_l=1` 8 帧、`blink_r=1` 6 帧；
  gaze 全 CC；yaw 全 0；pitch 0/‑1 = 22/8；roll 0/‑1/+1 = 16/11/3；
  strength 0.5/1.0 = 27/3。
- 这 30 帧 mouth 多样性很低（pilot_03 本身是连续微笑/说话），**不代表 180 帧**。
  主代理应优先看 sheet_00–02 的 profile/blink/gaze，以及 sheet_04–05 的嘴型变化。
- first-pass 已经暴露了参考偏差：
  - f004 画面明显圆 O，MP O=0.00；
  - f008 画面 wink（左眼闭），W2 `blink_r`=0.54（错眼）；
  - f001 画面只是闭嘴微笑，MP 嘴部五维均 ≤0.01，W2 O=0.79（O 偏高）。
  - 另一个独立例子：pilot_02 f001 画面闭嘴微笑，MP U=0.255（假 U），
    W2 O=0.801（O 偏高）。

---

## 6.1 主代理人工审计结果（141 帧有效）

主代理逐张看了 6 张 sheet，填了 **141 帧**（pilot_02 55 + pilot_03 86）；
其余 39 帧是 pilot_02 的丢脸/丢 landmark 段，MP 与 W2 都是 hold-filled，已跳过。
`runs/h3_audit/frames.csv` 增加了 `mp_detected` / `w2_valid` 列；
原始候选 CSV 保留为 `frames_candidate.csv`。评估脚本：`scripts/eval_h3_audit.py`，
结果 `runs/h3_audit/metrics.json`。

**这是主代理 first-pass，不是双人复标**；profile 帧的 blink/gaze 标为 0.5/LC，
置信度 0.5。下面的数字是“指示性”，不是最终人工研究结论。

### 6.1.1 标签分布

| 维度 | 分布 |
|---|---|
| blink_l/r | 1（闭）17/15；0（开）约 20/22；0.5（半闭/侧脸）其余 |
| gaze_dir | CC 81、LC 60；其余 0（pilot_02 侧脸统一 LC，pilot_03 正面 CC） |
| mouth_viseme | smile ~61、neutral ~41、open ~9、O ~6、其余 0 |
| head | pilot_02 yaw +1/+2 为主；pilot_03 全 0（正面） |

### 6.1.2 Blink（闭眼为正，跳过 0.5）

| 阈值 | W2-L F1 | W2-R F1 | MP-L F1 | MP-R F1 | hybrid-L | hybrid-R |
|---:|---:|---:|---:|---:|---:|---:|
| 0.20 | **0.70** | 0.39 | 0.52 | 0.24 | 0.52 | 0.25 |
| 0.25 | 0.45 | **0.55** | 0.38 | 0.00 | 0.38 | 0.00 |
| 0.50 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

- **没有任何模型在 0.5 阈值下抓到动漫闭眼**；闭眼帧的分数集中在 0.2–0.48。
- 在**校准阈值 0.20** 下，W2 左眼 F1 0.70，优于 MP 的 0.52；右眼 0.39 仍低
  （侧脸/遮挡）。
- hybrid 的 `max(W2, MP)` 并不比 W2 单独好；**H3 blink 建议用 W2 + 每角色阈值
  0.2，而不是 MP 或 max**。距目标 0.9 仍远，需要 E2 的快速 blink 数据/眼专家。

### 6.1.3 Gaze

| 口径 | W2 raw | MP | hybrid |
|---|---:|---:|---:|
| 9 类（3×3）accuracy | 0.546 | **0.560** | 0.553 |
| 3 类（L/C/R）accuracy | **1.000** | **1.000** | **1.000** |

- 3 类全对，因为审计帧主要是“向左/居中”；9 类只有 ~0.55，主要混淆是
  `LC→CC`（W2 38 帧、hybrid 53 帧、MP 32 帧）和垂直方向。
- **不能声称 9 类 gaze ≥0.8**；可以说“粗方向可用，细方向/垂直不可用”。
- MP 与 W2 在 9 类上几乎打平；MP 不是明显更好的 gaze 真值。

### 6.1.4 Mouth viseme（7 类，6 维 argmax；全 <0.2 为 neutral）

| 口径 | W2 raw | MP | hybrid |
|---|---:|---:|---:|
| 7 类 accuracy | 0.043 | 0.397 | **0.404** |
| 非 neutral accuracy | 0.070 | 0.174 | **0.349** |

- W2 raw 完全不可用：94.9% 的 viseme 判成 O（O 维系统性偏高）。
- hybrid（W2 open/smile + MP minor mouth）把非 neutral 准确率从 MP 的 0.174
  提到 **0.349**（2×），但仍远低于 0.85；主要错误是 smile→neutral（32 帧）、
  neutral→U（14 帧，MP 假 U）、smile→open（8 帧）。
- **hybrid 是目前最好的 H3 嘴部标签，但仍需人工修正/更好数据**；W2 的
  frown/O/U/close 不能直接用，MP 的 U/O/close 也有假阳性。

### 6.1.5 头姿

审计的 head 五档主要来自画面/MP，pilot_02 的 yaw 档位与 MP 同源，不能用来
独立评估 MP；pilot_03 全正面，信息量低。头姿结论仍以计划里的
“MP 头姿优于 W2 零样本、W2 需每角色校准”为准，本审计不新增头姿精度数字。

### 6.1.6 结论

1. **H3 blink 是最大失败**：0.5 阈值 F1=0；校准阈值 0.2 下 W2 左眼 0.70，
   仍不到 0.9。必须用快速 blink 数据/眼专家/每角色阈值，不能靠 MP。
2. **H3 gaze 粗方向可用（3 类 1.0），细方向/垂直不可用（9 类 0.55）**；
   MP 与 W2 打平，不能把 MP 当唯一真值。
3. **H3 嘴部 hybrid 比 MP 好 2×（非 neutral 0.349 vs 0.174），但离 0.85 很远**；
   W2 raw 的 O 偏置不可用。下游 W5 的 +0.08 dB 与这个“小幅改善”一致。
4. 需要 **30 帧二次复标** 才能把上面的数字升级为正式结论；当前先作为
   “方向性证据”和“失败分析”。
5. **E2 硬池 ckpt 的 H3 零样本**（`runs/label_regressor_hard/eval/h3/`）：
   blink-L F1@0.20 0.32（W2 0.70）、blink-R 0.60（W2 0.55）；gaze 9 类 0.156
   （W2 0.546，E2 强右偏）；mouth 非 neutral 0.570（最高，但 neutral→O 28 帧）。
   结论：E2 的灰模收益不迁移到 H3 blink/gaze；H3 仍需要动漫眼数据/每角色校准。

## 7. 主代理下一步

1. **30 帧复标**：隔 ≥24 h，固定抽 30 帧、打乱顺序、不看第一遍；逐维算
   agreement。目标每维 ≥0.8；低于 0.8 的维度不进入最终结论，或合并类别
   （如 blink open/closed 二分类、gaze 3×3）。
2. **若继续 H3**：优先做“W2 blink + 每角色阈值 0.2”和“W2 open/smile + 零 minor
   mouth”的干净 hybrid；当前 hybrid 的 MP U/O/close 有假阳性。
3. **若继续灰模**：E2 快速 blink 数据是最有希望把 blink F1 从 0.7 推向 0.9 的
   方向；E1 的分类头若只提升分类指标不降 RMS，则保留校准 + 事件指标。
4. **报告口径**：raw W2、校准后 W2、MP、hybrid 四组；同时报“覆盖率/无法判定帧”，
   不要把 `mp*` 帧算进 blink/gaze 分母。

---

## 8. 复现与限制

```bash
.venv/Scripts/python.exe scripts/h3_audit.py
# 只重算 CSV/统计/README，不重绘 sheet：
.venv/Scripts/python.exe scripts/h3_audit.py --skip-sheets
# 只重算候选统计：
.venv/Scripts/python.exe scripts/h3_audit.py --stats-only
```

限制：

- 只有 2 段 pilot、2 个角色、248 帧；180 帧是其中 73%，不是独立测试集。
- W2 是 raw 预测，未做 C0 校准；校准可能改变嘴部/O 的偏差，需在最终报告里
  同时给 raw 和 calibrated。
- MP、W2、landmark 共享失败模式（侧脸、闭眼、刘海），不能互相验证。
- contact sheet 的 face 是 220 px，eye/mouth zoom 是 170×90；虹膜细节仍有限，
  极端 gaze 建议回看原视频。
- 候选统计的“一致率”不是准确率；所有结论以人工 `human_*` 为准。

---

## 9. 异常与备注

- pilot_02 的 W2 检测 90/124，MP labels 92/124，landmarks 90/124；三个数字不同，
  `frames.csv` 的 `notes` 分别记录 `mp_detected` 与 `lm_ok`。
- pilot_03 f11–13 等帧 MP 检测到脸但 478 landmarks 缺失；sheet 的 eye/mouth zoom
  用 face box 比例回退，已标 `lm_ok=0`。
- pilot_02 的 profile 帧（f16–33 等）W2/MP 都可能丢脸；face crop 用固定大 crop，
  保证能看到整个头，但 eye zoom 可能包含头发/侧脸，判读时以 face crop 为主。
- `first_pass.csv` 只覆盖 sheet_03，mouth 分布偏 smile；不要把它当成 180 帧的
  分层统计。
- 本报告所有 MP/W2 数值来自已有 npz，未重新跑模型；零 API、零训练。
