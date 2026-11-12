# B2 四段教师批量与 H3 配对长度试验（2026-11-12）

本文件记录 W1 的 B2 批量教师试验：4 段 1 秒灰模驱动 → 5 秒 H3 Ref2VA 输出、
3 个配对长度受控试验、逐项 QA 数字与 G3 建议。所有数字由
`tools/runninghub/b2_qa.py` 从 mp4 重新计算，原始曲线在
`data/teacher/b2/qa/qa_summary.json`。

## 0. 结论

- 4 段均生成成功：124 帧 / 512×512 / 24 fps，H3 任务全部一次通过，无重试。
- **灰模泄漏只出现在相机与环绕段**：`b2_camera` 帧 0–47、`b2_orbit` 帧 0–34
  的面部近灰比例 > 0.25；转头/表情段为 0。
- **运动跟随只在前 1 秒成立**：转头、表情、相机三段把 1 秒驱动铺到 5 秒后，
  后 4 秒与驱动的整段相关降到 r≈0.03；后 4 秒仍有自发 idle 运动，但不是驱动动作。
- **H3 明显压低头部偏航**：同一鼻尖模板跟踪下，灰模驱动行程 86 px，5 秒转头输出
  只有 17 px；视觉上仍接近正脸，没有真正的 27° 侧脸。
- **表情段有构图/色彩漂移**：与 B1 的 face HSV 直方图相关只有 0.35（转头/相机/环绕
  在 0.75–0.86），背景与转头段 SSIM 0.565。
- **配对长度答案**：H3 的对齐窗口约 1 秒，不随参考长度或输出长度扩展；5 秒肤色
  代理参考不会被抄，但也只跟随第 1 个动作周期。
- **G3 建议：FAIL（当前批次），需补测后再评。** 不建议用当前 4 段直接进入 B4 的
  25–30 段批量。详见第 5 节。

## 1. 配方与驱动

### 1.1 驱动（均为 24 帧 / 24 fps / 512×512 / `b1_closeup`）

| 驱动 | 动作 | 峰值 | 输出 |
|---|---|---|---|
| `b2_head_turn` | 中立→右转→回正→左转→回正，带少量 pitch | yaw +0.90 @f6，−0.50 @f18；pitch +0.12 | 24 帧 + `b2_head_turn_1s.mp4` |
| `b2_expression` | 眨眼 + 挑眉 + 张嘴；微笑；O→U→抿嘴，3 个强节拍 | blink 1.0 @f3–4；smile 0.95 @f12–15；O 0.9 @f17–19；U 0.9 @f21–22；press 0.85 @f23 | 24 帧 + `b2_expression_1s.mp4` |
| `b2_camera` | cam_orbit_x 0→+0.8→0，cam_orbit_y 0→+0.5→0，distance +0.5→0；头/表情中立 | 峰值约 f10–18 | 24 帧 + `b2_camera_1s.mp4` |
| `b2_orbit` | 中立姿态 360°，24 帧 × 15°，背景隐藏 | az 0…345° | 24 views + `b2_orbit_1s.mp4` |

- 三个运动驱动的第 0 帧完全相同（SHA256 前缀 `f1348972e90079cf`，512×512），
  已确认 `motion[0]` 全零；orbit 第 0 帧为正面中立视角。
- 驱动 plan 与 motion 在 `data/teacher/b2/drivers/<name>/plan.json`、
  `motion.npz`；渲染帧在 `frames/`（orbit 为 `views/`）。
- `blender/render_orbit.py` 新增 `--framing`（默认 None，不改变原有行为）。
  orbit 驱动用 `--framing b1_closeup --resolution 512 --azimuths 24
  --elevations 0`，背景隐藏。
- `blender/render_clip_skinproxy.py`（试验 c 用）：只把 `NRU_Skin` 换成暖肤色，
  保留眼睛（`Human.low-poly`）、眉毛、牙齿、舌头、口腔；不加头发/服装。

### 1.2 H3

- 身份图：`data/teacher/b1/final/mingyue_b1_final.png`（B1 定稿）。
- 默认 prompt 未改；`length=124`、`steps=4`、`width=height=512`、
  `ref_image_size=max`、`seed=42`；参考视频为 1 秒 24 fps 灰模 mp4。
- 串行执行，8 次调用全部首次成功；每次 `points before` 与 `chargedPoint`
  见 `data/teacher/b2/h3_batch_ledger.json` 和各 `run_attempt1.log`。

## 2. 四段结果

| 段 | 帧/分辨率 | chargedPoint | 近灰帧（face_gray>0.25） | 最可疑帧 | 运动跟随 | 身份（face hist vs B1，f96） | 判定 |
|---|---|---:|---|---|---|---|---|
| `b2_head_turn` | 124 / 512² | 16.83 | 0 | f12，0.010 | 鼻尖 r=0.96 @lag+5；幅度 17 px vs 驱动 86 px | 0.857 | 跟随但幅度严重不足，无真正侧脸 |
| `b2_expression` | 124 / 512² | 8.84 | 0 | f42，0.003 | 嘴 r=0.82 @lag+8；眨眼峰值 f3 vs 输出眼裂最小 f19 | 0.354 | 时间/口型/构图均不稳 |
| `b2_camera` | 124 / 512² | 9.01 | **48（f0–47）** | f0，0.765 | 前 1 秒 camx vs 鼻尖 r=0.80 lag0 / 0.97 lag2；f48 后静止 | 0.846（f96） | 前 2 秒灰模，整段不可用 |
| `b2_orbit` | 124 / 512² | 8.84 | **35（f0–34）** | f8，1.000 | f35 后基本正面，未继续环绕 | 0.747（f96） | 灰模 + 环绕失败 |

补充：

- 四段第 0 帧/第 96 帧的背景与身份矩阵见 4.3/4.4。
- contact sheet（每段 12 帧）：
  `data/teacher/b2/runs/<name>/contact_sheet.png`。

## 3. 受控试验（配对长度 + 补充诊断）

| 试验 | 参考 | 请求 length | 实际输出 | 全片是否溟月 | 跟随 | chargedPoint |
|---|---|---|---:|---|---|---:|
| `length24` | 1 s 灰模 | 24 | **39 帧 / 1.625 s** | 是（gray max 0.008） | 鼻尖 r=0.949 @lag0，幅度 31 px | 9.69 |
| `ref2s` | 2 s 灰模（48 帧，重渲染转头） | 48 | **56 帧 / 2.333 s** | 是（gray max 0.004） | 第 1 周期 r=0.989 @lag6；第 2 周期 r=0.793 @lag3；幅度 23/20 px | 6.29 |
| `ref5s_proxy` | 5 s 肤色代理（120 帧，5 个转头周期） | 124 | 124 帧 / 5.167 s | 是（gray max 0.010） | 仅第 1 周期 r=0.924 lag0，幅度 26 px；后续周期 lag0 r=−0.07/−0.80/−0.85/−0.77，幅度 21/17/6/2 px；眼睛长期闭合（26 帧 eye_blue<0.15，均值 0.225 vs 其他试验 0.30–0.33） | 9.86 |
| `camera_proxy`（补充诊断） | 1 s 肤色代理相机驱动 | 124 | 124 帧 / 5.167 s | 是（gray max 0.011） | 无灰模；相机 camx vs 鼻尖 r=0.758 lag0 / 0.953 lag2；后续窗口迅速衰减 | 8.16 |

### 3.1 配对长度结论（回答计划 3.1）

1. **`length=24` 可用，但不是“1 秒输出”**：实际 39 帧 / 1.625 s，全片溟月，
   前 24 帧与驱动对齐（r=0.949，lag0）。成本 9.69，与 5 秒输出（8.84–9.01）
   基本持平甚至更高，**没有成本优势**。
2. **2 秒参考可得到约 2 秒对齐窗口**：输出 56 帧，两个转头周期都能跟上
   （第 1 周期 r=0.989 @lag6，第 2 周期 r=0.793 @lag3），成本 6.29，是本次
   单位对齐时长最便宜的方案；但输出不是精确 48 帧，且第 2 周期已衰减。
3. **5 秒肤色代理不会被抄，但不会带来 5 秒跟随**：全片溟月、无灰模
   （hair_blue 均值 0.702；代理驱动本身 hair_blue=0、hair_skin≈0.50），
   但只有第 1 个周期跟随；第 2 周期起幅度从 26→21→17→6→2 px 衰减。
   同时出现明显表情错误：眼睛在 f11–67 长期闭合（26 帧 eye_blue<0.15），
   不能当作可用的表情数据。
4. **H3 的对齐窗口约 1 秒，参考长度/输出长度都不能扩展它。** 5 秒输出中第 1 秒
   与驱动相关，后 4 秒是自由 idle；整段把 1 秒驱动平铺后与输出的相关仅
   r=0.03（转头/表情/相机三段均如此）。
5. **B4 建议**：
   - 质量优先：1 秒参考 → 5 秒输出，只取 **输出帧 5–28**（补偿 5 帧延迟）作为
     24 帧配对；成本 8.84–16.83/段。
   - 成本优先：2 秒参考 → 2 秒输出（56 帧），取帧 6–29 与 30–53 作为 48 帧配对；
     成本 6.29/段；第 2 周期质量略低。
   - 相机/环绕必须先把驱动**上色**（肤色代理）再送 H3；`camera_proxy` 已证明
     可消除灰模抄袭，但环绕的肤色代理仍需补测。
   - 延迟补偿：1 秒/2 秒参考的输出相对驱动滞后约 4–8 帧，配对时必须裁掉头部。

## 4. QA 数字

### 4.1 灰模泄漏（逐帧 HSV，face box x170–342 / y150–325）

判定：face 区域内 `S<0.05 且 V>0.25` 的像素占比 >0.25 记为近灰帧。
溟月正常帧该比例约 0.001–0.01；灰模/半灰帧 0.75–1.00，分离清楚。

| 段 | mean | max | 最可疑帧 | 近灰帧数 | 近灰区间 | face 饱和度均值 | 饱和度最低 |
|---|---:|---:|---|---:|---|---:|---|
| `b2_head_turn` | 0.0031 | 0.010 | f12 | 0 | — | 0.529 | 0.509 @f101 |
| `b2_expression` | 0.0011 | 0.003 | f42 | 0 | — | 0.650 | 0.622 @f19 |
| `b2_camera` | 0.2861 | 0.765 | **f0** | **48** | **0–47** | 0.399 | 0.166 @f47 |
| `b2_orbit` | 0.2773 | 1.000 | **f8** | **35** | **0–34** | 0.356 | 0.013 @f8 |

- `b2_camera` f0–47：灰色房间 + 蓝色头发/灰色皮肤的混合体；f48 硬切回溟月。
- `b2_orbit` f0–34：几乎纯灰模；f35 起淡入溟月，f88–102 才淡入深海背景。
- 试验段均无近灰帧：length24 0、ref2s 0、ref5s_proxy 0、camera_proxy 0。

### 4.2 闪烁（相邻帧差分的高频能量，Laplacian 均值，0–1 灰度）

| 段 | 均值 | 最大 | 最大帧 |
|---|---:|---:|---:|
| `b2_head_turn` | 0.02101 | 0.03553 | f18 |
| `b2_expression` | 0.02850 | 0.05077 | f40 |
| `b2_camera` | 0.01448 | 0.04378 | **f48**（灰模→溟月硬切） |
| `b2_orbit` | 0.01560 | 0.03216 | f86（背景切换附近） |

表情段整体最高（0.0285），与其持续口型/眉眼运动一致；相机/环绕的最大值出现在
外观切换帧，属于可见的硬切/闪跳，而不是普通高频噪声。

### 4.3 背景一致性（3 条边框带：上 64、左 64、右 64）

顺序：head_turn / expression / camera / orbit。帧 0（计划要求的“中立帧”）：

SSIM：

| | head | expr | cam | orbit |
|---|---:|---:|---:|---:|
| head | 1.000 | 0.588 | 0.308 | 0.362 |
| expr | 0.588 | 1.000 | 0.149 | 0.173 |
| cam | 0.308 | 0.149 | 1.000 | 0.869 |
| orbit | 0.362 | 0.173 | 0.869 | 1.000 |

PSNR (dB)：

| | head | expr | cam | orbit |
|---|---:|---:|---:|---:|
| head | 99.0 | 21.2 | 9.8 | 11.2 |
| expr | 21.2 | 99.0 | 9.1 | 10.2 |
| cam | 9.8 | 9.1 | 99.0 | 21.3 |
| orbit | 11.2 | 10.2 | 21.3 | 99.0 |

补充帧 96（泄漏结束后，四段都已是溟月）：

SSIM：

| | head | expr | cam | orbit |
|---|---:|---:|---:|---:|
| head | 1.000 | 0.565 | 0.868 | 0.506 |
| expr | 0.565 | 1.000 | 0.627 | 0.278 |
| cam | 0.868 | 0.627 | 1.000 | 0.510 |
| orbit | 0.506 | 0.278 | 0.510 | 1.000 |

PSNR (dB)：head–cam 28.0，head–expr 20.6，head–orbit 17.3，
expr–cam 21.6，expr–orbit 15.2，cam–orbit 17.3。

结论：只有 head–camera 在泄漏后达到 0.868 / 28.0 dB；expression 与 orbit 的
背景仍明显不一致，四段背景一致性不通过。

### 4.4 身份一致性（face box HSV 3D 直方图相关；face SSIM 作补充）

帧 96（泄漏结束后）：

| | head | expr | cam | orbit |
|---|---:|---:|---:|---:|
| head | 1.000 | 0.477 | 0.990 | 0.961 |
| expr | 0.477 | 1.000 | 0.520 | 0.464 |
| cam | 0.990 | 0.520 | 1.000 | 0.971 |
| orbit | 0.961 | 0.464 | 0.971 | 1.000 |

帧 0（含泄漏，供对照）：head–expr 0.502；head–cam 0.073；head–orbit 0.003；
cam–orbit 0.866（两者都是灰模/灰房间）。

与 B1 定稿的 face hist 相关（f0 / f60 / f96）：

| 段 | f0 | f60 | f96 |
|---|---:|---:|---:|
| head | 0.879 | 0.860 | 0.857 |
| expr | 0.325 | 0.409 | 0.354 |
| cam | 0.040 | 0.863 | 0.846 |
| orbit | 0.002 | 0.755 | 0.747 |

- 泄漏结束后，head/camera/orbit 三段身份高度一致（0.961–0.990）；expression
  是唯一持续偏离的段（0.46–0.52），对应其更饱和、更近的构图。
- face SSIM 数值普遍偏低（0.23–0.65），对几像素的构图/表情差异极敏感，
  仅作补充，不作为身份判据；直方图相关更能区分“同一角色、不同色调”。

### 4.5 动作跟随

| 段 | 主指标 | 结果 |
|---|---|---|
| `b2_head_turn` | 驱动 yaw vs 鼻尖 x | r=0.962 @lag+5（lag0 0.312）；鼻尖行程 17 px vs 驱动 86 px |
| `b2_head_turn` | 1 秒驱动平铺到 124 帧 | 全段 r=0.030；第 1 个 24 帧 0.312；最后 24 帧 −0.379 |
| `b2_expression` | blink（驱动峰值 f3） vs 眼裂 | 输出眼裂最小 f19（滞后约 16 帧）；blink 与 eye_blue 的 r=+0.45 @lag3（方向不符） |
| `b2_expression` | mouth_open vs 嘴部暗区 | r=0.819 @lag+8；暗区峰值 f14 vs 驱动 f5–8 |
| `b2_camera` | cam_orbit_x vs 鼻尖 x（前 24 帧） | r=0.802 lag0 / 0.967 lag2 |
| `b2_camera` | 1 秒驱动平铺到 124 帧 | 全段 r=0.033；第 1 个 24 帧 0.802；最后 24 帧 −0.211 |
| `b2_orbit` | 视觉/相位 | f0–34 灰模在转；f35 后基本正面，未继续 360°；无可靠数值跟随 |

注意：鼻尖模板在灰模大角度、或溟月与灰模外观切换时会跳到别的特征；因此
17 px vs 86 px 只作为“输出偏航明显小于驱动”的下界证据，绝对值不应过度解读。
主代理用 YuNet 鼻-眼偏移独立复核，也得到“输出仍接近正脸”的结论
（`docs/results/g3_review.md`）。

### 4.6 5 秒输出中第 1 秒 vs 后续 4 秒

每秒窗口的相邻帧平均绝对差（MAD，0–1 灰度；前 5 个完整 24 帧窗口）：

| 段 | 0–1 s | 1–2 s | 2–3 s | 3–4 s | 4–5 s |
|---|---:|---:|---:|---:|---:|
| head | 0.0121 | 0.0128 | 0.0096 | 0.0100 | 0.0089 |
| expr | 0.0171 | 0.0215 | 0.0187 | 0.0141 | 0.0128 |
| cam | 0.0140 | 0.0156 | 0.0102 | 0.0103 | 0.0069 |
| orbit | 0.0223 | 0.0121 | 0.0136 | 0.0127 | 0.0090 |

转头段鼻尖每秒平均 |位移|（px/帧）：4.67 → 2.42 → 1.71 → 1.08 → 1.38。
第 1 秒最大，之后降到 1/2–1/4；但并没有归零，说明 H3 在后 4 秒仍在自发 idle，
只是不再跟随驱动。表情段 MAD 后 4 秒仍高，是因为它在自发做表情，不是驱动锁定。

**结论：H3 只在前约 1 秒跟随驱动；后 4 秒是自由续写。** “后 4 秒运动幅度小”
不是可靠判据，真正判据是整段与驱动的相关 r≈0.03。

## 5. G3 建议

**FAIL（当前 4 段不可直接进入 B4），需补测后再评。** 依据：

1. **灰模泄漏**：camera f0–47（48 帧，max 0.765）、orbit f0–34（35 帧，max 1.000），
   且 f48/f35 有硬切；这是致命的身份/背景错误。
2. **头部偏航不足**：转头段有水平位移和相位相关，但没有真正的 27° 侧脸；
   鼻尖行程仅为驱动的约 20%，主代理 YuNet 复核同样判“接近正脸”。
3. **时间不对齐**：转头/相机滞后约 2–5 帧，表情嘴部滞后约 8 帧、眨眼约 16 帧；
   1 秒动作被摊到 5 秒，不能逐帧配对。
4. **背景/构图不一致**：泄漏后只有 head–camera 达 0.868/28 dB；expression 与
   orbit 的背景 SSIM 只有 0.278–0.565，expression 的 face 直方图与 B1 仅 0.35。
5. **环绕失败**：f35 后输出基本正面，没有继续 360°；背景到 f88–102 才淡入深海。

可用的部分（不应丢弃）：

- head/expression 两段无灰模；head/camera/orbit 在泄漏后的身份直方图相关
  0.961–0.990，说明“正面溟月外观”本身是稳定的。
- `camera_proxy` 证明：把驱动上成肤色后，H3 不再抄灰模，且相机运动在前 1 秒
  仍能跟随（r=0.758 lag0 / 0.953 lag2）。这给出一个低成本的相机段修复方向。
- `ref2s` 证明 2 秒参考可得到约 2 秒对齐窗口，单位成本低于 5 秒输出。

建议的补测（按优先级）：

1. **camera/orbit 肤色代理重跑**：camera 已证无泄漏；orbit 需用肤色代理 + 非灰
   背景再跑 1 条，确认是否仍抄灰模、是否恢复环绕。预计 8–10 积分/条。
2. **延迟补偿配对**：1 秒参考取输出帧 5–28；2 秒参考取 6–29 / 30–53。先在
   `proto_1s` 上验证中间教师能否过拟合这 24 帧。
3. **表情节拍放慢/加大**：当前 24 帧内 3 个强节拍对 H3 太快；改为 2 个节拍、
   每拍 8–10 帧，复测嘴部/眨眼时序。
4. **环绕降级**：若 orbit 代理仍失败，第一代按 `g3_review.md` 的选项 A/C，
   用静态关键姿态 + 正面 H3 数据，不做完整 360°。

## 6. 成本

| 项 | 任务 | chargedPoint |
|---|---|---:|
| B2 四段 | head_turn | 16.83 |
| | expression | 8.84 |
| | camera | 9.01 |
| | orbit | 8.84 |
| **四段小计** | | **43.52** |
| 受控试验 | length24 | 9.69 |
| | ref2s | 6.29 |
| | ref5s_proxy | 9.86 |
| | camera_proxy（补充） | 8.16 |
| **试验小计** | | **34.00** |
| **合计** | | **77.52** |

- 全部为 `task.json` 的 `usage.chargedPoint`；无失败扣费，无重试。
- 账户余额从 6437.29 降到 6218.11，差额 219.18 包含其他会话的并发消耗；
  本工作流只计 77.52，不能把余额差当作本工作流成本。
- `b2_head_turn` 16.83 偏高（生成 101 s，其余 53 s），属于成功调用；未超过
  预算，也未触发“单次失败 >15 停止”规则。

## 7. 复现命令

```bash
# 1) 4 段驱动（24 帧 / 512 / b1_closeup）
.venv/Scripts/python.exe tools/runninghub/b2_drivers.py

# 2) 试验驱动（2 s 转头、5 s 肤色代理、相机肤色代理）
.venv/Scripts/python.exe tools/runninghub/b2_test_drivers.py

# 3) H3（串行；每次打印 points before，读 task.json 的 chargedPoint）
.venv/Scripts/python.exe tools/runninghub/b2_h3_batch.py --stage runs
.venv/Scripts/python.exe tools/runninghub/b2_h3_batch.py --stage tests

# 4) QA（contact sheet + 全部数字）
.venv/Scripts/python.exe tools/runninghub/b2_qa.py
```

单段驱动渲染与 orbit 的关键参数：

```bash
"D:/Tools/blender-4.5.16-windows-x64/blender.exe" -b assets/grey_model_fast.blend \
  -P scripts/render_clip_fast.py -- \
  --motion-npz data/teacher/b2/drivers/b2_head_turn/motion.npz \
  --out-dir data/teacher/b2/drivers/b2_head_turn \
  --resolution 512 --framing b1_closeup --samples 8 --start 0 --end 23

"D:/Tools/blender-4.5.16-windows-x64/blender.exe" -b assets/grey_model.blend \
  -P blender/render_orbit.py -- \
  --out data/teacher/b2/drivers/b2_orbit --resolution 512 --samples 16 \
  --azimuths 24 --elevations 0 --framing b1_closeup
```

## 8. 产物清单

| 路径 | 内容 |
|---|---|
| `data/teacher/b2/drivers/` | 4 段驱动 + 2 s/5 s/相机代理试验驱动，plan/motion/frames/meta |
| `data/teacher/b2/runs/<name>/` | H3 输出 mp4、task.json、run log、contact_sheet.png |
| `data/teacher/b2/tests/<name>/` | 本工作流 4 个试验输出 + contact_sheet.png |
| `data/teacher/b2/qa/` | `qa_summary.json`、背景/身份 CSV 矩阵 |
| `data/teacher/b2/h3_batch_ledger.json` | 全部 H3 调用的 chargedPoint/积分明细 |
| `tools/runninghub/b2_drivers.py` | 4 段驱动生成 + Blender + ffmpeg |
| `tools/runninghub/b2_test_drivers.py` | 2 s / 5 s / 相机代理试验驱动 |
| `tools/runninghub/b2_h3_batch.py` | 串行 H3 批处理、重试、预算守卫、ledger |
| `tools/runninghub/b2_qa.py` | contact sheet + 灰模/背景/身份/运动/闪烁/时长 QA |
| `blender/render_clip_skinproxy.py` | 肤色代理渲染（只改 NRU_Skin） |
| `blender/render_orbit.py` | 新增 `--framing`；默认行为不变 |
