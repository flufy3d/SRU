# B2-free：H3 自由表演 pilot（2026-11-12）

> 路线：**不输入 ref_video**，H3 只吃一张角色参考图 + 文本表演脚本，
> 固定相机自由生成 10~15 秒，再从视频反推 18D 标签。
> 本文件记录第一波 pilot：1 条 10 秒 + 1 条 5 秒转头 + 1 条 5 秒链式表情，
> 以及 5 秒片段的拼接验证。

## 0. 结论（先看这里）

| 问题 | 结论 |
|---|---|
| H3 能否直接生成 10 秒？ | **能**。请求 `length=248`，实际输出 **260 帧 / 10.83 s / 512×512 / 24 fps**，1 次成功，扣费 **16.49**。 |
| 10 秒“全表演脚本”是否可用？ | **只能算半可用**。身份/背景/表情都在，但相机从第 3 秒开始明显推近（人脸尺度约 **1.94×**），头部偏航只有 **约 ±8°**，没有侧脸。 |
| 文本 prompt 能否让头转起来？ | **能，但必须短而专注**。5 秒纯转头脚本得到 **左右各约 35~45° 的 3/4 侧脸**（MediaPipe 检测 ±25°，校正 ±30°；脸宽投影 35~41°；目视约 40~45°）。 |
| 固定相机能否做到？ | **能**。5 秒片段背景 SSIM 0.89~0.90，最大位移 **0.3~0.4 px**；关键是 prompt 写明“三脚架锁定、不推近/拉远/变焦”，且不要塞 10 秒密集节拍。 |
| 身份/背景/闪烁/灰模 | 5 秒片段全部通过：同脸同服装同房间，无灰模帧，闪烁与 B2 通过段同级。 |
| 拼接是否可行？ | **可行**。用上一段末帧作下一段参考图，链式段身份直方图 **0.978**；边界帧完全重复（SSIM 1.0），拼接时**丢掉后段第 0 帧**即可。 |
| 成本 | 三条合计 **35.02 积分**（预算 50），余额 6218.11 → 6183.09，差额与 chargedPoint 完全一致。 |
| 是否建议扩到 2~3 段？ | **建议**，但用 **2~3 条 124 帧（5 秒）专注脚本**，不要再用一条 248 帧密集脚本。 |

一句话：**H3 自由表演可以提供侧脸，但前提是把“转头”单独做成 5 秒段；10 秒密集脚本会把转头稀释成 ±8°，并触发相机推近。**

## 1. 代码与 workflow 改动

新增 `tools/runninghub/h3_freeform.py`；`h3_video.py` **未改**，默认灰模驱动行为保持原样。

workflow 仍基于 `tools/runninghub/h3_ref2va_api.json`，改动：

| 项 | 改动 |
|---|---|
| `ref_images` | 只保留 `ref_images.ref_image_0` → `LoadImage`（节点 11） |
| 额外参考图 | 删除节点 24/25，以及 `ref_image_1/ref_image_2` 连接 |
| `ref_videos` | **不添加**任何 `LoadVideo` / `GetVideoComponents`；节点 30/31 不存在 |
| 低显存包装 | 默认删除 `MiniMaxLowVRAMAttention`(26) / `MiniMaxChunkFeedForward`(28)，模型直接 `1 → 5 → 8 → 15/16` |
| 模型 | UNET `minimax_h3_ref2va_pruned_int8_convrot`；LoRA `...turbo_4step_v1.0...`；CLIP `qwen3vl_32b_minimax_h3_nvfp4_awq`；video VAE fp16；audio VAE fp32 |
| 输出 | `width=512`、`height=512`、`length=248` 或 `124`、`steps=4`、`ref_image_size=max`、`fps=24` |
| 音频 | 保留 audio VAE / `CreateVideo`；mp4 带 H3 原生音频（本报告不评价音频） |
| 节点数 | 17（dry-run 审计：`ref_images=["ref_images.ref_image_0"]`，`ref_videos=[]`） |

新增 CLI：

```bash
# 一条 10 秒 pilot
.venv/Scripts/python.exe tools/runninghub/h3_freeform.py --name pilot_01 --length 248

# 5 秒专注脚本：full / face / turn / pitch
.venv/Scripts/python.exe tools/runninghub/h3_freeform.py \
  --name pilot_02_turn --length 124 --script turn --seed 43

# 用上一段末帧作下一段参考图
.venv/Scripts/python.exe tools/runninghub/h3_freeform.py \
  --name pilot_03_face_chain --length 124 --script face --seed 44 \
  --image-from-last-frame data/teacher/b2free/pilot/pilot_02_turn/pilot_02_turn_0.mp4

# 只跑本地 QA，不调 API
.venv/Scripts/python.exe tools/runninghub/h3_freeform.py \
  --qa-only <video.mp4> --name <name> --out-dir <dir>
```

其他参数：`--prompt`（整体覆盖）、`--dry-run`（不上传/不提交）、`--no-qa`、
`--low-vram`、`--max-charge 50`、`--unexpected-charge 20`。

每次成功会写：

- `<out>/<name>_0.mp4`
- `<out>/task.json`：task id、prompt、image、length、fps、points_before/after、`charged_point`、`usage`、原始返回
- `<out>/workflow.json`：实际提交的 workflow
- `<out>/qa.json`、`<out>/contact_sheet.png`、`<out>/face_labels.json`
- `data/teacher/b2free/ledger.jsonl`：一行一条成本记录

## 2. 表演脚本 prompt

### 2.1 全表演（pilot_01 实际使用，v1 相机措辞）

```text
同一角色溟月，同一 3D CG 风格、同一服装/头饰/鲸鳍耳、同一深海观测室背景。
固定相机，不移动、不切换镜头、不剪辑。
表演：眨眼、微笑、张嘴、O 型嘴、U 型嘴、挑眉、皱眉、向左转头约 30 度、
向右转头约 30 度、抬头/低头、回到中立。
动作自然连续，身份稳定，无文字/水印/多余人物。
保持 <Picture 1> 的近景构图与头肩比例；512×512，24fps。
```

### 2.2 相机锁定（pilot_02/03 起使用的 v2 前缀）

pilot_01 证明单写“固定相机，不移动”不够，H3 仍会推近。之后所有脚本默认改成：

```text
同一角色溟月，同一 3D CG 风格、同一服装/头饰/鲸鳍耳、同一深海观测室背景。
固定相机，三脚架完全锁定：不移动、不推近、不拉远、不变焦、不摇摄、
不切换镜头、不剪辑；人物在画面中的大小和构图从头到尾保持不变。
```

### 2.3 专注脚本

| `--script` | 表演节拍 | 用途 |
|---|---|---|
| `full` | 眨眼、微笑、张嘴、O/U、挑眉、皱眉、左右转头 30°、抬头/低头、回中立 | 10 秒全表演；实测会稀释转头并推近 |
| `face` | 眨眼两次、微笑、张嘴、O、U、抿嘴、挑眉、皱眉、回中立；头基本正对 | 5 秒表情段 |
| `turn` | 正脸 → 左转约 30° 停留 → 回正 → 右转约 30° 停留 → 回正；强调侧脸轮廓、脖子转动、肩不动 | **侧脸关键段** |
| `pitch` | 抬头 20°、低头 20°、左右轻侧头、回中立 | 备用第三段 |

## 3. length 试验与成本

| 测试 | task id | 请求 length | 实际帧 | 时长 | 脚本 | chargedPoint | 结果 |
|---|---|---:|---:|---:|---|---:|---|
| pilot_01 | `2120932856687841282` | 248 | **260** | 10.83 s | full（v1 相机） | **16.49** | 成功；身份/表情好，但推近 + 偏航弱 |
| pilot_02_turn | `2120933680663056386` | 124 | **124** | 5.17 s | turn（v2 相机） | **5.61** | 成功；固定相机 + 左右侧脸 |
| pilot_03_face_chain | `2120934014328332290` | 124 | **124** | 5.17 s | face（v2 相机），参考图=前段末帧 | **12.92** | 成功；链式身份稳定 |
| **合计** | | | | | | **35.02** | 预算 50 内 |

- 余额 `6218.11 → 6183.09`，差额 **35.02**，与三次 `usage.chargedPoint` 之和完全一致；
  本会话没有并发消耗。
- H3 会把 `length=248` 补到 **260 帧**（4 的倍数/时间对齐），`124` 保持 124。
- **最小可用长度：124 帧（5.17 s）**。248 能生成，但 10 秒密集脚本的可控性明显变差；
  推荐 2~3 段 124。
- 同长度 124 的扣费差异较大（5.61 vs 12.92），是实例/排队波动；以 `task.json` 的
  `charged_point` 为准，不能用余额差估算单条成本。
- 三次都远低于“单次意外扣费 >20 立即停止”的阈值；pilot_01 的 16.49 属于 10 秒成功调用，
  不是失败扣费。

## 4. QA 数字

固定区域（512 坐标）：face `(170,342,150,325)`、hair `(140,372,55,180)`；
背景为三条边带（上/左/右）。`face_hist_corr_b1` 是脸区 HSV 直方图与 B1 定稿的相关，
**对构图/推近敏感**；`face_hist_corr_frame0` 是段内自一致，用来判断有没有换人/漂移。

| 指标 | pilot_01 (10 s full) | pilot_02 (5 s turn) | pilot_03 (5 s face, chained) | stitched (247 f) |
|---|---:|---:|---:|---:|
| 帧数 | 260 | 124 | 124 | 247 |
| 时长 | 10.83 s | 5.17 s | 5.17 s | 10.29 s |
| 分辨率 / fps | 512×512 / 24 | 512×512 / 24 | 512×512 / 24 | 512×512 / 24 |
| face hist vs B1 | 0.310 | 0.867 | 0.817 | 0.839 |
| face hist vs frame0 | 0.851 | **0.975** | **0.982** | **0.974** |
| hair hist vs frame0 | 0.734 | 0.964 | 0.987 | 0.958 |
| 背景 SSIM vs f0（mean / min） | 0.484 / 0.234 | **0.889 / 0.855** | **0.902 / 0.886** | **0.872 / 0.844** |
| 背景最大位移（px） | **141.2 / 31.4** | **0.3 / 0.0** | **0.3 / 0.0** | **0.4 / 0.0** |
| flicker MAD mean / max | 0.0272 / 0.0647 | 0.0188 / 0.0452 | 0.0163 / 0.0450 | 0.0175 / 0.0450 |
| flicker Laplacian mean / max | 0.0365 / 0.0574 | 0.0278 / 0.0469 | 0.0239 / 0.0429 | 0.0257 / 0.0470 |
| 近灰最大比例 / >0.25 帧数 | 0.132 / 0 | 0.011 / 0 | 0.007 / 0 | 0.012 / 0 |
| MediaPipe 偏航 min..max（raw） | −4.6..8.0° | −25.0..25.3° | −3.6..3.6° | −26.1..36.5° |
| 偏航 ptp（raw / ×1.18 校正） | 12.7° / 15.0° | 50.3° / **59.4°** | 7.1° / 8.4° | 62.6° / **73.8°** |
| MediaPipe 检出率 | 100% | 72.6% | 96.8% | 85.8% |

B2 参考（同口径）：`b2_head_turn` flicker mean/max 0.0210/0.0355，`b2_expression`
0.0285/0.0508。三条新片的 flicker 都落在 B2 通过段范围内或更低。

### 4.1 身份

- 目视：四条视频都是同一张溟月脸、同一深蓝发/鲸鳍耳/白色女仆头饰/蓝宝石领结、
  同一深海观测室；没有换人、换装、换房间。
- 5 秒段段内直方图自一致 **0.975~0.982**，链式段也没有身份漂移。
- pilot_01 的 `face_hist_corr_b1=0.31` **不是换人**：10 秒里人脸尺度从 136 px 放大到
  265 px（约 **1.94×** 推近），固定 face box 里装的内容从“整脸+背景”变成“眼鼻特写”，
  直方图自然掉。段内自一致仍有 0.851；缩小/对齐构图后会回到 0.8 以上。
- pilot_03 生成时的自动 QA 以“上一段末帧”为参考，face hist 为 **0.978**；
  最终 `qa.json` 为了跨片统一改用 B1 作参考，所以显示 0.817。两个数不矛盾：
  前者说明链式保真，后者说明与 B1 的跨渲染一致。

### 4.2 背景与相机

- pilot_01：第 0~2 秒背景 SSIM 0.93→0.73，第 4 秒后掉到 0.48→0.24；
  最大水平位移 141 px，人脸放大 1.94×。**不是固定相机**，是持续推近（dolly-in/zoom）。
  这会让 18D 的 `cam_distance` 无法再置 0，也会破坏“相机固定”的标签假设。
- pilot_02/03：背景 SSIM 0.89/0.90，最大位移 0.3 px，构图从头到尾基本不变。
  v2 的“三脚架完全锁定、不推近/拉远/变焦”是有效的。
- 结论：**固定相机不是 H3 的默认行为，必须用强措辞 + 短片段；10 秒密集脚本会诱发推近。**

### 4.3 闪烁 / 灰模 / 剪辑

- 闪烁：MAD mean 0.016~0.027、Laplacian mean 0.024~0.037；与 B2 的
  head 0.021 / expression 0.029 同级，没有异常高频闪烁。
- 灰模：三条新片近灰最大比例 0.7%~13.2%，但**没有任何帧超过 0.25 阈值**，
  也没有连续近灰区间。13.2% 出现在 pilot_01 的皮肤高光，不是灰模。
  本路线没有 ref_video，H3 没有灰模可抄；实测也没有灰模帧。
- 剪辑：pilot_01 与两条 5 秒段内部无硬切；拼接段边界帧 SSIM=1.0（完全重复），
  去掉后段第 0 帧后过渡正常，无可见跳变。

## 5. 转头 / 侧脸结论（G3b' 核心）

### 5.1 测量方法

用 W1 已下载的 MediaPipe FaceLandmarker（`runs/labels_baseline/model/face_landmarker.task`），
在 `tmp/labels_env` 里逐帧取 facial transformation matrix 的 yaw；这是 QA 辅助，
不是最终 18D 提取器。脚本：`tmp/b2free/mp_face_labels.py`。

标定（灰模已知角度渲染）：

| 灰模渲染 | MediaPipe raw | 校正后（×1.18） |
|---|---:|---:|
| yaw_030 | 25.8° | 30.4° |
| yaw_045 | 37.8° | 44.6° |
| yaw_060 | 50.1° | 59.1° |
| B1 定稿（正脸） | 0.8° | 0.9° |

MediaPipe 在 3D CG 上会低估约 15~20%，所以报告同时给 raw 和 ×1.18。
另外用 YuNet 人脸框宽度做独立估计：正脸宽 `W0`，转头后宽 `W≈W0·cos(yaw)`。

### 5.2 结果

- **pilot_01（10 秒 full）**：yaw **−4.6°..+8.0°**（ptp 12.7°，校正 15.0°），
  100% 检出。目视也基本正脸。**密集 10 秒脚本没有把“左转 30°/右转 30°”执行出来**；
  眨眼、微笑、张嘴、O/U、挑眉、皱眉都出现了，但头只做了轻微摆动。
- **pilot_02_turn（5 秒纯转头）**：MediaPipe 检出 **−25.0°..+25.3°**（ptp 50.3°，
  校正 **−29.5°..+29.8°**），检出率 72.6%——**检不出的 27% 正好集中在最大侧脸**
  （f16–32、f74–84），说明真实角度比检出值更大。
  YuNet 脸宽从 137 px 缩到 104 px（比值 0.76），按 `acos` 估算 **约 40°**。
  目视 f24 / f79：单眼、鼻梁侧面、对侧耳鳍被遮住，是明确的 **3/4 侧脸，约 40~45°**。
  左右两个方向都出现，且相机保持固定。
- **stitched（turn + face，247 帧）**：MediaPipe **−26.1°..+36.5°**（ptp 62.6°，
  校正 **−30.8°..+43.0°**），检出率 85.8%。转头的两个峰值都在前 5 秒。

### 5.3 回答“文本 prompt 是否真的让头转起来、最大约多少度”

- **是，但只在专注的短脚本里。** 10 秒 full 脚本最大约 **8~10°**，没有侧脸；
  5 秒 turn 脚本最大约 **35~45°**（保守下界 30°，目视 40~45°），左右各一次。
- 这不是 90° 纯侧脸；是 3/4 侧脸。对计划里“左右转头约 30°”的要求**已经足够**，
  对“完整侧脸/耳朵全露”的极端角度还不够。
- MediaPipe 在极端侧脸会掉检，所以 raw 25°/36° 是**下界**；建议后续标签反推器
  对 `|yaw|>30°` 的帧单独做人工抽查，不要直接信 MediaPipe。

### 5.4 G3b' 判定

- **偏航/侧脸：PASS（有限角度）**。5 秒 turn 段左右各一次 3/4 侧脸，约 35~45°，
  满足“左右转头约 30°”的需求；不是 90° 纯侧脸。
- **固定相机：5 秒 PASS，10 秒密集脚本 FAIL**。5 秒段 0.3 px 位移；
  10 秒 full 段推近 1.94×、位移 141 px。必须用短片段 + v2 相机锁定。
- **身份/背景/灰模/闪烁：PASS**。5 秒段和拼接段均无换人、无换房间、无灰模、
  闪烁不高于 B2 通过段。
- **结论：可以进入 2~3 段扩展；不要再用一条 248 帧密集 full 脚本作为主数据。**

## 6. 拼接方案

已验证的两段式拼接：

```text
pilot_02_turn (124 f, 5.17 s)  ──last frame──▶  pilot_03_face_chain (124 f, 5.17 s)
        │                                              │
        └────────────── concat ────────────────────────┘
                        │
              pilot_stitched_0.mp4 (248 f, 10.36 s, 含 1 帧重复边界)
                        │  丢弃后段第 0 帧
                        ▼
              pilot_stitched_trimmed_0.mp4 (247 f, 10.29 s)
```

- 后段第 0 帧与上段末帧 **完全相同**（SSIM 1.0，MAD 0），因为 H3 会把参考图重建成首帧。
  直接 concat 会多 1 帧静止；训练/标注时丢后段第 0 帧即可。
- 拼接后身份 face hist vs frame0 **0.974**、背景 SSIM 0.872、最大位移 0.4 px、
  无灰模、flicker 0.0175；边界没有可见硬切。
- 音频是两段原生音频直接拼接，未做响度/连续性处理；训练若不用音频可丢弃。

## 7. 产物路径

| 内容 | 路径 |
|---|---|
| 10 秒 full pilot | `data/teacher/b2free/pilot/pilot_01/pilot_01_0.mp4` |
| 10 秒 contact sheet | `data/teacher/b2free/pilot/pilot_01/contact_sheet.png` |
| 10 秒 QA / task / workflow | `data/teacher/b2free/pilot/pilot_01/{qa.json,task.json,workflow.json}` |
| 5 秒转头 | `data/teacher/b2free/pilot/pilot_02_turn/pilot_02_turn_0.mp4` |
| 转头 contact sheet | `data/teacher/b2free/pilot/pilot_02_turn/contact_sheet.png` |
| 5 秒链式表情 | `data/teacher/b2free/pilot/pilot_03_face_chain/pilot_03_face_chain_0.mp4` |
| 链式参考图 | `data/teacher/b2free/pilot/pilot_03_face_chain/ref_from_last.png` |
| 未裁剪拼接 | `data/teacher/b2free/pilot/stitched_turn_face/pilot_stitched_0.mp4` |
| **裁剪后 10.29 s 拼接** | `data/teacher/b2free/pilot/stitched_turn_face/pilot_stitched_trimmed_0.mp4` |
| 拼接 contact sheet / QA | `data/teacher/b2free/pilot/stitched_turn_face/trimmed/{contact_sheet.png,qa.json}` |
| 成本 ledger | `data/teacher/b2free/ledger.jsonl` |
| 关键帧（10 秒） | `tmp/b2free/pilot01_keyframes.png` |
| 侧脸关键帧 | `tmp/b2free/turn_f024.png`、`tmp/b2free/turn_f079.png` |
| MediaPipe QA 脚本 | `tmp/b2free/mp_face_labels.py` |

## 8. 下一步建议

1. **不要再生成 248 帧密集 full 脚本作为训练主数据。** 它证明了 10 秒长度可行，
   但相机推近 + 转头稀释，不适合“固定相机 + 18D 标签”的假设。
2. **按 3 段 124 帧组织每个角色**：
   - `turn`：左右 30°（已通过，侧脸 35~45°）
   - `face`：眨眼/微笑/张嘴/O/U/挑眉/皱眉（已通过）
   - `pitch`：抬头/低头/轻侧头 + 呼吸/idle（未跑，建议补 1 条）
3. **每段都用 v2 相机锁定前缀**，并保持“人物大小从头到尾不变”。
4. **链式拼接**用上一段末帧作下一段参考图；concat 时丢后段第 0 帧。
   若做 3 段，建议顺序 `turn → face → pitch`，最后一段回到中立收尾。
5. **侧脸覆盖**：当前 35~45° 已够 30° 需求。如果 W1/W2 需要更大角度，
   先试把 turn 脚本改成“转到位后停留 0.5 秒”，仍不够再考虑相机 ±20° 侧视段；
   不要为侧脸重新引入 Gemini 主链路。
6. **成本**：3 段 5 秒按本批 5.6~12.9/段估算约 **20~39 积分/角色**；
   本批已花 35.02，仍低于 W3 预算 50。下一波建议只补 `pitch` 一条，先不要批量。
7. **标签 QA**：把 `tmp/b2free/mp_face_labels.py` 的 yaw 当**辅助真值/抽查工具**；
   极端侧脸帧（MP 掉检、YuNet 脸宽 <0.8×正脸）要单独标记，供 W1/W2 评估。

## 9. 复现命令

```bash
# 10 秒 full（pilot_01 实际命令；v1 相机措辞已记录在 task.json）
.venv/Scripts/python.exe tools/runninghub/h3_freeform.py \
  --name pilot_01 --length 248 --script full

# 5 秒纯转头（侧脸关键段）
.venv/Scripts/python.exe tools/runninghub/h3_freeform.py \
  --name pilot_02_turn --length 124 --script turn --seed 43

# 5 秒链式表情（用 turn 末帧作参考）
.venv/Scripts/python.exe tools/runninghub/h3_freeform.py \
  --name pilot_03_face_chain --length 124 --script face --seed 44 \
  --image-from-last-frame data/teacher/b2free/pilot/pilot_02_turn/pilot_02_turn_0.mp4

# 本地 QA（0 成本）
.venv/Scripts/python.exe tools/runninghub/h3_freeform.py \
  --qa-only data/teacher/b2free/pilot/pilot_02_turn/pilot_02_turn_0.mp4 \
  --name pilot_02_turn --out-dir data/teacher/b2free/pilot/pilot_02_turn

# 拼接 + 裁掉后段重复首帧
FFMPEG=$(.venv/Scripts/python.exe -c "import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())")
"$FFMPEG" -y \
  -i data/teacher/b2free/pilot/pilot_02_turn/pilot_02_turn_0.mp4 \
  -i data/teacher/b2free/pilot/pilot_03_face_chain/pilot_03_face_chain_0.mp4 \
  -filter_complex "[0:v]trim=start_frame=0:end_frame=124,setpts=PTS-STARTPTS[a];\
[1:v]trim=start_frame=1,setpts=PTS-STARTPTS[b];[a][b]concat=n=2:v=1:a=0[v]" \
  -map "[v]" -r 24 -c:v libx264 -crf 16 -pix_fmt yuv420p \
  data/teacher/b2free/pilot/stitched_turn_face/pilot_stitched_trimmed_0.mp4

# MediaPipe 偏航辅助标签（W1 环境）
tmp/labels_env/Scripts/python.exe tmp/b2free/mp_face_labels.py \
  --input data/teacher/b2free/pilot/pilot_02_turn/pilot_02_turn_0.mp4 \
  --out tmp/b2free/turn_labels.json
```

## 10. 限制

- MediaPipe 是通用真人脸模型，3D CG 大角度侧脸会掉检/低估；本报告的“35~45°”
  是 MediaPipe + YuNet 脸宽 + 目视三种估计的区间，不是精确真值。
- 10 秒 full 的“推近”也可能是 H3 的镜头先验，不完全是 prompt 措辞；
  但 v2 + 5 秒已实测压住，说明短片段 + 明确锁定是有效工程解。
- 只跑了 1 个角色（溟月）和 3 条片段；跨角色/跨 seed 的稳定性未验证。
- 音频未做主观/客观评价；训练默认只用视频帧。
- `length=248` 实际 260 帧；如果下游要求严格 10.00 秒，生成后按 240 帧裁剪。
