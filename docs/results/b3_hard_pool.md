# E2：快速瞬态 + 硬组合数据池（2026-11-12）

基线：`5713b1a`　实验：E2　子代理 A　GPU 预算：<2h（实际约 70 min）

范围：只新增数据与 `runs/label_regressor_hard/`，不改
`nru/models/student.py`、`nru/train.py`、`nru/data/dataset.py`、`nru/motion.py`
的数值路径，不改 W2 的 `runs/label_regressor/`，不改 val / combo_test 的标签或帧。

---

## 0. 结论先行

1. **硬组合池确实补上了 A1 的两个明确缺口。** A1 的 600 条 clip 中 blink run
   中位 **61 帧**、最短 8 帧、**≤5 帧占 0%**；E2 的 80 条 clip 中 blink run
   中位 **4 帧**、范围 **3–7 帧**、**≤5 帧占 86.2%**。A1 的嘴部连续段中位
   **91 帧**，E2 为 **14 帧**（8–12 帧保持 + 3 帧过渡）。
   数据：`runs/label_regressor_hard/pool_comparison.json`、
   `runs/label_regressor_hard/hard_motion_stats.json`。

2. **在 10 条 hard-val 上，W2 的失败被大幅修复。** raw face15
   **0.0269 → 0.0095（2.8×）**；blink 组 **0.0327 → 0.0039（8.4×）**，
   head **0.0336 → 0.0104（3.2×）**，gaze **0.0340 → 0.0123（2.8×）**，
   mouth **0.0127 → 0.0090（1.4×）**。这是“瞬态 + 组合覆盖不足”假设的
   **强支持**。表见 §4.3，原始 JSON：
   `runs/label_regressor_hard/eval_w2/eval_hard_pool.json`、
   `runs/label_regressor_hard/eval/eval_hard_pool.json`。

3. **原 30 val（与 W2 同口径）只温和改善，且不是全面改善。**
   raw face15 **0.0464 → 0.0416**；5-fold 按 clip 校准后
   **0.0297 → 0.0277（−6.7%）**，差 0.0007 未达到 ≤0.027 目标。
   mouth 组 **0.0256 → 0.0198（−23%）**，其中 O **0.0320 → 0.0159**、
   U **0.0288 → 0.0171**、frown **0.0354 → 0.0283**、open **0.0170 → 0.0156**。
   但 gaze_x **0.0395 → 0.0468**、gaze_y **0.0378 → 0.0396**、
   smile **0.0131 → 0.0186**、close **0.0190 → 0.0204**、
   blink_r **0.0172 → 0.0216** 变差；head 基本持平。表见 §4.1。

4. **combo_test（40 条 unseen 组合）raw 基本持平，transfer 校准后略好，但 combo 内部 5-fold 不支持嘴部优势。**
   raw face15 **0.0502 → 0.0486**；用 val_main 全量系数 transfer 后
   **0.0275 → 0.0255**，mouth **0.0251 → 0.0179**；但 combo 内部 5-fold
   的 face15 两者均 **0.0330**，mouth E2 **0.0369** vs W2 **0.0344**
   （E2 略差），eyes E2 **0.0327** vs W2 0.0361（E2 好）。
   因此 combo 的嘴部“改善”主要是校准斜率对齐，不是 raw 增益。表见 §4.2。

5. **结论：支持“瞬态 + 组合是 hard-case 的主因”，不支持它是全部 val 误差的主因。**
   80 条 / 9,600 帧（训练 70 条 / 8,400 帧，占 76,800 帧的 10.9%）足以修复
   hard-val 的瞬态与组合，但不足以修复 256 face crop 下 3/4 侧脸极端 gaze、
   右眼 blink 不对称、smile/close 的残余误差。下一步应转向 E4/几何或 E1 头设计，
   不应继续堆同配方 clip。见 §7。

---

## 1. 数据配方

80 条 120 帧、24 fps、512×512、`tight512`、`--mask --regions`、samples 16，
固定相机（`cam_orbit_x/y`、`cam_distance` 恒 0），18D 全部 clamp 到合法范围。
每条 clip 的 `meta.json` 为 `split="train"`、`clip_id="train/hard_*"`。

| 类别 | 条数 | 子型（每条 120 帧内多次事件） | 验证 |
|---|---:|---|---|
| 快速 blink | 24 | 3/4/5/7 帧闭眼各 3 条；wink（单眼，3–5 帧）3；半闭（0.34–0.48）3；双眨 3；blink+gaze 3 | 300 个闭眼 run，中位 4，范围 3–7，≤5 帧 86.2%，651 个闭眼帧 |
| 快速嘴型 | 24 | one-hot open/smile/frown/O/U/close 各 2；pairs open+smile、open+O、open+U、smile+close、frown+close、U+close 各 2 | 每条 4 个事件，保持 8–12 帧 + 3 帧过渡；1,371 个 active 帧（max≥0.3）；连续段 12–17 帧 |
| gaze saccade | 16 | ±0.9 x/y 各 2；四对角各 1；gaze+yaw（yaw ±0.5）4 | 887 帧 max(|gx|,|gy|)≥0.6（gaze 类帧的 46%） |
| 极端头姿 | 12 | yaw+pitch+roll 组合，固定相机 | 12 条全部三轴 ≥0.508，最大 0.920；camera max=0 |
| 中性/微动 | 4 | 小幅正弦 + 亚阈值 blink/微 O | expr max <0.26（blink），mouth max ≤0.12 |

命名与落盘：

```text
tmp/hard_motion/hard_<kind>_<idx>.npz      motion/velocity/frame/time
data/pool512/train/hard_<kind>_<idx>/      frames/ masks/ params.npz meta.json regions.npz
```

10 条 hard-val（每类 2 条，永不出现在 train）：

```text
hard_blink_half_02, hard_blink_double_02,
hard_mouth_u_01, hard_mouth_pair_openu_01,
hard_gaze_diag_pm, hard_gaze_yaw_03,
hard_head_combo_06, hard_head_combo_10,
hard_neutral_01, hard_neutral_03
```

划分文件：`runs/label_regressor_hard/split.json`
（训练时被 `run_training` 重写为 train/val 两个键，当前为 **train 640 / val 40**；
`val` 前 30 条是原 W2 val，后 10 条是 hard-val；`val_main`/`hard_val` 可在
`hard_manifest.json` 中恢复）。

> 注：`data/pool512/train/` 里还有 5 个 **不是本实验生成** 的 `hard_000000..3`、
> `hard_fastblink_000000` 测试目录（21:13–21:15 创建），以及 3 个
> `ceiling_*` 诊断目录。它们不在 E2 的 split 中，未参与训练/评估，也未删除。

### 1.1 A1 与 E2 的覆盖对照

来自 `runs/label_regressor_hard/pool_comparison.json`（A1 600 条 / 72,000 帧；
E2 80 条 / 9,600 帧，阈值均为 0.5 / 0.3）：

| 指标 | A1 原池 | E2 硬池 |
|---|---:|---:|
| blink run 数 | 239 | 348 |
| blink run 中位 / 最短 / 最长 | **61 / 8 / 102** | **4 / 3 / 7** |
| blink run ≤5 帧占比 | **0%** | **86.2%** |
| blink ≥0.5 帧占比 | 19.8% | 15.1% |
| 嘴部连续段（max≥0.3）中位 | **91** | **14** |
| ≥2 个 mouth 维 >0.3 帧占比 | 32.8% | 6.6% |
| ≥2 个 mouth 维 >0.5 帧占比 | 11.3% | 4.2% |
| \|gaze\|≥0.6 帧占比 | 9.0% | 11.0% |
| \|yaw\|≥0.6 帧占比 | 5.8% | 7.6% |

E2 的“≥2 维”帧占比反而低于 A1，因为 24 条嘴型 clip 中有 12 条是严格 one-hot、
且事件之间回到中性；E2 提供的是 **高幅值、成对、有相关性的组合帧**
（12 条 pair clip、每条 4 个事件），而不是随机独立的多维帧。A1 的 32.8% 是
六维独立随机叠加，二者的联合分布不同。

---

## 2. 渲染、缓存、训练耗时

### 2.1 渲染

```bash
.venv/Scripts/python.exe scripts/render_hard_pool.py --workers 4
```

- 4 个 Blender 进程，单条 120 帧约 **26.4 s**（单进程实测）；
  4 workers 下 76 条新增 **1,145.7 s**，加 4 条预渲染测试与 4 条头姿修正，
  总计 **1,266 s（21.1 min）**，约 **15.8 s/clip**。
- 渲染器：`scripts/render_clip_fast.py --motion-npz ... --frames 120 --fps 24
  --resolution 512 --mask --samples 16 --framing tight512 --regions --split train`
- 日志：`tmp/hard_motion_test/render_all.log`；
  汇总：`runs/label_regressor_hard/render_summary.json`。
- 80 条全部通过结构校验：120 帧、120 mask、params/regions、motion 与输入 npz
  一致、`meta.split=="train"`、`num_frames=120`、`resolution=[512,512]`
  （`tmp/hard_motion_test/validate_pool.py`，problems=0）。

### 2.2 缓存与训练

```bash
# 先把 W2 的 72k face-crop 缓存只读复制到新 run，build_cache 只增量编码新 clip
cp -r runs/label_regressor/cache/train runs/label_regressor_hard/cache/train
.venv/Scripts/python.exe scripts/train_label_regressor.py \
  --config configs/label_regressor_hard.yaml --build-cache --cache-workers 10
```

- 缓存：`runs/label_regressor_hard/cache/train/`，256 px、pad 0.30、JPEG q95。
  复制 600 条旧 clip 后 `build_cache` 新增 **10,209 帧**（80 条 hard + 5 条
  预存测试 clip + 3 条 ceiling 诊断 clip）；缓存 meta 记录 688 个目录。
- 训练：640 条 / **76,800 帧**，val 8 条 / 960 帧；batch 128，bf16，
  AdamW + cosine，lr 3e-4，warmup 2 epoch，grad clip 1.0，20 epoch；
  与 W2 完全相同，只换数据与 run 名。
- **训练 2,585 s（43m05s）**，best epoch **19**，`best_score=0.01987`；
  `history.json`、`metrics.csv`、`best.pth`、`last.pth` 均在
  `runs/label_regressor_hard/`。日志：`runs/label_regressor_hard/train_log.txt`。
- GPU 总耗时约 **70 min**（渲染 21 + 训练 43 + 评估约 6），<2h。

---

## 3. 评估协议

- **val_main**：原 30 条 val clip / 3,600 帧。head 三维使用
  camera-compensated 输出（与 `scripts/eval_label_regressor.py` 的 `dims` 完全同口径）。
- **combo_test**：40 条 / 4,800 帧，unseen 组合。
- **hard_val**：10 条 / 1,200 帧，2 条/类。
- 校准：逐维仿射 `pred_cal = a·target + b`，**按 clip 5-fold 交叉拟合**，
  不在同一帧上拟合和评估；combo_test 用 val_main 全量拟合的系数做 transfer
  （与 C0 一致），另报 combo 内部 5-fold 作为补充。
- blink 事件 F1：逐眼、闭眼阈值 **0.5**，预测 run 与目标 run 有任意帧重叠即匹配。
- viseme accuracy：6 个 mouth 维 argmax；max<0.2 记为 neutral；报 overall 与
  active（target≠neutral）两档。
- top-3 集中度：逐维 per-clip MSE 中最大的 3 条 clip 占该维总 MSE 的比例。
- 代码：`scripts/eval_hard_pool.py`（新增，只读模型/数据）；
  W2 基线用同一脚本跑 `runs/label_regressor/best.pth`，输出到
  `runs/label_regressor_hard/eval_w2/`，其 val_main 数值与本报告 C0 基线一致
  （raw 0.0464 / cal 0.0297），协议自校验通过。

复现命令：

```bash
.venv/Scripts/python.exe scripts/eval_hard_pool.py \
  --ckpt runs/label_regressor_hard/best.pth \
  --out-dir runs/label_regressor_hard/eval --contact-sheet

.venv/Scripts/python.exe scripts/eval_hard_pool.py \
  --ckpt runs/label_regressor/best.pth \
  --out-dir runs/label_regressor_hard/eval_w2
```

---

## 4. 主结果

### 4.1 原 30 val（W2 同口径，3,600 帧）

| dim | W2 raw | W2 cal | E2 raw | E2 cal | W2 r | E2 r |
|---|---:|---:|---:|---:|---:|---:|
| `head_yaw` | 0.0113 | 0.0038 | 0.0115 | 0.0046 | +0.999 | +0.999 |
| `head_pitch` | 0.0260 | 0.0137 | 0.0262 | 0.0137 | +0.991 | +0.991 |
| `head_roll` | 0.0164 | 0.0090 | 0.0165 | 0.0111 | +0.998 | +0.998 |
| `eye_blink_l` | 0.0208 | 0.0132 | 0.0154 | **0.0082** | +0.998 | +0.999 |
| `eye_blink_r` | 0.0308 | 0.0172 | 0.0324 | 0.0216 | +0.991 | +0.992 |
| `eye_gaze_x` | 0.0565 | 0.0395 | 0.0612 | 0.0468 | +0.974 | +0.973 |
| `eye_gaze_y` | 0.0505 | 0.0378 | 0.0517 | 0.0396 | +0.975 | +0.976 |
| `mouth_open` | 0.0261 | 0.0170 | 0.0229 | **0.0156** | +0.997 | +0.998 |
| `mouth_smile` | 0.0259 | 0.0131 | 0.0257 | 0.0186 | +0.993 | +0.995 |
| `mouth_frown` | 0.0494 | 0.0354 | 0.0463 | **0.0283** | +0.974 | +0.974 |
| `mouth_o` | 0.0472 | 0.0320 | 0.0254 | **0.0159** | +0.981 | +0.994 |
| `mouth_u` | 0.0663 | 0.0288 | 0.0483 | **0.0171** | +0.952 | +0.975 |
| `mouth_close` | 0.0462 | 0.0190 | 0.0430 | 0.0204 | +0.962 | +0.969 |

| group | W2 raw | W2 cal | E2 raw | E2 cal |
|---|---:|---:|---:|---:|
| head | 0.0189 | 0.0097 | 0.0191 | 0.0105 |
| eyes | 0.0422 | 0.0294 | 0.0439 | 0.0328 |
| brows | 0.0757 | 0.0525 | 0.0671 | 0.0474 |
| mouth | 0.0458 | 0.0256 | 0.0369 | **0.0198** |
| **face15** | 0.0464 | 0.0297 | 0.0416 | **0.0277** |

**raw vs 校准**：E2 的 raw face15 改善 10.3%，校准后改善 6.7%；
校准把 E2 的 raw 0.0416 压到 0.0277，但未到 0.027 目标。
E2 的 mouth 校准收益最大（−23%），O/U 的斜率从 W2 的 0.833/0.867 升到
0.925/0.921，说明输出压缩减少。

**fold 随机性**：5-fold 的 clip 划分会影响校准数。用 seeds 0–9 重做
（同一 `pred/target`，只换 clip 划分）：W2 face15 **0.0318 ± 0.0032**，
E2 **0.0289 ± 0.0021**；E2 在 10/10 个 seed 上都更低（平均 −9.2%）。
同口径 mouth 0.0284 → 0.0223（E2 好），eyes 0.0272 → 0.0307（E2 差），
gaze 0.0355 → 0.0404（E2 差）。C0 使用的 seed 0 是 0.0297/0.0277。
逐 seed 数值：`runs/label_regressor_hard/eval/calibration_seed_sweep.json`。

### 4.2 combo_test（40 条 unseen 组合，4,800 帧）

| dim | W2 raw | W2 cal | E2 raw | E2 cal | W2 r | E2 r |
|---|---:|---:|---:|---:|---:|---:|
| `head_yaw` | 0.0132 | 0.0034 | 0.0109 | 0.0056 | +0.999 | +0.999 |
| `head_pitch` | 0.0514 | 0.0141 | 0.0501 | 0.0123 | +0.985 | +0.984 |
| `head_roll` | 0.0179 | 0.0084 | 0.0166 | 0.0102 | +0.997 | +0.997 |
| `eye_blink_l` | 0.0254 | 0.0127 | 0.0286 | **0.0080** | +0.995 | +0.994 |
| `eye_blink_r` | 0.0205 | 0.0174 | 0.0218 | 0.0221 | +0.996 | +0.996 |
| `eye_gaze_x` | 0.0587 | 0.0381 | 0.0529 | 0.0451 | +0.965 | +0.973 |
| `eye_gaze_y` | 0.0996 | 0.0321 | 0.0916 | 0.0345 | +0.852 | +0.874 |
| `mouth_open` | 0.0308 | 0.0173 | 0.0280 | **0.0121** | +0.987 | +0.991 |
| `mouth_smile` | 0.0334 | 0.0131 | 0.0222 | 0.0184 | +0.987 | +0.995 |
| `mouth_frown` | 0.0671 | 0.0224 | 0.0751 | **0.0172** | +0.936 | +0.898 |
| `mouth_o` | 0.0461 | 0.0378 | 0.0444 | **0.0164** | +0.983 | +0.981 |
| `mouth_u` | 0.0777 | 0.0311 | 0.0748 | **0.0182** | +0.943 | +0.948 |
| `mouth_close` | 0.0342 | 0.0206 | 0.0345 | 0.0235 | +0.985 | +0.989 |

| group | W2 raw | W2 cal | E2 raw | E2 cal |
|---|---:|---:|---:|---:|
| head | 0.0323 | 0.0096 | 0.0311 | 0.0098 |
| eyes | 0.0601 | 0.0271 | 0.0559 | 0.0307 |
| brows | 0.0467 | 0.0466 | 0.0469 | 0.0434 |
| mouth | 0.0515 | 0.0251 | 0.0511 | **0.0179** |
| **face15** | 0.0502 | 0.0275 | 0.0486 | **0.0255** |

**combo 的校准口径很重要。** 上表的 `cal` 是 C0 协议：用 val_main 30 条全量
拟合的系数 transfer 到 combo（没有在 combo 帧上拟合）。若改在 combo 内部做
5-fold 按 clip 校准（32 条拟合 / 8 条评估），E2 与 W2 的 face15 **都是 0.0330**，
mouth **0.0369 vs 0.0344**（E2 略差），eyes **0.0327 vs 0.0361**（E2 好），
head 0.0186 vs 0.0209（E2 好）。也就是说：**combo 的 raw 嘴部基本持平
（0.0511 vs 0.0515），transfer 后的 −29% 主要是 E2 的校准斜率与 val 分布更一致，
不能当作纯模型增益**；combo 上更稳健的增益是 eyes/head（内部 5-fold 也成立）。

### 4.3 hard-val（10 条，1,200 帧；W2 从未见过这些 clip）

| dim | W2 raw | W2 cal | E2 raw | E2 cal | W2 r | E2 r |
|---|---:|---:|---:|---:|---:|---:|
| `head_yaw` | 0.0144 | 0.0055 | **0.0047** | 0.0013 | +0.998 | +1.000 |
| `head_pitch` | 0.0266 | 0.0196 | **0.0073** | 0.0055 | +0.997 | +1.000 |
| `head_roll` | 0.0312 | 0.0172 | **0.0105** | 0.0044 | +0.979 | +0.998 |
| `eye_blink_l` | 0.0173 | 0.0086 | **0.0039** | 0.0023 | +0.996 | +1.000 |
| `eye_blink_r` | 0.0359 | 0.0114 | **0.0074** | 0.0040 | +0.978 | +0.999 |
| `eye_gaze_x` | 0.0357 | 0.0321 | **0.0143** | 0.0117 | +0.997 | +0.999 |
| `eye_gaze_y` | 0.0697 | 0.0289 | **0.0195** | 0.0078 | +0.940 | +0.997 |
| `mouth_open` | 0.0171 | 0.0312 | **0.0099** | 0.0197 | +0.997 | +0.999 |
| `mouth_smile` | 0.0091 | 0.0070 | **0.0077** | 0.0069 | +0.873 | +0.947 |
| `mouth_frown` | 0.0128 | 0.0066 | **0.0047** | 0.0039 | nan | nan |
| `mouth_o` | 0.0051 | 0.0037 | **0.0039** | 0.0029 | +0.938 | +0.973 |
| `mouth_u` | 0.0176 | 0.0076 | **0.0127** | 0.0087 | +0.996 | +0.998 |
| `mouth_close` | 0.0072 | 0.0059 | **0.0061** | 0.0055 | nan | nan |

| group | W2 raw | W2 cal | E2 raw | E2 cal |
|---|---:|---:|---:|---:|
| head | 0.0251 | 0.0154 | **0.0079** | 0.0041 |
| eyes | 0.0439 | 0.0227 | **0.0128** | 0.0074 |
| brows | 0.0125 | 0.0091 | **0.0075** | 0.0065 |
| mouth | 0.0124 | 0.0140 | **0.0081** | 0.0097 |
| **face15** | 0.0269 | 0.0166 | **0.0095** | 0.0078 |

hard-val 只有 10 条 clip，5-fold 校准每折仅 2 条，校准本身会过拟合
（mouth 0.0081→0.0097；mouth_open 0.0099→0.0197）。**hard-val 结论以 raw 为主**；
表中 cal 列仅用于与 val 的 5-fold 口径对齐。hard-val 的 `mouth_frown`/`mouth_close`
目标在 10 条 clip 中恒为 0（没有该子型），相关系数无定义，记为 `nan`。

按类别（raw → 5-fold cal，face15）：

| category | n | W2 raw | E2 raw | W2 cal | E2 cal |
|---|---:|---:|---:|---:|---:|
| blink | 240 | 0.0327 | **0.0039** | 0.0084 | 0.0037 |
| mouth | 240 | 0.0127 | **0.0090** | 0.0189 | 0.0123 |
| gaze | 240 | 0.0340 | **0.0123** | 0.0241 | 0.0088 |
| head | 240 | 0.0336 | **0.0104** | 0.0171 | 0.0051 |
| neutral | 240 | 0.0102 | **0.0097** | 0.0086 | 0.0062 |

E2 的 raw 分组：blink eyes 0.0043 / mouth 0.0042 / head 0.0014；
gaze eyes 0.0230；head head 0.0154；neutral eyes 0.0108 / mouth 0.0090。

### 4.4 事件、viseme、集中度

| set | blink F1 raw（W2/E2） | F1 cal | viseme acc raw | viseme acc cal | active acc raw | top-3 face15（W2/E2） |
|---|---|---:|---:|---:|---:|---:|
| val_main | 0.789 / **0.714** | 0.889 / **0.966** | 0.909 / **0.935** | 0.954 / **0.975** | 0.881 / **0.913** | 0.426 / **0.409** |
| combo_test | 0.955 / **0.977** | 0.977 / 0.977 | **0.930** / 0.906 | 0.951 / **0.973** | **0.888** / 0.843 | **0.376** / 0.382 |
| hard_val | 1.000 / 1.000 | 1.000 / 1.000 | **0.998** / 0.989 | 0.999 / 0.999 | **1.000** / 0.897 | 0.748 / **0.528** |

补充：

- val_main 的 blink 目标事件只有 15 个（A1 的 blink run 很长）；E2 raw 预测 27 个
  （12 FP），校准后 14 个（1 FN）。FP 集中在 `clip_000514`（5）、
  `clip_000116`（4）、`clip_000494`（3）——这是快速 blink 训练带来的
  “raw 更敏感”副作用，校准可修复。
- combo_test 的 active viseme：E2 raw 0.843 低于 W2 0.888，但 val_main transfer
  校准后 **0.955** 高于 W2 0.920；raw 主要丢在 open/frown（open recall
  0.741，frown 0.593），U 0.843、O 0.86。
- hard_val 的 active viseme：raw 0.897（open recall 0.739，U 1.0），
  cal 1.0；open 的 raw 错误集中在 open+U pair 的主导维竞争。

per-clip top-3 MSE 集中度（E2，raw）：

| set | face15 | gaze_x | gaze_y | blink_l | mouth_u | mouth_close |
|---|---:|---:|---:|---:|---:|---:|
| val_main | 0.409 | 0.842 | 0.817 | 0.578 | 0.756 | 0.783 |
| combo_test | 0.382 | 0.577 | 0.762 | 0.679 | 0.781 | 0.634 |
| hard_val | 0.528 | 0.789 | 0.814 | 0.656 | **0.930** | 0.502 |

hard-val 的 u 集中度 0.930 来自 `hard_mouth_pair_openu_01` 的 U 欠预测；
face15 0.528 低于 W2 的 0.748，说明 E2 把 hard-val 的误差摊平了。

---

## 5. 分桶：组合与极端值

val_main（30 条）分桶，W2 vs E2，raw → 校准：

| bucket | n | W2 raw face15 | E2 raw | W2 cal | E2 cal | 关键维（cal W2/E2） |
|---|---:|---:|---:|---:|---:|---|
| gaze extreme（max\|g\|≥0.6） | 252 | 0.0823 | **0.0809** | 0.0449 | 0.0457 | gaze_x 0.0794 / **0.0957**；gaze_y 0.1002 / **0.1037** |
| mouth ≥2 维 >0.3 | 1,257 | 0.0679 | **0.0592** | 0.0382 | **0.0356** | O 0.0446 / **0.0231**；U 0.0414 / **0.0233**；open 0.0959 / **0.0714** |
| blink 闭眼帧 | 806 | 0.0698 | **0.0648** | 0.0338 | **0.0321** | U 0.0430 / **0.0241**；O 0.0295 / **0.0126** |
| head \|yaw\|≥0.6 | 218 | 0.0393 | **0.0367** | 0.0263 | **0.0221** | O 0.0220 / **0.0088**；U 0.0122 / **0.0107** |

**组合帧（mouth ≥2）确实改善**：face15 −7%，O/U 约减半，open −26%。
**极端 gaze 没有改善**：calibrated gaze_x 0.0794→0.0957、gaze_y 0.1002→0.1037。
gaze 极端帧的 raw 回归斜率（pred~target）：

| dim | W2 raw slope | E2 raw slope | E2 calibrated slope |
|---|---:|---:|---:|
| gaze_x（\|target\|≥0.6） | 0.767 | 0.739 | 0.778 |
| gaze_y（\|target\|≥0.6） | 0.727 | 0.716 | 0.816 |

目标 0.8–1.2；E2 的 gaze_x 校准斜率 0.778 仍低于 0.8，gaze_y 0.816 刚进入。
E2 的 gaze 数据补了 hard-val 的 saccade，但没有改变 3/4 侧脸极端 gaze 的
信息/特征分配瓶颈。

---

## 6. 失败案例

### 6.1 原 val：3/4 侧脸 + 极端 gaze 仍是主要失败

- `train/clip_000542`，frame 50：target `gaze_x=+0.809`，E2 raw pred `+0.449`
  （误差 0.360）；W2 raw 同一帧 `+0.453`。E2 校准后该帧为 `+0.710`
  （误差 0.099），说明这一帧主要是 raw 全局压缩；但极端 gaze bucket 的
  校准 RMS 仍变差（§5），因为校准会压坏 raw 已经准确的峰值帧。
  E2 的 gaze_x top-3 clip MSE 中 `clip_000542` 为 **0.0500**，仍高于
  W2 的 0.0421。
- 同一 clip 的 top-3 集中度：gaze_x 0.842（E2），说明 gaze_x 误差仍由
  2–3 条 clip 主导；E2 没有把这一类误差摊开。
- 结论：这是 256 face crop 下虹膜在眼角 + 3/4 侧脸的可见性/特征格问题，
  不是“数据里没有 gaze saccade”。新增的 gaze+yaw clip 让 hard-val 的
  gaze_yaw_03 变好（raw gaze_x 0.021、gaze_y 0.027），但不足以迁移到该 val clip；
  校准能修单帧的全局压缩，不能修 3/4 侧脸的信息损失。

### 6.2 hard-val：峰值可跟，过渡/欠幅

- `hard_gaze_diag_pm`（hard-val 最差，face15 RMS 0.0145）：
  gaze_x RMS 0.0305、gaze_y 0.0446；最差帧 5，target `+0.900/−0.900`，
  pred `+0.852/−0.828`（单帧误差 0.072）。峰值基本正确，误差来自
  2 帧 saccade 与回中过渡的累积。
- `hard_head_combo_10`（RMS 0.0121）：roll 0.0270、pitch 0.0178、
  blink_r 0.0172；最差帧 61，roll target 0.195 → pred 0.115（误差 0.080）。
  极端 yaw+pitch+roll 仍有角度欠幅。
- `hard_mouth_pair_openu_01`（RMS 0.0109）：U RMS 0.0310、open 0.0229；
  最差帧 8，U target 0.95 → pred 0.871，open 0.72 → 0.746。
  模型能同时输出 open 与 U，但 U 被压低；这是 hard-val 里 u top-3 集中度
  0.930 的来源。
- `hard_neutral_01/03`（RMS 0.0097/0.0096）：gaze_y 0.019、smile 0.014 的
  小幅虚假信号；raw 比 W2（0.0102）只好 5%，neutral 仍不是完全干净。
- `hard_blink_double_02` / `hard_blink_half_02`：face15 RMS 0.0034/0.0043，
  blink_l/r 0.0033–0.0058；半闭 0.48/0.43 → 0.49/0.46，双眨 0.98/0.97 →
  0.98/0.97。快速瞬态本身已经学到位。

### 6.3 其他回归

- **blink_r**：val 0.0172→0.0216。E2 的快速 blink 全部双眼同步，wink 只有
  3 条；A1 的右眼不对称没有被覆盖，反而被同步先验拉坏。
- **smile / close**：val smile 0.0131→0.0186、close 0.0190→0.0204。
  E2 的 pair 数据集中在 open/O/U/frown；smile 的校准斜率从 0.937 降到 0.909，
  close 从 0.891 降到 0.875，输出更压缩。
- **gaze**：val gaze_x/y 校准后分别 +18%/+5%；combo eyes +13%。
  硬池的 24 条 mouth、12 条 head、4 条 neutral 都带 gaze=0，可能把 gaze 头
  往中心拉；同时 3/4 极端 gaze 的信息瓶颈仍在。
- **raw blink F1**：val 0.714（27 预测事件 / 15 目标），校准后 0.966。
  若下游用 raw 阈值 0.5 做事件，必须先校准或改用事件后处理；这是本实验的
  部署注意点。

---

## 7. 结论：是否支持“瞬态 + 组合是主因”？

**支持的部分（强）**

1. hard-val 上 W2 的误差几乎全部集中在 E2 覆盖的维度：blink 8.4×、head 3.2×、
   gaze 2.8×、face15 2.8× 改善；说明这些 hard clip 的失败确实来自
   “训练分布没有快速瞬态/极端组合”，而不是模型完全不会看脸。
2. val 的嘴部组合帧（≥2 维）和 O/U/frown/open 显著改善：
   mouth 组 −23%，O/U 约减半，且这是 val 内部 5-fold 的结果，不是
   transfer 假象。combo 的 raw 嘴部基本持平（0.0511 vs 0.0515），
   transfer 后的 −29% 在 combo 内部 5-fold 不成立（0.0369 vs 0.0344），
   因此只能作为“校准一致性”证据，不能作为纯模型增益。
   这与 A1 六维独立随机、E2 提供成对高幅值组合的假设一致，但组合收益
   在 val 上成立、在 unseen combo 的独立校准下不稳健。
3. 快速 blink 的幅度/事件在 hard-val 上达到 0.0034–0.0058 RMS、F1 1.0；
   说明 3–7 帧瞬态是可学的，A1 的 49–67 帧平滑 run 不是充分训练信号。

**不支持的部分（同样明确）**

1. 原 val 的校准 face15 只从 0.0297 到 **0.0277**，未达到 ≤0.027；
   combo 的 transfer 校准 0.0275→0.0255，改善 7%，但 combo 内部 5-fold
   两者均为 0.0330。80 条 / 8,400 帧（10.9%）的剂量不足以改变聚合误差的主项。
2. gaze（尤其 3/4 侧脸极端值）、blink_r、smile、close 没有改善甚至变差；
   这些不是“再加同类 clip”能解决的：gaze 是 256 crop 的可见性/特征分配，
   blink_r 是左右不对称覆盖，smile/close 是标签/形状歧义。
3. 因而更准确的表述是：**快速瞬态 + 硬组合是 hard-case 尾部的主因，
   是 mouth 组合误差的主因之一，但不是全部 val 聚合误差的主因。**
   剩余误差仍符合 §1 诊断的“极端值视觉饱和 + 眼部特征分配 + 18D 映射歧义”。

**建议下一步**

- 不要把预算继续投在“同配方更多 clip”；若要做数据，优先
  **每角色/每侧眼 wink、smile/close 的成对数据**，以及 **gaze+3/4 侧脸**
  的定向数据（但先做 E4 的 384/区域融合，确认是否信息上限）。
- 部署侧：raw blink 事件阈值 0.5 会产生 12 个 FP/3,600 帧；用 5-fold
  校准（或事件级后处理）后再报 F1。
- hard-val 的 5-fold 校准在 10 条 clip 上不稳定（mouth 变差），
  后续 hard-val 应扩到 ≥30 条或固定用 val_main transfer。

---

## 8. 产物与复现

| 路径 | 内容 |
|---|---|
| `scripts/render_hard_pool.py` | 80 条 motion 生成 + manifest/split + 4-worker Blender 渲染 |
| `scripts/eval_hard_pool.py` | val/combo/hard-val 评估、校准、事件/viseme/top3、contact sheet |
| `configs/label_regressor_hard.yaml` | 同 W2 超参，20 epoch，split/cache 指向 hard run |
| `runs/label_regressor_hard/split.json` | train 640 / val 40（训练时重写；val 前 30 原 val，后 10 hard-val） |
| `runs/label_regressor_hard/hard_manifest.json` | 80 条类别/子型/hard_val/active_dims/peak |
| `runs/label_regressor_hard/hard_motion_stats.json` | blink run 3–7、嘴型 hold 8–12、gaze/head/neutral 覆盖 |
| `runs/label_regressor_hard/pool_comparison.json` | A1 vs E2 的 blink/嘴型/gaze/yaw 覆盖对照 |
| `runs/label_regressor_hard/render_summary.json` | 渲染 passes 与耗时 |
| `runs/label_regressor_hard/best.pth` / `last.pth` | epoch 19 / 20 |
| `runs/label_regressor_hard/metrics.csv` / `history.json` | 20 epoch 曲线（训练 2,585 s，best 19） |
| `runs/label_regressor_hard/train_log.txt` | 完整训练日志 |
| `runs/label_regressor_hard/eval/eval_hard_pool.json` | E2 三套评估的完整逐维/分组/事件/viseme/top3/bucket |
| `runs/label_regressor_hard/eval/val_main_curves.npz` 等 | pred/target/calibrated，可复核校准 |
| `runs/label_regressor_hard/eval/calibration_seed_sweep.json` | 5-fold clip 划分 seeds 0–9 的 face15/mouth/eyes/gaze 波动 |
| `runs/label_regressor_hard/eval_w2/eval_hard_pool.json` | W2 基线同脚本结果 |
| `runs/label_regressor_hard/eval/compare_tables.txt` | W2 vs E2 的对比表（本报告表源） |
| `runs/label_regressor_hard/contact_sheet.png` | 12 帧 hard contact sheet：face 256 + eye/mouth zoom，target/pred raw |
| `tmp/hard_motion/hard_*.npz` | 80 条 motion/velocity/frame/time |
| `data/pool512/train/hard_*/` | 80 条渲染 clip（frames/masks/params/meta/regions） |

复现（按顺序）：

```bash
# 1) 生成 + 渲染 80 条（已渲染的会跳过；--overwrite 可重渲）
.venv/Scripts/python.exe scripts/render_hard_pool.py --workers 4

# 2) 缓存 + 20 epoch 训练（W2 cache 只读复制是可选的加速，不影响结果）
cp -r runs/label_regressor/cache/train runs/label_regressor_hard/cache/train
.venv/Scripts/python.exe scripts/train_label_regressor.py \
  --config configs/label_regressor_hard.yaml --build-cache --cache-workers 10

# 3) 评估（E2 + W2 同脚本）
.venv/Scripts/python.exe scripts/eval_hard_pool.py \
  --ckpt runs/label_regressor_hard/best.pth \
  --out-dir runs/label_regressor_hard/eval --contact-sheet
.venv/Scripts/python.exe scripts/eval_hard_pool.py \
  --ckpt runs/label_regressor/best.pth \
  --out-dir runs/label_regressor_hard/eval_w2
```

---

## 8.1 H3 零样本迁移（主代理补充）

用 `scripts/predict_h3_checkpoint.py` 在 pilot_02/03 上跑 E2，再用
`scripts/eval_h3_audit.py` 的 `hard` source 对 141 帧人工审计评估：

| 指标 | W2 | E2 | 读法 |
|---|---:|---:|---|
| blink-L F1 @0.20 | **0.703** | 0.320 | E2 左眼更差 |
| blink-R F1 @0.25 | 0.545 | **0.595** | E2 右眼略好 |
| blink L/R F1 @0.50 | 0.00 | 0.00 | 两者都不到 0.5 |
| gaze 9 类 acc | **0.546** | 0.156 | E2 强右偏（CR 62 帧） |
| gaze 3 类 acc | 1.000 | 1.000 | 粗方向仍可用 |
| mouth 7 类 acc | 0.043 | 0.348 | E2 比 W2 raw 好，略低于 hybrid 0.404 |
| mouth 非 neutral acc | 0.070 | **0.570** | E2 最敢输出 smile/O，但 neutral→O 28 帧 |

**结论：E2 的灰模收益没有干净迁移到 H3。**
- blink：灰模 F1 0.966，H3 左眼只有 0.32、右眼 0.60；动漫眼睑是域 gap。
- gaze：E2 在 H3 强右偏，9 类 0.156，不能用于 H3 gaze。
- mouth：非 neutral 0.570 是最高，但 neutral 假阳性多；需人工/每角色校准。
- 用途：**E2 用于灰模标签器；H3 仍用 MP 头姿 + W2/E2 open/smile + 人工/MP
  minor mouth + 每角色 blink 阈值 0.2。**

---

## 9. 异常与边界

1. **渲染 skip 统计 bug（已修）**：首轮 `_render_one` 对已存在 clip 返回
   `"skip"`，汇总时误用了 `results["skip"]`（正确键是 `"skipped"`），导致 4 条
   预渲染 clip 被记为 failed。图像本身完整；修复后最终 pass 为
   `skipped=80, failed=0`（`runs/label_regressor_hard/render_summary.json`）。
2. **4 条 head combo 重渲**：首版 `HEAD_COMBOS[8:12]` 有一条轴为 0；已改为
   yaw+pitch+roll 全非零（最小 0.508），并重渲 08–11。所有 12 条现在三轴
   都有覆盖。
3. **5 个预存 hard_* 测试目录**（`hard_000000..3`、`hard_fastblink_000000`）
   不是本实验产物；未删除、未加入 split、未训练。`ceiling_*` 同理。
4. **hard-val 校准不稳定**：10 条 clip、每折 2 条，mouth 的 5-fold 校准反而
   变差（0.0081→0.0097）。hard-val 结论以 raw 为准；val/combo 的 5-fold
   不受影响（30/40 条，每折 6/8 条）。
5. **训练时 GPU 与其他子代理共享**：epoch 1–12 约 150 s，后段降到 85 s；
   总训练 43m05s 已包含争用。若独占 GPU，时间会更短，数值不受影响
   （固定 seed、固定 split、无 early stop 之外的随机性）。
6. **W2 基线复跑**：`eval_w2` 的 val_main raw/cal 为 0.0464/0.0297，与 C0
   报告一致；说明本报告的 crop、camera compensation、5-fold 与 W2 同口径。
