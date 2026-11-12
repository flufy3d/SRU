# B5 学生数据管线与 1~2 步 smoke（W4，2026-11-12）

> **2026-11-12 路线修订注记**：直接 H3 配对不再是主线。本工具仍用于把
> H3 自由视频帧 + 反推 18D 标签构造成 `ClipDataset` 兼容数据，以及 base/asset 训练。

> **主代理复核注记（2026-11-12）**
> - 机械对齐已逐像素复核：`data/teacher_whale/proto/clip_000000` 的 24 帧与 H3 源视频前 24 帧
>   **max pixel diff = 0**；motion/velocity 与驱动 `params.npz` 前 24 行逐值一致。
> - 但“前 24 帧语义对齐”不成立：B2 实测 H3 不严格遵守 1 秒参考的时间结构（转头被忽略、
>   表情节拍漂移）。本管线只保证“第 i 帧配第 i 行动作”的机械格式，不保证动作语义对齐。
>   B4.5 主数据应使用静态关键姿态对；视频对必须做时间对齐或降权。
> - 正式 B5 前需补 `regions.npz`（B1 closeup）与 `face_box.json`；否则 face/eye/mouth
>   加权和 face PSNR 无效。见 `docs/results/phase_B_plan.md` §3.4.1。
> - `.gitignore` 已改为根目录锚定（`/data/`），`nru/data/teacher_pairs.py` 可正常追踪。

本文件记录 W4 的交付：把「H3 教师帧 + 灰模驱动参数」转成现有 `ClipDataset`
可读的 clip，并用 `proto_1s` 跑通 `dataset → model → loss → backward`。
**没有**调用 RunningHub API，也**没有**开始正式 B5 训练。

## 1. 交付物

| 文件 | 作用 |
|---|---|
| `nru/data/teacher_pairs.py` | 配对数据构建核心：视频解码、参数切片/重生成、`meta.json`、覆盖保护 |
| `scripts/build_teacher_clips.py` | 命令行入口 |
| `configs/b5_whale_512.yaml` | B5 学生配置，512，从 A2+ checkpoint 初始化 |
| `tests/test_teacher_pairs.py` | 11 个测试：对齐、`first24`/`all`、缺帧、ClipDataset 读取 |
| `data/teacher_whale/proto/clip_000000/` | 样例 clip（24 帧 / 512×512） |
| `runs/b5_smoke/` | 2 步训练与单帧对比 grid |

未修改 `nru/data/dataset.py`、`nru/train.py`、`nru/models/student.py`。

> **提交注意**：仓库 `.gitignore` 里的 `data/` 规则也会匹配 `nru/data/`，
> 新文件 `nru/data/teacher_pairs.py` 因此不会出现在普通 `git status` 中。
> 主代理提交时需显式 `git add -f nru/data/teacher_pairs.py`（`data/teacher_whale/`
> 仍保持忽略，不要提交）。这是仓库既有规则，本工作流未改 `.gitignore`。

## 2. 配对长度限制（重要）

当前 H3 配方是 **1 秒参考 → 5 秒输出**，只有前 1 秒与灰模驱动严格对齐：

| 输入 | 帧数 | 说明 |
|---|---|---|
| 驱动视频 `clip_000000_b1_closeup_1s.mp4` | 24 | 1 秒 / 24fps |
| 驱动参数 `data/pool512/train/clip_000000/params.npz` | 120 | 完整 5 秒计划；前 24 行与驱动视频对齐 |
| H3 输出 `proto_1s/proto_0.mp4` | 124 | 5.17 秒；前 24 帧与驱动对齐，其余为自由延续 |

因此默认 `--frames first24`：只取教师前 24 帧 + 驱动前 24 行动作。
`--frames all` 要求驱动与教师长度完全相等，否则直接报错，绝不静默错位：

```text
[build_teacher_clips] ERROR: length mismatch: driver has 120 frames, teacher has 124 frames;
--frames all needs equal lengths (use --frames first24, or pass an explicit --start/--end)
```

若 B2/B4 的受控试验确认 `length=24` 或“5 秒肤色代理”可用，只需改
`--frames` / `--start` / `--end`，管线无需改动。

## 3. 用法

### 3.1 构建样例 clip

```bash
.venv/Scripts/python.exe scripts/build_teacher_clips.py \
  --driver data/teacher/b2/drivers/clip_000000_b1_closeup_1s.mp4 \
  --driver-params data/pool512/train/clip_000000/params.npz \
  --teacher data/teacher/b2/proto_1s/proto_0.mp4 \
  --out-root data/teacher_whale/proto \
  --name clip_000000 \
  --frames first24 --resize 512 --overwrite
```

参数：

- `--frames first24|all`：默认 `first24`（24 帧）；`all` 需长度一致。
- `--start/--end`：源视频帧区间，`end` 为开区间；`first24` 固定 24 帧，
  因此只允许 `--end == --start + 24`。
- `--resize 512`：输出正方形；`0` 保留教师原始分辨率。
- `--overwrite`：只重写该 clip 的 `frames/`、`params.npz`、`meta.json`，
  不动 `masks/`、`regions.npz` 等其他文件。
- 若 `params.npz` 不存在，用 `--driver-plan data/plans/train/clip_000000.json`
  重新生成（先生成完整 120 帧，再取窗口，保证与参数文件一致）。
- 教师视频旁的 `task.json` 会自动记录 `task_id` / `chargedPoint` 到 meta。

产物结构与 `data-format-v0` 的 pool clip 相同：

```text
data/teacher_whale/proto/
  clip_000000/
    frames/000000.png ... 000023.png     # 24 × 512×512 RGB
    params.npz                           # motion/velocity (24,18), frame/time (24,)
    meta.json
```

`meta.json` 关键字段：

```json
{
  "clip_id": "train/clip_000000",
  "split": "train",
  "source": "teacher",
  "teacher": "data/teacher/b2/proto_1s/proto_0.mp4",
  "teacher_info": {"num_frames": 124, "fps": 24.0, "task_id": "2120905030005780482", "charged_points": "8.16"},
  "driver": {"params": "data/pool512/train/clip_000000/params.npz",
              "motion_start": 0, "motion_end": 24, "motion_total": 120},
  "fps": 24.0,
  "num_frames": 24,
  "resolution": [512, 512],
  "motion_version": "0.1.0",
  "alignment": "teacher frame i is driven by driver motion row 0+i"
}
```

帧号在输出中重新编号为 `0..23`，保证 `frames/00000i.png` 与
`params.npz` 第 i 行一一对应；原始起始帧记录在 `driver.motion_start`。

### 3.2 训练 smoke

```bash
.venv/Scripts/python.exe -m nru.train \
  --config configs/b5_whale_512.yaml \
  --run-dir runs/b5_smoke --max-steps 2
```

`configs/b5_whale_512.yaml` 的要点：

- `data.root=data/teacher_whale/proto`，`resolution=512`，`batch_size=2`；
- `model` 与 `a2p_512_final` 完全同构（22.376M 参数）；
- `init_from=runs/a2p_512_final/best.pth`，`init_expand=preserve`；
- `max_steps=10`（config 上限），smoke 用 CLI 覆盖为 2；
- `eval_splits=[]`、`val_max_samples=2`、`max_samples=24`、`every_steps=1000`，
  中间 eval 极小，仅跑最终 24 帧。
- 教师 clip 没有 `regions.npz`，`val_metric` 用整图 `psnr`（face 指标自动为空）。

### 3.3 单帧推理对比

```bash
.venv/Scripts/python.exe -m nru.evaluate \
  --checkpoint runs/b5_smoke/best.pth \
  --config configs/b5_whale_512.yaml \
  --data-root data/teacher_whale/proto --split train \
  --max-samples 1 --num-grids 1 \
  --out runs/b5_smoke/eval_teacher_compare
```

输出 `grid_000.png`：`teacher target | pred | alpha | error`。
当前 pred 是 A2+ 灰模学生（初始化权重），与鲸鱼娘教师差异大，属预期；
这一步只验证“教师帧能被读入、模型能出图、grid 能保存”。

## 4. Smoke 结果（2026-11-12，RTX 5080 Laptop）

| 项 | 结果 |
|---|---|
| 数据集 | 1 clip / 24 帧 / 512×512，`has_masks=False` |
| 初始化 | `31 copied, 0 resized, 0 expanded, 0 skipped, 0 fresh` |
| step 1 | loss 0.31467, mse 0.14726, lr 5.0e-5 |
| step 2 | loss 0.31788, mse 0.14919, lr 1.0e-4 |
| 训练耗时 | 2.8 s（含最终 eval） |
| 最终 eval（24 帧） | PSNR 8.398 dB，SSIM 0.206 |
| 单帧对比 | PSNR 8.284 dB，grid 已保存 |
| backward 证据 | 与 `best.pth` 相比，`frame_net.trunk.0.weight` / 两张特征表最大变化 ≈ 1.5e-4 |
| 测试 | `pytest tests/test_teacher_pairs.py -q` → **11 passed**；全仓 `pytest -q` 运行当时 → **153 passed**（含并行子代理新增测试） |

PSNR 只有 ~8 dB 是正常的：A2+ 学生输出灰模，标签是 H3 鲸鱼娘，两者外观
完全不同；要等 B4.5 中间教师数据后再训练学生。

产物：

- `runs/b5_smoke/{best,last}.pth`、`config.yaml`、`metrics.csv`
- `runs/b5_smoke/eval/{metrics.json,grid_000.png}`（24 帧）
- `runs/b5_smoke/eval_teacher_compare/{metrics.json,grid_000.png}`（1 帧）

## 5. 测试覆盖

`tests/test_teacher_pairs.py`（11 个，全部通过）：

1. `first24` 生成 24 帧，motion/velocity 与驱动前 24 行逐位一致；
2. 生成目录可被 `ClipDataset(root, split="train")` 读取，sample 的 motion/frame 对齐；
3. `all` 在等长时取全长；
4. `all` 长度不一致时报出双方帧数，且不创建输出目录；
5. 教师视频不足 24 帧时报错；
6. 驱动参数不足 24 帧时报错；
7. `all --start 4 --end 28` 正确切片并重新编号；
8. 无 `params.npz` 时从 plan 重生成，motion 与 `generate_motion(plan)[:24]` 一致；
9. 既无 params 也无 plan 时报错；
10. 教师文件缺失时报错；
11. `--overwrite` 保护与重写。

## 6. 阻塞与下一步

**阻塞**：无。管线已通，样例已生成。

**限制**：

- 目前每个 H3 任务只有 24 帧对齐数据；`proto_1s` 仅 1 个 clip，不能用于
  任何有意义的训练/评估。`--frames all` 在当前 24 vs 124 数据上会按设计报错。
- 教师 clip 没有 `masks/` 和 `regions.npz`，所以 B5 smoke 不含 mask IoU、
  face/eye/mouth 指标；正式训练前建议从灰模 `data/pool512` 对应 clip 复制
  masks（同一批渲染，帧数 120 与教师 24 不一致，需要按窗口切片）或由教师
  画面分割生成，属 B4.5 数据放大时的工作。
- 直接向 H3 学生蒸馏不是 3.3 的主路线；本管线用于打通数据格式和 smoke，
  正式 B5 应使用 B4.5 中间教师在大量灰模帧上的输出。

**下一步（等 B4.5 放大数据后）**：

1. 把 B4.5 生成的 `(灰模帧, 鲸鱼娘帧, params)` 按同样目录格式落盘，
   `source` 改为 `midteacher`（或保留 `teacher` + `teacher_kind`）。
2. 按 5 秒全长生成数据后，用 `--frames all`（或 `--start/--end`）构造
   24/120 帧窗口；确认 H3 对齐窗口后再决定是否全片使用。
3. 正式训练时把 `max_steps`、`warmup_steps≈300`、`table_pyramid=5` 调回，
   并划出独立 val split；当前 config 的 `eval_splits=[]` 只适合 smoke。
4. 补 masks/regions，恢复 `val_metric=face_psnr` 与 face/eye/mouth 权重。
5. 在 B5 正式训练前，先用 1 个 clip 过拟合，确认 loss 能明显下降、grid 中
   灰模被鲸鱼娘外观替换，再扩到全量数据。
