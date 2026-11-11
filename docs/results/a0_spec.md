# A0 冻结内容索引

版本：`0.1.0`  
冻结日期：2026-11-11  
状态：规范与工具已就绪；A1 渲染产物（600/40/5 画面）由 Blender 管线生成后，再冻结测试集 manifest。

## 1. 冻结文件

| 内容 | 路径 | 说明 |
|---|---|---|
| Motion State v0 | `docs/spec/motion-state-v0.md` | 18 维顺序、范围、ARKit 52→18、18→Blender 映射 |
| 数据包格式 v0 | `docs/spec/data-format-v0.md` | 目录、`params.npz`、`meta.json`、PNG、manifest |
| 验收清单 | `docs/spec/acceptance.md` | P/A 阶段逐项验收 |
| Motion 代码 | `nru/motion.py` | `MOTION_VERSION = "0.1.0"`，`--selftest` |
| 程序化采样 | `nru/sampling.py` | `ClipPlan` / `make_plan` / `generate_motion` |
| Manifest 工具 | `nru/data/manifest.py` | SHA256 分块读取、build/verify/save/load |
| 指标 | `nru/metrics.py` | PSNR、SSIM、mask IoU、temporal flicker |
| 计划生成 | `scripts/make_clip_plans.py` | 600 训练 + 40 组合 + 5 动捕 |
| 动捕预处理 | `scripts/prepare_mocap_source.py` | FaceCap 52 列 → Live Link Face CSV |
| 冻结测试集 | `scripts/freeze_testset.py` | 生成/校验冻结 manifest |
| 数据审计 | `scripts/audit_dataset.py` | meta/params/PNG/plan/manifest 一致性 |
| 渲染编排 | `scripts/generate_pool.py` | 逐 plan 调用 Blender，支持并行/续跑 |
| Split v0 | `configs/split_v0.json` | clip 列表、逐维覆盖、检查结果、动捕来源 |

## 2. Split v0 统计

生成时间：`2026-11-11T02:57:08Z`（`configs/split_v0.json` 为准）。  
Motion State：18 维，5 秒，24 fps，120 帧。

| split | 段数 | 来源 |
|---|---:|---|
| `train` | 600 | `nru.sampling.make_plan`，seed `20261111 + i` |
| `combo_test` | 40 | 训练集未出现的“激活维集合 + 幅度档位” |
| `mocap_test` | 5 | AI-SPEAK 真实 ARKit 52 录制（CC BY 4.0） |

训练计划：每段 3–6 个面部激活维；相机 3 维按 `nru.sampling` 默认（70% 概率追加），
因此总激活维为 3–9。18 维每一维在训练集中出现次数均 ≥ 156（要求 ≥ 20）。

组合测试构成：4 段单维、6 段双维、30 段多维（4–6 个面部维，部分带相机维）。
单/双维用于参数响应扫描；这是测试集定义的一部分，尽管“至少 4 个维”与
“覆盖单维、双维、多维修饰”无法在同 40 段上同时满足，A0 选择覆盖三种探测类型。
多维段与训练集的激活维集合完全不重复；训练集与组合集在集合层面无交集，
且训练集中不存在相同的 `(维, 幅度档位)` 签名。

| # | 维 | 训练覆盖 | 组合覆盖 | 动捕覆盖 |
|---:|---|---:|---:|---:|
| 0 | `head_yaw` | 165 | 12 | 0 |
| 1 | `head_pitch` | 182 | 13 | 0 |
| 2 | `head_roll` | 185 | 8 | 0 |
| 3 | `eye_blink_l` | 191 | 18 | 3 |
| 4 | `eye_blink_r` | 188 | 19 | 3 |
| 5 | `eye_gaze_x` | 178 | 8 | 5 |
| 6 | `eye_gaze_y` | 161 | 10 | 5 |
| 7 | `brow_raise` | 156 | 9 | 5 |
| 8 | `brow_furrow` | 176 | 13 | 4 |
| 9 | `mouth_open` | 180 | 8 | 5 |
| 10 | `mouth_smile` | 180 | 13 | 5 |
| 11 | `mouth_frown` | 181 | 4 | 4 |
| 12 | `mouth_o` | 175 | 13 | 5 |
| 13 | `mouth_u` | 162 | 13 | 5 |
| 14 | `mouth_close` | 190 | 11 | 5 |
| 15 | `cam_orbit_x` | 434 | 16 | 0 |
| 16 | `cam_orbit_y` | 434 | 13 | 0 |
| 17 | `cam_distance` | 434 | 14 | 0 |

所有计划生成后都通过：范围合法、首帧 motion 全 0、首帧 velocity 全 0、
`num_frames = 120`、`fps = 24`。`configs/split_v0.json` 的 `checks` 记录了这些结果。

## 3. 测试集定义

### `combo_test`（40 段）

- 训练中未出现的参数组合；以“激活维集合 + 每维幅度档位”定义。
- 幅度档位：`low`（0.35–0.55）、`mid`（0.55–0.80）、`high`（0.80–1.00）；
  有符号维额外记 `+`/`-`。
- 拒绝采样：新集合不得等于任一训练计划、不得与其他组合重复；
  幅度签名同样不得与训练集重复。
- 每段 5 秒、24 fps、120 帧、256×256、含 mask。

### `mocap_test`（5 段）

- 来源：**AI-SPEAK**（Zenodo `10.5281/zenodo.20310208`，CC BY 4.0）。
  5 位不同说话人的真实 ARKit 52 系数（FaceCap 导出），60 fps。
- 每段取 4.5 秒真实窗口，前置 0.5 秒中性帧，共 5 秒；`read_arkit_csv()` 读取，
  线性重采样到 24 fps，clamp 到合法范围。
- 头部三维与相机三维固定为中性：源 CSV 只有面部系数，没有头部/相机。
- 原始 CSV、归一化 CSV、SHA256、说话人与窗口记录在
  `data/mocap_source/index.json`；授权与引用见 `data/mocap_source/README.md`。
- 如果将来没有可用的授权真实数据，`make_clip_plans.py --force-standin` 会生成
  确定性的 `stand-in` 曲线，并在 plan、split config 和报告中明确标注
  `stand-in`。本次运行使用的是真实录制，`mocap.source_kind = "real"`。

## 4. 生成与验收命令

```powershell
# 1) 计划（幂等；--clean 会重建 data/plans 下的 json/npz）
.venv\Scripts\python.exe scripts\make_clip_plans.py --clean

# 2) 动捕源（仅当 raw/ 已存在；不联网）
.venv\Scripts\python.exe scripts\prepare_mocap_source.py

# 3) 渲染（当前 Blender 脚本就绪后；先 dry-run）
.venv\Scripts\python.exe scripts\generate_pool.py --dry-run --limit 1
.venv\Scripts\python.exe scripts\generate_pool.py --workers 4 --resume
.venv\Scripts\python.exe scripts\generate_pool.py --splits combo_test,mocap_test --workers 2 --resume

# 4) 审计（有错误时退出码 1）
.venv\Scripts\python.exe scripts\audit_dataset.py --root data\pool --manifest data\manifests\pool_v0.json --report docs\results\a1_audit.md

# 5) 冻结测试集（必须在渲染完成后执行一次）
.venv\Scripts\python.exe scripts\freeze_testset.py
.venv\Scripts\python.exe scripts\freeze_testset.py --verify

# 6) 测试
.venv\Scripts\python.exe -m pytest tests\test_sampling.py tests\test_manifest.py -q
```

`generate_pool.py` 的 Blender 基础命令为：

```text
blender.exe -b assets/grey_model.blend -P blender/render_clip.py -- ^
  --plan-json <plan> --out-dir <data/pool/...> --frames 120 --fps 24 ^
  --resolution 256 --mask
```

编排器额外追加 `--split <train|combo_test|mocap_test>` 和
`--source procedural|combo|mocap`（保证 `meta.json` 的 split/source 正确）；
对 `mocap_test` 还会追加 `--motion-npz <plan.extra.motion_npz>`，避免渲染器把动捕段
误程序化生成。`--motion-npz` 是 `blender/render_clip.py` 已支持的参数。
这三个是渲染器已支持的显式参数；缺少 `--split/--source` 时渲染器默认写
`train/procedural`，会导致 meta 错误。

日志与进度/失败清单在 `data/logs/`：`generate_pool_<run_id>.json` 和
`generate_pool_report.json`（最新一次）。单个 clip 日志在 `data/logs/pool/<split>/`。

## 5. Manifest 与冻结规则

- `build_manifest(root, name, extra)` 递归扫描含 `meta.json` 的 clip 目录，
  分块计算 `meta.json`、`params.npz`、全部 frame PNG、全部 mask PNG 的 SHA256；
  每个 clip 另有一个合并 `sha256`。`frames_sha256` / `mask_sha256` 是
  按文件名排序的聚合摘要，支持任意大小文件。
- `verify_manifest(manifest, root)` 逐项重算并检查：文件存在、连续帧号、
  数量、meta 字段、`params.npz` 形状、全部 SHA256、总数统计。返回空列表即通过。
- `freeze_testset.py` 生成 `data/manifests/combo_test_v0.json` 和
  `mocap_test_v0.json`，额外写 `frozen_at`、`frozen_by`、`source_root`。
  默认要求 combo=40、mocap=5；数量不足会拒绝冻结（`--allow-partial` 仅供测试）。
  已存在的冻结文件默认拒绝覆盖；测试集只允许新增版本文件（`*_v1.json`）。
- 测试 `tests/test_manifest.py` 覆盖“人为改一个字节必须报错”的临时副本场景。

**当前状态**：`data/pool/combo_test` 与 `data/pool/mocap_test` 尚未渲染，
冻结脚本会以退出码 2 报 `WAITING`；这是 A1 渲染完成后的步骤，不能提前冻结空集。

### A0 smoke 验证（已完成）

`generate_pool.py --limit 1` 已实际调用 Blender 渲染了：

- `data/pool/train/clip_000000`：120 帧、256×256、frames+masks、耗时 58.7 s；
- `data/pool/mocap_test/mocap_000000`：120 帧、256×256、frames+masks、耗时 68.6 s，
  验证了 `--motion-npz` 真实动捕路径。

`scripts/audit_dataset.py` 对两段的审计结果均为 **0 errors / 0 warnings**
（训练报告：`docs/results/a0_smoke_audit.md`；动捕报告：
`docs/results/a0_smoke_audit_mocap.md`），包括 params 与 plan 逐值一致、
动捕 params 与 plan npz 逐值一致、帧号连续、PNG 尺寸、manifest SHA256 与
meta.params_sha256。其余 599 段训练、40 段组合、4 段动捕尚未渲染。

## 6. 指标脚本

```powershell
# 逐帧 PSNR / SSIM（目录内同名 PNG 一一对应）
.venv\Scripts\python.exe -m nru.metrics --pred <pred_dir> --target <target_dir> --out docs\results\eval.json

# 代码中同时计算 mask IoU：
python -c "from nru.metrics import evaluate_arrays; ..."
```

`nru.metrics.mask_iou(pred, gt)` 与 `evaluate_arrays(pred, target, alpha, mask)`
可直接用于遮罩 IoU。注意：当前 `nru.metrics.py` 的命令行虽然接受 `--mask`，
但 `main()` 尚未把它传给 `evaluate_arrays()`；CLI 的 mask IoU 需要主代理确认后
补齐（本次 A0 不修改 `nru/metrics.py`，以免越过子代理边界）。

## 7. 版本变更规则

1. 任何 18 维字段的增删、顺序变化、范围变化：
   - 改 `nru/motion.py` 的 `MOTION_VERSION`（如 `0.2.0`）；
   - 新增 `docs/spec/motion-state-v0.2.md` 与 `data-format-v0.2.md`，保留 v0；
   - 重新生成计划到新目录/新 split 文件，旧计划不得原地修改；
   - 重新渲染、重新冻结 manifest（新文件名）。
2. 仅新增 manifest 字段/工具行为且不改变数据语义：提升 `MANIFEST_VERSION`
   （`nru/data/manifest.py`）的 patch/minor，并更新本文档。
3. 测试集一旦冻结：不得覆盖；只能新增 `combo_test_v1.json` / `mocap_test_v1.json`
   并记录冻结原因。`--force` 只用于修错，不得用于绕过版本管理。
4. 计划目录 `data/plans/` 被 `.gitignore` 忽略（`data/`）；不要把 600 段计划
   提交进 git。`configs/split_v0.json` 是可提交的 split 索引，可据此重跑
   `make_clip_plans.py` 复现计划。

## 8. 已知边界

- A1 渲染脚本 `blender/render_clip.py`、`assets/grey_model.blend` 由 Blender
  子代理负责；本子代理只验证了命令拼装（`generate_pool.py --dry-run`）。
- 计划 JSON 是渲染器的输入契约：程序化/组合段用 `style = "minjerk"` 和
  `active_dims/amplitudes`；动捕段 `style = "mocap"`，`extra.motion_npz`
  指向预生成的 `(120,18)` Motion State，`extra.motion_sha256` 固定其字节。
- 所有 `mocap_test` 的 `params.npz` 必须逐位等于 `extra.motion_npz`；
  `audit_dataset.py` 会检查。
