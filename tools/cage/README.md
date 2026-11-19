# tools/cage/

从 VRM 重建正式资产（`tmp/mingyue_5000.sru`，MD5 `f399d243c28851d43e8111feb4805bf7`）
用的控制笼；也可以给新模型建一套笼。全部是离线工具，`sru/` 不 import 这里。

## 文件

| 文件 | 做什么 |
|---|---|
| `base.py` | 整套基础笼构建（原 M2.4b）：预算表、规则网格 / 模板 / 弦收缩 / 荷叶边 / 小球路线，写 `unit.npz`、`orig/`、`_manifest.json`、`_summary.json`。 |
| `build.py` | 入口。`rebuild`：按 `official.json` 建基础笼 + 逐分量替换 + 拟合；`probe`：单分量的路线 / 点数 / 误差标定。 |
| `official.json` | 正式笼的重建配置：90 个单元的目标点数、路线、逐分量替换与全部阈值。只有名字和数字，没有几何。 |
| `rd.py` | 弦收缩建笼 `build_quadsimp_cage`、自动取景、单分量渲染与参考图（体检和 probe 共用）。 |
| `components.py` | 按连通分量切开 / 拼回笼；现有笼的分量点数与几何。 |
| `audit.py` | 质量体检：逐单元逐分量取景，量 IoU / 深度 / 颜色 / 残差 / 翻面 / 折角。 |

## 工具链

1. **拆单元**：`sru.asset.parts.build_unit_set` 把 VRM 按材质 / prim 拆成 90 个单元，
   每个单元再拆成连通分量。
2. **按分量选路线和点数**：`base.allocate` 用 5000 档预算表给每类单元目标点数；
   每片按几何性质走 `grid / sheet / rim / tube / template / quadsimp / faceted /
   blob / quad / keep+pin`。正式笼的逐单元预算和阈值在 `official.json`。
3. **弦收缩 / 模板 / 条带**：`rd.build_quadsimp_cage`（沿非流形边拆片、折痕检测、
   三角配对、共用预算收缩、极限位置贴回原曲面、退化三角形写成退化四边面）。
4. **逐分量替换**：正式笼的基础构建里下身单元还是旧的坏鞋；`official.json` 的
   `replacements` 用误差分配后的 7 个分量笼替换它（两只鞋各 165 / 147 点）。
5. **拟合**：`sru.asset.fit.run_fit` 对需要拟合的单元做 Loop–Schaefer 模板最小二乘；
   弦收缩 / 条带单元的 `no_fit=1`，直接沿用建笼结果。
6. **质量体检**：`python -m tools.cage.audit --asset ...` 出逐分量表与拼图。

## 常用命令

重建正式笼（输出到新目录，不覆盖 `tmp/cage_mix`、`tmp/fit_mix`、`tmp/cage_grid`）：

```bash
python -m tools.cage.build rebuild --config tools/cage/official.json \
    --out tmp/cage_rebuild/official
# 输出：tmp/cage_rebuild/official/cage（笼）、fit（拟合）、base（基础笼，可复用）
```

再编译并核对 MD5：

```bash
python -m sru.asset.compile --budget 5000 \
    --cage-dir tmp/cage_rebuild/official/cage \
    --fit-dir tmp/cage_rebuild/official/fit \
    --out tmp/cage_rebuild/rebuild.sru
```

META 记录目录字符串，所以与正式资产的 MD5 只在 `cage_dir` / `fit_dir` 两行不同；
逐 chunk 比对时剔除 META（见 `tmp/refactor/STEP3A.md`）。

给新模型建笼（先改 `official.json` 的 `model` 或直接传 `--model`；预算表在
`base.TIER`）：

```bash
# 只建基础笼（不套正式笼的下身替换、不拟合）
python -m tools.cage.base --budget 5000 --model path/to/New.vrm \
    --out-dir tmp/new_model/base

# 如果新模型也要逐分量替换 + 拟合：复制 official.json 改 units/replacements 后
python -m tools.cage.build rebuild --config path/to/new_model.json \
    --out tmp/new_model --model path/to/New.vrm
```

单分量 probe（逐路线逐档打印距离 / 轮廓 / 合成误差；需要 `tmp/cage_grid/5000`
作为「现有点数」参考）：

```bash
python -m tools.cage.build probe --unit lower_body_Body_p1 --comp 1 2
```

质量体检：

```bash
python -m tools.cage.audit --asset tmp/cage_rebuild/rebuild.sru \
    --out tmp/cage_rebuild/audit --backend cuda --size 320 --top 20
```

## 耗时（本机 2026-11-19，RTX 机器 CPU）

| 步骤 | 实测 |
|---|---:|
| 基础笼 90 单元（`base.py`） | 3 分 20 秒 |
| 逐分量替换（下身 7 个分量） | 3 秒 |
| 拟合 90 单元（`sru.asset.fit.run_fit`） | 41 秒 |
| 重建合计（`build.py rebuild`） | 约 4 分钟 |
| 正式资产编译（对照用，`sru.asset.compile`） | 约 13–16 分钟 |
| 单分量 probe | 1–5 秒 |

## 依赖

- Python（`.venv/`）：numpy、scipy（KD 树 / 稀疏方程 / ConvexHull）、Pillow（probe
  的轮廓栅格）、`sru` 包。
- **不需要 Blender**。Blender 只用于已暂停的 QuadriFlow / remesh 实验，已从仓库删除。
- 输入：VRM 模型（默认 `../deepseek-chan-vrm/DeepSeek-chan.vrm`）。
- 正式笼的 3 个 `keep+pin` 小件（额头 / 鼻子 / 未识别脸片）需要 M2.3 的老笼
  `tmp/cage_quad/5000`；丢了 tmp 的话这 3 个单元无法逐位重建（见下）。

## 与 `sru.asset.compile` 的接口

`compile --cage-dir D --fit-dir F` 只要求两个目录里各有 `<safe_name>.npz` 和
`_manifest.json`；`D/orig/<safe_name>.npz` 给原网格。笼 npz 的字段：

| 字段 | 含义 |
|---|---|
| `vertices (N,3) float64` | 控制点 |
| `quads (Q,4) int32` | 四边面（三角形写成退化四边面 `[a,b,c,c]`） |
| `cage_comp (N,) int32` | 每个控制点属于哪个原网格连通分量 |
| `orig_comp (M,) int32` | 每个原顶点属于哪个分量 |
| `crease_edges (K,2) int32` | 折痕边 |
| `pin_boundary` / `no_fit` / `double_sided` | 标志位 |

拟合 npz 字段：`vertices`、`quads`、`target`。`no_fit=1` 的单元 fit 文件是笼的拷贝。

## 已知限制

- **建笼布局研究已暂停**（计划书已定事项第 23 条）：不再做 QuadriFlow、自适应
  弦收缩、局部细分。这里只保留能重建正式笼的生产路线。
- 正式笼的 `official.json` 是溟月模型专用：单元名、目标点数、下身 7 个分量的
  替换都绑定这一份 VRM。换模型要重新定预算与替换，不能直接套用。
- 3 个 `keep+pin` 单元（`face_forehead_Head_p0` / `face_nose_Head_p0` /
  `face_unknown_Head_p0`）来自 M2.3 老笼，仓库里没有从 VRM 重建它们的代码；
  需要 `tmp/cage_quad/5000` 的对应 npz。其余 87 个单元可以从 VRM 逐位重建。
- 下身替换的组件顺序（`[5,6,0,2,3,4,1]`）和 blob 分量的「用整单元原网格再对齐
  一次绕向」是正式笼的实测结果，不是通用规则；新模型不要照抄。
- 资产里的 META 记录 `cage_dir` / `fit_dir` 字符串，所以重建产物与正式资产的
  MD5 不会相等；逐 chunk（剔除 META）比对为逐位相同。
- `probe` 需要一份现有笼目录（默认 `tmp/cage_grid/5000`）来取「当前点数」；
  丢了 tmp 时 probe 只能给绝对目标点数，不能给相对档位。
