# 验收与评估

定位：所有「画面对不对」的数字都在这里定义与复现。原则只有三条：

1. **参考只有两个**：原三角网格在同一相机下的光栅（几何/深度/颜色），和 `vrm-viewer/`
   的 capture 画面（外观）。不改参考去迁就金模型。
2. **每个数字实测，达不到就写达到了多少**，不改验收线。
3. **基线可复核**：正式资产有固定 MD5，画面有基线快照，测试数量有名单。

工具都在 `tools/`（用法见 `tools/README.md`），输出默认写 `tmp/<工具名>/`，不再写 `docs/images/`。

## 1. 镜头与机位

三个标准验收镜头（800×600，M2.5 起固定）：

| 镜头 | eye → target | fov |
|---|---|---:|
| `upper`（主验收镜头） | (0, 1.40, 1.75) → (0, 1.40, 0) | 30° |
| `face` | (0, 1.50, 0.55) → (0, 1.50, 0) | 25° |
| `full` | (0, 0.90, 3.40) → (0, 0.90, 0) | 30° |

G4 七机位在此之上加 `back`、`side`、`hair`、`hand`（见 [shading-shadow](shading-shadow.md) 第 6 节）。

整套评估（`tools/evaluate_asset.py`）默认还跑：

- 两个近景：`face_closeup` 420×420（按脸皮包围盒自动取景）、`mouth_closeup` 480×480（fov 4°）；
- 24 个环绕视角：胸像与全身各 8 个水平方位（0°/45°/…/315°）+ 4 个 20° 俯视方位，512×512；
- 可选表情转移（`--rig`）与变形后不裂。

## 2. 指标定义

- **轮廓 IoU**：两边 mask 的交并比。mask 是「非背景」像素。
- **类别一致率**：两边都覆盖的像素里，材质类别相同的比例。类别表 20 组（脸皮、眼白、虹膜、
  高光、眉、睫、口内四类、主发块、摇摆束、上衣、下身、裙摆、身体皮肤、后脑、鲸尾、丝带、配饰、其它）。
- **深度中位 / 95 分位**：对**原三角网格在同一相机下的 z-buffer 光栅**比较，不是查看器深度
  （查看器 capture 不导出深度）。单位 mm。
- **颜色（原口径）**：两边覆盖且类别一致的像素，RGB 三通道绝对差的平均，sRGB 0–255。
- **颜色（1 像素口径）**：同一批像素，在参考图 3×3 邻域（只看参考有覆盖的像素）里取最接近的颜色
  算绝对差。这个口径偏宽，报告时两套数字并列。2026-11-16 起以 1 像素口径为验收线，原口径照旧报告。
- **孤立色点**：先按 1 像素口径取颜色差；>40 且 3×3 窗口里超过阈值的像素 ≤4 个，记一个孤立色点。
  用来抓减点/换档后冒出来的单像素红点、白点。
- **孔洞率**：参考覆盖但金模型深度为 −1。贴着参考背景的孔算轮廓孔，其余算内部孔；
  内部孔里落在面片边界一圈的算接缝孔。验收线：内部孔洞 < 0.05%；
  轮廓相对像素中心参考帧的平均有符号偏移 ≤ 0.25 px。原口径总孔洞率继续报告，不作过线条件。
- **公共边一致**：同一帧里跨面片的公共边逐行比较采样点位置/深度（Q4 单位），统计不一致行数。
- **运动孔洞**：参考是同一帧、同一组**变形后**面片控制点的像素中心参考帧（不是原网格）。

![三镜头：全身（左查看器 / 右 SRU）](images/shot_full.png)

![三镜头：脸](images/shot_face.png)

## 3. 烘焙验收（`tools/evaluate_bake.py`）

三镜头、800×600，参考 = 原三角网格光栅。正式资产现行值（2026-11-18，带位移）：

| 镜头 | IoU | 类别一致率 | 深度中位 / p95 (mm) | 颜色 1px / 原口径 |
|---|---:|---:|---:|---:|
| upper | 0.9859 | 0.9802 | 0.344 / 3.47 | 2.92 / 6.28 |
| face | 0.9996 | 0.9737 | 0.082 / 0.85 | 2.97 / 4.73 |
| full | 0.9908 | 0.9932 | 0.373 / 5.23 | 3.79 / 8.09 |

```bash
.venv/Scripts/python.exe -X utf8 -m tools.evaluate_bake --asset tmp/mingyue_5000.sru
```

输出 JSON 与并排图到 `tmp/evaluate_bake/`（默认），三镜头约 140 s。

## 4. 整套评估与判定（`tools/evaluate_asset.py`）

```bash
# 完整评估（三镜头 + 两个近景 + 24 环绕，约 3 分钟）
.venv/Scripts/python.exe -X utf8 -m tools.evaluate_asset --asset tmp/m262_shoe.sru \
    --tag m262_shoe --baseline tmp/m248_eval/m249_zero.json

# 只判定已有的评估 JSON（不渲染）
.venv/Scripts/python.exe -X utf8 -m tools.evaluate_asset --judge tmp/m248_eval/m262_shoe.json
```

**判定规则**（相对旧模式基线 `m249_zero.json`，2026-11-17 起）：

| 指标 | 允许 |
|---|---|
| IoU / 类别一致率 | 每项下降 ≤ 0.0005 |
| 深度中位 / 95 分位、颜色两种口径 | 每项上升 ≤ 2% |
| 孤立色点 | 每项 ≤ max(+2 个, +2%)；嘴部近景另按正式资产 1.0 +2 判 |
| 表情转移 | 40/40 |
| 变形后内部孔洞 | ≤ 0.05%（只在最终配置上跑） |

正式资产 / 候选资产的整套评估是 **79 项**（三个镜头 + 两个近景 + 24 环绕的平均与最差 +
表情/变形），早期配置是 77 项（没有两个近景）。当前正式资产 79/79；历史候选 `z2` 73/77 未全过，
所以没投产。判定的基线资产与 JSON 不在仓库里，见 [rtl-handoff.md](rtl-handoff.md)。

![G4 放大细节页](images/final_details.png)

## 5. 表情 / 绑定验收（`tools/check_rig.py`）

41 个表情逐个把权重设为 1，比较面片曲面与原网格对应形态：脸部单元池化中位 ≤1.5× 中性；
另有严格口径（每个实际运动单元单独 ≤1.5× 自身中性）。

```bash
.venv/Scripts/python.exe -X utf8 -m tools.check_rig --budgets 5000 --no-images
```

正式资产 **40/40**、`strict_failed = []`、中性曲面误差中位 0.0753 mm（2026-11-18，约 330 s）。

## 6. 动画 / 孔洞验收

```bash
.venv/Scripts/python.exe -X utf8 -m tools.check_motion_holes --clips turn --frames 2 --disp
.venv/Scripts/python.exe -X utf8 -m tools.check_dims --no-images
.venv/Scripts/python.exe -X utf8 -m tools.check_spring --no-images
```

- 18 维响应：`check_dims`，18/18；相机三维没有笼响应（设计如此），所以笼响应 15/18。
- 摇摆骨骼：`check_spring`，关节最小有符号距离、穿入列表、每帧耗时。
- 运动孔洞：`check_motion_holes`，内部孔洞、轮廓偏移、公共边不一致（见 [animation](animation.md) 第 7 节）。

![运动孔洞掩码（look_around 脸）](images/holes_look_around_face.png)

## 7. 阴影与画质评审

- 单层阴影用「阴影掩码 IoU / 边界距离 / 面积比」与查看器比；同源真值另算漏光与错误自阴影。
- 深度阴影对 64 子样本离线参考算 MAE / p95 / 齿宽 / 齿深。
- G4 由用户看图：七机位三联图 + 动态联系表 + 放大细节页。数字只作参考，决策是主观的
  （2026-11-19 通过）。

```bash
# 七机位（需要查看器截图；没有时只出 SRU 帧并报错提示）
.venv/Scripts/python.exe -X utf8 -m tools.render_review --viewer-dir tmp/g4/viewer --size 800 600
```

![M4.3 与离线参考的误差曲线](images/dsm_mae.png)

![M4.3 光向扫描](images/dsm_sweep.png)

## 8. 通用 OBJ 验收（`tools/evaluate_obj.py`）

Spot 奶牛（5856 三角形，公有领域）16 视角 + 两个特写，512²：

```bash
.venv/Scripts/python.exe -X utf8 -m tools.evaluate_obj --assets tmp/spot_600.sru --images
```

600 片（实际 583）：IoU 0.9864（最差 0.9808）、深度 p95 15.34 mm、颜色 1.67、孤立色点 165.2。

![Spot：原模型 | 面片资产](images/obj_cmp_side.png)

## 9. 基线快照与复核

重构（2026-11-19）留下了 `tmp/refactor/baseline.json`：茶壶/圆环 800×600 的
`depth/normal/patch_id/u/v/gbuffer/color` sha256 + stats；`render_lit` 三种阴影的 RGB/可见性
sha256（`tmp/m41_shade.sru` + upper 400×300）；M2.5 三镜头；M2.6 40/40 与逐表情；
pytest 名单；正式资产 MD5。重构前后**时间字段外 0 处差异**。

复核顺序（新机器或大改后）：

```bash
.venv/Scripts/python.exe -m pytest                      # 502 项，2026-11-19 为 63.5 s（预算 100 s）
md5sum tmp/check.sru                                    # f399d243c28851d43e8111feb4805bf7
.venv/Scripts/python.exe -X utf8 -m tools.evaluate_bake --asset tmp/mingyue_5000.sru
```

`tmp/refactor/baseline.py` 可重跑基线（只改 import 与工具名）。时间字段
（`timings_s`、`render_s`、`seconds`、`created`、`git_head`）不参与比较。

## 10. 结果怎么记录

**不再按里程碑编号建结果文档。** 每次实验的结论写进对应子系统的现状文档（本套八份之一），
或新增一份按子系统命名的文档；实验脚本放 `tmp/` 或分支里，不进 `tools/`。
`tools/` 只保留可重复运行的构建/验收工具。测试按被测模块/子系统命名。
提交前核对基线：全量 pytest 通过、正式资产 MD5 不变（改了资产默认才允许变，并要写明原因）。

## 11. 试过但没采用的路线

- **用查看器深度当深度参考**：查看器 capture 不导出深度，深度一律对原三角网格光栅。
- **画面差 >8 的阴影重合度口径**：只认强阴影，已改为可见性图掩码（IoU 从 0.347 变 0.760）。
- **点采样参考帧**：它会把轮廓外胖半个像素，已改为像素中心口径（M1.7 第三轮）。
- **只跑三个正面镜头**：会漏掉环绕视角的颜色/轮廓退化，整套评估固定加 24 个环绕。
- **按里程碑编号写结果文档**：已废弃，改成本套现状文档（历史见标签 `pre-refactor-2026-11-19`）。

历史细节（每个数字的口径演变、候选资产逐项）见标签 `pre-refactor-2026-11-19` 里的
`m2_5_bake.md`、`m2_48_global_allocation.md`、`m2_62_candidate_checks.md`、`g4_review.md`。
