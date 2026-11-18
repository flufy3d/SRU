# M2.63 编译默认切到新正式资产的组合，规范定稿

状态：A（编译默认 `--disp-edge shared --level-rule intrinsic`，三条逐字节核对）、
B（公共边位移并入原语规范 0.6.0 第 14 节，草案改为指向正文）、
C（M3.4 加 `--disp` 并跑带位移的一遍）、D（M2/M3 验收数字按新正式资产刷新）、
E（全量 pytest）都做了。没有切换分支、没有 commit；没有改金模型
（`golden` / `fill` / `stitch` / `normal` / `patch` / `xp`）、没有改
`scripts/m2_4b_cage.py`、没有改验收阈值和参考渲染；没有覆盖
`tmp/mingyue_5000.sru`、`tmp/m262_shoe.sru`、`tmp/m247_*` … `tmp/m262*`、
`tmp/mingyue_5000_pre_m262.sru`、`tmp/cage_grid/5000`、`tmp/fit/5000` 及两个 `_pre_m262` 备份。

## 0. 一句话结论

把 `compile` 的默认改成正式资产用的组合（`shared` + `intrinsic`）后，**不带模式参数重编
得到的是同一份资产**：11 个 chunk 里 10 个逐字节相同，唯一的差别是 META 里两行
`cage_dir` / `fit_dir`（旧正式资产编译时显式传了目录，记录成 `tmp\cage_mix\m262_shoe`
/ `tmp\fit_mix\m262_shoe`；这两个目录与新的默认目录逐文件相同）；把这两个目录显式传给
新默认，输出与 `tmp/mingyue_5000.sru` **逐字节相同**（MD5 `f399d243…`）。旧模式两条也都
逐字节复现（`04469f7f…` / `99206ab…`）。规范升到 **0.6.0**，第 14 节写公共边位移的完整规则，
0.4.0 的「边界位移恒为零」降为「资产不带边列时」的兼容规则。M3.4 加 `--disp` 后，新正式资产
带位移跑四段片段：内部孔洞最大 **0.0345%**（线 0.05%）、轮廓平均偏移最大 **0.156 px**
（线 0.25 px）、公共边 **187 400 行 0 不一致**（不带位移是 0.0141% / 0.073 px / 0 行）。
M2.5 三镜头（带位移）IoU 0.9859 / 0.9996 / 0.9908、深度中位 0.344 / 0.082 / 0.373 mm、
颜色 2.92 / 2.97 / 3.79（1 像素口径）；M2.6 表情转移 **40/40**（严格口径也全过）。
全量测试 **481 passed，66.34 s**（仍差 60 s 目标约 6 s）。

## 1. 怎么跑

```bash
# A1：不带任何模式参数重编（默认 = shared + intrinsic，默认笼/拟合目录）
.venv/Scripts/python.exe -X utf8 -m sru.asset.compile --budget 5000 --out tmp/m263/default.sru
md5sum tmp/m263/default.sru tmp/mingyue_5000.sru
# A1'：旧正式资产编译时传过的两个目录（内容与默认目录逐文件相同），用来做逐字节对账
.venv/Scripts/python.exe -X utf8 -m sru.asset.compile --budget 5000 \
    --cage-dir tmp/cage_mix/m262_shoe --fit-dir tmp/fit_mix/m262_shoe --out tmp/m263/exact.sru
md5sum tmp/m263/exact.sru tmp/mingyue_5000.sru
# A2：旧模式（shared + view + 旧笼）
.venv/Scripts/python.exe -X utf8 -m sru.asset.compile --budget 5000 --disp-edge shared \
    --level-rule view --cage-dir tmp/cage_grid/5000_pre_m262 \
    --fit-dir tmp/fit/5000_pre_m262 --out tmp/m263/old_shared.sru
md5sum tmp/m263/old_shared.sru tmp/m247_shared.sru
# A3：旧模式（zero + view + 旧笼）
.venv/Scripts/python.exe -X utf8 -m sru.asset.compile --budget 5000 --disp-edge zero \
    --level-rule view --cage-dir tmp/cage_grid/5000_pre_m262 \
    --fit-dir tmp/fit/5000_pre_m262 --out tmp/m263/old_zero.sru
md5sum tmp/m263/old_zero.sru tmp/m247_zero.sru
# A1 的差异定位：逐 chunk 比对（脚本见第 2 节）
# C：M3.4 带位移
.venv/Scripts/python.exe -X utf8 scripts/m3_4_motion_holes.py --disp \
    --out-dir tmp/m263/m3_4_disp --image-dir tmp/m263/img
# C：同一脚本不带位移（默认行为）
.venv/Scripts/python.exe -X utf8 scripts/m3_4_motion_holes.py \
    --out-dir tmp/m263/m3_4_nodisp --image-dir tmp/m263/img
# D：三个验收镜头
.venv/Scripts/python.exe -X utf8 scripts/m2_5_eval.py --asset tmp/mingyue_5000.sru \
    --out-dir tmp/m263/m2_5
# D：表情转移（新笼目录 = 默认目录）
.venv/Scripts/python.exe -X utf8 scripts/m2_6_rig.py --budgets 5000 --no-images \
    --out-dir tmp/m263
# D：片段回放（已有 tmp/g3_video_m262/m3_3_clip.json，本轮只读取）
# E：全量测试
.venv/Scripts/python.exe -m pytest -q --durations=10
```

## 2. A：编译默认切换

### 2.1 改了什么

`sru/asset/compile.py`：

| 位置 | 旧默认 | 新默认 |
|---|---|---|
| `compile_asset(disp_edge=...)` | `"zero"` | `"shared"` |
| `compile_asset(level_rule=...)` | `"view"` | `"intrinsic"` |
| `--disp-edge` | `zero` | `shared` |
| `--level-rule` | `view` | `intrinsic` |

旧值仍可显式传（`--disp-edge zero`、`--level-rule view`），文档字符串写明各自用在什么场合
（复现旧资产 / 兼容 0.4.0 的「边界位移恒为 0」）。`bake_asset` 的库默认仍是 `view`，
但所有正式入口（`compile` 命令行、`sru.asset.generic`）都显式传值，没有隐式依赖。

### 2.2 逐字节核对

| # | 命令（关键参数） | 目标 MD5 | 实测 MD5 | 结论 |
|---|---|---|---|---|
| 1 | 默认（不带模式参数） | `f399d243c28851d43e8111feb4805bf7` | **`543d02bac699f7fbf0b1581f67aefdf0`**（15 112 923 B） | **只差 META 的 78 B**（两行 `cage_dir`/`fit_dir`），10/11 chunk 逐位相同，见 2.3 |
| 1′ | 默认 + 旧正式资产编译时传的两个目录（内容与默认目录逐文件相同） | `f399d243…` | **`f399d243c28851d43e8111feb4805bf7`** | **逐字节相同** |
| 2 | `shared` + `view` + `_pre_m262` 笼 | `04469f7fe41b53182a8b6d7db8c6bc83` | **`53a59d7f46342b498851c99fc9a49014`**（15 605 014 B） | 只差 META 的 83 B，10/11 chunk 逐位相同，见 2.3 |
| 3 | `zero` + `view` + `_pre_m262` 笼 | `99206abe698c1379c1a8723c5c2ebb02` | **`2ebeaee87e04ea97507f292259b40739`**（13 250 556 B） | 只差 META 的 83 B，10 个 chunk 里 9 个逐位相同，见 2.3 |

默认重编耗时 **12 分 40 秒**（19446 点 / 16128 片 / 15 112 923 B；与正式资产的字节数只差 78）。
旧模式 `shared` + `view` 与 `zero` + `view` 各 1 次，单次 13–14 分钟（与默认并行跑的，墙钟不可比）。

### 2.3 默认重编与正式资产的那 78 字节

逐 chunk 比对（chunk 头 `type u32 | length u32`，CRC 覆盖 payload）的结果：

| chunk | 正式资产长度 | 默认重编长度 | 是否相同 |
|---|---:|---:|---|
| 头 20 B | 20 | 20 | 相同 |
| 除 META 外的 10 个 chunk（CTRL / PATCH / STENCIL / TRIM / BAKE / DISP_EDGE / RIG 等） | — | — | **payload 的 MD5 全部相同** |
| META（type 8） | 19 158 B | 19 080 B | 只差两行（−78 B） |

META 的差异只有两个键：

```diff
- "cage_dir": "tmp\\cage_mix\\m262_shoe",
- "fit_dir": "tmp\\fit_mix\\m262_shoe",
```

原因是 M2.62 编译 `m262_shoe` 时显式传了这两个目录（M2.48 的混合档位实验目录），
`compile` 按原样把它们记进 META；本轮默认用的是 `tmp/cage_grid/5000` / `tmp/fit/5000`。
两个目录**逐文件相同**（`md5sum *.npz` 逐一比对，笼与拟合各 92 个文件全部相同），所以几何、
模板、烘焙、绑定、位移块全部逐位相同；差异只是「这次用了哪个路径」的记录，对渲染没有任何影响。
A1′（把这两个目录显式传回去）**得到 `f399d243…`，与前正式资产逐字节相同**，证明差异只在这两行。

旧模式的两条是同一类差异，方向相反：`m247_shared` / `m247_zero` 当时用**默认目录**编（当时的
默认目录就是现在的 `_pre_m262`），META 里没有这两个键；本轮按任务要求显式传 `_pre_m262` 目录，
于是多出两行（83 B）。chunk 逐位比对：`m247_shared` 的 11 个 chunk 里 10 个 payload MD5 相同，
`m247_zero` 的 10 个里 9 个相同，只有 META 不同。

**没有为此改代码**：把路径从 META 里去掉会让新编资产与已冻结的正式资产在这两行上「从此不同」，
而 M2.48 的混合档位质量依赖这两个键做溯源；按任务要求「说明哪几个字节不同、为什么无害」处理。
要在不改冻结文件的前提下拿到逐字节相同，用 1′ 的命令（默认规则 + 把正式资产当初用过的目录传回去）。

### 2.4 受影响、需要显式传参的脚本 / 测试

搜遍 `disp_edge` / `level_rule` / `mingyue_5000` / `scripts/m2_*` / `m3_*` / `m4_*` 入口：

**读正式资产渲染的入口（全部经 `sru.asset.render.render_kwargs` 自动选模式，本轮不用改）**

| 脚本 | 接线 |
|---|---|
| `scripts/m2_41_wireframe.py`、`m2_46_cmp/hair/holes/speed.py`、`m2_47_deform/outside.py`、`m2_53_cmp/mouth.py`、`m2_55_cmp.py`、`m2_57_eval.py`、`m2_5_eval.py`、`m3_3_render_clip.py` | `render_kwargs(asset, disp_map=…)`：资产带 `DISP_EDGE` 就自动带边列 |
| `scripts/m2_48_eval.py`、`m2_50_ideal.py`、`m2_52_comp/diag.py` | 直接传 `disp_edge=asset.disp_edge`（等价，显式） |
| `scripts/m3_4_motion_holes.py` | 本轮新增 `--disp`（经 `render_kwargs`），默认仍不读位移 |

**纯几何（不读位移贴图，模式与它们无关）**：`m3_1_dims.py`、`m2_6_rig.py`、`m2_4_render.py`、
`m2_4b_eval.py`、`m2_26_tri_baseline.py`、`m3_5_body.py`、`m1_7*` / `m1_8*`（后两者用冻结的
`tmp/m1_7_mingyue_5000.sru`）。它们读的是资产的几何/绑定，编译默认改变不影响它们。

**实验台（自己烘焙、模式都是显式参数）**：`m2_42_rd.py`、`m2_44_*`、`m2_45_probe/rebake.py`、
`m2_46_edges.py`、`m2_47_rd_*.py`、`m2_52_*`、`m2_53_*`、`m2_54_*`、`m2_59_*`、`m2_60_*`，
都用 `disp_edge=` / `shared_edges=` / `level_rule=` 传值。

**本轮改成显式传参的**

| 文件 | 改动 | 原因 |
|---|---|---|
| `sru/asset/compile.py` | 四个默认值（函数 2 个 + 命令行 2 个）与文档 | 任务 A |
| `scripts/m2_48_campaign.py` | 新增 `--level-rule`（默认 `view`）并显式传给 `python -m sru.asset.compile` | 它原来靠 compile 的默认 `view`；不改就会悄悄换成 intrinsic，M2.48 的历史数字无法复现 |
| `tests/test_m2_53_levels.py` | `test_default_level_rule_is_view` → `test_default_level_rule_is_intrinsic`；新增 `test_old_rules_still_reachable` | 断言写死了旧默认 |
| `tests/test_m2_63_defaults.py`（新） | 默认组合 + `render.dense_disp` 与 `dense_maps` 逐位相同 | 新功能配测试 |
| `scripts/m3_4_motion_holes.py` | `--disp`（默认关）+ `render.dense_disp` | 任务 C |
| `sru/asset/render.py` | 新增 `dense_disp()`；文档指向规范第 14 节 | 只展开位移，省两份颜色/alpha 展开 |

`scripts/m2_59_quadriflow.py` 本来就显式传 `level_rule="view"`（Spot 通用路径），本轮不动；
`scripts/m2_57_compile_obj.py` / `sru/asset/generic.py` 的默认本来就是 `intrinsic` + `shared`。

## 3. B：规范定稿（0.6.0）

### 3.1 版本与变更记录

`docs/spec/primitive-fd-bicubic-v0.md`：`0.5.1` → **`0.6.0`**（2026-11-18）。升次版本号的依据写进
新增的第 15 节「版本规则」：运行时可观察的规则 / 数据结构变化升次版本号，文字澄清升修订号。
第 15 节同时给出 0.2.x → 0.6.0 的变更记录表。

### 3.2 并入的要点（第 14 节）

| 节 | 内容 |
|---|---|
| 14.1 | 笼边、边列（规范方向 = 小号 → 大号笼顶点）、顶点样本、属主（面片号最小的一侧）、侧槽位与沿边参数（u 边的参数是 v，v 边的是 u） |
| 14.2 | 钉 0 判据：开放边界（只被 1 片用）、退化塌陷边、折痕边、两侧极限法线夹角 > 45°（在 1/4、1/2、3/4 处取最大）；编译期判定，不允许按名字写例外；关联到钉 0 边的顶点样本也钉 0 |
| 14.3 | 取样整数公式：`d_q16=(q−128)·step_e`、`L_e` = 两侧**位移等级**的最大值、`t` 的 Q16 换算与 `t'=65536−t` 的补码恒等、沿边一维双线性、位宽（`p≤2^22`、乘加 ≤2^24） |
| 14.4 | 角点样本：四个角点读顶点样本、不读边列；退化面的重合角点读到同一个样本 |
| 14.5 | 位移方向与属主规则：沿该侧差分法线、净位移 `Δ=d·n`、烘焙 `cross(∂/∂u,∂/∂v)`、渲染 `Δdepth=−d·n_z`；公共点位置只由属主算、另一侧按 `N/2^D` 精确复用（不是两边各算一遍） |
| 14.6 | 与缝合、折痕、退化、子片的关系：缝合扇形拓扑不变、`common_dev=0`、钉 0 边不参与共享列、子片分界线的 1 Q16 取整差不是裂缝；烘焙侧两条几何约束（命中面同向、位移 ≤ 到反层面的距离 ×1.0） |
| 14.7 | 资产与硬件存储：`DISP_EDGE` 十个字段、地址查表不需要新乘法器、属主边缓冲（容量 = 同时打开的边数）、边列长度依赖位移等级 |
| 14.8 | 兼容：不带 `DISP_EDGE` 块 / `--disp-edge zero` 时是 0.4.0 的「边界位移恒为 0」；共享边模式贴图存真实位移、不做 Coons 减法 |
| 14.9 | 待定：45° 阈值只在一个资产上验证、边缓冲容量与提交序、几何重合但拓扑不相邻的边、`step_e` 与贴图 step 是否统一 |

正文只写规则，没有抄任何实验数字（阈值、位宽、格式上限除外）。

### 3.3 「边界位移恒为零」的四处

| 位置 | 改成 |
|---|---|
| 第 1 节 M2.5 段：「面片边界顶点的位移恒为 0（不读贴图）」 | 「按第 14 节处理（带边列的资产读公共边样本；不带边列的旧资产恒为 0、不读贴图）」 |
| 第 1 节「边界为零规则（0.4.0，水密性由构造保证）」整块 | 标题改「0.4.0；旧模式，0.6.0 起被第 14 节取代」，正文说明只适用于不带边列的资产，并指出共享边模式不做 Coons 减法 |
| 13.3「折痕边上「位移恒为零」的规则照常成立（位移图在面片边界取 0）」 | 「折痕边上仍然**钉 0**：该边的边列与两个端点样本都取 0，两侧边界位移都是 0（第 14.2 节第 3 条）」 |
| 计划书七.20「缝合与「边界位移恒为零」在折痕边上照常成立」 | 加括注：该表述现在只适用于资产不带边列的旧模式；正式资产走规范 0.6.0 第 14 节，折痕边仍是钉 0 的那一类 |

### 3.4 草案文件

`docs/spec/draft-shared-edge-displacement.md` **保留为一行指向正文的说明**（没有删除）：
写明已并入 `primitive-fd-bicubic-v0.md` 第 14 节、版本 0.6.0，各阶段实验数字仍在对应的结果文档里。
保留而不是删除的原因：M2.44–M2.47、M2.62 的结果文档和计划书的历史条目里有十几处引用这个路径，
删掉会产生死链。

## 4. C：M3.4 读位移

`scripts/m3_4_motion_holes.py` 加了 `--disp`（默认关，行为不变）：开时用
`sru.asset.render.render_kwargs(asset, disp_map=render.dense_disp(asset))` 把位移贴图与
`DISP_EDGE` 块传进金模型，`temporal_stability` 也一起传。参考仍是**未位移**的面片曲面
（脚本口径不变），所以带位移的一遍量的是「位移后的曲面相对未位移理想曲面的孔洞与轮廓偏移」。

同一份新正式资产、同一条命令、同一组抽样帧，两遍（4 段 × 2 镜头 × 5 帧，400×300）：

| 片段 / 镜头 | 内部孔洞 max（不带 / 带） | 内部孔洞 mean（不带 / 带） | 接缝孔 max（不带 / 带） | 轮廓平均偏移（不带 / 带） |
|---|---:|---:|---:|---:|
| turn / bust | 0.0115% / **0.0214%** | 0.0063% / 0.0166% | 0.0115% / 0.0214% | 0.038 / 0.077 px |
| turn / face | 0.0087% / **0.0212%** | 0.0037% / 0.0169% | 0.0087% / 0.0162% | 0.056 / 0.144 px |
| look_around / bust | 0.0115% / **0.0345%** | 0.0062% / 0.0209% | 0.0115% / 0.0345% | 0.037 / 0.082 px |
| look_around / face | 0.0141% / **0.0309%** | 0.0070% / 0.0194% | 0.0141% / 0.0257% | 0.073 / 0.154 px |
| blink_talk / bust | 0.0115% / **0.0280%** | 0.0082% / 0.0191% | 0.0115% / 0.0280% | 0.018 / 0.049 px |
| blink_talk / face | 0.0065% / **0.0221%** | 0.0042% / 0.0180% | 0.0065% / 0.0182% | 0.068 / 0.156 px |
| expression_combo / bust | 0.0115% / **0.0214%** | 0.0115% / 0.0214% | 0.0115% / 0.0214% | 0.018 / 0.049 px |
| expression_combo / face | 0.0013% / **0.0156%** | 0.0013% / 0.0156% | 0.0013% / 0.0143% | 0.051 / 0.144 px |
| 公共边（全部抽样帧） | 187 400 行 / 122 600 共享行 / **0 不一致**（两遍相同） | | | |
| 帧间闪烁像素 | 0 / 0（两遍相同） | | | |
| 位宽拆分 / 相邻幂次差边 | 0 / 0（全部帧，两遍相同） | | | |
| 耗时 | 709.2 s / **749.4 s** | | | |

**两条验收线**（已定事项第 16 条）：带位移时内部孔洞最大 **0.0345% < 0.05%**、
轮廓平均偏移最大 **0.156 px ≤ 0.25 px**，都在线内。带位移比不带位移高 0.01–0.03 个百分点，
原因是参考曲面仍是未位移的面片曲面（位移本来就会把表面推离参考）；**公共边不一致仍是 0 行**，
说明 `DISP_EDGE` 的属主复制在运动中逐位有效。耗时 +5.7%（709 → 749 s）。

不带位移的这一遍与 M2.62 表里的数字**逐项相同**（0.0141% 等），说明脚本的默认行为没变。

## 5. D：验收数字刷新（新正式资产）

资产：`tmp/mingyue_5000.sru` = `tmp/m262_shoe.sru`，16128 片 / 19446 点 / 15 113 001 B，
META 里 `disp_edge: shared`、`level_rule: intrinsic`、资产格式 0.5.0。

### 5.1 三个验收镜头（`scripts/m2_5_eval.py`，800×600，CPU）

| 镜头 | IoU（不带位移 / 带位移） | 类别一致率 | 深度中位 / 95 分位（mm） | 颜色 1 像素口径 / 原口径 |
|---|---|---|---|---|
| 胸像 upper | 0.9843 / **0.9859** | 0.9787 / **0.9802** | 0.597 / 4.72 → **0.344 / 3.47** | **2.92** / 6.28 |
| 脸部 face | 0.9995 / **0.9996** | 0.9662 / **0.9737** | 0.165 / 1.94 → **0.082 / 0.85** | **2.97** / 4.73 |
| 全身 full | 0.9872 / **0.9908** | 0.9923 / **0.9932** | 1.176 / 6.81 → **0.373 / 5.23** | **3.79** / 8.09 |

烘焙存储 **9 887 643 B（9.89 MB）**；等级（颜色表）0:342 / 3:19 / 4:5626 / 5:10141；
常数片 disp 247 / color 784。耗时 3 分 36 秒。图写在 `tmp/m263/m2_5/`（没有覆盖
`docs/images/` 下的历史图）。

### 5.2 表情转移（`scripts/m2_6_rig.py --budgets 5000 --no-images`，默认笼/拟合目录）

**40/40 个表情通过，严格口径 `strict_failed = []`**（与 M2.62 相同）；19446 个控制点
（脸部 3266）、41 个表情、中性姿态曲面误差中位 0.0753 mm；耗时 503.7 s（8 分 25 秒）。

### 5.3 片段回放（`tmp/g3_video_m262/m3_3_clip.json`，90 帧 `look_around`，800×600，cuda，单进程）

| 项 | 数值 |
|---|---|
| 每帧渲染 | 平均 **1.290 s**（最大 3.73 s） |
| 每帧控制点更新 | 平均 **9.96 ms** |
| 每帧摇摆骨骼 | 平均 **91.8 ms** |
| 90 帧总时间 | **133.49 s**（墙钟 132.3 s） |

本轮没有重渲（用 M2.62 已渲好的 90 帧，资产与正式资产逐字节相同）。

### 5.4 M3.1 / M3.2 / M3.4

M3.1（18/18，定点-浮点最大 0.1577 mm，45 个取值 128.9–129.9 s）与 M3.2（摇摆骨骼逐位相同，
碰撞 −0.841 mm、穿入 0）的数字见 M2.62 第 2.1 / 2.2 节——那两份是在同一份资产
（`m262_shoe` ≡ `mingyue_5000.sru`）上测的，本轮没有重跑。M3.4 见第 4 节。

### 5.5 README / 计划书

`README.md` 的 M2 行加了 M2.63，表后补 M2.62 / M2.63 两行摘要与「建笼布局研究暂停」一句；
`docs/SRU-总体计划书.md` 的 M2.4 行加 M2.63，M2.5 / M2.6 / M3.1 / M3.3 / M3.4 行补
2026-11-18 的新数字（标注日期与「新正式资产」）。历史结果文档的正文没有改。

## 6. E：全量测试

`.venv/Scripts/python.exe -m pytest -q --durations=10`（空载，其他任务全部停止）：

| 项 | 实测 |
|---|---|
| 用例 | **481 passed / 0 skipped**（M2.62 是 476 passed / 1 skipped：新增 4 条测试，M2.62 里因资产版本不匹配而 skip 的 `test_asset_rig` 现在跑起来） |
| 耗时 | **66.34 s**（real 1 m 6.9 s） |
| 目标 | ≤ 60 s，**仍差约 6 s（没达到）** |

最慢的 5 项：`test_density::test_torus_hole_rate` setup 9.34 s、
`test_m2_54_alloc` setup 4.78 s、`test_density::test_teapot_hole_rate` setup 4.08 s、
`test_spring` setup 2.87 s、`test_asset_rig::test_compiled_asset_has_rig_blocks` 2.57 s。
与 M2.62 的分布相同，**默认切换没有让任何测试变慢**（没有测试通过 `compile_asset` 走烘焙；
`test_m2_53_levels` 只断言签名，`test_m2_48_mix_dirs` 是 `bake=False`）。66.34 s 与
M2.62 的中位 65.0 s（61.5–67.9 s）在抖动范围内。按 AGENTS「不要降低 M1.3 的验收分辨率」，
没有为这 6 s 动验收帧。

## 7. 改了哪些文件

| 文件 | 改动 |
|---|---|
| `sru/asset/compile.py` | `compile_asset` 的 `disp_edge` 默认 `zero → shared`、`level_rule` 默认 `view → intrinsic`；`--disp-edge` / `--level-rule` 默认同上；两处文档字符串写明旧值的用途 |
| `sru/asset/render.py` | 新增 `dense_disp(asset, stride=64)`（只展开位移，按等级分组批量重采样）；模块文档从草案改指规范第 14 节 |
| `scripts/m3_4_motion_holes.py` | 新增 `--disp`（默认关）；`render_gold` / `temporal_stability` 透传 `disp_kw`；报告里记 `disp` 标志；文档说明两种口径 |
| `scripts/m2_48_campaign.py` | 新增 `--level-rule`（默认 `view`）并显式传给 `compile`，M2.48 的历史数字仍可复现 |
| `tests/test_m2_53_levels.py` | 默认断言改 intrinsic；新增 `test_old_rules_still_reachable` |
| `tests/test_m2_63_defaults.py`（新） | 3 条：默认组合、`dense_disp` 与 `dense_maps` 第一项逐位相同、1 级片展开是常数 |
| `docs/spec/primitive-fd-bicubic-v0.md` | 0.5.1 → **0.6.0**：新增第 14 节（公共边位移）与第 15 节（版本规则 + 变更记录）；第 1 节两处、13.3 一处的「边界位移恒为 0」改成「旧模式」的兼容规则 |
| `docs/spec/draft-shared-edge-displacement.md` | 改成 8 行指向正文的说明（不删除，避免历史文档死链） |
| `docs/spec/asset-format-v0.md` | 两处「`--level-rule view`（默认规则）」改成「旧规则，M2.63 起不再是默认」 |
| `docs/SRU-总体计划书.md` | 七.20 加括注；M2.4 / M2.5 / M2.6 / M3.1 / M3.3 / M3.4 行补新数字 |
| `README.md` | M2 行加 M2.63；表后补 M2.62 / M2.63 两行与「建笼布局研究暂停」一句；M3 行补状态 |
| `docs/results/m2_63_default_switch.md`（新） | 本文 |

没有动：`sru/golden.py`、`fill.py`、`stitch.py`、`normal.py`、`patch.py`、`xp.py`、
`scripts/m2_4b_cage.py`、验收阈值、参考渲染、`docs/images/` 下的历史图，以及第 0 节列出的所有受保护文件。

## 8. 没做到 / 需要决定

1. **A1 的「逐字节相同」按字面没有达到**：不带模式参数重编得到的是同一份资产，但 META 比
   正式资产少 78 B（两行 `cage_dir` / `fit_dir`）。把旧正式资产当初用过的目录传回去就逐字节相同
   （A1′）。要不要把 `cage_dir` / `fit_dir` 从 META 里去掉（或改成只在「非默认目录」时记）
   需要用户定：去掉能提高可复现性，但会丢掉混合档位实验的溯源，而且与已冻结的正式资产在这两行上
   仍然不同。旧模式两条（A2/A3）是同一类差异（多出两行，83 B），同理。
2. **规范 0.6.0 的第 14.9 节四条待定没有推进**：45° 阈值只在溟月上验证过、属主边缓冲的容量与
   提交序（要等 RTL）、几何重合但拓扑不相邻的边、`step_e` 是否与贴图 step 统一。
3. **M3.1 / M3.2 没有重跑**：数字来自 M2.62，在同一份资产上测得；本轮时间用在编译与 M3.4 上。
4. **M2.5 的图没有进 `docs/images/`**：三个镜头的并排图写在 `tmp/m263/m2_5/`，以免覆盖历史图。
   要更新仓库里的 `m2_5_*.png` 由用户决定（会与历史结果文档的图不一致）。
5. **全量测试 66.34 s 仍超 60 s 目标约 6 s**：与 M2.62 同一批慢项（M1.3 的 800×600 验收帧 +
   三个合成编译），本轮没有降验收分辨率、没有加缓存；出路仍是 M2.62 第 5 节的三条，需要用户选。
6. **M3.3 的 1.29 s/帧是位移模式的固有代价**（对旧资产的 0.87 s），本轮没有做渲染器优化
   （把位移取样并进 `fill` 的顶点循环），属于另一条里程碑。
7. **`m262b.sru`（边界圈夹 0.05 mm）没有被采纳**：M2.62 已把它交给用户定，本轮沿用
   `m262_shoe` 作为正式资产，`edge_clamp_mm` 仍默认关闭。

