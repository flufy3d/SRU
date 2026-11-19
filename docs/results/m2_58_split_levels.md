# M2.58 资产格式 0.5.0：位移与颜色各用一张等级表

状态：A（格式 0.5.0 + 兼容 + 测试）、B（位移判据改分位数 + 三组阈值）、C（`bake_asset` 两个
正式参数 + 通用入口默认 intrinsic）、D（四个配置的编译/评估/看图）、F（慢测试）都做了。
**D1 的字节、颜色、深度、环绕平均全部达标，但脸部孤立色点 555 对 540（+15，判据 +10.8）
差 4 个点没有过**，所以 E（把默认等级规则改成 intrinsic）**没有做**，默认仍是 `view`。
没有切换分支、没有 commit；没有改金模型（`golden` / `fill` / `stitch` / `normal` /
`patch` / `xp`）、没有改验收阈值与参考渲染、没有碰 M2.59 代理的文件。

## 0. 一句话结论

**格式 0.5.0 把烘焙等级表拆成两张（颜色/alpha 一张、位移一张）以后，M2.55 推荐组
（`--level-rule intrinsic` 的默认参数）从 23.21 MB 降到 14.95 MB（−8.25 MB，−35.5%），
画面与 23.21 MB 的推荐组几乎逐项相同**（脸部颜色 2.971 对 2.974、嘴部近景 2.113 对
2.110、环绕 3.134 对 3.135、嘴部近景深度 95 分位 0.797 对 0.813 mm 反而更好）。
两张表逐片相同时按 0.4.1 布局写出，默认 `view` 规则重编与 `tmp/m247_shared.sru`
**逐字节相同**（MD5 `04469f7fe41b53182a8b6d7db8c6bc83`）。唯一没过的验收项是脸部
孤立色点 +15（判据 +10.8，差 4 个点）；三组阈值/颜色表都排除以后，剩下的差异指向
位移贴图从共用表的 32 级变成原生的 16 级。这一条决定了默认规则本轮**不切换**。

## 1. 怎么跑

```bash
# A：默认规则重编（必须与 tmp/m247_shared.sru 逐字节相同）
.venv/Scripts/python.exe -X utf8 -m sru.asset.compile --budget 5000 --disp-edge shared \
    --out tmp/m258_default.sru
md5sum tmp/m258_default.sru tmp/m247_shared.sru
# A：格式往返测试
.venv/Scripts/python.exe -m pytest tests/test_m2_58_format.py -q
# B/D1：intrinsic 推荐组（0.02/0.006，95 分位 + 4× 最大）并导出试点场
SRU_INTRINSIC_DUMP=tmp/m258_g1.npz .venv/Scripts/python.exe -X utf8 -m sru.asset.compile \
    --budget 5000 --disp-edge shared --level-rule intrinsic \
    --disp-max-mm 0.02 --disp-rms-mm 0.006 --out tmp/m258_g1.sru
# B：三组阈值的等级直方图与位移字节（离线重算，同一份试点场）
.venv/Scripts/python.exe -X utf8 scripts/tools/m258_disp_scan.py --dump tmp/m258_g1.npz \
    --asset tmp/m258_g1.sru
# D1：完整评估 + 判定（对旧规则 1.0 基线）
.venv/Scripts/python.exe -X utf8 scripts/m2_48_eval.py --asset tmp/m258_g1.sru \
    --tag m258_g1 --baseline tmp/m248_eval/m249_shared.json
.venv/Scripts/python.exe -X utf8 scripts/tools/m252_judge.py tmp/m248_eval/m258_g1.json
# D1：字节拆分
.venv/Scripts/python.exe -X utf8 scripts/tools/m258_bytes.py --asset tmp/m258_g1.sru \
    --json tmp/m258_g1_bytes.json
# B：另外两组阈值（只跑三个验收镜头 + 两个近景，不跑环绕）
.venv/Scripts/python.exe -X utf8 -m sru.asset.compile --budget 5000 --disp-edge shared \
    --level-rule intrinsic --disp-max-mm 0.05 --disp-rms-mm 0.015 --out tmp/m258_g2.sru
.venv/Scripts/python.exe -X utf8 scripts/m2_48_eval.py --asset tmp/m258_g2.sru \
    --tag m258_g2 --baseline tmp/m248_eval/m249_shared.json --no-orbit
.venv/Scripts/python.exe -X utf8 -m sru.asset.compile --budget 5000 --disp-edge shared \
    --level-rule intrinsic --disp-max-mm 0.10 --disp-rms-mm 0.030 --out tmp/m258_g3.sru
.venv/Scripts/python.exe -X utf8 scripts/m2_48_eval.py --asset tmp/m258_g3.sru \
    --tag m258_g3 --baseline tmp/m248_eval/m249_shared.json --no-orbit
# D2：减点配置（M2.53 的最终配置）
.venv/Scripts/python.exe -X utf8 -m sru.asset.compile --budget 5000 --disp-edge shared \
    --level-rule intrinsic --cage-dir tmp/cage_mix/m253_final \
    --fit-dir tmp/fit_mix/m253_final --out tmp/m258_reduced.sru
.venv/Scripts/python.exe -X utf8 scripts/m2_48_eval.py --asset tmp/m258_reduced.sru \
    --tag m258_reduced --baseline tmp/m248_eval/m249_zero.json --rig --deform \
    --rig-cage-dir tmp/cage_mix/m253_final --rig-fit-dir tmp/fit_mix/m253_final
.venv/Scripts/python.exe -X utf8 scripts/tools/m252_judge.py tmp/m248_eval/m258_reduced.json
# D3：鞋修好的配置（M2.54 equal）
.venv/Scripts/python.exe -X utf8 -m sru.asset.compile --budget 5000 --disp-edge shared \
    --level-rule intrinsic --cage-dir tmp/cage_mix/m254_equal \
    --fit-dir tmp/fit_mix/m254_equal --out tmp/m258_m254.sru
.venv/Scripts/python.exe -X utf8 scripts/m2_48_eval.py --asset tmp/m258_m254.sru \
    --tag m258_m254 --baseline tmp/m248_eval/m249_zero.json
.venv/Scripts/python.exe -X utf8 scripts/tools/m252_judge.py tmp/m248_eval/m258_m254.json
# D3：脚部特写（M2.54 修好鞋以后看鞋面贴图）
.venv/Scripts/python.exe -X utf8 scripts/m2_41_wireframe.py \
    --assets tmp/m247_shared.sru tmp/m258_m254.sru --shot custom --fov 14 --cy 0.09 \
    --size 500 400 --backend cuda --fill textured --out tmp/m258_shoe.png
# D4：Spot 600 片 + intrinsic（新产物 tmp/spot/m258_*）
.venv/Scripts/python.exe -X utf8 scripts/m2_57_compile_obj.py \
    --obj D:/Projects/models-public/spot/spot/spot_triangulated.obj \
    --texture D:/Projects/models-public/spot/spot/spot_texture.png \
    --patches 600 --level-rule intrinsic --out tmp/spot/m258_600.sru
.venv/Scripts/python.exe -X utf8 scripts/m2_57_eval.py --assets tmp/spot/m258_600.sru \
    --json tmp/spot/m258_eval.json --images --out-dir tmp/spot/m258
# D5：对比图（原模型 | 旧规则 | 本轮）
.venv/Scripts/python.exe -X utf8 scripts/m2_55_cmp.py --old tmp/m247_shared.sru \
    --new tmp/m258_g1.sru --old-tag old_rule --new-tag m258 --prefix m258_cmp
# F：全量测试
.venv/Scripts/python.exe -m pytest -q
```

## 2. A：格式 0.5.0

### 2.1 布局与位宽

0.4.1 及以前（BAKE ver=2/3）：

```
u32 P
u8  level_log2[P]        # 位移 / 颜色 / alpha 共用
i32 disp_step_q16[P]
u8  flags[P]
# 每片 disp[L²] / color[L²]（BC1 时 L²/2） / alpha[L²]
```

0.5.0（BAKE ver=4）：

```
u32 P
u8  color_level_log2[P]  # 颜色与 alpha 用，0..6 -> L=1..64
u8  disp_level_log2[P]   # 位移用，0..6（本规则只用到 0..4，即 ≤16）
i32 disp_step_q16[P]
u8  flags[P]
# 每片 disp[Ld²] / color[Lc²]（BC1 时 Lc²/2） / alpha[Lc²]
```

- 两张表都是 u8、有效值 0..6，`L = 1 << v` 与 0.4.1 完全相同。硬件侧每片两个
  **3 比特**等级字段（颜色 / 位移各一，值 0..5 对应 1..32；0.5.0 的颜色上限仍 32，
  位移上限 16），文件里保留 u8 不做位打包。
- 位移的 `step_q16`、读数、常数片标记（bit0 位移常数 / bit1 颜色常数 / bit2 alpha
  常数）语义不变；唯一变的是每张图的 L。

### 2.2 兼容规则与逐字节证据

- 读取端接受 0.2.x / 0.3.x / 0.4.x / 0.5.x。BAKE ver=1/2/3 只有一张表，读出来
  `bake_disp_level_log2 == bake_level_log2`（`SruAsset.level_log2_tables()` 返回两列）；
  ver=4 两张表分开。
- **两张表逐片相同时，写出端退回 0.4.1 布局**（文件头 `0x00040001`、BAKE ver=2/3、
  单张表）。默认 `view` 规则下两张表天然相同，所以：
  `tmp/m258_default.sru` 与 `tmp/m247_shared.sru` 都是 **15 604 931 B，MD5
  `04469f7fe41b53182a8b6d7db8c6bc83`**（本轮实测，回归门槛通过）。
- 0.5.0 只在两张表不同时写；旧读取器看到 0.5.0 版本号会明确拒绝（不是静默跳过），
  这是有意的：ver=4 的 BAKE 布局不同。
- `format.write_sru` 的 `_validate` 会检查两张表长度都等于面片数；`compile.verify_roundtrip`
  增加了两表往返检查（`roundtrip: true`）。

### 2.3 测试（`tests/test_m2_58_format.py`，8 条，0.3 s）

两张表往返（ver=4、每张图按自己的 L）；常数片（三个 flag）往返与字节数；两表相同
时按 0.4.1 写出且与显式单表**逐字节相同**；0.4.1 资产读回两表相同；`render.dense_maps`
按各自的表展开；`BakeResult` 的逐片字节与 dense 展开；位移判据的分位数行为（见 3.1）。
另有 `tests/test_asset_bake.py` 15 条（原有）全部通过。

## 3. B：位移等级的内容判据

### 3.1 判据改动

M2.55 的判据是「最大误差 ≤ 0.02 mm 且 RMS ≤ 0.006 mm」，96% 的片停在 16，原因是
16×16 试点场里个别纹素（射线命中/未命中 + 真实细节）把 `max` 打穿。本轮改成：

```
A档（从 16 往低试，降到 L 时把场箱式降采样再双线性放大回 16 比较）：
  |e| 的 95 分位          ≤ disp_max_mm      （默认 0.02 mm）
  max|e|                  ≤ disp_max_factor × disp_max_mm（默认 4× = 0.08 mm）
  RMS(|e|)                ≤ disp_rms_mm      （默认 0.006 mm）
```

三个参数进 `levels.DEFAULTS`（`disp_quantile` / `disp_max_factor`），CLI 是
`--disp-quantile` / `--disp-max-factor`。判据仍是「从高往低连续可接受的最低档」。

### 3.2 三组阈值：等级直方图与位移字节

同一份 1.0 资产（15 903 片、同一套 16×16 试点场，`tmp/m258_g1.npz`），离线用
`scripts/tools/m258_disp_scan.py` 重算（位移字节按资产里实测的常数片标记）：

| 组 | max/rms mm | 等级 1/2/4/8/16 | 位移字节 | 文件估算 |
|---|---|---:|---:|---:|
| **G1（推荐/默认）** | **0.02 / 0.006** | 247 / 4 / 69 / 368 / **15 215** | **3 919 950** | **14 952 754** |
| G2 | 0.05 / 0.015 | 344 / 39 / 354 / 1 503 / 13 663 | 3 600 084 | 14 632 878 |
| G3 | 0.10 / 0.030 | 652 / 125 / 1 067 / 2 927 / 11 132 | 3 055 344 | 14 088 127 |

直方图说明：**分位数判据只把 95.7% → 95.7% 的片从 16 上挪下来**（247+4+69+368 = 688 片，
M2.55 的纯 max 判据是 `1:242 2:4 4:58 8:292 16:15307`，几乎一样）。放阈值到 0.10 mm
仍有 70% 的片在 16：16×16 试点场的**真实高频内容**（不只是噪声）就在这个量级。
这一点与 M2.55 的结论一致，只是本轮把「被单个纹素吃掉」排除掉了（`tests/test_m2_58_format.py`
的两条判据测试：1 个 0.05 mm 离群纹素在 95 分位判据下降到 1 级、纯 max 判据留 16；
1 个 0.5 mm 尖刺被 `max_factor` 挡住）。

### 3.3 深度与轮廓（三组实测）

三组都用同一套颜色配置（只差 `--disp-max-mm/--disp-rms-mm`），D2 表见第 5 节。

| 组 | 文件 B | 脸部 颜色 1px | 脸部 深度中位/95 | 嘴部 颜色 / 深度中位/95 | 近景 颜色（脸/嘴） | 脸部色点 |
|---|---:|---:|---|---|---|---:|
| G1 0.02/0.006 | 14 952 754 | 2.971 (+0.92%) | 0.0816 / 0.852 | 2.113 / 0.0765 / 0.797 | 2.862 / 2.113 | 555 |
| G2 0.05/0.015 | 14 632 878 | 2.972 (+0.95%) | 0.0820 / 0.853 | 2.112 / 0.0763 / 0.796 | 2.863 / 2.112 | 554 |
| G3 0.10/0.030 | 14 088 127 | 2.972 (+0.95%) | 0.0834 / 0.853 | 2.113 / **0.0788 (+4.3%)** / 0.796 | 2.861 / 2.113 | 555 |

（相对旧规则 1.0 `m249_shared`；G2/G3 只跑了三个验收镜头 + 两个近景，没有跑 24 环绕。）

- G1/G2 的深度、颜色、色点与前一轮的 E 组（23.21 MB）完全同级，**位移等级从 16 降到
  8 的 1 100 多个片没有带来可见的改善，也没有可见的退化**；G3 把嘴部近景的深度中位
  抬到 +4.3%（0.0756 → 0.0788 mm），轮廓开始变糙。
- 三组的脸部色点都是 554–555，与阈值无关：它们来自位移贴图从共用表的 32 级变成
  原生 16 级（M2.55 的 E 是 32 级、541 个），不是位移阈值。G1 与 E 的 32/16 级颜色
  直方图一致（32:10 059、16:5 482 对 5 682），所以颜色不是差异来源。
- **推荐 G1（0.02/0.006）**：它是现有默认值，深度最好；G2 只多省 0.32 MB、指标完全
  同级，可作为可选替代；G3 否掉。位移等级降下来以后深度与轮廓都看过（第 6 节图；
  三组的脸部/嘴部近景颜色差 ≤0.002，没有台阶或色块）。


## 4. C：`bake_asset` 正式参数 + 通用入口默认

- `bake_asset(..., cap_max_mm=None, same_face_hits=None)`：
  - `cap_max_mm` = 每片位移射线搜索半径上限（mm），`None` = `DISP_CAP_MAX_MM`（16）。
    显式给值时写进 META 的 `disp_cap_rule.max_mm` 和 `disp_cap_max_mm`；默认路径不写，
    META 逐字节不变。
  - `same_face_hits` = `_ray_search` 的「命中面法线必须与射线同向」。`None` = 现状
    （共享边模式 True、其余 False），`False` = 关掉（闭合网格 / 笼在曲面外侧）。
- `sru/asset/generic.py` 删掉了运行期覆盖函数 `_patched_probe_cap` / `_patched_same_face`，
  改成把 `cap_max_mm=48.0`、`same_face_hits=False` 传给 `bake_asset`。
- 通用入口的默认等级规则切到 **intrinsic**（`compile_obj(level_rule="intrinsic")`、
  `generic.main --level-rule` 默认 intrinsic、`scripts/m2_57_compile_obj.py` 同步）；
  `uniform` 仍可用作对照。`tests/test_m2_57_generic.py` 5 条通过（1.3 s，球 36 片，
  IoU 0.9668）。

**生产入口 `sru.asset.compile` 的默认等级规则没有改：仍是 `view`。** 任务 E 的门槛
是 D1–D3 全部达标；D1 差 4 个孤立色点，所以这一步没有做，回归门槛「与
`tmp/m247_shared.sru` 逐字节相同」也仍然由默认 `view` 直接保证（不依赖
`--level-rule view` 显式传入）。

## 5. D：四个配置

### 5.1 D1：1.0 配置（intrinsic 推荐参数）→ `tmp/m258_g1.sru`
15 903 片 / 19 232 点 = **14 952 754 B（14.95 MB）≤ 15.60 MB**。等级：
颜色 `1:342 / 8:20 / 16:5482 / 32:10059`，位移 `1:247 / 2:4 / 4:69 / 8:368 / 16:15215`；
`hist_reference` 是 `8:2 / 16:18 / 32:15883`（贴图上限把 20 片压在 16 以下），
`recolored_patches 0`、平滑抬高 28 片。

字节拆分（`scripts/tools/m258_bytes.py`，和 = 文件字节）：

| 项 | 字节 | 说明 |
|---|---:|---|
| 文件 | **14 952 754** | 0.5.0（头 `0x00050000`、BAKE ver=4） |
| 控制点 | 115 404 | 19 232 × 6 B |
| 面片表 + 模板 | 1 524 812 | PATCH + STENCIL |
| 位移贴图 | 3 919 950 | 位移表：2 248 片在 ≤8、15 215 片在 16 |
| 颜色贴图 | 5 848 596 | 颜色表 BC1（10 059 片 32、5 482 片 16、342 片常数） |
| alpha | 0 | 全 OPAQUE |
| 等级表 | 31 806 | 两张 u8 表（15 903 × 2）+ 块头 |
| 边列（DISP_EDGE） | 1 524 595 | 列长 = 两侧位移等级最大值，所以比旧规则小 |
| 其他（骨骼/表情/材质/摇摆/META/裁剪） | 1 908 036 | |
| 文件头 | 20 | |

相对 M2.55 的推荐组（E，23 206 939 B）：**−8 254 185 B（−35.6%）**；相对旧规则
1.0（15 604 931 B）：**−652 177 B（−4.2%）**。

完整评估（`--baseline tmp/m248_eval/m249_shared.json`，判定 75/77）：

| 镜头 | 颜色 1px（相对） | 颜色 原口径 | 深度中位 / 95 mm（相对） | 色点 | IoU / 类别 |
|---|---|---|---|---|---|
| 胸像 | 2.924 (+0.34%) | 6.275 | 0.3438 (+0.38%) / 3.469 (+0.84%) | 442 (−6) | 0.9859 / 0.9802 |
| 脸部 | **2.971 (+0.92%)** | 4.733 | 0.0816 (−1.2%) / 0.852 (+0.6%) | **555 (+15)** | 0.9996 / 0.9737 |
| 全身 | 3.784 (+0.05%) | 8.098 | 0.3734 (−1.9%) / 5.259 (−0.13%) | 422 (−8) | 0.9906 / 0.9932 |
| 脸部近景 | 2.862 (−0.59%) | 6.000 | 0.2143 (−0.3%) / 2.715 (+0.85%) | 335 (+6) | 0.9921 / 0.9738 |
| 嘴部近景 | 2.113 (+0.05%) | 2.761 | 0.0765 (+1.19%) / 0.797 (+0.76%) | 88 (−22) | 1.0000 / 0.9813 |
| 环绕 均 | **3.134**（≤3.3 ✓） | — | 0.459 / 6.06 | — | 0.9836 / 0.9872 |
| 环绕 最差 | 3.752 | — | — | 380（基线 512） | 0.9779 / 0.9737 |

三项目标逐条判：

| 目标 | 结果 |
|---|---|
| 文件 ≤ 15 604 931 B | **成立**：14 952 754 B（−652 177，−4.2%） |
| 每镜头颜色 ≤ +2%、深度 ≤ +2% | **成立**：颜色最大 +0.92%（脸部），深度最大 +1.19%（嘴部近景中位）、95 分位最大 +0.85% |
| 孤立色点 ≤ +max(2, 2%) | 脸部 **555 对 540（+15，限 +10.8）不成立**；脸部近景 +6（限 +6.58）成立；其余 4 个镜头都变少（−6/−8/−22） |
| 环绕平均颜色 ≤ 3.3 | **成立**：3.134（最差 3.752） |

**所以 D1 差 4 个孤立色点没有全过**。色点差与阈值无关（G2 554、G3 555），
与颜色等级也无关（三组的 32/16 级直方图相同）；剩下唯一的差别是位移贴图的
等级（共用表下 10 059 片按 32 存，现在按原生 16 存，而 `disp_step_q16` 也随边列
写回略有不同）。这是**排除法**的结论，没有做「同一张颜色图配两种位移等级」的
对照渲染（两份资产的 step_q16 不同，直接混用不成立）。把位移重新抬回 32 需要 10 059 × 768 B ≈ 7.7 MB，直接越过 15.60 MB
预算，所以本轮没有走这条路（第 9 节列为需要决定的事项）。

### 5.2 D2：减点配置（`tmp/m248_cfg/m253_final.json`）→ `tmp/m258_reduced.sru`

14 868 片 / 18 097 点 / **14 187 194 B（14.19 MB）**（M2.55 同配置 22 151 243 B，
−7 964 049 B / −35.9%）。等级：颜色 `1:342 / 8:17 / 16:4778 / 32:9731`、
位移 `1:247 / 2:3 / 4:68 / 8:318 / 16:14232`。

判定（`scripts/tools/m252_judge.py`，基线 `m249_zero`）：**79/79 项通过**。

| 判据 | 结果 |
|---|---|
| 表情转移（`--rig`） | **40/40**（18 097 点 / 脸 3 069 点） |
| 变形后内部破洞率（6 帧最大，新口径） | **0.0162%**（27 px / 166 194）≤ 0.05% |
| 变形后跨面片不一致 | 最多 8 处（pose_f75），最大 1 Q4（M2.55 同配置 8 处） |
| 环绕颜色 | 均 **3.193**（≤3.3）、最差 3.768、最差色点 416（基线 512） |
| 面片 | 15 903 → **14 868（−1 035）** |

五个镜头：胸像 2.980 / 脸部 3.036 / 全身 3.801 / 脸部近景 2.878 / 嘴部近景 2.109
（M2.55 同配置 3.037），嘴部近景色点 85。

### 5.3 D3：鞋修好的配置（`tmp/cage_mix/m254_equal`）→ `tmp/m258_m254.sru`

15 903 片 / 18 997 点 / **14 901 423 B（14.90 MB）**（同一套笼的旧规则资产
`tmp/m254_equal.sru` 是 15 549 787 B，−648 364 B / −4.2%）。等级：颜色
`1:302 / 8:15 / 16:5569 / 32:10017`、位移 `1:249 / 2:6 / 4:64 / 8:318 / 16:15266`。

判定（`scripts/tools/m252_judge.py`，基线 `m249_zero`）：**75/77**，与 M2.54 的同一套笼
（`m254_equal`）**完全同级**，越线两项都是孤立色点：

| 项 | 本轮 | 旧规则同笼（M2.54） | 基线 / 门槛 |
|---|---:|---:|---|
| `shot_face_closeup.color_dots` | **373** | 373 | 335，限 337（+2） |
| `shot_mouth_closeup.color_dots` | **92** | 115 | 87 / 新模式 110，限 112 |

五个镜头对旧规则同笼：颜色 2.964 / 3.087 / 3.732 / 2.933 / 2.124（旧 2.957 / 3.068 /
3.728 / 2.952 / 2.124），深度全部持平（0.3607/3.544、0.0865/0.853、0.3626/5.040、
0.2153/2.539、0.0780/0.812），环绕均色 3.108、最差 3.695、最差色点 368。

脚部特写（`scripts/m2_41_wireframe.py --fov 14 --cy 0.09 --fill textured`，
`tmp/m258_shoe.png`）：原模型 | `m247_shared`（旧规则）| `m258_m254`
三格。旧规则的**左脚鞋面有一大块灰黑色块**、两只鞋尖形状塌陷；本轮两只鞋的
深蓝鞋面、鞋带口与鞋尖高光都正常，和原模型一致——M2.54 修好形状以后，旧规则给
脚部贴图的等级太低（`m254_equal` 的脚是 16 级片、按名字下限表给的），本轮按内容
给到 32 级，色块消失（看图确认）。

### 5.4 D4：Spot 600 片 + intrinsic

`tmp/spot/m258_600.sru`：583 片 / 585 点 / **429 640 B**（M2.57 的统一 32 级
`tmp/spot/spot_600.sru` 是 899 986 B，**−52.3%**）。等级：颜色
`4:15 / 8:94 / 16:224 / 32:250`（位移全部 16 级）。

同一套 16 视角评估（`tmp/spot/m258_eval.json`）：

| 项 | 统一 32 级（M2.57） | **intrinsic** | 差 |
|---|---:|---:|---|
| 文件字节 | 899 986 | **429 640** | −470 346（−52.3%） |
| IoU 均 / 最差 | 0.9862 / 0.9808 | 0.9864 / 0.9808 | 持平 |
| 深度 p50 / p95 mm | 1.6 / 15.25 | 1.6 / 15.34 | 持平（+0.6%） |
| 颜色 1px / 色点 | 1.66 / 165.6 | 1.67 / 165.2 | 持平 |
| 位移后曲面 p50 / p95 mm | 0.18 / 4.0 | **0.10** / 4.0 | 中位更好 |

字节拆分：控制点 3 510、位移 149 248、颜色 129 674、边列 35 758、等级表 1 166、
其余（面片/模板/元数据）≈ 110 KB。

**坑（与 M2.57 数字对不上时先查这里）**：`tmp/spot/_ref/s512/closeup_head.npz`
是一张坏掉的参考图缓存（深度 ~1000 mm），会让 `closeup_head` 的 IoU 掉到 0.51、
把汇总平均从 0.986 拖到 0.956。删掉重算以后，**旧的统一 32 级资产也复现出 M2.57 的
0.9864 / 15.25 mm**，所以这不是本轮改动造成的；M2.57 结果文档里的数字仍然有效，
只是这份缓存要在下一次跑评估前清掉。

## 6. 看图（D5）

八张三格「原模型 | 旧规则 1.0 | 本轮 `m258_g1`」：`tmp/m258_cmp_face.png`、
`_mouth`、`_mouth_aa`、`_eye`、`_bust`、`_back_full`、`_side_bust`、`_skirt`；
脚部特写 `tmp/m258_shoe.png`（见 5.3）；Spot 的 10 张对照在 `tmp/spot/m258/`。

逐张看过：

1. **脸部近景**：三格几乎无法区分；本轮的发丝高光、睫毛、脸颊渐变与旧规则一致，
   没有新增色块或台阶。
2. **嘴部近景（闭嘴）**：本轮的口缝比旧规则略深、更连续；下唇下方仍有一块很淡的
   偏黄片（等级 16 的脸皮片，旧规则也有，M2.55 同一现象），没有 M2.52 的暗红短划。
3. **张嘴 aa**：口腔内颜色连续，舌/内壁无色块；上唇那条白色缺口三格都有（已知的
   alpha/几何缝，不是本轮引入）。
4. **单眼特写**：虹膜渐变、高光位置、眼白都一致；本轮睫毛边缘与旧规则同样连续，
   没有 16 级色块。左上角刘海的多边形感是笼的几何误差（三格都有）。
5. **胸像**：头发、领口、袖口、手一致；没有破洞或重叠。
6. **背面全身**：裙摆白衬裙、金边、蝴蝶结都在；本轮裙摆左下缘有一小块略亮的片
   （16 级），与旧规则的差别只在明暗，没有层间穿透。
7. **侧面胸像**：后脑头发没有出现 M2.55 记过的那种 16 级明暗块，整体与旧规则一致。
8. **裙摆**：鲸鱼刺绣完整，白围裙上缘干净，蓝色裙布的竖纹两者相同。
9. **脚部特写**：旧规则左脚鞋面一大块灰黑色块、鞋尖形状塌陷；本轮两只鞋的鞋面、
   鞋带口、鞋尖高光都正常（见 5.3）。这是本轮最明显的一处「旧规则差、新规则好」。
10. **Spot**：`tmp/spot/m258/cmp_front/side/back/top.png` 与两个特写——斑纹位置、
    轮廓、角/耳与 M2.57 的统一 32 级资产看不出差别；`closeup_head` 修复参考缓存后
    也正常。

没有看到的（本轮没查）：位移等级降到 8 的片在 24 环绕之外的极端视角（例如贴脸仰视）
是否会出现曲面台阶；G2/G3 两组没有出图（只看了数字）。

## 7. 测试与耗时（F）

- `tests/test_m2_58_format.py`（新）：8 条，0.3 s。`tests/test_m2_57_generic.py` 5 条
  1.3 s（通用入口默认 intrinsic 后仍通过）。`tests/test_asset_bake.py` 15 条 0.4 s。
- 改了两个慢测试（只改 `tests/`，对应脚本没动）：
  - `tests/test_m2_56_alloc.py::test_route_is_chosen_by_error`：合成网格从
    48×4 环带 / 24×10 球缩到 20×3 / 16×8，**21.5 s → 0.9 s**（并发编译时 2.1 s），
    四条断言（环带选 rim/sheet、球选 blob、赢家不是全分量最优）不变。
  - `tests/test_m2_54_alloc.py` 的 module fixture：候选档位 `LADDER` 从 10 档缩到
    7 档（0.4/0.6/0.8/1.0/1.3/1.8/2.6，保留 1.0 附近的三档，ε 二分的单调性才成立），
    **2.3 s → 1.6 s**，五个测试全部通过。
- 全量 `python -m pytest`（超时 600 s）：三次实测 **469 passed / 1 skipped，
  65.7 s / 64.8 s / 65.4 s**，仍比 60 s 目标慢 5–6 s。慢的不是本轮的文件：
  `test_density.py` 两个 setup 13.2 s（teapot 参考 256×256 细分 + torus 32×32）、
  `test_spring.py` setup 4.2 s、另一个代理这一轮新加的 `test_m2_60_quadops.py` 4.0 s。
  本轮的三个相关文件合计 ~2.6 s。三次都与其他代理的编译并发跑，数字偏悲观；
  把时间上限用在改这两个文件上（24 s → 2.7 s）已经是本轮能做的部分，
  剩下 5–6 s 不在本任务范围（见第 9 节第 7 条）。
- 收尾时的两次失败是版本号断言：`test_asset_format.py::test_version_mismatch`
  （改成 0.6.0 这个未实现版本）与 `test_m2_46_shared_asset.py::test_format_version_is_bumped`
  （改成 `0x00050000`），已修，之后全绿。

## 8. 改了哪些文件

| 文件 | 改动 |
|---|---|
| `sru/asset/format.py` | 0.5.0：`FORMAT_VERSION=0x00050000`、`FORMAT_VERSION_LEGACY=0x00040001`；`SruAsset.bake_disp_level_log2` + `level_log2_tables()` / `has_split_levels()`；写 BAKE ver=4（两张表）或 ver=2/3（相同时退回 0.4.1）；读 ver=1/2/3/4 与 0.2–0.5 文件头；`_validate` 检查两表长度 |
| `sru/asset/bake.py` | `BakeResult.disp_levels` + `level_color/level_disp`；`bytes_by_patch` / `dense` 按各自的表；`_average_seams` 位移与 alpha 分别用对应的表；`_write_edges_into_maps` / `_build_shared_edge_arrays` 用位移表；`_intrinsic_levels` 返回两张表 + **颜色下限 `color_min_level=16`（非常数色片）** + 分位数位移判据参数 + 试点场写进 dump；`bake_asset` 加 `cap_max_mm` / `same_face_hits`；META 只在两张表不同时加 `disp_level_hist` / `bytes_disp` / `seam_pairs_disp` |
| `sru/asset/levels.py` | `disp_content_level` 改成「95 分位 ≤ max、最大 ≤ 4×max、RMS ≤ rms」；`DEFAULTS` 加 `disp_quantile` / `disp_max_factor` / `color_min_level`；文档更新 |
| `sru/asset/compile.py` | 写两张等级表；`--color-min-level` / `--disp-quantile` / `--disp-max-factor`；`verify_roundtrip` 检查两表；打印两套直方图 |
| `sru/asset/render.py` | 新增 `level_tables` / `patch_levels` / `dense_maps` / `bake_bytes`（所有脚本统一走这四个函数） |
| `sru/asset/generic.py` | 删掉运行期覆盖（`_patched_probe_cap` / `_patched_same_face`），改成传 `cap_max_mm=48` / `same_face_hits=False`；默认等级规则切到 intrinsic；写两张表 |
| `scripts/m2_5_eval.py` | `dense_maps` 调 `render.dense_maps`；`_stored_bytes` 调 `render.bake_bytes`（颜色按 BC1 算，旧的按 RGB565 多算了一倍）；level_hist 旁边加 `disp_level_hist` |
| `scripts/m2_43_disp.py` / `m2_45_probe.py` / `m2_47_deform.py` | 位移取样器/分组按位移表 |
| `scripts/m2_46_hair.py` / `m2_52_diag.py` / `m2_53_levels.py` | 颜色比较按颜色表 |
| `scripts/m2_53_table.py` / `m2_53_vis.py` / `m2_55_bytes.py` / `m2_54_audit.py` / `m2_57_eval.py` | 字节拆分按两张表；`m2_54_audit` 切片时两张表都切；`m2_57_eval` 的字节统计改用 `render.bake_bytes` |
| `scripts/m2_57_compile_obj.py` | `--level-rule` 默认 intrinsic |
| `tests/test_m2_58_format.py`（新） | 8 条格式/判据测试 |
| `tests/test_m2_56_alloc.py` / `test_m2_54_alloc.py` | 慢测试缩小（见第 7 节） |
| `tests/test_asset_format.py` / `test_m2_46_shared_asset.py` | 版本号断言更新 |
| `docs/spec/asset-format-v0.md` | 版本 0.5.0；第 16 节（两张等级表、位宽、兼容、硬件 3 比特字段、边列规则） |
| `docs/results/m2_58_split_levels.md`（新） | 本文 |
| `README.md` / `docs/SRU-总体计划书.md` | 加 M2.54 / M2.56 / M2.57 / M2.58 四行 |

新脚本（都在 `tmp/`，不入库）：`m258_disp_scan.py`（阈值扫描）、`m258_bytes.py`
（字节拆分）、`m258_dots_probe.py`（色点诊断，没得出结论）、`m258_run_d.sh`、
`m258_fmt_probe.py`。新资产也都在 `tmp/`（`m258_g1/g2/g3/reduced/m254.sru`、
`m258_default.sru`、`tmp/spot/m258_600.sru`），没有覆盖任何保护文件
（`tmp/mingyue_5000.sru`、`m2_40_base`、`m247_*`…`m257_*`、`tmp/cage_grid/5000`、
`tmp/fit/5000`、`tmp/rd47`、`tmp/cage_mix/*`、`tmp/spot/spot_*` 都没动；
`tmp/m258_int.sru` 是颜色下限之前的中间产物，留作对照）。

## 9. 没做到 / 需要决定

1. **D1 差 4 个孤立色点，所以默认规则没有切换**（E 没做）。字节、颜色、深度、
   环绕四项全部达标，唯一越线是 `shot_face.color_dots` 555 对 540（限 550.8）。
   三条证据说明它来自「位移贴图从 32 级变原生 16 级」：三组阈值都是 554–555、
   32 级颜色片数与 M2.55 的 E 完全相同（10 059 片）、E（位移按 32 存）是 541。
   把位移抬回 32 需要 10 059 片 × 768 B ≈ **7.7 MB**，直接越过 15.60 MB。
   需要决定：(a) 接受这 +15 个色点（比旧规则多 2.8%，绝对数 15 个）并把默认切到
   intrinsic；(b) 只对「颜色是 32 且位移内容需要 16」的片把位移抬到 32（字节会
   超预算）；(c) 给边列单独的更高分辨率（语义改动）。本轮按任务 E 的规则没有切。
2. **位移判据的分位数版仍然把 95.7% 的片留在 16 级**，与 M2.55 的纯 max 判据几乎
   一样（688 片 vs 596 片降档）。真正的原因不是单个纹素，而是 16×16 试点场自身的
   高频内容；本轮只是把「单个离群纹素」这一类排除掉（两条测试证明），**没有**
   实现 M2.55 建议的 3×3 平滑对比（时间不够）。如果要让位移等级真正降下来，建议
   下一轮先试「试点场 3×3 中值后再比」，并接受位移细节的损失。
3. **脸部孤立色点这一项与位移等级绑在一起**，而验收口径把它算在「颜色」里。若
   下一轮要用 intrinsic 当默认，建议把这一项的口径写清（是否允许 +2.8% / 绝对 +15）。
4. **`.sru` 0.5.0 的旧读取器不兼容**：0.5.0 文件在旧代码里会因为版本号直接拒绝。
   这是有意的（BAKE ver=4 布局不同），但意味着「同一份资产同时喂新旧两条渲染
   管线」需要重编或加兼容读取。
5. **`bake_bytes` / `_stored_bytes` 的口径修正**：旧代码把颜色按 RGB565 2 B/纹素
   算，实际文件是 BC1（L²/2），历史结果文档里的 `bake_bytes` 字段因此偏大一倍；
   本轮改成按实际存放算（不影响任何画面指标）。
6. **`tmp/spot/_ref/s512/closeup_head.npz` 是坏缓存**（已在 5.4 说明并重算）。
   如果别的流程复用了这份缓存，`closeup_head` 的 IoU 会掉到 0.51。
7. **全量测试 64.8 s**，仍超 60 s 目标 4.8 s。本轮的两个文件已经从 24 s 降到 2.7 s，
   剩下的慢点在 `test_density.py`（13.2 s setup）、`test_spring.py`（4.2 s）和另一个
   代理新加的 `test_m2_60_quadops.py`（4.0 s），不在本轮范围。
8. **没有做的**：没有验证 0.5.0 资产的 CUDA 后端逐位一致（`render_kwargs` 不变，
   dense map 形状与 0.4.1 相同，理论上无影响）；没有给 `m2_53_table.py` 的
   `--assets` 列表补 G2/G3（用第 3 节表格代替）；没有重跑 M2.53/M2.55 的
   历史实验台。
