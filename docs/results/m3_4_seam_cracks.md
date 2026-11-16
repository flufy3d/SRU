# 脸皮公共边单像素裂缝：诊断与修法（2026-11-16）

一句话结论：裂缝不是位移、也不是像素中心落在公共边上的归属问题，而是 **`sru/stitch.py` 的
`flip` 归一化把公共边参数写成降序**，导致反向前后的缝合配对全部被 `lo_n >= hi_n` 跳过，
粗侧弦与细侧折线之间那条亚像素缝从未被扇形补齐。修正后同一帧裂缝 **40 像素 / 31 处 →
18 像素 / 10 处**。

## 复现与命令

```sh
.venv/Scripts/python.exe -X utf8 tmp/chin_probe.py tmp/mingyue_5000.sru 16 3.2 1.44
.venv/Scripts/python.exe -X utf8 tmp/diag_chin.py tmp/mingyue_5000.sru 16 3.2 1.44
.venv/Scripts/python.exe -X utf8 tmp/diag_cover.py      # 单像素覆盖判定
.venv/Scripts/python.exe -X utf8 tmp/diag_cover2.py     # 裂缝像素到公共边折线的距离
.venv/Scripts/python.exe -X utf8 tmp/diag_rest.py       # 剩余裂缝点的邻域材质
```

裂缝统计口径：非脸皮（材质 12）像素，且 7×7 邻域脸皮占比 > 0.6（`scipy.ndimage.uniform_filter`）。

## (a)–(e)

| 项 | 实测 |
|---|---|
| (a) 不加位移 | 39 像素 / 31 处（vs 40 / 31）→ 裂缝与位移无关 |
| (b) 中性姿态（`asset.control_points`） | 65 像素 / 42 处（+位移与+位移结果逐像素相同）→ 与表情/蒙皮无关 |
| (c) 4 对指定面片公共边 | 同参数采样点屏幕坐标 max L1 = 0 Q4（含位移、不含位移都是 0）；级数不同：6776/6779 = E1 vs E3，6803/6804 = E1 vs E2，7129/7397 = E2 vs E1，6803/6806 = E2 vs E2；边界顶点 22530 个全部落在 `u/v ∈ {0,65536}`，原始贴图值非零 0 个 → 边界位移恒为 0 |
| (d) 类型 | 全部是「级数不同的缝合扇形」缺失；不是同幂次普通边，也不是四片角点 |
| (e) 左上规则 | 不是原因。裂缝像素中心到公共边折线的距离 0.05–1.3 Q4（个别 >10 Q4 的是材质边界），像素中心落在**缝里**而不是恰好落在边上 |

## 原因

`stitch.build()` 里反向前后：

```python
if p["flip"]:
    nums = top - nums          # 原来升序 → 变成降序
    V = V[::-1].copy()
```

之后 `lo_n = max(N[0])`、`hi_n = min(N[-1])` 与 `np.searchsorted(N, ...)` 都假设 N 升序，
于是 `lo_n >= hi_n` 恒成立，配对直接 `continue`（全帧 `pairs_skipped = 1099` vs
`interfaces = 568`）。这些边正是粗侧（E=1，整条边一根弦）与细侧（E=3）之间的缝，
缝宽 0.1–1 像素，所以表现为单像素深红点（透出后面的嘴唇/口腔内壁）。

## 修法（已实现，`sru/stitch.py` 2 行）

```python
nums = top - nums[::-1]        # 反转后再取补，N 仍升序且与 V 一一对应
V = V[::-1].copy()
```

不是通用三角形光栅化：仍然只补「已有边界顶点构成的扇形」，拓扑和属性都没变。

## 修后

| 帧/配置 | 修前 | 修后 |
|---|---|---|
| frame 16 / 带位移 / 有表情 | 40 像素 / 31 处 | **18 像素 / 10 处** |
| frame 16 / 无位移 | 39 / 31 | 17 / 10 |
| 中性姿态 / 带位移 | 65 / 42 | 10 / 4 |
| 中性姿态 / 无位移 | 65 / 42 | 10 / 4 |

缝合统计：`interfaces 568 → 1490`，`pairs_skipped 1099 → 177`，`triangles 1928 → 4083`。

剩下的 10 处（18 像素）全部在**脸皮与嘴唇/其它材质**的面片边界上（邻域材质 12 与 1/16），
不是脸皮-脸皮公共边；属于 M1.7 已记录的轮廓弦高内缩，与本次缺陷无关。

测试：`python -m pytest tests/ -q -k "golden or microquad or raster or cull"` → **52 passed**。

## 没做到 / 待办

1. 只测了 `expression_combo` 第 16 帧一帧，没有跑整段片段或多分辨率。
2. 修后 `common_dev_max_q4` 从 19 升到 29、`endpoint_mismatch` 872 → 1610、`degenerate`
   7302 → 16787（这些统计此前在降序参数下是错的，新数字才是真实值），没有进一步追查
   这 1.8 像素级的位置偏差来自哪里（怀疑是逐面片 `sc` 不同导致 `round_div` 不同）。
3. 剩余裂缝（材质边界）没有修：那是轮廓/边界覆盖问题，需要另立一项。
