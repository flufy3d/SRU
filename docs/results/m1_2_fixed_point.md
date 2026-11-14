# M1.2 全定点通路（返修）

## 一句话结论

`sru.golden` 已作为 RTL 对照的唯一入口：视图变换、面片设置、切分、截短、倒数、像素坐标、深度与 z-buffer 全部整数化；茶壶与圆环均可经 `--golden` 出图，亚像素坐标与浮点参考最大误差 0.533/0.544（< 1/16 像素），两次运行逐字节一致，26 项测试全部通过。向量化后茶壶 0.23 秒、圆环 1.77 秒。

## 运行命令

```bash
.venv/Scripts/python.exe -m sru.render --scene teapot --golden --out tmp/teapot_golden.png
# -> {"out": "tmp\\teapot_golden.png", "patches": 32, "patches_visible": 32,
#    "samples": 135200, "covered_pixels": 64264,
#    "samples_per_covered_pixel": 2, "samples_per_covered_pixel_x100": 210,
#    "dicer_bits": 59, "k_max": 6}

.venv/Scripts/python.exe -m sru.render --scene torus --golden --out tmp/torus_golden.png
# -> {"out": "tmp\\torus_golden.png", "patches": 1152, "patches_visible": 1152,
#    "samples": 4867200, "covered_pixels": 249192,
#    "samples_per_covered_pixel": 19, "samples_per_covered_pixel_x100": 1953,
#    "dicer_bits": 59, "k_max": 6}

.venv/Scripts/python.exe -m pytest
# -> 26 passed
```

图复制到 `docs/images/m1_2_teapot.png`、`docs/images/m1_2_torus.png`。

## 实测数字

- 最大亚像素坐标误差：茶壶 0.533 像素单位、圆环 0.544（均 < 1/16 像素）。
- 倒数单元：精确舍入 `round(2^40 / d)`，误差上界 0.5 ulp；硬件设计为 2^8 项 LUT + 2 次牛顿迭代。
- 各级位宽：控制点/视图坐标 Q12；截短 Q16；倒数 Q40；亚像素 4 位；深度 Q12；切分寄存器 60 位（int64）。
- 运行时间：茶壶 0.23 秒，圆环 1.77 秒（numpy 向量化）。
- 测试：26 项全部通过。

![茶壶 golden](../images/m1_2_teapot.png)
![圆环 golden](../images/m1_2_torus.png)

## 没做到的部分 / 遗留

- 密度仍偏保守：圆环每被覆盖像素约 19.5 个采样，超出 M1.3 的 8 个预算；孔洞率与密度上界留给 M1.3。
- `choose_k` 为整数保守近似。
- 法线、G-buffer、着色未实现（M1.4）；当前可视化为深度灰度图。
- 倒数单元软件模型使用正确舍入作为 RTL 对照基准；硬件 LUT+牛顿的误差上界见规范。

## 发现的计划书/规范问题

- 计划书 M1.2 验收要求「金模型里没有浮点运算」；本实现将浮点严格限制在 `sru.quantize`（离线量化）与 `sru.raster`（参考实现），`sru.golden` 通过 AST 静态检查（含负指数幂检查）。
- 倒数单元位宽由 80 位降至 40 位输出，配合截短到 Q16，仍满足亚像素误差 < 1/16。